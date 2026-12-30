//! lmcpp server registrations
//! ==========================
//!
//! A launch claims its socket before spawning. The process that owns the
//! claim changes from launcher to child while the launch ID stays fixed.

use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroU128},
    sync::{Arc, Mutex, OnceLock, Weak},
};

use holobase::{
    database, holobase,
    logical::{CloseErr, TableErr},
    record_table,
};

use super::FileId;
use crate::server::{
    ipc::uds::SocketId,
    process::{
        error::{ProcessError, Result},
        pid::identity::{ProcessIdentity, State},
    },
};

// This mutex only transfers process-local ownership. Opening, transactions
// and closing all run outside it. A guard holds only a Weak reference.
static REGISTRY: Mutex<RegistryState> = Mutex::new(RegistryState::Idle);

enum RegistryState {
    Idle,
    Active(Arc<Registry>),
    Closing,
}

#[derive(Default)]
struct Registry {
    database: OnceLock<ServerRegistry>,
}

/// Close this application's shared registry after calling [`crate::LmcppServer::stop`]
/// on each server. This operation leaves running processes alone.
///
/// Safe to repeat. A later launch reopens the registry. If a launch, a server,
/// a snapshot or another shutdown is still active, retry after it finishes.
/// Pending client cleanup also keeps the registry in use. These cases return
/// [`ProcessError::RegistryInUse`] inside [`crate::LmcppError::Process`].
/// A storage error consumes the database handle.
///
/// This can wait for disk I/O or internal file locks. Server destructors
/// never call it. Skipping shutdown can require recovery on the next open.
pub fn shutdown() -> crate::LmcppResult<()> {
    let database = {
        let mut state = REGISTRY.lock().expect("registry ownership lock");
        let registry = match &mut *state {
            RegistryState::Idle => return Ok(()),
            RegistryState::Closing => return Err(ProcessError::RegistryInUse.into()),
            RegistryState::Active(registry) => registry,
        };
        // get_mut excludes both in-flight operations and weak references held
        // by live registrations. No new references can be issued under the lock.
        let registry = Arc::get_mut(registry).ok_or(ProcessError::RegistryInUse)?;
        let Some(database) = registry.database.take() else {
            *state = RegistryState::Idle;
            return Ok(());
        };
        *state = RegistryState::Closing;
        database
    };
    let result = database.close();
    let mut state = REGISTRY.lock().expect("registry ownership lock");
    *state = RegistryState::Idle;
    match result {
        Ok(()) => Ok(()),
        Err(CloseErr::Database(error)) => Err(Registration::failure(error).into()),
        Err(CloseErr::SnapshotsOpen(database)) => {
            *state = RegistryState::Active(Arc::new(Registry {
                database: OnceLock::from(database),
            }));
            Err(ProcessError::RegistryInUse.into())
        }
    }
}

#[cfg(feature = "integration-tests")]
pub fn open_test_registry(root: &std::path::Path) -> crate::LmcppResult<()> {
    shutdown()?;
    Registry::open(|| Ok(root.join("servers.holobase")))?;
    Ok(())
}

impl Registry {
    fn shared() -> Result<Arc<Self>> {
        Self::open(|| {
            let project = directories::ProjectDirs::from("com", "llama_cpp_toolchain", "lmcpp")
                .ok_or_else(|| Registration::failure("cannot locate local lmcpp data directory"))?;
            let directory = project.data_local_dir();
            std::fs::create_dir_all(directory).map_err(Registration::failure)?;
            Ok(directory.join("servers.holobase"))
        })
    }

    fn open(path: impl FnOnce() -> Result<std::path::PathBuf>) -> Result<Arc<Self>> {
        let registry = {
            let mut state = REGISTRY.lock().expect("registry ownership lock");
            match &*state {
                RegistryState::Closing => return Err(ProcessError::RegistryInUse),
                RegistryState::Active(registry) => Arc::clone(registry),
                RegistryState::Idle => {
                    let registry = Arc::new(Self::default());
                    *state = RegistryState::Active(Arc::clone(&registry));
                    registry
                }
            }
        };
        if registry.database.get().is_none() {
            let database = ServerRegistry::builder()
                .open_shared_or_create(&path()?)
                .map_err(Registration::failure)?;
            // Concurrent first launches can race to install the same shared file.
            if let Err(extra) = registry.database.set(database) {
                extra.close().map_err(Registration::failure)?;
            }
        }
        Ok(registry)
    }

    fn db(&self) -> &ServerRegistry {
        self.database.get().expect("registry was opened before use")
    }
}

#[derive(Debug)]
pub struct Registration {
    registry: Weak<Registry>,
    host: String,
    pub owner: NonZeroU128,
}

impl Registration {
    pub fn reserve(host: &str) -> Result<Self> {
        if !Registrant::valid_host(host) {
            return Err(ProcessError::CommandFailed {
                action: "reserve server endpoint",
                source: "expected a single nonempty host".into(),
            });
        }
        let key = SocketId::endpoint_key(host).map_err(Self::failure)?;
        let registry = Registry::shared()?;
        let db = registry.db();
        let stale = db.stale(&key)?;
        let claim = Self {
            registry: Arc::downgrade(&registry),
            host: key,
            owner: NonZeroU128::new(uuid::Uuid::new_v4().as_u128()).expect("UUID v4 is nonzero"),
        };
        let mut launcher = claim.record(std::process::id())?;
        // Reserve first. Carry forward the previous socket identity until
        // the path is free, in case this launcher is itself interrupted.
        db.write(|tx| {
            for (key, observed) in &stale {
                if tx.remove_if_unchanged(key, observed)? && *key == claim.host {
                    launcher.socket = observed.socket;
                }
            }
            tx.servers.insert(&claim.host, &launcher)
        })
        .map_err(|e| match e {
            TableErr::KeyExists => ProcessError::EndpointInUse { host: host.into() },
            other => Self::failure(other),
        })?;
        if host.ends_with(".sock")
            && let Err(error) = Self::prepare_socket(host, launcher.socket)
        {
            // Preserve evidence for a future retry if inspection failed.
            let restore = db.write(|tx| {
                if tx.remove_claim(&claim)? == Removal::Removed
                    && launcher.socket.is_some()
                    && let Some((_, previous)) = stale.iter().find(|(key, _)| *key == claim.host)
                {
                    tx.servers.insert(&claim.host, previous)?;
                }
                Ok::<_, TableErr>(())
            });
            if let Err(rollback) = restore {
                crate::error!("Failed to roll back reservation of {host}: {rollback}");
            }
            return Err(error);
        }
        Ok(claim)
    }

    fn prepare_socket(host: &str, previous: Option<FileId>) -> Result<()> {
        let path = std::path::Path::new(host);
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Self::failure(e)),
            Ok(_) => {}
        }
        // An unpinned inode can be reused after a crash.
        #[cfg(unix)]
        let previous = previous.filter(FileId::has_creation_time);
        if let Some(id) = previous
            && SocketId(id).reclaim(path).map_err(Self::failure)?
        {
            return Ok(());
        }
        Err(ProcessError::EndpointInUse { host: host.into() })
    }

    fn record(&self, pid: u32) -> Result<Registrant> {
        let process = ProcessIdentity::capture(pid)?;
        Ok(Registrant {
            owner: self.owner,
            pid: process.pid,
            started: process.started,
            socket: None,
        })
    }

    pub fn publish(&self, pid: u32) -> Result<()> {
        let child = self.record(pid)?;
        self.update(|current| *current = child)
    }

    pub fn record_socket(&self, id: SocketId) -> Result<()> {
        self.update(|current| current.socket = Some(id.0))
    }

    fn update(&self, change: impl FnOnce(&mut Registrant)) -> Result<()> {
        let updated = self
            .registry()
            .db()
            .write(|tx| {
                let Some(mut current) = tx.servers.get(&self.host)?.map(|row| row.to_owned())
                else {
                    return Ok(false);
                };
                if current.owner != self.owner {
                    return Ok(false);
                }
                change(&mut current);
                tx.servers.replace(&self.host, &current)
            })
            .map_err(Self::failure)?;
        if !updated {
            return Err(ProcessError::EndpointInUse {
                host: self.host.clone(),
            });
        }
        Ok(())
    }

    // A failed spawn leaves a claim for a *live* launcher. Finish rolling it
    // back as part of startup, since liveness checks cannot reclaim it yet.
    pub fn cancel_launch(self) -> Result<()> {
        self.registry()
            .db()
            .write(|tx| tx.remove_claim(&self))
            .map_err(Self::failure)?;
        Ok(())
    }

    pub fn release(self) -> Result<Option<Removal>> {
        let outcome = self
            .registry()
            .db()
            .try_write(|tx| tx.remove_claim(&self))
            .map_err(Self::failure)?;
        if outcome.is_none() {
            crate::trace!("Registry busy, deferring cleanup of {}", self.host);
        }
        Ok(outcome)
    }

    fn registry(&self) -> Arc<Registry> {
        self.registry
            .upgrade()
            .expect("a registration prevents shutdown")
    }

    fn failure(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ProcessError {
        ProcessError::Registration {
            source: source.into(),
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Removal {
    Removed,
    Missing,
    Replaced,
}

#[holobase]
#[derive(Debug, PartialEq)]
struct Registrant {
    owner: NonZeroU128,
    pid: NonZeroU32,
    started: NonZeroU64,
    socket: Option<FileId>,
}

impl Registrant {
    fn valid_host(host: &str) -> bool {
        !host.is_empty() && !host.contains([',', '\0'])
    }
}

record_table!(String, Registrant, Servers, 2);
database! {
    ServerRegistry<1> {
        servers: Servers<2>,
    }
}

impl ServerRegistry {
    fn stale(&self, requested: &str) -> Result<Vec<(String, Registrant)>> {
        let rows = {
            let snapshot = self.read().map_err(Registration::failure)?;
            let mut rows = Vec::new();
            for row in snapshot.servers.range(..).map_err(Registration::failure)? {
                let (key, item) = row.map_err(Registration::failure)?;
                let host = key.to_owned();
                if !Registrant::valid_host(&host) {
                    return Err(Registration::failure("invalid server endpoint"));
                }
                rows.push((host, item.to_owned()));
            }
            rows
        };
        Ok(rows
            .into_iter()
            .filter(|(host, row)| {
                let process = ProcessIdentity {
                    pid: row.pid,
                    started: row.started,
                };
                // Only a claimant of that path may reclaim a leftover socket.
                matches!(process.state(), State::Stale)
                    && (host == requested
                        || row.socket.is_none()
                        || std::path::Path::new(host)
                            .symlink_metadata()
                            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound))
            })
            .collect())
    }
}

impl ServerRegistryWrite<'_> {
    fn remove_claim(&mut self, claim: &Registration) -> std::result::Result<Removal, TableErr> {
        match self
            .servers
            .get(&claim.host)?
            .map(|row| row.to_owned().owner)
        {
            None => return Ok(Removal::Missing),
            Some(owner) if owner != claim.owner => return Ok(Removal::Replaced),
            _ => {}
        }
        self.servers.remove(&claim.host)?;
        Ok(Removal::Removed)
    }

    fn remove_if_unchanged(
        &mut self,
        host: &str,
        observed: &Registrant,
    ) -> std::result::Result<bool, TableErr> {
        if self
            .servers
            .get(host)?
            .is_some_and(|row| row.to_owned() == *observed)
        {
            return self.servers.remove(host);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        env,
        path::Path,
        process::{Child, Command},
        time::{Duration, Instant},
    };

    use wait_timeout::ChildExt;

    use super::*;
    use crate::server::process::{
        guard::ServerProcessGuard, kill_pid, pid_alive, tests_helpers::waiting_shell,
    };

    struct Application<'a> {
        path: &'a Path,
        db: &'a ServerRegistry,
    }

    // Run each application in its own process with one isolated registry.
    #[test]
    fn registration_lifecycle() {
        let Some(path) = env::var_os(Application::DB) else {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("servers.holobase");
            let racers = ["left", "right"].map(|role| Application::spawn(&path, role));
            let mut exits = racers.map(|child| Application::wait(child, 15));
            exits.sort();
            assert_eq!(exits, [Some(0), Some(Application::INTERRUPTED)]);
            assert_eq!(
                Application::wait(Application::spawn(&path, "owner"), 40),
                Some(0)
            );
            // A writable open could repair the file and hide a missed close.
            let reopened = ServerRegistry::read_existing(&path).unwrap();
            assert_eq!(reopened.servers.len().unwrap(), 0);
            drop(reopened);
            dir.close().unwrap();
            return;
        };
        let path = Path::new(&path);
        let role = env::var(Application::PEER).unwrap();
        crate::shutdown().unwrap();
        if matches!(role.as_str(), "left" | "right") {
            return Application::compete(path, &role);
        }
        assert!(matches!(
            Registry::open(|| Ok(path.parent().unwrap().to_owned())),
            Err(ProcessError::Registration { .. })
        ));
        crate::shutdown().unwrap();
        let registry = Registry::open(|| Ok(path.to_owned())).unwrap();
        let app = Application {
            path,
            db: registry.db(),
        };
        if role == "peer" {
            app.peer();
            drop(registry);
            crate::shutdown().unwrap();
            return;
        }
        app.ownership();
        app.contention();
        app.replacement();
        app.socket_recovery();
        Application::shutdown_and_reopen(path, registry);
    }

    impl Application<'_> {
        const DB: &str = "LMCPP_TEST_REGISTRY";
        const PEER: &str = "LMCPP_REGISTRY_PEER";
        const INTERRUPTED: i32 = 42;

        fn spawn(path: &Path, role: &str) -> Child {
            Command::new(env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(Self::DB, path)
                .env(Self::PEER, role)
                .spawn()
                .unwrap()
        }

        fn wait(mut child: Child, seconds: u64) -> Option<i32> {
            if let Some(status) = child.wait_timeout(Duration::from_secs(seconds)).unwrap() {
                return status.code();
            }
            let _ = child.kill();
            child.wait().unwrap();
            None
        }

        fn compete(path: &Path, role: &str) {
            // Race the first open. The winner stays alive until the other
            // application observes the conflict, then exits without cleanup.
            let deadline = Instant::now() + Duration::from_secs(10);
            let await_marker = |name: &str| {
                while !path.with_extension(name).try_exists().unwrap() {
                    assert!(Instant::now() < deadline, "missing {name} marker");
                    std::thread::sleep(Duration::from_millis(5));
                }
            };
            std::fs::write(path.with_extension(role), []).unwrap();
            await_marker(if role == "left" { "right" } else { "left" });
            Registry::open(|| Ok(path.to_owned())).unwrap();
            match Registration::reserve("contended") {
                Ok(_claim) => {
                    await_marker("rejected");
                    std::process::exit(Self::INTERRUPTED);
                }
                Err(ProcessError::EndpointInUse { .. }) => {
                    std::fs::write(path.with_extension("rejected"), []).unwrap();
                    crate::shutdown().unwrap();
                }
                Err(e) => panic!("unexpected reservation error: {e}"),
            }
        }

        fn lookup(&self, host: &str) -> Option<Registrant> {
            self.db
                .read()
                .unwrap()
                .servers
                .get(host)
                .unwrap()
                .map(|r| r.to_owned())
        }

        fn launch(host: &str) -> ServerProcessGuard {
            let mut cmd = waiting_shell();
            cmd.args(["--host", host]);
            ServerProcessGuard::launch(cmd, host).unwrap()
        }

        fn peer(&self) {
            assert!(matches!(
                Registration::reserve("first"),
                Err(ProcessError::EndpointInUse { .. })
            ));
            let other = Self::launch("second");
            assert_eq!(self.lookup("second").unwrap().pid.get(), other.pid());
            assert!(self.lookup("first").is_some());
            drop(other);
        }

        fn ownership(&self) {
            let abandoned = self.lookup("contended").unwrap();
            let recovered = Registration::reserve("contended").unwrap();
            assert_ne!(recovered.owner, abandoned.owner);
            assert_eq!(recovered.release().unwrap(), Some(Removal::Removed));

            let bad = Command::new(self.path.with_file_name("no-executable"));
            assert!(ServerProcessGuard::launch(bad, "failed").is_err());
            assert!(self.lookup("failed").is_none());

            let first = crate::LmcppServer::with_dummy_client(Self::launch("first"));
            let pid = first.pid();
            assert_eq!(Self::wait(Self::spawn(self.path, "peer"), 15), Some(0));
            assert_eq!(self.lookup("first").unwrap().pid.get(), pid);
            assert!(self.lookup("second").is_some());
            first.stop().unwrap();
            first.stop().unwrap();
            drop(first);
            assert!(!pid_alive(pid).unwrap());
            assert!(self.lookup("first").is_none());
        }

        fn contention(&self) {
            let deferred = Self::launch("busy");
            assert!(self.lookup("second").is_none());
            let dropped = Self::launch("drop");
            let dropped_pid = dropped.pid();
            let writer = ServerRegistry::builder()
                .open_shared_existing(self.path)
                .unwrap();
            writer
                .write(|_| {
                    deferred.stop().unwrap();
                    drop(dropped);
                    Ok::<_, TableErr>(())
                })
                .unwrap();
            writer.close().unwrap();
            assert!(!pid_alive(deferred.pid()).unwrap());
            assert!(!pid_alive(dropped_pid).unwrap());
            assert!(self.lookup("busy").is_some() && self.lookup("drop").is_some());
            drop(deferred);
        }

        fn replacement(&self) {
            let old = Self::launch("reuse");
            assert!(self.lookup("busy").is_none() && self.lookup("drop").is_none());
            kill_pid(old.pid()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while old.exit_status().unwrap().is_none() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let stale = self.db.stale("reuse").unwrap();
            assert_eq!(stale.len(), 1);
            let replacement = Self::launch("reuse");
            let (key, observed) = &stale[0];
            self.db
                .write(|tx| tx.remove_if_unchanged(key, observed))
                .unwrap();
            old.stop().unwrap();
            drop(old);
            let mut record = self.lookup("reuse").unwrap();
            assert_eq!(record.pid.get(), replacement.pid());
            assert_ne!(record.owner, observed.owner);
            assert!(pid_alive(replacement.pid()).unwrap());

            // Same live PID, different creation time.
            record.started = NonZeroU64::new(record.started.get() + 1).unwrap();
            self.db
                .write(|tx| tx.servers.insert("other", &record))
                .unwrap();
            assert_eq!(
                self.db.stale("reuse").unwrap(),
                vec![("other".into(), record)]
            );
            let last = crate::LmcppServer::with_dummy_client(Self::launch("other"));
            let pid = last.pid();
            replacement.stop().unwrap();
            drop(replacement);
            drop(last);
            assert!(!pid_alive(pid).unwrap());
            assert!(matches!(
                ServerRegistry::open_existing(self.path),
                Err(holobase::logical::DatabaseErr::AlreadyOpen)
            ));
            assert_eq!(self.lookup("other").unwrap().pid.get(), pid);
            let claim = Registration::reserve("other").unwrap();
            self.db.write(|tx| tx.remove_claim(&claim)).unwrap();
            assert_eq!(claim.release().unwrap(), Some(Removal::Missing));
        }

        fn socket_recovery(&self) {
            use socket2::{Domain, SockAddr, Socket, Type};

            let path = self.path.with_file_name("x.sock");
            let host = path.to_str().unwrap();
            let key = SocketId::endpoint_key(host).unwrap();
            let mut old = Self::launch(host);
            let socket = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
            socket.bind(&SockAddr::unix(&path).unwrap()).unwrap();
            socket.listen(1).unwrap();
            let id = SocketId::at(&path).unwrap().unwrap();
            old.record_socket(id).unwrap();
            let previous = old.terminate().unwrap().unwrap();
            // A stale PID alone never authorizes deleting a live listener.
            assert!(matches!(
                Registration::reserve(host),
                Err(ProcessError::EndpointInUse { .. })
            ));
            assert_eq!(self.lookup(&key).unwrap().socket, Some(id.0));
            drop(socket);
            Registration::reserve("unrelated")
                .unwrap()
                .release()
                .unwrap();
            assert!(self.lookup(&key).is_some());
            #[cfg(unix)]
            if !id.0.has_creation_time() {
                assert!(Registration::reserve(host).is_err());
                std::fs::remove_file(&path).unwrap();
            }
            let new = Registration::reserve(host).unwrap();
            assert!(!path.try_exists().unwrap());
            assert!(matches!(
                previous.record_socket(id),
                Err(ProcessError::EndpointInUse { .. })
            ));
            assert_eq!(previous.release().unwrap(), Some(Removal::Replaced));
            assert_eq!(self.lookup(&key).unwrap().owner, new.owner);
            new.cancel_launch().unwrap();

            std::fs::write(&path, b"replacement").unwrap();
            assert!(matches!(
                Registration::reserve(host),
                Err(ProcessError::EndpointInUse { .. })
            ));
            assert!(self.lookup(&key).is_none());
            assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        }

        fn shutdown_and_reopen(path: &Path, registry: Arc<Registry>) {
            let busy = || {
                assert!(matches!(
                    crate::shutdown(),
                    Err(crate::LmcppError::Process(ProcessError::RegistryInUse))
                ));
            };
            busy(); // An operation still holds the registry.
            let snapshot = registry.db().read().unwrap();
            drop(registry);
            busy(); // Holobase returned the handle for retry.
            assert_eq!(snapshot.servers.len().unwrap(), 0);
            drop(snapshot);

            let running = Self::launch("shutdown");
            let id = running.launch_id();
            busy(); // Only the guard's weak registration remains.
            assert!(pid_alive(running.pid()).unwrap());
            running.stop().unwrap();
            assert_eq!(running.launch_id(), id);
            crate::shutdown().unwrap();
            crate::shutdown().unwrap();
            drop(running);
            ServerRegistry::open_existing(path)
                .unwrap()
                .close()
                .unwrap();

            // A later launch may open a fresh registry in the same application.
            Registry::open(|| Ok(path.to_owned())).unwrap();
            let dropped = Self::launch("reopened");
            drop(dropped);
            assert!(matches!(
                ServerRegistry::open_existing(path),
                Err(holobase::logical::DatabaseErr::AlreadyOpen)
            ));
            Self::launch("reopened").stop().unwrap();
            crate::shutdown().unwrap();
        }
    }
}
