//! Server Process - Guard
//! ====================
//!
//! Launches and supervises a *single* instance of the inference‑server
//! binary, guaranteeing robust clean‑up across Linux, macOS and
//! Windows.
//!
//! Key responsibilities  
//! --------------------
//! * **Spawn** the server with validated command‑line arguments.  
//! * **Persist** a unique *pid‑file*.  
//! * **Contain** the server process (`PDEATHSIG` on Linux, a terminal of its
//!   own on macOS, a job object on Windows).  
//! * **Clean up** gracefully (`SIGTERM`/`Kill` → timeout → force kill)
//!   and delete artefacts on [`stop`](ServerProcessGuard::stop) or on `Drop`.
//!
//! The implementation favours **RAII** over global state.

use std::{
    io::Write,
    num::NonZeroU64,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    time::Duration,
};

use wait_timeout::ChildExt;

use super::{error::*, kill::*, output::OutputTail, pid::*, *};
use crate::server::types::start_args::ServerArgs;

/// RAII handle owning a running server instance.
///
/// Dropping the guard (or calling [`stop`](Self::stop)) kills the server process
/// and removes the pid‑file, regardless of the platform‑specific containment method.
///
/// **Platform notes**
/// | OS | Containment method | Extra field |
/// |----|--------------------|-------------|
/// | Linux | Process‑group + `prctl(PDEATHSIG)` | `_life` |
/// | macOS | Own terminal, which hangs up when the guard or the program is gone | `_life` |
/// | Windows | NT Job object (*kill‑on‑close*) | `_job` |
#[derive(Debug)]
pub struct ServerProcessGuard {
    process: std::sync::RwLock<ProcessState>,
    /// Absolute path to the pid‑file created on successful launch.
    pidfile: PathBuf,
    /// What the server writes to stderr; `None` if that isn’t piped.
    output: Option<OutputTail>,
    /// Windows‑only: RAII wrapper around the Job object.
    _job: attach::JobGuard,
    /// macOS: our end of the server’s terminal. Linux: keeps the launching thread alive.
    _life: attach::Lifeline,
}

#[derive(Debug)]
enum ProcessState {
    Attached(Child),
    Stopped { pid: u32, status: ExitStatus },
}

impl ServerProcessGuard {
    #[must_use]
    pub fn new(
        bin_path: &Path,
        bin_dir: &Path,
        pidfile_path: &Path,
        server_args: &ServerArgs,
    ) -> Result<Self> {
        debug_assert!(bin_path.is_file(), "Server binary path must be a file");
        debug_assert!(
            bin_dir.is_dir(),
            "Server binary directory must be a directory"
        );

        let mut cmd = Command::new(bin_path);
        cmd.current_dir(bin_dir);

        use cmdstruct::Command as _;
        // Always passed, because the server's default is four requests that share one context.
        let parallel = server_args.parallel.unwrap_or(NonZeroU64::MIN).to_string();
        cmd.args(server_args.command().get_args());
        // A second `--host` would replace the first, so one value lists both addresses.
        let ip = server_args.http.map(|http| http.ip.to_string());
        let hosts: Vec<_> = server_args.host.clone().into_iter().chain(ip).collect();
        if !hosts.is_empty() {
            cmd.args(["--host", &hosts.join(",")]);
        }
        cmd.args(["--parallel", &parallel]);
        if let Some(http) = server_args.http {
            // `localhost` refuses requests from other websites.
            cmd.args(["--port", &http.port.to_string()])
                .args(["--cors-origins", "localhost"]);
        }
        let web_ui = server_args.http.is_some_and(|http| http.web_ui);
        cmd.arg(if web_ui { "--webui" } else { "--no-webui" })
            .stderr(Stdio::piped());

        let mut pidfile_handle = create_pidfile(&pidfile_path)?;

        let guard = match Self::new_inner(cmd, pidfile_path.to_path_buf()) {
            Ok(g) => g,
            Err(e) => {
                // start-up failed → remove the empty pid-file we just created
                let _ = std::fs::remove_file(&pidfile_path);
                return Err(e);
            }
        };
        let pid = guard.pid();
        if let Err(e) = writeln!(&mut pidfile_handle, "{}", pid) {
            let _ = std::fs::remove_file(&pidfile_path); // rollback on failure
            return Err(ProcessError::CommandFailed {
                action: "write pidfile",
                source: e.into(),
            });
        }

        // The kernel never gives PID 0 to user processes; catching a hypothetical failure from spawn early costs nothing in release builds.
        debug_assert!(pid > 0, "OS returned an invalid PID (0)");

        debug_assert!(
            matches!(
                std::fs::read_to_string(&guard.pidfile),
                Ok(ref contents) if contents.trim() == pid.to_string()
            ),
            "pid-file was not created or contains the wrong PID"
        );

        Ok(guard)
    }

    fn new_inner(cmd: Command, pidfile: PathBuf) -> Result<Self> {
        crate::info!("Starting ServerProcessGuard with command: {:?}", cmd);
        let guard = attach::attach(cmd, pidfile)?;
        Ok(guard)
    }

    /// Attempt a best‑effort, idempotent shutdown:
    /// 1. *Polite* → send `SIGTERM` / `TerminateProcess`.  
    /// 2. Wait up to `POLITE_WAIT`.  
    /// 3. *Force* → `kill(‑9)` / `TerminateProcess`.  
    /// 4. Delete the pid‑file (ignoring permissions errors).
    ///
    /// Logging is performed at **info** level for graceful exits and at
    /// **error** level for failures.
    pub fn stop(&self) -> Result<()> {
        let mut process = self.process.write().expect("Failed to acquire write lock");
        let ProcessState::Attached(child) = &mut *process else {
            return Ok(());
        };
        match Self::kill_child(child) {
            Ok(status) => {
                let pid = child.id();
                *process = ProcessState::Stopped { pid, status };
                // Waits until the rest of the log is shown.
                self.last_output();
                // Leave a pid-file that holds another PID.
                if std::fs::read_to_string(&self.pidfile)
                    .is_ok_and(|s| s.trim().parse::<u32>().is_ok_and(|other| other != pid))
                {
                    return Ok(());
                }
                match std::fs::remove_file(&self.pidfile) {
                    Ok(()) => {
                        debug_assert!(
                            !self.pidfile.exists(),
                            "pid-file should be gone after successful remove_file"
                        );
                    }
                    Err(e) => {
                        crate::error!("Failed to remove pidfile {:?}: {}", self.pidfile, e);
                    }
                }

                Ok(())
            }
            Err(e) => {
                crate::error!("Failed to stop server process: {}", e);
                Err(e)
            }
        }
    }

    /// `None` while the server runs. The exit status remains available after `stop()`.
    pub fn exit_status(&self) -> Result<Option<ExitStatus>> {
        let mut process = self.process.write().expect("Failed to acquire write lock");
        match &mut *process {
            ProcessState::Attached(child) => {
                child.try_wait().map_err(|e| ProcessError::CommandFailed {
                    action: "get exit status",
                    source: e.into(),
                })
            }
            ProcessState::Stopped { status, .. } => Ok(Some(*status)),
        }
    }

    /// The end of the server’s log. Call it when the server has ended.
    pub fn last_output(&self) -> String {
        self.output
            .as_ref()
            .map(OutputTail::last_lines)
            .unwrap_or_default()
    }

    fn kill_child(child: &mut Child) -> Result<ExitStatus> {
        if let Some(status) = child.try_wait().map_err(|e| ProcessError::CommandFailed {
            action: "get exit status",
            source: e.into(),
        })? {
            return Ok(status);
        }

        if let Err(e) = kill_pid(child.id() as u32) {
            crate::error!("Failed to send TERM to PID {}: {}", child.id(), e);
        }

        if let Some(status) =
            child
                .wait_timeout(POLITE_WAIT)
                .map_err(|e| ProcessError::CommandFailed {
                    action: "polite wait for exit",
                    source: e.into(),
                })?
        {
            crate::info!("Server process exited gracefully with status: {}", status);
            return Ok(status);
        }

        child.kill().map_err(|e| match e.kind() {
            std::io::ErrorKind::PermissionDenied => ProcessError::PermissionDenied {
                action: "force-kill",
                source: e.into(),
            },
            _ => ProcessError::CommandFailed {
                action: "force-kill",
                source: e.into(),
            },
        })?;

        match child
            .wait_timeout(Duration::from_secs(FORCE_KILL_TIMEOUT_SECS))
            .map_err(|e| ProcessError::CommandFailed {
                action: "wait after force-kill",
                source: e.into(),
            })? {
            Some(status) => {
                crate::info!("Server force-killed; exit status {status}");
                Ok(status)
            }
            None => Err(ProcessError::TerminationTimeout {
                operation: "force-kill",
                elapsed: Duration::from_secs(FORCE_KILL_TIMEOUT_SECS),
                leftovers: vec![child.id()],
            }),
        }
    }

    /// The original child PID. The OS can reuse it after the child exits.
    pub fn pid(&self) -> u32 {
        match &*self.process.read().expect("Failed to acquire read lock") {
            ProcessState::Attached(child) => child.id(),
            ProcessState::Stopped { pid, .. } => *pid,
        }
    }

    #[cfg(test)]
    pub fn dummy() -> Self {
        Self {
            process: ProcessState::Stopped {
                pid: 0,
                status: ExitStatus::default(),
            }
            .into(),
            pidfile: PathBuf::from("/dummy/path"),
            output: None,
            #[cfg(unix)]
            _job: (),
            #[cfg(windows)]
            _job: attach::JobGuard(None),
            #[cfg(all(unix, not(target_os = "macos")))]
            _life: std::sync::mpsc::channel().0,
            #[cfg(target_os = "macos")]
            _life: attach::Lifeline(None),
            #[cfg(windows)]
            _life: (),
        }
    }
}

impl Drop for ServerProcessGuard {
    fn drop(&mut self) {
        match self.stop() {
            Ok(()) => (),
            Err(e) => crate::error!("Failed to stop server process: {}", e),
        }
    }
}

// Linux ────────────────────────────
#[cfg(all(unix, not(target_os = "macos")))]
mod attach {
    //! Platform glue for `ServerProcessGuard`
    //!
    //! Each sub‑module provides:
    //! * a platform‑specific `attach` function that spawns the child and
    //!   returns a fully‑initialised [`ServerProcessGuard`], and
    //! * minimal helper types (`JobGuard`, `Lifeline`) whose sole purpose is
    //!   to automate resource release via `Drop`.

    use std::os::unix::process::CommandExt;

    use nix::{
        sys::{prctl::set_pdeathsig, signal::Signal},
        unistd::{Pid, setpgid},
    };

    use super::*;

    pub type JobGuard = ();

    /// Dropping it ends the thread that launched the server.
    pub type Lifeline = std::sync::mpsc::Sender<()>;

    pub fn attach(mut cmd: Command, pidfile: PathBuf) -> Result<ServerProcessGuard> {
        // Put the child in its own PGID **and** arm the parent-death signal.
        unsafe {
            cmd.pre_exec(|| {
                // Child becomes leader of a new process-group (PGID = its PID)
                setpgid(Pid::from_raw(0), Pid::from_raw(0))
                    .map_err(|e| std::io::Error::from_raw_os_error(e as i32))?;

                // Ensure the kernel delivers SIGTERM to the child if the parent dies
                set_pdeathsig(Some(Signal::SIGTERM))?;

                Ok(())
            })
        };
        // The signal is sent when the launching *thread* ends, not the program,
        // so launch from a thread that lives as long as the guard.
        let (life, guard_dropped) = std::sync::mpsc::channel();
        let (result, launched) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = result.send(cmd.spawn());
            let _ = guard_dropped.recv();
        });
        let launched = launched
            .recv()
            .expect("the launching thread sends its result");
        let mut child = launched.map_err(|e| ProcessError::CommandFailed {
            action: "spawn child process",
            source: e.into(),
        })?;
        Ok(ServerProcessGuard {
            output: child.stderr.take().map(OutputTail::follow),
            process: ProcessState::Attached(child).into(),
            pidfile,
            _job: (),
            _life: life,
        })
    }
}

// macOS ──────────────────────────────────────────────────
#[cfg(target_os = "macos")]
mod attach {
    //! Platform glue for `ServerProcessGuard`
    //!
    //! Each sub‑module provides:
    //! * a platform‑specific `attach` function that spawns the child and
    //!   returns a fully‑initialised [`ServerProcessGuard`], and
    //! * minimal helper types (`JobGuard`, `Lifeline`) whose sole purpose is
    //!   to automate resource release via `Drop`.

    use std::os::{fd::OwnedFd, unix::process::CommandExt};

    use nix::{
        errno::Errno,
        fcntl::{FcntlArg, FdFlag, fcntl},
        libc::{TIOCSCTTY, ioctl},
        pty::openpty,
        sys::signal::{SigHandler, Signal, signal},
        unistd::setsid,
    };

    use super::*;

    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct Lifeline(pub Option<OwnedFd>);

    // No manual Drop needed - OwnedFd handles it automatically!

    pub type JobGuard = (); // no job object on mac

    pub fn attach(mut cmd: Command, pidfile: PathBuf) -> Result<ServerProcessGuard> {
        // The server gets a terminal of its own. However this program ends, macOS closes
        // our end, which sends the server SIGHUP, like closing a terminal window.
        let terminal = openpty(None, None)
            // Rarely fails when another thread or program opens one at the same moment.
            .or_else(|_| openpty(None, None))
            .map_err(|e| ProcessError::CommandFailed {
                action: "open a terminal for the server",
                source: e.into(),
            })?;
        // A child that inherits our end would keep it open.
        fcntl(&terminal.master, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).map_err(|e| {
            ProcessError::CommandFailed {
                action: "set terminal flags",
                source: e.into(),
            }
        })?;

        cmd.stdin(terminal.slave);
        unsafe {
            cmd.pre_exec(|| {
                // Ignored in programs started with `nohup`, and inherited from them.
                signal(Signal::SIGHUP, SigHandler::SigDfl)?;

                // Only the leader of a new session can take over a terminal.
                setsid()?;
                Errno::result(ioctl(0, TIOCSCTTY.into(), 0))?;

                Ok(())
            })
        };
        let mut child = cmd.spawn().map_err(|e| ProcessError::CommandFailed {
            action: "spawn",
            source: Box::new(e),
        })?;

        Ok(ServerProcessGuard {
            output: child.stderr.take().map(OutputTail::follow),
            process: ProcessState::Attached(child).into(),
            pidfile,
            _job: (),
            _life: Lifeline(Some(terminal.master)),
        })
    }
}

// Windows ────────────────────────────────────────────────
#[cfg(windows)]
mod attach {
    //! Platform glue for `ServerProcessGuard`
    //!
    //! Each sub‑module provides:
    //! * a platform‑specific `attach` function that spawns the child and
    //!   returns a fully‑initialised [`ServerProcessGuard`], and
    //! * minimal helper types (`JobGuard`, `Lifeline`) whose sole purpose is
    //!   to automate resource release via `Drop`.

    use std::os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    };

    use windows::Win32::{
        Foundation::HANDLE,
        System::{JobObjects::*, Threading::CREATE_NEW_PROCESS_GROUP},
    };

    use super::*;

    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct JobGuard(pub Option<OwnedHandle>);

    // No manual Drop needed - OwnedHandle closes the job by itself.

    pub type Lifeline = (); // no lifeline on Windows

    pub fn attach(mut cmd: Command, pidfile: PathBuf) -> Result<ServerProcessGuard> {
        // ── 1. Create a job object ─────────────────────────────────────
        let hjob = unsafe {
            CreateJobObjectW(None, None).map_err(|e| ProcessError::CommandFailed {
                action: "CreateJobObjectW",
                source: Box::new(e),
            })?
        };

        // Job handle validity
        debug_assert!(!hjob.is_invalid(), "CreateJobObjectW returned NULL handle");

        // SAFETY: the handle was just created and nothing else closes it.
        let mut job_guard = JobGuard(Some(unsafe { OwnedHandle::from_raw_handle(hjob.0) }));

        // ── 2. Set “kill on job close” so dropping the handle nukes the tree ──
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        unsafe {
            SetInformationJobObject(
                hjob,
                JobObjectExtendedLimitInformation,
                &info as *const _ as _,
                std::mem::size_of_val(&info) as _,
            )
            .map_err(|e| ProcessError::CommandFailed {
                action: "SetInformationJobObject",
                source: Box::new(e),
            })?;
        }

        // ── 3. Spawn the child process normally ───────────────────────────────
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP.0);
        let mut child = cmd.spawn().map_err(|e| ProcessError::CommandFailed {
            action: "spawn",
            source: Box::new(e),
        })?;

        // ── 4. Put the child into the job ─────────
        let assign_res = unsafe { AssignProcessToJobObject(hjob, HANDLE(child.as_raw_handle())) };

        if let Err(e) = assign_res {
            if let Err(kill_err) = child.kill() {
                crate::error!(
                    "Failed to kill PID {} after AssignProcessToJobObject failed: {kill_err}",
                    child.id()
                );
            }
            drop(job_guard);
            return Err(ProcessError::CommandFailed {
                action: "AssignProcessToJobObject",
                source: Box::new(e),
            });
        }

        // ── 5. Success! Transfer ownership of the job handle ──────────────────────
        // Extract the handle without dropping it
        let hjob = job_guard
            .0
            .take()
            .expect("job handle should still be present");

        Ok(ServerProcessGuard {
            output: child.stderr.take().map(OutputTail::follow),
            process: ProcessState::Attached(child).into(),
            pidfile,
            _job: JobGuard(Some(hjob)), // RAII: handle closed (and tree killed) on Drop
            _life: (),                  // no lifeline semantics needed on Windows
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{
        process::{error::ProcessError, tests_helpers::*},
        types::start_args::ServerArgs,
    };
    /// Cross-platform helper: make a directory read-only so that, on Unix, a
    /// subsequent `std::fs::remove_file` call in it fails.
    fn make_dir_read_only(path: &std::path::Path) -> std::io::Result<()> {
        let meta = std::fs::metadata(path)?;
        let mut perms = meta.permissions();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            perms.set_mode(0o555);
        }
        #[cfg(windows)]
        {
            perms.set_readonly(true);
        }
        std::fs::set_permissions(path, perms)
    }

    // ───────────────────────── Consolidated happy- / sad-paths ─────────────

    /// Exercises shutdown after a natural exit and while the child is running.
    #[test]
    fn stop_variants() {
        // ── 1. Child has already exited ────────────────────────────────────
        {
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            let cmd = std::process::Command::new("true");
            #[cfg(target_os = "windows")]
            let cmd = {
                let mut c = std::process::Command::new("cmd");
                c.args(["/C", "exit", "0"]);
                c
            };

            let pf = tempfile::NamedTempFile::new().expect("tmp pidfile");
            let g = attach::attach(cmd, pf.path().into()).unwrap();
            let status = {
                let mut process = g.process.write().unwrap();
                let ProcessState::Attached(child) = &mut *process else {
                    panic!("expected a newly attached child");
                };
                child.wait().unwrap()
            };
            assert!(g.stop().is_ok(), "stop() should succeed after exit");
            assert_eq!(g.exit_status().unwrap(), Some(status));
        }

        // ── 2. Child still running; must be killed once ───────────────────
        {
            let td = tempfile::tempdir().unwrap();
            let pf = td.path().join("pid");
            let g = attach::attach(long_cmd(), pf).unwrap();
            assert!(g.stop().is_ok(), "stop() should succeed for live child");
            assert!(g.stop().is_ok(), "stop() should succeed twice");
        }
    }

    // ───────────────────────── Stand-alone negative paths ──────────────────

    #[test]
    fn attach_invalid_bin_path_errors() {
        let cmd = std::process::Command::new("definitely-does-not-exist-xyz");
        let td = tempfile::tempdir().unwrap();
        let pf = td.path().join("pid");
        assert!(crate::server::process::guard::attach::attach(cmd, pf).is_err());
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn new_guard_writes_pidfile() {
        let td = tempfile::tempdir().unwrap();
        let bin_dir = td.path();
        #[cfg(target_os = "macos")]
        let bin_path = Path::new("/usr/bin/true");
        #[cfg(all(unix, not(target_os = "macos")))]
        let bin_path = Path::new("/bin/true");
        let pf = td.path().join(format!("true_write_test.pid"));

        let guard = ServerProcessGuard::new(
            bin_path,
            bin_dir,
            &pf,
            &ServerArgs::builder()
                .model(bin_path.to_path_buf())
                .unwrap()
                .build(),
        )
        .unwrap();

        assert!(pf.exists(), "new() must create pid-file");
        let _ = guard.stop();
    }

    #[test]
    fn guard_drop_cleans_up() {
        let td = tempfile::tempdir().unwrap();
        let pf = td.path().join(TEST_EXE).join("drop-test");
        let pid = {
            let guard = attach::attach(long_cmd(), pf.clone()).unwrap();
            guard.pid()
        };
        std::thread::sleep(std::time::Duration::from_secs(2));
        assert!(!pf.exists(), "pid-file should be gone after Drop");
        assert!(!pid_alive(pid).unwrap());
    }

    #[test]
    fn stop_pidfile_removal_failure_is_ok() {
        let td = tempfile::tempdir().unwrap();
        let ro_dir = td.path().join("ro");
        std::fs::create_dir(&ro_dir).unwrap();
        let pf = ro_dir.join("pid");
        std::fs::write(&pf, "").unwrap(); // ensure remove_file will be attempted
        make_dir_read_only(&ro_dir).unwrap();

        let guard = attach::attach(long_cmd(), pf).unwrap();
        assert!(
            guard.stop().is_ok(),
            "stop() should ignore remove_file errors and still return Ok"
        );
    }

    #[test]
    fn new_guard_refuses_stale_pidfile() {
        let td = tempfile::tempdir().unwrap();
        let bin_dir = td.path();
        #[cfg(target_os = "macos")]
        let bin_path = Path::new("/usr/bin/true");
        #[cfg(all(unix, not(target_os = "macos")))]
        let bin_path = Path::new("/bin/true");
        #[cfg(windows)]
        let bin_path = std::env::current_exe().unwrap();
        let pf = bin_dir.join("stale.pid");
        std::fs::write(&pf, "9999").unwrap(); // simulate stale file

        let err = ServerProcessGuard::new(
            &bin_path,
            bin_dir,
            &pf,
            &ServerArgs::builder()
                .model(bin_path.to_path_buf())
                .unwrap()
                .build(),
        )
        .expect_err("should fail when pid-file already exists");

        match err {
            ProcessError::CommandFailed { action, .. } => {
                assert_eq!(action, "check pidfile existence");
            }
            _ => panic!("unexpected error variant: {err:?}"),
        }
    }
}
