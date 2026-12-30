//! Installation records identify the two managed directories and published
//! server. The per-version filesystem lock spans inspection and publication.
//! Holobase transactions only persist transitions between these steps.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, TryLockError, Weak},
};

use fs4::fs_std::FileExt;

use super::{
    backend::{ServerBackend, ServerCheck},
    builder::*,
};
use crate::{
    error::{LmcppError, LmcppResult},
    server::{
        persistence::{
            FileId,
            installations::{Backend, Installation, InstallationKey, InstallationRecord},
        },
        types::file::{ValidDir, ValidFile},
    },
};

pub struct LmcppRecipe {
    backend: ServerBackend,
    key: InstallationKey,
    initial: Option<InstallationRecord>,
    mode: InstallMode,
    expected_build_args: ArgSet,
    root_dir: ValidDir,
    version: String,
    lock: Arc<Mutex<()>>,
}

impl LmcppRecipe {
    const RECIPE_NAME: &'static str = "llama_cpp";

    const LLAMA_CPP_REPO_URL: &str = "https://github.com/ggml-org/llama.cpp";
    const LLAMA_CPP_ENV_OVERRIDE: &str = "LLAMA_CPP_INSTALL_DIR";

    pub fn new(
        override_root: &Option<PathBuf>,
        repo_tag: &str,
        backend: ServerBackend,
        mode: &InstallMode,
        build_args: ArgSet,
        if_missing: IfMissing,
    ) -> LmcppResult<Self> {
        assert!(!repo_tag.is_empty(), "Repo tag cannot be empty");
        assert!(
            !build_args.iter().any(|s| s.is_empty()),
            "A build argument cannot be empty"
        );
        let compute_backend = backend.compute_backend();
        let expected_build_args = build_args;
        #[cfg(any(
            target_os = "macos",
            all(feature = "cuda", any(windows, target_os = "linux"))
        ))]
        let mut expected_build_args = expected_build_args;
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if matches!(backend, ServerBackend::LocalCuda) {
            expected_build_args.insert(LmcppToolchain::CUDA_ARG.to_owned());
        }
        #[cfg(target_os = "macos")]
        {
            expected_build_args.insert("-DBUILD_SHARED_LIBS=OFF".to_owned());
            expected_build_args.insert(LmcppToolchain::METAL_ON.to_owned());
        }

        let version = format!("llama_cpp_{}_{}", repo_tag, compute_backend);
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let version = match backend {
            ServerBackend::DownloadCuda(cuda) => format!("{version}_{cuda}"),
            _ => version,
        };
        if version.contains(['/', '\\']) {
            return Err(LmcppError::InvalidConfig {
                field: "repo_tag",
                reason: "the installation must fit in a single directory name".into(),
            });
        }
        let key = InstallationKey {
            repo_tag: repo_tag.to_owned(),
            backend: match backend {
                ServerBackend::Cpu => Backend::Cpu,
                #[cfg(target_os = "macos")]
                ServerBackend::Metal => Backend::Metal,
                #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
                ServerBackend::LocalCuda => Backend::LocalCuda,
                #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
                ServerBackend::DownloadCuda(version) => match version {
                    CudaVersion::V12 => Backend::Cuda12,
                    CudaVersion::V13 => Backend::Cuda13,
                },
                #[cfg(all(
                    feature = "vulkan",
                    target_arch = "x86_64",
                    any(windows, target_os = "linux")
                ))]
                ServerBackend::Vulkan => Backend::Vulkan,
            },
        };
        let root_dir = Self::resolve_root(override_root.as_deref(), if_missing)?;
        // Only used to detect publication of a different configuration while waiting.
        let initial = match if_missing {
            IfMissing::Create => key.load(&root_dir)?,
            IfMissing::Fail => None,
        };
        // Only recipes for the same version share the in-process lock.
        static LOCKS: LazyLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> =
            LazyLock::new(Mutex::default);
        let lock = {
            let mut locks = LOCKS.lock().unwrap_or_else(PoisonError::into_inner);
            locks.retain(|_, lock| lock.strong_count() != 0);
            let slot = locks.entry(root_dir.join(&version)).or_default();
            slot.upgrade().unwrap_or_else(|| {
                let lock = Arc::new(Mutex::new(()));
                *slot = Arc::downgrade(&lock);
                lock
            })
        };
        Ok(Self {
            lock,
            backend,
            initial,
            mode: *mode,
            root_dir,
            version,
            key,
            expected_build_args,
        })
    }

    pub fn run(&self) -> LmcppResult<(LmcppToolchainOutcome, Vec<ServerDevice>)> {
        let t0 = std::time::Instant::now();
        let _lock = self.lock_file(Access::Install)?;
        let stored = self.key.load(&self.root_dir)?;
        let changed = stored != self.initial;
        let dirs = self.directories(IfMissing::Create)?;
        let mut record = dirs.inspect(stored)?;
        let mut outcome = match self.outcome(&dirs, &record) {
            Err(LmcppError::Fingerprint { .. })
                if !changed || matches!(record.state, Installation::Incomplete(_)) =>
            {
                record = self.run_locked(&dirs, record)?;
                self.outcome(&dirs, &record)?
            }
            outcome => outcome?,
        };
        let checked = self.backend.check_installation(&outcome)?;
        #[cfg(not(all(feature = "cuda", any(windows, target_os = "linux"))))]
        let ServerCheck::Ready(devices) = checked;
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let devices = match checked {
            ServerCheck::Ready(devices) => devices,
            ServerCheck::MissingCudaRuntime(e) => {
                self.invalidate(&record)?;
                self.install_cuda_runtime(&dirs, &outcome)
                    .map_err(|cause| {
                        LmcppError::ServerLaunch(format!(
                            "{e}\nCould not install the CUDA runtime: {cause}"
                        ))
                    })?;
                self.key.store(&self.root_dir, Some(&record))?;
                self.backend.check_devices(outcome.bin_path())?
            }
        };
        outcome.duration = t0.elapsed();
        Ok((outcome, devices))
    }

    fn run_locked(
        &self,
        dirs: &InstallationDirs,
        current: InstallationRecord,
    ) -> LmcppResult<InstallationRecord> {
        self.reset_toolchain(dirs, &current)?;
        let working_dir = dirs.attempt_dir()?;
        match self.mode {
            InstallMode::Download => self.install_prebuilt(&working_dir),
            InstallMode::Build => self.build_from_source(&working_dir),
        }
        .and_then(|src_binary| self.finalise(dirs, current.working, src_binary))
        .inspect_err(|e| crate::error!("Failed to run recipe for {}: {e}", Self::RECIPE_NAME))
    }

    pub fn validate(&self) -> LmcppResult<LmcppToolchainOutcome> {
        let t0 = std::time::Instant::now();
        let _lock = self.lock_file(Access::Validate)?;
        let stored = self.key.read_existing(&self.root_dir)?;
        let dirs = self.directories(IfMissing::Fail)?;
        let record = dirs.inspect(stored)?;
        let mut outcome = self.outcome(&dirs, &record)?;
        outcome.duration = t0.elapsed();
        Ok(outcome)
    }

    fn outcome(
        &self,
        dirs: &InstallationDirs,
        record: &InstallationRecord,
    ) -> LmcppResult<LmcppToolchainOutcome> {
        Ok(LmcppToolchainOutcome {
            status: self.fingerprint_matches(&record.state)?,
            bin_path: ValidFile::new(dirs.bin.join(LMCPP_SERVER_EXECUTABLE))?,
            duration: std::time::Duration::ZERO,
            repo_tag: self.key.repo_tag.clone(),
            compute_backend: self.backend.compute_backend(),
            executable_name: LMCPP_SERVER_EXECUTABLE.to_string(),
        })
    }

    pub fn remove(&self) -> LmcppResult<()> {
        let _lock = self.lock_file(Access::Remove)?;
        let stored = self.key.load(&self.root_dir)?;
        let dirs = self.directories(IfMissing::Create)?;
        let current = dirs.inspect(stored)?;
        self.invalidate(&current)?;
        dirs.working.remove()?;
        dirs.bin.remove()?;
        let dir = self.root_dir.join(&self.version);
        if let Err(e) = std::fs::remove_dir(&dir)
            && e.kind() != ErrorKind::DirectoryNotEmpty
        {
            return Err(LmcppError::file_system(
                "remove installation directory",
                dir,
                e,
            ));
        }
        self.key.store(&self.root_dir, None)
    }

    fn directories(&self, if_missing: IfMissing) -> LmcppResult<InstallationDirs> {
        // Resolve each component only while holding this version's filesystem lock.
        let managed = |path: PathBuf| {
            let dir = if_missing.dir(&path)?;
            if dir.as_ref() != path {
                return Err(LmcppError::InvalidConfig {
                    field: "installation directory",
                    reason: format!("{} resolves to {}", path.display(), dir.display()),
                });
            }
            Ok(dir)
        };
        let version = managed(self.root_dir.join(&self.version))?;
        Ok(InstallationDirs {
            working: managed(version.join("working_dir"))?,
            bin: managed(version.join("bin"))?,
        })
    }

    fn install_prebuilt(&self, working_dir: &ValidDir) -> LmcppResult<ValidFile> {
        let repo_tag = &self.key.repo_tag;
        let file = self.backend.archive()?;
        let url = format!(
            "{}/releases/download/{repo_tag}/llama-{repo_tag}-bin-{file}",
            Self::LLAMA_CPP_REPO_URL
        );

        if cfg!(windows) {
            super::zip::download_and_extract_zip(&url, working_dir, "llama_cpp_binary")?;
        } else {
            super::zip::download_and_extract_tar(&url, working_dir, "llama_cpp_binary", 0)?;
        }
        ValidFile::find_specific_file(working_dir, LMCPP_SERVER_EXECUTABLE)
    }

    /// Puts NVIDIA's CUDA libraries next to the server.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    fn install_cuda_runtime(
        &self,
        dirs: &InstallationDirs,
        outcome: &LmcppToolchainOutcome,
    ) -> LmcppResult<()> {
        let tag = &outcome.repo_tag;
        let release = format!("{}/releases/download/{tag}", Self::LLAMA_CPP_REPO_URL);
        let archive = self.backend.archive()?;

        // Unpacked elsewhere, so that a half-written file never gets next to the server.
        let _ = dirs.working.reset();
        let unpacked = dirs.attempt_dir()?;
        if cfg!(windows) {
            let url = format!("{release}/cudart-llama-bin-{archive}");
            super::zip::download_and_extract_zip(&url, &unpacked, "cudart")?;
        } else {
            let url = format!("{release}/cudart-llama-{tag}-bin-{archive}");
            super::zip::download_and_extract_tar(&url, &unpacked, "cudart", 1)?;
        }
        let move_libraries = || -> std::io::Result<()> {
            for library in std::fs::read_dir(&unpacked)? {
                let library = library?;
                std::fs::rename(library.path(), outcome.bin_dir().join(library.file_name()))?;
            }
            Ok(())
        };
        move_libraries()
            .map_err(|e| LmcppError::file_system("move the CUDA runtime", outcome.bin_dir(), e))?;
        let _ = dirs.working.reset();
        Ok(())
    }

    fn build_from_source(&self, working_dir: &ValidDir) -> LmcppResult<ValidFile> {
        super::cmake::cmake_is_available()?;

        let repo_url = Self::LLAMA_CPP_REPO_URL;

        let url = format!("{repo_url}/archive/refs/tags/{}.zip", self.key.repo_tag);
        let build_args: Vec<&str> = self
            .expected_build_args
            .iter()
            .map(String::as_str)
            .collect();

        super::zip::download_and_extract_zip(&url, working_dir, "llama_cpp_repo")?;
        super::cmake::cmake_project_buildsystem(working_dir, &build_args)?;
        super::cmake::cmake_build_project(working_dir)?;
        ValidFile::find_specific_file(working_dir, LMCPP_SERVER_EXECUTABLE)
    }

    fn resolve_root(
        override_root: Option<&std::path::Path>,
        if_missing: IfMissing,
    ) -> LmcppResult<ValidDir> {
        // ── 0. Environment override, but only if the variable is *actually* set ─────
        let env_path = std::env::var_os(Self::LLAMA_CPP_ENV_OVERRIDE).map(PathBuf::from); //  None if not set

        // 1. explicit path from the caller
        if let Some(p) = override_root {
            return if_missing.dir(p);
        }

        // 2. environment variable (only when set)
        if let Some(p) = env_path.as_ref() {
            return if_missing.dir(p);
        }

        // 3. platform-native data directory
        let project_dir =
            directories::ProjectDirs::from("com", "llama_cpp_toolchain", Self::RECIPE_NAME)
                .ok_or_else(|| {
                    LmcppError::file_system(
                        "resolve_root",
                        "directories derives path",
                        std::io::Error::new(
                            ErrorKind::NotFound,
                            "Failed to resolve platform-native data directory",
                        ),
                    )
                })?;
        let p = if_missing.dir(project_dir.data_dir())?;

        #[cfg(unix)]
        if matches!(if_missing, IfMissing::Create) {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| LmcppError::file_system("resolve_root", p.as_ref(), e))?;
        }
        Ok(p)
    }

    fn fingerprint_matches(&self, state: &Installation) -> LmcppResult<InstallStatus> {
        match (self.mode, state) {
            (InstallMode::Download, Installation::Installed(_)) => Ok(InstallStatus::Installed),
            (InstallMode::Build, Installation::Built(_, args)) => {
                if self.expected_build_args.iter().ne(args) {
                    return Err(LmcppError::Fingerprint {
                        reason: format!(
                            "expected build arguments {:?}, found {:?}",
                            self.expected_build_args, args
                        ),
                    });
                }
                Ok(InstallStatus::Built)
            }
            _ => Err(LmcppError::Fingerprint {
                reason: format!(
                    "no complete {:?} installation for {}",
                    self.mode, self.version
                ),
            }),
        }
    }

    fn invalidate(&self, current: &InstallationRecord) -> LmcppResult<()> {
        self.key.store(
            &self.root_dir,
            Some(&InstallationRecord {
                state: Installation::Incomplete(current.binary()),
                working: current.working,
                bin: current.bin,
            }),
        )
    }

    fn reset_toolchain(
        &self,
        dirs: &InstallationDirs,
        current: &InstallationRecord,
    ) -> LmcppResult<()> {
        self.invalidate(current)?;
        // Interrupted compilers can still have files open in their own attempt directory.
        let _ = dirs.working.reset();
        dirs.bin.reset()
    }

    fn finalise(
        &self,
        dirs: &InstallationDirs,
        working: FileId,
        src_binary: ValidFile,
    ) -> LmcppResult<InstallationRecord> {
        src_binary.make_executable()?;
        let src_dir = src_binary
            .parent()
            .expect("an absolute regular file has a parent");
        let binary = InstallationDirs::identity(&src_binary)?;
        let mut record = InstallationRecord {
            working,
            bin: InstallationDirs::identity(src_dir)?,
            state: Installation::Incomplete(Some(binary)),
        };
        // A crash can leave either an empty destination or this exact directory
        // at bin/. A different, nonempty directory is never ours to reset.
        self.key.store(&self.root_dir, Some(&record))?;
        std::fs::remove_dir(&dirs.bin).map_err(|e| {
            LmcppError::file_system("remove empty bin directory", dirs.bin.as_ref(), e)
        })?;
        std::fs::rename(src_dir, &dirs.bin).map_err(|e| {
            LmcppError::file_system("move src_dir to bin_dir", dirs.bin.as_ref(), e)
        })?;
        let _ = dirs.working.reset();
        if InstallationDirs::identity(&dirs.bin.join(LMCPP_SERVER_EXECUTABLE))? != binary {
            return Err(LmcppError::Fingerprint {
                reason: format!("server changed during publication of {}", self.version),
            });
        }
        record.state = match self.mode {
            InstallMode::Download => Installation::Installed(binary),
            InstallMode::Build => {
                Installation::Built(binary, self.expected_build_args.iter().cloned().collect())
            }
        };
        self.key.store(&self.root_dir, Some(&record))?;
        Ok(record)
    }

    fn lock_file(&self, access: Access) -> LmcppResult<InstallationLock<'_>> {
        let lock_path = self.root_dir.join(format!("{}.lock", self.version));
        let guard = match access {
            Access::Install | Access::Validate => {
                self.lock.lock().unwrap_or_else(PoisonError::into_inner)
            }
            Access::Remove => match self.lock.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    return Err(LmcppError::file_system(
                        "installation is in use by another thread",
                        lock_path,
                        std::io::Error::from(ErrorKind::WouldBlock),
                    ));
                }
            },
        };
        // Validation must never create a lock file, even for a missing installation.
        let read_only = matches!(access, Access::Validate);
        let file = OpenOptions::new()
            .read(true)
            .write(!read_only)
            .create(!read_only)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| LmcppError::file_system("open lock file", &lock_path, e))?;

        let locked = loop {
            let result = match access {
                Access::Validate => FileExt::lock_shared(&file).map(|()| true),
                Access::Install => file.lock_exclusive().map(|()| true),
                Access::Remove => file.try_lock_exclusive(),
            };
            match result {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                result => break result,
            }
        };
        match locked {
            Ok(true) => Ok(InstallationLock {
                file,
                _guard: guard,
            }),
            Ok(false) => Err(LmcppError::file_system(
                "installation is in use by another process",
                lock_path,
                std::io::Error::from(ErrorKind::WouldBlock),
            )),
            Err(e) => Err(LmcppError::file_system(
                "acquire directory lock",
                lock_path,
                e,
            )),
        }
    }
}

struct InstallationLock<'a> {
    file: File,
    _guard: MutexGuard<'a, ()>,
}

impl Drop for InstallationLock<'_> {
    fn drop(&mut self) {
        // A concurrent fork can keep the file open until exec. Release the
        // filesystem lock explicitly before letting another thread proceed.
        if let Err(e) = FileExt::unlock(&self.file) {
            crate::error!("Failed to release installation lock: {e}");
        }
    }
}

struct InstallationDirs {
    working: ValidDir,
    bin: ValidDir,
}

impl InstallationDirs {
    // A root-level record outlives a manually moved or replaced installation.
    // Only empty directories can be adopted when ownership has changed.
    fn inspect(&self, stored: Option<InstallationRecord>) -> LmcppResult<InstallationRecord> {
        let working = Self::identity(&self.working)?;
        let bin = Self::identity(&self.bin)?;
        let mut changed = false;
        for (dir, observed, expected) in [
            (
                &self.working,
                working,
                stored.as_ref().map(|row| row.working),
            ),
            (&self.bin, bin, stored.as_ref().map(|row| row.bin)),
        ] {
            if Some(observed) == expected {
                continue;
            }
            changed = true;
            let first = std::fs::read_dir(dir)
                .and_then(|mut entries| entries.next().transpose())
                .map_err(|e| LmcppError::file_system("inspect installation", dir.as_ref(), e))?;
            if first.is_some() {
                return Err(LmcppError::Fingerprint {
                    reason: format!(
                        "{} contains untracked files. Choose a new installation root or use the existing binary as a custom server.",
                        dir.display()
                    ),
                });
            }
        }
        let path = self.bin.join(LMCPP_SERVER_EXECUTABLE);
        let binary = match path.symlink_metadata() {
            Ok(metadata) if metadata.is_file() => Some(Self::identity(&path)?),
            Ok(_) => {
                return Err(LmcppError::Fingerprint {
                    reason: format!("{} is not a regular server file", path.display()),
                });
            }
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(LmcppError::file_system("inspect server", path, e)),
        };
        if binary.is_some() && binary != stored.as_ref().and_then(InstallationRecord::binary) {
            return Err(LmcppError::Fingerprint {
                reason: format!("{} is not the managed server binary", path.display()),
            });
        }
        if !changed
            && binary.is_some()
            && let Some(record) = stored
        {
            return Ok(record);
        }
        Ok(InstallationRecord {
            working,
            bin,
            state: Installation::Incomplete(binary),
        })
    }

    fn identity(path: &Path) -> LmcppResult<FileId> {
        #[cfg(unix)]
        let id = path.symlink_metadata().and_then(|metadata| {
            let id = FileId::from_metadata(&metadata);
            // An inode alone can be reused after an installation is deleted.
            if !id.has_creation_time() {
                return Err(std::io::Error::new(
                    ErrorKind::Unsupported,
                    "the installation filesystem does not report creation times",
                ));
            }
            Ok(id)
        });
        #[cfg(windows)]
        let id = {
            use std::os::windows::fs::OpenOptionsExt;

            use windows::Win32::Storage::FileSystem::{
                FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
            };
            File::options()
                .access_mode(FILE_READ_ATTRIBUTES.0)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0 | FILE_FLAG_OPEN_REPARSE_POINT.0)
                .open(path)
                .and_then(|file| FileId::from_file(&file))
        };
        id.map_err(|e| LmcppError::file_system("identify installation artifact", path, e))
    }

    fn attempt_dir(&self) -> LmcppResult<ValidDir> {
        let attempt = uuid::Uuid::new_v4().simple().to_string();
        ValidDir::new(self.working.join(&attempt[..8]))
    }
}

/// What to do about a folder that does not exist.
#[derive(Clone, Copy)]
pub enum IfMissing {
    Create,
    Fail,
}

impl IfMissing {
    fn dir<P: AsRef<Path>>(self, path: P) -> LmcppResult<ValidDir> {
        match self {
            IfMissing::Create => ValidDir::new(path),
            IfMissing::Fail => ValidDir::existing(path),
        }
    }
}

enum Access {
    Install,
    Validate,
    Remove,
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::server::process::tests_helpers::retry_in_use;

    fn when_unlocked<T>(attempt: impl Fn() -> LmcppResult<T>) -> LmcppResult<T> {
        retry_in_use(
            |e| matches!(e, LmcppError::FileSystem { source, .. } if source.kind() == ErrorKind::WouldBlock),
            attempt,
        )
    }

    fn recipe(root: &Path, mode: InstallMode, if_missing: IfMissing) -> LmcppResult<LmcppRecipe> {
        let mut args = ArgSet::default();
        args.extend(["-DB=2".to_owned(), "-DA=1".to_owned(), "-DB=2".to_owned()]);
        LmcppRecipe::new(
            &Some(root.to_owned()),
            "v0",
            ServerBackend::Cpu,
            &mode,
            args,
            if_missing,
        )
    }

    fn publish(recipe: &LmcppRecipe) -> LmcppResult<InstallationDirs> {
        let _lock = recipe.lock_file(Access::Install)?;
        let dirs = recipe.directories(IfMissing::Create)?;
        let current = dirs.inspect(recipe.key.load(&recipe.root_dir)?)?;
        recipe.reset_toolchain(&dirs, &current)?;
        let src = dirs.attempt_dir()?.join(LMCPP_SERVER_EXECUTABLE);
        std::fs::write(&src, b"dummy").unwrap();
        recipe.finalise(&dirs, current.working, ValidFile::new(src)?)?;
        Ok(dirs)
    }

    #[test]
    fn validation_rereads_the_fingerprint_without_mutating_the_cache() -> LmcppResult<()> {
        let tmp = tempdir().unwrap();
        let build = |if_missing| recipe(tmp.path(), InstallMode::Build, if_missing);
        let read_only = build(IfMissing::Fail)?;
        assert!(read_only.validate().is_err());
        assert!(read_only.key.read_existing(tmp.path())?.is_none());
        assert!(std::fs::read_dir(tmp.path()).unwrap().next().is_none());

        let first = build(IfMissing::Create)?;
        let dirs = publish(&first)?;
        let binary = dirs.bin.join(LMCPP_SERVER_EXECUTABLE);
        let database = tmp.path().join(InstallationKey::FILE);
        let before = std::fs::read(&database).unwrap();
        assert_eq!(read_only.validate()?.bin_path(), binary);
        assert_eq!(before, std::fs::read(&database).unwrap());
        assert!(std::fs::read_dir(&dirs.working).unwrap().next().is_none());

        // Both callers were prepared while the original matching binary was current.
        let waiting = build(IfMissing::Create)?;
        let stale = build(IfMissing::Fail)?;
        let mut replacement = build(IfMissing::Create)?;
        replacement.expected_build_args.insert("-DC=3".to_owned());
        publish(&replacement)?;
        assert!(matches!(
            stale.validate(),
            Err(LmcppError::Fingerprint { .. })
        ));
        assert!(matches!(waiting.run(), Err(LmcppError::Fingerprint { .. })));
        replacement.validate()?;

        let download = recipe(tmp.path(), InstallMode::Download, IfMissing::Create)?;
        publish(&download)?;
        assert!(matches!(
            replacement.validate(),
            Err(LmcppError::Fingerprint { .. })
        ));
        assert_eq!(download.run()?.0.status, InstallStatus::Installed);
        Ok(())
    }

    #[test]
    fn untracked_artifacts_survive_stale_or_missing_records() -> LmcppResult<()> {
        for target in ["legacy", "bin", "working_dir", "binary"] {
            let tmp = tempdir().unwrap();
            let download = recipe(tmp.path(), InstallMode::Download, IfMissing::Create)?;
            let dirs = if target == "legacy" {
                let _lock = download.lock_file(Access::Install)?;
                download.directories(IfMissing::Create)?
            } else {
                publish(&download)?
            };
            let binary = dirs.bin.join(LMCPP_SERVER_EXECUTABLE);
            let untracked = match target {
                "legacy" => binary,
                "binary" => {
                    std::fs::rename(&binary, tmp.path().join("old")).unwrap();
                    binary
                }
                _ => {
                    let dir = if target == "bin" {
                        &dirs.bin
                    } else {
                        &dirs.working
                    };
                    if target == "working_dir" {
                        let _lock = download.lock_file(Access::Install)?;
                        download.invalidate(&download.key.load(tmp.path())?.unwrap())?;
                    }
                    std::fs::rename(dir, tmp.path().join("old")).unwrap();
                    std::fs::create_dir(dir).unwrap();
                    dir.join(LMCPP_SERVER_EXECUTABLE)
                }
            };
            std::fs::write(&untracked, b"other").unwrap();
            let reopened = recipe(tmp.path(), InstallMode::Download, IfMissing::Create)?;
            assert!(matches!(
                reopened.validate(),
                Err(LmcppError::Fingerprint { .. })
            ));
            assert!(matches!(
                reopened.run(),
                Err(LmcppError::Fingerprint { .. })
            ));
            assert!(matches!(
                when_unlocked(|| reopened.remove()),
                Err(LmcppError::Fingerprint { .. })
            ));
            assert_eq!(std::fs::read(untracked).unwrap(), b"other");
        }
        Ok(())
    }

    #[test]
    fn interrupted_publication_and_removal_can_resume_under_lock() -> LmcppResult<()> {
        for renamed in [false, true] {
            let tmp = tempdir().unwrap();
            let download = || recipe(tmp.path(), InstallMode::Download, IfMissing::Create);
            let first = download()?;
            let dirs = publish(&first)?;
            let lock = first.lock_file(Access::Install)?;
            let current = dirs.inspect(first.key.load(tmp.path())?)?;
            first.reset_toolchain(&dirs, &current)?;
            let stage = dirs.attempt_dir()?;
            let binary = stage.join(LMCPP_SERVER_EXECUTABLE);
            std::fs::write(&binary, b"unpublished").unwrap();
            first.key.store(
                tmp.path(),
                Some(&InstallationRecord {
                    working: current.working,
                    bin: InstallationDirs::identity(&stage)?,
                    state: Installation::Incomplete(Some(InstallationDirs::identity(&binary)?)),
                }),
            )?;
            std::fs::remove_dir(&dirs.bin).unwrap();
            // A new caller must not recreate bin while the publisher holds the lock.
            let waiting = download()?;
            assert!(!dirs.bin.exists());
            if renamed {
                std::fs::rename(&stage, &dirs.bin).unwrap();
            }
            drop(lock);
            assert!(waiting.validate().is_err());
            publish(&waiting)?;
            waiting.validate()?;

            let waiter = download()?;
            let sibling = tmp.path().join(&first.version).join("unrelated");
            std::fs::write(&sibling, b"keep").unwrap();
            when_unlocked(|| waiting.remove())?;
            assert!(!dirs.bin.exists() && !dirs.working.exists());
            assert!(first.key.read_existing(tmp.path())?.is_none());
            // This caller constructed its recipe before the other caller removed the tree.
            publish(&waiter)?;
            waiter.validate()?;
            assert_eq!(std::fs::read(sibling).unwrap(), b"keep");

            // Retry a removal interrupted after deleting only the working directory.
            let lock = when_unlocked(|| waiter.lock_file(Access::Remove))?;
            waiter.invalidate(&waiter.key.load(tmp.path())?.unwrap())?;
            dirs.working.remove()?;
            drop(lock);
            when_unlocked(|| download()?.remove())?;
            assert!(first.key.read_existing(tmp.path())?.is_none());
        }
        Ok(())
    }

    #[test]
    fn installation_lock_blocks_only_while_held() {
        let tmp = tempdir().unwrap();
        let build = || recipe(tmp.path(), InstallMode::Build, IfMissing::Create).unwrap();
        let first = build();
        let lock = first.lock_file(Access::Install).unwrap();
        let recipe = build();
        assert!(Arc::ptr_eq(&first.lock, &recipe.lock));
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            send.send(recipe.lock_file(Access::Remove).is_err())
                .unwrap();
        });
        assert!(
            receive
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
        );
        worker.join().unwrap();

        // A forked child may still hold its copy when removal starts.
        #[cfg(unix)]
        let _inherited = lock.file.try_clone().unwrap();
        drop(lock);
        let _removal = first.lock_file(Access::Remove).unwrap();
    }

    #[test]
    fn resolve_root_precedence_across_processes() -> LmcppResult<()> {
        use std::{process::Command, time::Duration};

        use wait_timeout::ChildExt;

        const CHILD: &str = "LMCPP_INSTALLATION_TEST_CHILD";
        if let Ok(tag) = std::env::var(CHILD) {
            let explicit = tempdir().unwrap();
            let dir = LmcppRecipe::resolve_root(Some(explicit.path()), IfMissing::Fail)?;
            assert_eq!(dir.as_ref(), explicit.path().canonicalize().unwrap());
            let recipe = LmcppRecipe::new(
                &None,
                &tag,
                ServerBackend::Cpu,
                &InstallMode::Download,
                ArgSet::default(),
                IfMissing::Create,
            )?;
            let _lock = recipe.lock_file(Access::Remove)?;
            let dirs = recipe.directories(IfMissing::Create)?;
            return recipe.invalidate(&dirs.inspect(None)?);
        }

        let root = tempdir().unwrap();
        let tags = ["first", "second"];
        let mut children = tags.map(|tag| {
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "server::toolchain::recipe::tests::resolve_root_precedence_across_processes",
                ])
                .env(CHILD, tag)
                .env(LmcppRecipe::LLAMA_CPP_ENV_OVERRIDE, root.path())
                .spawn()
                .unwrap()
        });
        for child in &mut children {
            if child
                .wait_timeout(Duration::from_secs(30))
                .unwrap()
                .is_none()
            {
                let _ = child.kill();
                child.wait().unwrap();
            }
        }
        for (mut child, tag) in children.into_iter().zip(tags) {
            assert!(child.wait().unwrap().success());
            let key = InstallationKey {
                repo_tag: tag.to_owned(),
                backend: Backend::Cpu,
            };
            assert!(matches!(
                key.read_existing(root.path())?,
                Some(InstallationRecord {
                    state: Installation::Incomplete(None),
                    ..
                })
            ));
        }
        Ok(())
    }
}
