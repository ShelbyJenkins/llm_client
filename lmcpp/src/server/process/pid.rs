//! lmcpp process discovery
//! =======================
//!
//! The OS supplies live process identities. A database entry can outlive its child.

use std::ffi::OsString;

use sysinfo::{ProcessRefreshKind, RefreshKind, UpdateKind};

use super::error::*;

/// Snapshot visible processes matching the executable name, including
/// servers started outside lmcpp.
pub fn get_all_server_pids(executable_name: &str) -> Vec<u32> {
    let sys = sysinfo::System::new_with_specifics(
        RefreshKind::nothing().with_processes(
            ProcessRefreshKind::nothing()
                .with_exe(UpdateKind::Always)
                .without_tasks(),
        ),
    );

    sys.processes()
        .values()
        .filter(|p| runs_executable(p, executable_name))
        .map(|p| p.pid().as_u32())
        .collect()
}

fn runs_executable(process: &sysinfo::Process, executable_name: &str) -> bool {
    #[cfg(target_os = "linux")]
    if matches!(
        process.status(),
        sysinfo::ProcessStatus::Zombie | sysinfo::ProcessStatus::Dead
    ) {
        return false;
    }
    // Linux truncates the process name at 15 bytes. Compare the complete file name
    // when a prefix match alone could identify a different executable.
    #[cfg(target_os = "linux")]
    if executable_name.len() >= 15 {
        return process
            .exe()
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == executable_name);
    }
    process.name() == executable_name
}

/// Find one matching executable with any of the supplied argument sequences.
/// A socket after `--host` or `-h` also matches a combined socket and IP argument.
pub fn get_server_pid_by_cmd_args(executable_name: &str, patterns: &[&[&str]]) -> Option<u32> {
    let sys = sysinfo::System::new_with_specifics(
        RefreshKind::nothing().with_processes(
            ProcessRefreshKind::nothing()
                .with_cmd(UpdateKind::Always)
                .with_exe(UpdateKind::Always)
                .without_tasks(),
        ),
    );
    sys.processes()
        .values()
        .find(|p| {
            runs_executable(p, executable_name)
                && patterns
                    .iter()
                    .any(|pat| argv_contains_sequence(p.cmd(), pat))
        })
        .map(|p| p.pid().as_u32())
}

fn argv_contains_sequence(cmd: &[OsString], seq: &[&str]) -> bool {
    // `--host` can list an IP address after the socket.
    !seq.is_empty()
        && cmd.windows(seq.len()).any(|args| {
            seq.iter().zip(args).enumerate().all(|(i, (&pat, arg))| {
                arg == pat
                    || (i > 0
                        && matches!(seq[i - 1], "--host" | "-h")
                        && arg
                            .as_encoded_bytes()
                            .strip_prefix(pat.as_bytes())
                            .is_some_and(|rest| rest.starts_with(b",")))
            })
        })
}

/// Check whether a PID is live. The OS may have reused it since discovery.
pub fn pid_alive(pid: u32) -> Result<bool> {
    Ok(identity::ProcessIdentity::start(pid)?.is_some())
}

pub(in crate::server) mod identity {
    use std::num::{NonZeroU32, NonZeroU64};

    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ProcessIdentity {
        pub pid: NonZeroU32,
        pub started: NonZeroU64,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum State {
        Live,
        Stale,
        Unknown,
    }

    impl ProcessIdentity {
        pub fn capture(pid: u32) -> Result<Self> {
            let started = Self::start(pid)?.ok_or_else(|| ProcessError::NoSuchProcess {
                query: format!("PID {pid}"),
            })?;
            Ok(Self {
                pid: NonZeroU32::new(pid).expect("a live child has a nonzero PID"),
                started: NonZeroU64::new(started).ok_or_else(|| ProcessError::CommandFailed {
                    action: "identify",
                    source: format!("no creation time for PID {pid}").into(),
                })?,
            })
        }

        pub fn state(&self) -> State {
            match Self::start(self.pid.get()) {
                Ok(Some(stamp)) if stamp == self.started.get() => State::Live,
                Ok(_) => State::Stale,
                Err(_) => State::Unknown,
            }
        }

        // Recheck discovery criteria after capturing the timestamp. Otherwise a
        // reused PID between discovery and capture could authorize another process.
        pub fn target(pid: u32, executable: &str, host: Option<&str>) -> Result<Option<Self>> {
            let identity = match Self::capture(pid) {
                Err(ProcessError::NoSuchProcess { .. }) => return Ok(None),
                other => other?,
            };
            let sys = Self::snapshot(pid);
            let Some(process) = sys.process(sysinfo::Pid::from_u32(pid)) else {
                if identity.state() == State::Stale {
                    return Ok(None);
                }
                return Err(ProcessError::CommandFailed {
                    action: "inspect",
                    source: format!("no information for PID {pid}").into(),
                });
            };
            Ok((runs_executable(process, executable)
                && host.is_none_or(|host| Self::at_host(process, host)))
            .then_some(identity))
        }

        fn snapshot(pid: u32) -> sysinfo::System {
            let mut sys = sysinfo::System::new();
            sys.refresh_processes_specifics(
                sysinfo::ProcessesToUpdate::Some(&[sysinfo::Pid::from_u32(pid)]),
                true,
                ProcessRefreshKind::nothing()
                    .with_cmd(UpdateKind::Always)
                    .with_exe(UpdateKind::Always)
                    .without_tasks(),
            );
            sys
        }

        fn at_host(process: &sysinfo::Process, host: &str) -> bool {
            ["--host", "-h"]
                .iter()
                .any(|flag| argv_contains_sequence(process.cmd(), &[flag, host]))
        }

        // Non-positive arguments to kill address a process group.
        #[cfg(unix)]
        pub fn unix_pid(pid: u32) -> Result<nix::unistd::Pid> {
            if pid == 0 || pid > i32::MAX as u32 {
                return Err(ProcessError::CommandFailed {
                    action: "identify",
                    source: format!("invalid PID {pid}").into(),
                });
            }
            Ok(nix::unistd::Pid::from_raw(pid as i32))
        }

        // sysinfo reports whole seconds, too coarse for a reused PID.
        #[cfg(unix)]
        pub fn start(pid: u32) -> Result<Option<u64>> {
            use nix::{errno::Errno, sys::signal::kill};

            let target = Self::unix_pid(pid)?;
            match kill(target, None) {
                Err(Errno::ESRCH) => return Ok(None),
                Err(Errno::EPERM) => {
                    return Err(ProcessError::PermissionDenied {
                        action: "probe process (signal 0)",
                        source: Errno::EPERM.into(),
                    });
                }
                Err(e) => {
                    return Err(ProcessError::CommandFailed {
                        action: "probe",
                        source: e.into(),
                    });
                }
                Ok(()) => {}
            }
            Self::birth(pid).or_else(|source| {
                // The parent can collect an exited process right after the probe.
                if kill(target, None) == Err(Errno::ESRCH) {
                    return Ok(None);
                }
                Err(ProcessError::CommandFailed {
                    action: "read start time of",
                    source: source.into(),
                })
            })
        }

        #[cfg(target_os = "linux")]
        fn birth(pid: u32) -> std::io::Result<Option<u64>> {
            use std::io::{Error, ErrorKind};
            let stat = std::fs::read(format!("/proc/{pid}/stat"))?;
            // Field 2, the command, can contain spaces and closing parentheses.
            let invalid = || Error::new(ErrorKind::InvalidData, "invalid process stat");
            let close = stat.iter().rposition(|&b| b == b')').ok_or_else(invalid)?;
            let data = &stat[close + 1..];
            let mut fields = std::str::from_utf8(data)
                .map_err(|_| invalid())?
                .split_ascii_whitespace();
            if matches!(fields.next(), Some("Z" | "X" | "x")) {
                return Ok(None);
            }
            let ticks: u64 = fields
                .nth(18)
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)?;
            // Field 22 counts ticks since boot. Include the boot ID so a reboot
            // does not make the same tick count identify an old server.
            let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
            let id = uuid::Uuid::parse_str(boot.trim()).map_err(Error::other)?;
            Ok(Some(id.as_u64_pair().0 ^ ticks))
        }

        #[cfg(target_os = "macos")]
        fn birth(pid: u32) -> std::io::Result<Option<u64>> {
            use std::mem::{MaybeUninit, size_of};

            use nix::libc;
            let mut info = MaybeUninit::<libc::proc_bsdinfo>::uninit();
            let size = size_of::<libc::proc_bsdinfo>() as i32;
            // SAFETY: The buffer matches PROC_PIDTBSDINFO and is read only after
            // the OS reports that it filled the entire structure.
            let info = unsafe {
                if libc::proc_pidinfo(
                    pid as i32,
                    libc::PROC_PIDTBSDINFO,
                    1, // Include zombies, which the probe reports as alive.
                    info.as_mut_ptr().cast(),
                    size,
                ) != size
                {
                    return Err(std::io::Error::last_os_error());
                }
                info.assume_init()
            };
            Ok((info.pbi_status != libc::SZOMB)
                .then_some(info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec))
        }

        #[cfg(windows)]
        pub fn start(pid: u32) -> Result<Option<u64>> {
            use std::os::windows::io::{FromRawHandle, OwnedHandle};

            use windows::Win32::{
                Foundation::{ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER},
                System::Threading::{
                    OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
                },
            };

            // SAFETY: On success OpenProcess transfers one valid handle, closed
            // by OwnedHandle after the wait and creation time query.
            match unsafe {
                OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                    false,
                    pid,
                )
            } {
                Ok(handle) => {
                    // SAFETY: This is the only owner of the fresh OpenProcess handle.
                    let owned = unsafe { OwnedHandle::from_raw_handle(handle.0) };
                    Self::start_of(&owned)
                }
                Err(e) if e.code() == ERROR_INVALID_PARAMETER.to_hresult() => Ok(None),
                Err(e) if e.code() == ERROR_ACCESS_DENIED.to_hresult() => {
                    Err(ProcessError::PermissionDenied {
                        action: "probe process (OpenProcess)",
                        source: e.into(),
                    })
                }
                Err(e) => Err(ProcessError::CommandFailed {
                    action: "probe",
                    source: e.into(),
                }),
            }
        }

        #[cfg(windows)]
        pub fn start_of(process: &std::os::windows::io::OwnedHandle) -> Result<Option<u64>> {
            use std::os::windows::io::AsRawHandle;

            use windows::Win32::{
                Foundation::{FILETIME, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT},
                System::Threading::{GetProcessTimes, WaitForSingleObject},
            };
            let handle = HANDLE(process.as_raw_handle());
            let mut created = FILETIME::default();
            // SAFETY: The borrowed process handle stays open for both calls.
            // All four FILETIME outputs have distinct writable storage.
            unsafe {
                match WaitForSingleObject(handle, 0) {
                    WAIT_OBJECT_0 => return Ok(None),
                    WAIT_TIMEOUT => {}
                    _ => {
                        return Err(ProcessError::CommandFailed {
                            action: "probe process (WaitForSingleObject)",
                            source: std::io::Error::last_os_error().into(),
                        });
                    }
                }
                GetProcessTimes(
                    handle,
                    &mut created,
                    &mut FILETIME::default(),
                    &mut FILETIME::default(),
                    &mut FILETIME::default(),
                )
                .map_err(|source| ProcessError::CommandFailed {
                    action: "read start time of",
                    source: source.into(),
                })?;
            }
            Ok(Some(
                (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        identity::{ProcessIdentity, State},
        *,
    };
    use crate::server::process::tests_helpers::*;

    #[test]
    fn get_all_server_pids_name_fallback() {
        let mut child = waiting_shell().spawn().unwrap();
        let found = get_all_server_pids(SHELL).contains(&child.id());
        let _ = child.kill();
        child.wait().unwrap();
        assert!(found);
    }

    #[test]
    fn get_all_server_pids_canonical_path_match() {
        #[cfg(unix)]
        let path = std::path::PathBuf::from("/bin").join(SHELL);
        #[cfg(windows)]
        let path = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap())
            .join("System32")
            .join(SHELL);
        let mut child = std::process::Command::new(&path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let found =
            get_all_server_pids(path.file_name().unwrap().to_str().unwrap()).contains(&child.id());
        let _ = child.kill();
        child.wait().unwrap();
        assert!(found);
    }

    #[test]
    fn test_get_server_pid_by_cmd_args_cases() {
        let host = uuid::Uuid::new_v4().to_string();
        let mut child = waiting_shell()
            .args(["--host", &format!("{host},127.0.0.1"), "--foo", &host])
            .arg(format!("--test-flag={host}"))
            .spawn()
            .unwrap();
        let pid = child.id();
        let cases: &[(&[&[&str]], Option<u32>)] = &[
            (&[&["--unlikely-flag", &host]], None),
            (&[&["--foo", &host]], Some(pid)),
            (&[&[&host, "--host"]], None),
            (
                &[&["--test-flag", &host], &[&format!("--test-flag={host}")]],
                Some(pid),
            ),
        ];
        for (patterns, expected) in cases {
            assert_eq!(
                get_server_pid_by_cmd_args(SHELL, patterns),
                *expected,
                "failed to find PID for patterns {patterns:?}"
            );
        }
        let identity = ProcessIdentity::capture(pid).unwrap();
        assert_eq!(identity.state(), State::Live);
        assert_eq!(
            ProcessIdentity::target(pid, SHELL, Some("missing")).unwrap(),
            None
        );
        let previous = ProcessIdentity {
            started: identity.started.checked_add(1).unwrap(),
            ..identity
        };
        assert_eq!(previous.state(), State::Stale);
        assert!(child.try_wait().unwrap().is_none());
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(identity.state(), State::Stale);
    }

    #[test]
    fn test_pid_alive_states() -> Result<()> {
        let mut child = waiting_shell().spawn().unwrap();
        let pid = child.id();
        let alive = pid_alive(pid);
        child.kill().unwrap();
        #[cfg(unix)]
        let zombie = {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while matches!(pid_alive(pid), Ok(true)) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            (pid_alive(pid), get_all_server_pids(SHELL).contains(&pid))
        };
        child.wait().unwrap();
        assert!(alive?);
        #[cfg(unix)]
        assert!(!zombie.0? && !zombie.1, "a zombie is no longer running");
        assert!(!pid_alive(pid)?);

        // The parent can also collect the process during a check.
        #[cfg(unix)]
        {
            let mut child = waiting_shell().spawn().unwrap();
            let pid = child.id();
            child.kill().unwrap();
            let parent = std::thread::spawn(move || child.wait().unwrap());
            while !parent.is_finished() {
                pid_alive(pid)?;
            }
        }
        Ok(())
    }
}
