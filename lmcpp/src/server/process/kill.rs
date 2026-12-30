//! lmcpp process termination
//! =========================
//!
//! Discovery uses executable names and, for a single client, its socket argument.
//! Linux and Windows bind signals to native process handles. On macOS a PID
//! can still be reused between checking the creation time and sending the signal.

use std::time::{Duration, Instant};

use super::{error::*, pid::identity::ProcessIdentity, *};

/// Find a process matching the executable name and socket argument and wait
/// for it to stop. Returns [`ProcessError::NoSuchProcess`] if none matches.
pub fn kill_by_client(executable_name: &str, host: &str) -> Result<()> {
    let patterns: &[&[&str]] = &[&["--host", host], &["-h", host]];
    let missing = || ProcessError::NoSuchProcess {
        query: format!("executable={executable_name} host={host}"),
    };
    let pid = get_server_pid_by_cmd_args(executable_name, patterns).ok_or_else(missing)?;
    let target = ProcessIdentity::target(pid, executable_name, Some(host))?.ok_or_else(missing)?;
    crate::info!("Killing server at {host} (PID {pid})");
    kill_pids(&[target], POLITE_WAIT)
}

/// Stop all processes discovered by executable name, including unmanaged servers.
pub fn kill_all_servers(executable_name: &str) -> Result<()> {
    crate::info!("Killing all {executable_name} processes");
    let mut targets = Vec::new();
    let mut failure = None;
    for pid in get_all_server_pids(executable_name) {
        match ProcessIdentity::target(pid, executable_name, None) {
            Ok(Some(target)) => targets.push(target),
            Ok(None) => (),
            Err(e) => {
                crate::warn!("Could not identify PID {pid}: {e}");
                failure.get_or_insert(e);
            }
        }
    }
    kill_pids(&targets, POLITE_WAIT)?;
    failure.map_or(Ok(()), Err)
}

fn kill_pids(targets: &[ProcessIdentity], polite_wait: Duration) -> Result<()> {
    let mut seen = std::collections::HashSet::with_capacity(targets.len());
    let mut pending: Vec<_> = targets
        .iter()
        .copied()
        .filter(|target| seen.insert(target.pid))
        .map(|target| (target, None))
        .collect();
    let start = Instant::now();
    let force_wait = Duration::from_secs(FORCE_KILL_TIMEOUT_SECS);
    let poll_interval = Duration::from_millis(POLL_INTERVAL_MS);

    #[cfg(unix)]
    let stages = [
        (nix::sys::signal::Signal::SIGTERM, polite_wait),
        (nix::sys::signal::Signal::SIGKILL, force_wait),
    ];
    #[cfg(windows)]
    let stages = [((), polite_wait), ((), force_wait)];
    for (_signal, wait) in stages {
        for (target, failure) in &mut pending {
            let pid = target.pid.get();
            let started = Some(target.started.get());
            #[cfg(windows)]
            let result = terminate(pid, started);
            #[cfg(unix)]
            let result = signal_pid(pid, _signal, started);
            *failure = result.err();
            if let Some(e) = failure {
                crate::error!("Failed to stop PID {pid}: {e}");
            }
        }

        let deadline = Instant::now() + wait;
        loop {
            let expired = Instant::now() >= deadline;
            pending.retain_mut(|(target, failure)| {
                match ProcessIdentity::start(target.pid.get()) {
                    Ok(current) => current == Some(target.started.get()),
                    Err(e) => {
                        if expired && failure.is_none() {
                            *failure = Some(e);
                        }
                        true
                    }
                }
            });
            if pending.is_empty() {
                return Ok(());
            }
            if expired {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(poll_interval.min(remaining));
        }
    }

    let mut leftovers = Vec::with_capacity(pending.len());
    for (target, failure) in pending {
        if let Some(e) = failure {
            return Err(e);
        }
        leftovers.push(target.pid.get());
    }
    Err(ProcessError::TerminationTimeout {
        operation: "kill_pids",
        elapsed: start.elapsed(),
        leftovers,
    })
}

/// Send `SIGTERM` without waiting for exit. The caller must verify the PID
/// still identifies the intended process.
#[cfg(unix)]
pub fn kill_pid(pid: u32) -> Result<()> {
    signal_pid(pid, nix::sys::signal::Signal::SIGTERM, None)
}

#[cfg(unix)]
fn signal_pid(pid: u32, signal: nix::sys::signal::Signal, expected: Option<u64>) -> Result<()> {
    use nix::errno::Errno;
    let target = ProcessIdentity::unix_pid(pid)?;

    #[cfg(target_os = "linux")]
    let descriptor = {
        use std::os::fd::{FromRawFd, OwnedFd};

        use nix::libc;

        // SAFETY: pidfd_open takes a positive PID and zero flags. Success
        // returns a fresh descriptor, transferred once into OwnedFd.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, target.as_raw(), 0u32) };
        if fd < 0 {
            return match Errno::last() {
                Errno::ESRCH => Ok(()),
                e => Err(ProcessError::CommandFailed {
                    action: "open pidfd for",
                    source: e.into(),
                }),
            };
        }
        // SAFETY: The successful syscall returned a new, nonnegative file descriptor.
        unsafe { OwnedFd::from_raw_fd(fd as i32) }
    };

    // On Linux the pidfd must be acquired before rechecking identity. A
    // subsequent PID reuse cannot redirect this signal to another process.
    if expected.is_some() && ProcessIdentity::start(pid)? != expected {
        return Ok(());
    }

    #[cfg(target_os = "linux")]
    let result = {
        use std::os::fd::AsRawFd;

        use nix::libc;
        // SAFETY: The pidfd is held for the call, the signal is valid and
        // a null siginfo requests the kernel-generated sender information.
        let sent = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                descriptor.as_raw_fd(),
                signal as libc::c_int,
                std::ptr::null::<libc::siginfo_t>(),
                0u32,
            )
        };
        Errno::result(sent).map(|_| ())
    };
    // Darwin only exposes a numeric signal target. Keep the identity check adjacent.
    #[cfg(target_os = "macos")]
    let result = nix::sys::signal::kill(target, signal);

    match result {
        Ok(()) | Err(Errno::ESRCH) => Ok(()),
        Err(Errno::EPERM) => Err(ProcessError::PermissionDenied {
            action: "signal process",
            source: Errno::EPERM.into(),
        }),
        Err(e) => Err(ProcessError::CommandFailed {
            action: "signal",
            source: e.into(),
        }),
    }
}

/// Request termination without waiting for exit. The caller must verify
/// the PID still identifies the intended process.
#[cfg(windows)]
pub fn kill_pid(pid: u32) -> Result<()> {
    terminate(pid, None)
}

/// Equivalent to [`kill_pid`] on Windows.
#[cfg(windows)]
pub fn force_kill_pid(pid: u32) -> Result<()> {
    terminate(pid, None)
}

#[cfg(windows)]
fn terminate(pid: u32, expected_start: Option<u64>) -> Result<()> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};

    use windows::Win32::{
        Foundation::ERROR_ACCESS_DENIED,
        System::Threading::{
            OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE,
            TerminateProcess,
        },
    };

    let mut access = PROCESS_TERMINATE;
    if expected_start.is_some() {
        access |= PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE;
    }
    // SAFETY: The successful open transfers ownership to OwnedHandle, which
    // keeps this exact process object alive through the query and termination.
    let handle = match unsafe { OpenProcess(access, false, pid) } {
        Ok(handle) => handle,
        Err(e) => return check_termination_failure(pid, "OpenProcess", e),
    };
    // SAFETY: OpenProcess returned a fresh handle with no other owners.
    let process = unsafe { OwnedHandle::from_raw_handle(handle.0) };
    if expected_start.is_some() && ProcessIdentity::start_of(&process)? != expected_start {
        return Ok(());
    }
    // SAFETY: The owned handle is still open and has PROCESS_TERMINATE access.
    match unsafe { TerminateProcess(handle, 1) } {
        Ok(()) => Ok(()),
        // A second TerminateProcess can be denied before the process signals exit.
        Err(e) if e.code() == ERROR_ACCESS_DENIED.to_hresult() => Ok(()),
        Err(e) => check_termination_failure(pid, "TerminateProcess", e),
    }
}

#[cfg(windows)]
fn check_termination_failure(
    pid: u32,
    action: &'static str,
    source: windows::core::Error,
) -> Result<()> {
    match pid_alive(pid) {
        Ok(false) => Ok(()),
        _ => Err(ProcessError::CommandFailed {
            action,
            source: source.into(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;
    use wait_timeout::ChildExt;

    use super::*;
    use crate::server::process::tests_helpers::*;

    #[test]
    #[serial]
    fn kill_pids_scenarios() {
        kill_pids(&[], Duration::ZERO).unwrap();
        for wait in [POLITE_WAIT, Duration::ZERO] {
            let mut child = waiting_shell().spawn().unwrap();
            let target = ProcessIdentity::capture(child.id()).unwrap();
            // A previous instance's timestamp must never authorize this process.
            let previous = ProcessIdentity {
                started: target.started.checked_add(1).unwrap(),
                ..target
            };
            kill_pids(&[previous], wait).unwrap();
            assert!(child.try_wait().unwrap().is_none());
            let _input = child.stdin.take();
            kill_pids(&[target, target], wait).unwrap();
            assert!(
                child
                    .wait_timeout(Duration::from_secs(1))
                    .unwrap()
                    .is_some()
            );
            kill_pids(&[target], wait).unwrap();
        }
    }

    #[test]
    #[serial]
    fn kill_by_client_scenarios() {
        let host = format!("test-{}", uuid::Uuid::new_v4());
        assert!(matches!(
            kill_by_client(SHELL, &host),
            Err(ProcessError::NoSuchProcess { .. })
        ));

        let mut child = waiting_shell()
            .args(["--host", &format!("{host},127.0.0.1")])
            .spawn()
            .unwrap();
        let mut other = waiting_shell()
            .args(["--host", &format!("{host}-other")])
            .spawn()
            .unwrap();
        // wait_timeout closes the child's stdin unless we hold it here.
        let _input = child.stdin.take();
        let killed = kill_by_client(SHELL, &host);
        let exited = child
            .wait_timeout(Duration::from_secs(1))
            .unwrap()
            .is_some();
        let other_alive = other.try_wait().unwrap().is_none();
        if !exited {
            let _ = child.kill();
            child.wait().unwrap();
        }
        let _ = other.kill();
        other.wait().unwrap();
        killed.unwrap();
        assert!(
            exited && other_alive,
            "only the selected host should have stopped"
        );
    }
}
