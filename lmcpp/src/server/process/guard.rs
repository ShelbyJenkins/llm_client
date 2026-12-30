//! lmcpp process guard
//! ===================
//!
//! [`ServerProcessGuard`] controls one child process. Use [`crate::LmcppServer`]
//! for a handle that also owns the socket client and checks model readiness.

use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroU128},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::Mutex,
    time::Duration,
};

use wait_timeout::ChildExt;

use super::{error::*, output::OutputTail, *};
use crate::server::{ipc::uds::SocketId, persistence::Registration, types::start_args::ServerArgs};

/// Owns a child and its registration. Dropping the guard attempts to stop
/// the child and leaves the registration for a later launch to reclaim.
#[derive(Debug)]
#[must_use = "dropping the guard terminates the child"]
pub struct ServerProcessGuard {
    pid: NonZeroU32,
    launch_id: NonZeroU128,
    process: Mutex<ProcessState>,
    output: Option<OutputTail>,
}

#[derive(Debug)]
enum ProcessState {
    Attached {
        child: Child,
        registration: Registration,
        _life: attach::Lifeline,
    },
    Stopped(ExitStatus),
}

impl ServerProcessGuard {
    /// Prepare the settings, reserve the required `host` and spawn the binary
    /// with `bin_dir` as its working directory. The caller checks readiness
    /// and handles socket cleanup after the process exits.
    pub fn new(bin_path: &Path, bin_dir: &Path, server_args: &ServerArgs) -> Result<Self> {
        server_args
            .prepare()
            .map_err(|source| ProcessError::CommandFailed {
                action: "prepare server",
                source: source.into(),
            })?;
        Self::from_prepared(bin_path, bin_dir, server_args)
    }

    pub(in crate::server) fn from_prepared(
        bin_path: &Path,
        bin_dir: &Path,
        server_args: &ServerArgs,
    ) -> Result<Self> {
        let host = server_args
            .host
            .as_deref()
            .ok_or_else(|| ProcessError::CommandFailed {
                action: "register server",
                source: "missing server host".into(),
            })?;
        let mut cmd = Command::new(bin_path);
        cmd.current_dir(bin_dir);

        use cmdstruct::Command as _;
        // Always passed, because the server's default is four requests that share one context.
        let parallel = server_args.parallel.unwrap_or(NonZeroU64::MIN).to_string();
        cmd.args(server_args.command().get_args());
        cmd.args(["--parallel", &parallel]);
        if let Some(http) = server_args.http {
            // A second `--host` would replace the first, so one value lists both addresses.
            // `localhost` refuses requests from other websites.
            cmd.args(["--host", &format!("{host},{}", http.ip)])
                .args(["--port", &http.port.to_string()])
                .args(["--cors-origins", "localhost"]);
        } else {
            cmd.args(["--host", host]);
        }
        let web_ui = server_args.http.is_some_and(|http| http.web_ui);
        cmd.arg(if web_ui { "--webui" } else { "--no-webui" })
            .stderr(Stdio::piped());

        Self::launch(cmd, host)
    }

    pub(in crate::server) fn launch(cmd: Command, host: &str) -> Result<Self> {
        let registration = Registration::reserve(host)?;
        let (child, life) = match attach::spawn(cmd) {
            Ok(attached) => attached,
            Err(error) => {
                Self::rollback(registration);
                return Err(error);
            }
        };
        // Own the child before any other fallible setup, including stderr capture.
        let mut guard = Self {
            pid: NonZeroU32::new(child.id()).expect("spawn returned a nonzero child PID"),
            launch_id: registration.owner,
            process: Mutex::new(ProcessState::Attached {
                child,
                registration,
                _life: life,
            }),
            output: None,
        };
        if let Err(error) = guard.publish() {
            let exited = guard.exit_status().ok().flatten();
            match guard.terminate() {
                Ok(Some(claim)) => Self::rollback(claim),
                Ok(None) => unreachable!("a failed launch still owns its child"),
                Err(termination) => {
                    crate::error!("Server startup failed: {error}");
                    return Err(termination);
                }
            }
            if let Some(status) = exited {
                return Err(ProcessError::Startup {
                    status: status.to_string(),
                    output: guard.last_output(),
                    source: Box::new(error),
                });
            }
            return Err(error);
        }
        Ok(guard)
    }

    fn publish(&mut self) -> Result<()> {
        let ProcessState::Attached {
            child,
            registration,
            _life,
        } = self.process.get_mut().expect("fresh process lock")
        else {
            unreachable!("only a newly spawned server can be published");
        };
        // A very short-lived child may exit before Windows can assign the job.
        // Drain its stderr before reporting the failed assignment.
        #[cfg(windows)]
        let assignment = attach::assign_job(_life, child);
        let output = child.stderr.take().map(OutputTail::try_follow).transpose();
        #[cfg(windows)]
        if let Err(error) = assignment {
            match output {
                Ok(reader) => self.output = reader,
                Err(e) => crate::error!("Failed to start stderr reader: {e}"),
            }
            return Err(error);
        }
        self.output = output.map_err(|source| ProcessError::CommandFailed {
            action: "start stderr reader for",
            source: source.into(),
        })?;
        registration.publish(self.pid.get())
    }

    fn rollback(registration: Registration) {
        if let Err(e) = registration.cancel_launch() {
            crate::error!("Failed to roll back server registration: {e}");
        }
    }

    pub(in crate::server) fn launch_id(&self) -> NonZeroU128 {
        self.launch_id
    }

    pub(in crate::server) fn record_socket(&mut self, id: SocketId) -> Result<()> {
        let ProcessState::Attached { registration, .. } =
            self.process.get_mut().expect("fresh process lock")
        else {
            unreachable!("only a newly spawned server records its socket");
        };
        registration.record_socket(id)
    }

    /// Terminate the child and wait for exit before trying to release its registration.
    /// Repeated calls after exit leave the original exit status available.
    /// A busy writer defers cleanup to a later launch. Disk I/O and internal
    /// synchronization can still block, including a suspended lock query on Windows.
    pub fn stop(&self) -> Result<()> {
        if let Some(claim) = self.terminate()? {
            claim.release()?;
        }
        Ok(())
    }

    // Only the caller that establishes exit can initiate registration cleanup.
    pub(in crate::server) fn terminate(&self) -> Result<Option<Registration>> {
        let mut process = self
            .process
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let ProcessState::Attached { child, .. } = &mut *process else {
            return Ok(None);
        };
        let status = Self::kill_child(child)?;
        match std::mem::replace(&mut *process, ProcessState::Stopped(status)) {
            ProcessState::Attached { registration, .. } => Ok(Some(registration)),
            ProcessState::Stopped(_) => {
                unreachable!("the process lock protects the attached child")
            }
        }
    }

    /// `None` while the server runs. The exit status remains available after `stop()`.
    pub fn exit_status(&self) -> Result<Option<ExitStatus>> {
        let mut process = self.process.lock().expect("process state lock");
        match &mut *process {
            ProcessState::Attached { child, .. } => {
                child.try_wait().map_err(|e| ProcessError::CommandFailed {
                    action: "get exit status",
                    source: e.into(),
                })
            }
            ProcessState::Stopped(status) => Ok(Some(*status)),
        }
    }

    /// The tail of the child's stderr. Call after exit to include the final messages.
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

        #[cfg(unix)]
        if let Err(e) = kill_pid(child.id()) {
            crate::error!("Failed to send TERM to PID {}: {}", child.id(), e);
        }
        // Terminate through the original Windows handle, even if the PID was reused.
        #[cfg(windows)]
        if let Err(e) = child.kill() {
            crate::error!("Failed to terminate PID {}: {}", child.id(), e);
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
        self.pid.get()
    }

    #[cfg(test)]
    pub fn dummy() -> Self {
        Self {
            pid: NonZeroU32::MAX,
            launch_id: NonZeroU128::MIN,
            process: Mutex::new(ProcessState::Stopped(ExitStatus::default())),
            output: None,
        }
    }
}

impl Drop for ServerProcessGuard {
    fn drop(&mut self) {
        if let Err(e) = self.terminate() {
            crate::error!("Failed to stop server process: {e}");
        }
    }
}

#[cfg(target_os = "linux")]
mod attach {
    use std::os::unix::process::CommandExt;

    use nix::{
        sys::{prctl::set_pdeathsig, signal::Signal},
        unistd::{Pid, getpid, getppid, setpgid},
    };

    use super::*;

    // PDEATHSIG tracks the launching thread, which must live as long as the child.
    pub type Lifeline = std::sync::mpsc::Sender<()>;

    pub fn spawn(mut cmd: Command) -> Result<(Child, Lifeline)> {
        let parent = getpid();
        // SAFETY: Only async-signal-safe process setup runs between fork and exec.
        unsafe {
            cmd.pre_exec(move || {
                setpgid(Pid::from_raw(0), Pid::from_raw(0))?;
                set_pdeathsig(Some(Signal::SIGTERM))?;
                // No signal is delivered if the parent died before prctl.
                if getppid() != parent {
                    return Err(std::io::Error::from_raw_os_error(nix::libc::ESRCH));
                }
                Ok(())
            })
        };
        let (life, guard_dropped) = std::sync::mpsc::channel();
        let (result, launched) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                let _ = result.send(cmd.spawn());
                let _ = guard_dropped.recv();
            })
            .map_err(|e| ProcessError::CommandFailed {
                action: "start launcher thread for",
                source: e.into(),
            })?;
        let child = launched
            .recv()
            .expect("the launching thread sends its result")
            .map_err(|e| ProcessError::CommandFailed {
                action: "spawn",
                source: e.into(),
            })?;
        Ok((child, life))
    }
}

#[cfg(target_os = "macos")]
mod attach {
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

    // Closing the master end sends the child a SIGHUP.
    pub type Lifeline = OwnedFd;

    pub fn spawn(mut cmd: Command) -> Result<(Child, Lifeline)> {
        let terminal = openpty(None, None)
            .or_else(|_| openpty(None, None))
            .map_err(|e| ProcessError::CommandFailed {
                action: "open a terminal for the server",
                source: e.into(),
            })?;
        fcntl(&terminal.master, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).map_err(|e| {
            ProcessError::CommandFailed {
                action: "set terminal flags",
                source: e.into(),
            }
        })?;
        cmd.stdin(terminal.slave);
        // SAFETY: The child owns its terminal on fd 0. Only signal and terminal
        // setup runs here, without allocation or shared Rust state.
        unsafe {
            cmd.pre_exec(|| {
                signal(Signal::SIGHUP, SigHandler::SigDfl)?;
                setsid()?;
                Errno::result(ioctl(0, TIOCSCTTY.into(), 0))?;
                Ok(())
            })
        };
        let child = cmd.spawn().map_err(|e| ProcessError::CommandFailed {
            action: "spawn",
            source: e.into(),
        })?;
        Ok((child, terminal.master))
    }
}

#[cfg(windows)]
mod attach {
    use std::os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    };

    use windows::Win32::{
        Foundation::HANDLE,
        System::{JobObjects::*, Threading::CREATE_NEW_PROCESS_GROUP},
    };

    use super::*;

    pub type Lifeline = OwnedHandle;

    pub fn spawn(mut cmd: Command) -> Result<(Child, Lifeline)> {
        // SAFETY: No security descriptor or job name. Success transfers an owned handle.
        let handle =
            unsafe { CreateJobObjectW(None, None) }.map_err(|e| ProcessError::CommandFailed {
                action: "CreateJobObjectW",
                source: e.into(),
            })?;
        // SAFETY: The new job has no other owner.
        let job = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: The job remains open and the buffer matches the information class.
        unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                std::mem::size_of_val(&info) as u32,
            )
        }
        .map_err(|e| ProcessError::CommandFailed {
            action: "SetInformationJobObject",
            source: e.into(),
        })?;
        let child = cmd
            .creation_flags(CREATE_NEW_PROCESS_GROUP.0)
            .spawn()
            .map_err(|e| ProcessError::CommandFailed {
                action: "spawn",
                source: e.into(),
            })?;
        Ok((child, job))
    }

    pub fn assign_job(job: &Lifeline, child: &Child) -> Result<()> {
        // SAFETY: The guard owns both handles for the duration of the call.
        unsafe {
            AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle()))
        }
        .map_err(|e| ProcessError::CommandFailed {
            action: "AssignProcessToJobObject",
            source: e.into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::process::tests_helpers::*;

    #[test]
    fn stop_variants() {
        let bad = Command::new("definitely-does-not-exist-xyz");
        assert!(matches!(
            attach::spawn(bad),
            Err(ProcessError::CommandFailed { .. })
        ));
        for exited in [true, false] {
            let (mut child, _life) = attach::spawn(long_cmd()).unwrap();
            if exited {
                child.kill().unwrap();
                child.wait().unwrap();
            }
            let status = ServerProcessGuard::kill_child(&mut child).unwrap();
            assert_eq!(child.try_wait().unwrap(), Some(status));
        }
    }
}
