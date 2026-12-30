//! lmcpp server processes
//! ======================
//!
//! For a managed server, use [`crate::LmcppServer::stop`] to clean up the
//! process, socket and registration together. The discovery and termination
//! helpers also see unmanaged processes and leave socket cleanup to the caller.

pub mod error;
pub mod guard;
pub mod kill;
pub mod output;
pub mod pid;

pub use error::ProcessError;
#[cfg(windows)]
pub use kill::force_kill_pid;
pub use kill::{kill_all_servers, kill_by_client, kill_pid};
pub use pid::{get_all_server_pids, get_server_pid_by_cmd_args, pid_alive};

const POLITE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
const POLL_INTERVAL_MS: u64 = 100;
const FORCE_KILL_TIMEOUT_SECS: u64 = 1;

#[cfg(test)]
// Shared test utilities for process management
pub(in crate::server) mod tests_helpers {

    #[cfg(target_os = "linux")]
    pub const SHELL: &str = "sh";
    #[cfg(target_os = "macos")]
    pub const SHELL: &str = "bash"; // `sh` turns into this
    #[cfg(windows)]
    pub const SHELL: &str = "cmd.exe";

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn long_cmd() -> std::process::Command {
        let mut c = std::process::Command::new("sleep");
        c.arg("30");
        c
    }
    #[cfg(windows)]
    pub fn long_cmd() -> std::process::Command {
        waiting_shell()
    }

    // The child lives until the test closes stdin, even with redirected test output.
    pub fn waiting_shell() -> std::process::Command {
        use std::process::{Command, Stdio};
        let mut command = Command::new(SHELL);
        #[cfg(unix)]
        command.args(["-c", "read line", "--"]);
        #[cfg(windows)]
        command.args(["/D", "/Q", "/K", "REM"]);
        command.stdin(Stdio::piped()).stdout(Stdio::null());
        command
    }
}
