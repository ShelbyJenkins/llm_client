//! Process-control integration tests
//! =================================
//!
//! These end-to-end checks spawn *real* OS processes and exercise the
//! public helpers in `lmcpp::server::process` to make sure that
//! launching, crashing, and shutting down work exactly as specified.

mod common;
use common::*;
use lmcpp::{
    server::{
        process::{get_server_pid_by_cmd_args, kill_by_client, kill_pid},
        toolchain::LMCPP_SERVER_EXECUTABLE,
    },
    *,
};
use serial_test::serial;
use socket2::{Domain, SockAddr, Socket, Type};

#[test]
#[serial]
fn server_launch_is_discoverable_by_host() -> LmcppResult<()> {
    common::isolated(|root| {
        let srv = make_server(root)?;
        let pid = srv.pid();
        let host = srv.host();
        assert_eq!(
            get_server_pid_by_cmd_args(LMCPP_SERVER_EXECUTABLE, &[&["--host", &host]]),
            Some(pid)
        );
        srv.stop()?;
        Ok(())
    })
}

#[test]
#[serial]
fn guard_stop_graceful() -> lmcpp::LmcppResult<()> {
    common::isolated(|root| {
        let srv = make_server(root)?;
        let pid = srv.pid();
        let socket = std::path::PathBuf::from(srv.host());
        assert_eq!(srv.exit_status()?, None);
        srv.stop()?; // polite path
        assert_eq!(srv.pid(), pid);
        let status = srv.exit_status()?.expect("stopped server has exited");
        srv.stop()?;
        assert_eq!(srv.exit_status()?, Some(status));
        assert!(
            !socket.try_exists().unwrap(),
            "socket {socket:?} survived stop()"
        );
        assert!(
            !server::process::pid::pid_alive(pid).expect("pid_alive failed"),
            "PID {pid} still alive after stop()"
        );

        let replacement = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
        replacement.bind(&SockAddr::unix(&socket).unwrap()).unwrap();
        replacement.listen(1).unwrap();
        let response = srv
            .client()
            .get_raw_within("/health", std::time::Duration::from_millis(100));
        drop(replacement);
        std::fs::remove_file(socket).unwrap();
        assert!(
            matches!(
                response,
                Err(server::ipc::ClientError::Io(e)) if e.kind() == std::io::ErrorKind::NotConnected
            ),
            "a stopped client must not reconnect to a reused socket"
        );
        Ok(())
    })
}

#[test]
#[serial]
fn guard_drop_cleans_up() -> LmcppResult<()> {
    common::isolated(|root| {
        let server = make_server(root)?;
        let pid = server.pid();
        assert!(
            server::process::pid::pid_alive(pid).unwrap(),
            "child should be alive right after launch"
        );
        let socket = std::path::PathBuf::from(server.host());

        drop(server);

        assert!(
            !server::process::pid::pid_alive(pid).unwrap(),
            "child PID {pid} survived guard Drop"
        );
        assert!(!socket.try_exists().unwrap(), "socket survived guard Drop");
        Ok(())
    })
}

#[test]
#[serial]
fn guard_handles_external_crash() -> LmcppResult<()> {
    common::isolated(|root| {
        let server = make_server(root)?;
        let pid = server.pid();
        kill_pid(pid)?;
        server.stop().expect("stop() after hard-kill failed");
        Ok(())
    })
}

#[test]
#[serial]
fn kill_by_client_end_to_end() -> LmcppResult<()> {
    common::isolated(|root| {
        let server = make_server(root)?;
        let pid = server.pid();
        let host = server.host();
        kill_by_client(LMCPP_SERVER_EXECUTABLE, &host)?;
        assert!(
            !server::process::pid::pid_alive(pid).expect("pid_alive failed"),
            "child PID {pid} should be dead after kill_by_client"
        );

        #[cfg(unix)]
        {
            // Another listener takes the path before the old handle learns its child exited.
            let socket = std::path::Path::new(&host);
            if socket.try_exists().unwrap() {
                std::fs::remove_file(socket).unwrap();
            }
            let replacement = std::os::unix::net::UnixListener::bind(socket).unwrap();
            server.stop()?;
            drop(replacement);
            drop(server);
            std::fs::remove_file(socket).expect("old handle unlinked the replacement");
        }
        Ok(())
    })
}

#[test]
#[serial]
fn pid_alive_and_relaunch_flow() -> lmcpp::LmcppResult<()> {
    common::isolated(|root| {
        let srv = make_server(root)?;
        let pid = srv.pid();
        assert!(
            server::process::pid::pid_alive(pid).unwrap(),
            "pid_alive false for fresh server"
        );
        kill_pid(pid)?;
        // A server that has just started may need a second, and longer on a busy machine.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while server::process::pid::pid_alive(pid).unwrap() && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(
            !server::process::pid::pid_alive(pid).unwrap(),
            "pid still alive after explicit kill"
        );
        drop(srv);

        // Re‑launch should succeed
        let srv2 = make_server(root)?; // new unique host
        srv2.stop()?;
        Ok(())
    })
}
