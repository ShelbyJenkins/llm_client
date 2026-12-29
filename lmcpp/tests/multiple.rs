use lmcpp::{
    server::process::{get_server_pid_by_cmd_args, kill_by_client, pid_alive},
    *,
};
use serial_test::serial;

mod common;
use common::*;

#[test]
#[serial]
fn multiple_servers_at_once() -> LmcppResult<()> {
    common::isolated(|root| {
        let srv1 = make_server(root)?;
        let srv2 = make_server(root)?;
        let srv3 = make_server(root)?;
        let pid1 = srv1.pid();
        let pid2 = srv2.pid();
        let pid3 = srv3.pid();
        assert!(server::process::pid::pid_alive(pid1).unwrap());
        assert!(server::process::pid::pid_alive(pid2).unwrap());
        assert!(server::process::pid::pid_alive(pid3).unwrap());
        let exe_name = current_server_exe_name(pid1);
        let pids = server::process::pid::get_all_server_pids(&exe_name);
        assert!(
            pids.contains(&pid1) && pids.contains(&pid2) && pids.contains(&pid3),
            "Expected pids {pid1} & {pid2} & {pid3} in list, got {pids:?}"
        );
        let host1 = srv1.host();
        let host2 = srv2.host();
        let host3 = srv3.host();
        // All hosts must be unique
        assert_ne!(host1, host2);
        assert_ne!(host1, host3);
        assert_ne!(host2, host3);

        std::thread::scope(|s| {
            s.spawn(|| common::endpoints::exercise_all(&srv1).expect("srv1 endpoints failed"));
            s.spawn(|| common::endpoints::exercise_all(&srv2).expect("srv2 endpoints failed"));
            s.spawn(|| common::endpoints::exercise_all(&srv3).expect("srv3 endpoints failed"));
        });

        srv1.stop()?;
        srv2.stop()?;
        srv3.stop()?;
        assert!(
            !server::process::pid::pid_alive(pid1).unwrap()
                && !server::process::pid::pid_alive(pid2).unwrap()
                && !server::process::pid::pid_alive(pid3).unwrap(),
            "One or more PIDs survived stop()"
        );
        Ok(())
    })
}

#[test]
#[serial]
fn kill_by_client_preserves_other_instances() -> LmcppResult<()> {
    common::isolated(|root| {
        let srv1 = make_server(root)?;
        let srv2 = make_server(root)?;
        let pid1 = srv1.pid();
        let pid2 = srv2.pid();
        let exe_name = current_server_exe_name(pid1);
        let host1 = srv1.host();
        let host2 = srv2.host();
        assert_ne!(host1, host2);
        kill_by_client(&exe_name, &host1)?;
        assert!(!pid_alive(pid1)?);
        assert!(pid_alive(pid2)?);
        assert_eq!(
            get_server_pid_by_cmd_args(&exe_name, &[&["--host", &host2]]),
            Some(pid2)
        );
        srv1.stop()?;
        srv2.stop()?;
        Ok(())
    })
}
