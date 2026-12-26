use lmcpp::{
    server::ipc::{
        ClientError, ServerClient,
        uds::{NEW, REUSED, STALE, UdsClient},
    },
    *,
};
use serde_json::{Value, json};
use socket2::{Domain, SockAddr, Socket, Type};
use std::{
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    path::PathBuf,
    sync::{Barrier, atomic::Ordering::Relaxed, mpsc},
    thread,
    time::{Duration, Instant},
};

fn fixture() -> (tempfile::TempDir, UdsClient, Socket) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.sock");
    let client = UdsClient::new(
        "fixture",
        path.to_str(),
        RequestTimeout(Duration::from_secs(3)),
    )
    .unwrap();
    let socket = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
    socket.bind(&SockAddr::unix(&path).unwrap()).unwrap();
    socket.listen(10).unwrap();
    socket.set_nonblocking(true).unwrap();
    (dir, client, socket)
}

fn accept(listener: &Socket) -> Socket {
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((socket, _)) => {
                socket.set_nonblocking(false).unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(4)))
                    .unwrap();
                socket
                    .set_write_timeout(Some(Duration::from_secs(4)))
                    .unwrap();
                return socket;
            }
            Err(e)
                if e.kind() == ErrorKind::WouldBlock
                    && start.elapsed() < Duration::from_secs(4) =>
            {
                thread::sleep(Duration::from_millis(1))
            }
            Err(e) => panic!("accept: {e}"),
        }
    }
}
fn recv(socket: &Socket, path: &str) {
    let mut r = BufReader::new(socket);
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    assert!(
        line.contains(&format!(" {path} HTTP/1.1")),
        "{path} {line:?}"
    );
    let mut size = 0;
    loop {
        line.clear();
        assert_ne!(r.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some(v) = line.strip_prefix("Content-Length: ") {
            size = v.trim().parse().unwrap()
        }
    }
    r.read_exact(&mut vec![0; size]).unwrap();
}
fn answer(mut socket: &Socket, path: &str, text: &str) {
    recv(socket, path);
    socket.write_all(text.as_bytes()).unwrap();
}
const OK: &str = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc";
const STREAM: &str =
    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\none\n\r\n4\r\ntwo\n\r\n0\r\n\r\n";

#[test]
fn framed_close_timeout_and_recovery() {
    let (_dir, c, l) = fixture();
    let (tx, rx) = mpsc::channel();
    let (expired, silent) = mpsc::channel();
    let handle = thread::spawn(move || {
        let a = accept(&l);
        answer(&a, "/a", OK);
        answer(&a, "/b", STREAM);
        answer(&a, "/c", STREAM);
        answer(
            &a,
            "/d",
            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 3\r\n\r\nxyz",
        );
        let b = accept(&l);
        drop(a);
        answer(&b, "/e", OK);
        drop(b);
        tx.send(()).unwrap();
        let f = accept(&l);
        answer(&f, "/f", OK);
        recv(&f, "/timeout");
        silent.recv_timeout(Duration::from_secs(4)).unwrap();
        drop(f);
        let g = accept(&l);
        answer(
            &g,
            "/truncated",
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nxyz",
        );
        drop(g);
        let h = accept(&l);
        answer(
            &h,
            "/error",
            "HTTP/1.1 503 Unavailable\r\nContent-Length: 2\r\n\r\n{}",
        );
        let j = accept(&l);
        answer(&j, "/again", OK);
    });
    assert_eq!(c.get_raw("/a").unwrap(), b"abc");
    let lines: Vec<_> = c
        .post_lines("/b", b"{}")
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(lines, ["one", "two"]);
    assert_eq!(c.post_raw("/c", b"{}").unwrap(), b"one\ntwo\n");
    assert_eq!(c.get_raw("/d").unwrap(), b"xyz");
    assert_eq!(c.get_raw("/e").unwrap(), b"abc");
    rx.recv_timeout(Duration::from_secs(4)).unwrap();
    assert_eq!(c.get_raw("/f").unwrap(), b"abc");
    let err = c
        .get_raw_within("/timeout", Duration::from_millis(150))
        .unwrap_err();
    expired.send(()).unwrap();
    assert!(matches!(err, ClientError::Timeout(_)), "{err:?}");
    assert!(c.get_raw("/truncated").is_err());
    assert!(matches!(
        c.get_raw("/error"),
        Err(ClientError::Remote { code: 503, .. })
    ));
    assert_eq!(c.get_raw("/again").unwrap(), b"abc");
    handle.join().unwrap();
    c.stop().unwrap();
}

#[test]
fn open_stream_allows_another_request_and_early_drop() {
    let (_dir, c, l) = fixture();
    let handle = thread::spawn(move || {
        let a = accept(&l);
        answer(
            &a,
            "/start",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\none\n\r\n",
        );
        let b = accept(&l);
        answer(&b, "/while", OK);
        let mut buf = [0; 1];
        assert!(matches!((&a).read(&mut buf), Ok(0) | Err(_)));
        answer(&b, "/after", OK);
    });
    let mut stream = c.post_lines("/start", b"{}").unwrap();
    assert_eq!(stream.next().unwrap().unwrap(), "one");
    assert_eq!(c.get_raw("/while").unwrap(), b"abc");
    drop(stream);
    assert_eq!(c.get_raw("/after").unwrap(), b"abc");
    handle.join().unwrap();
    c.stop().unwrap();
}

#[test]
fn late_completion_cannot_reopen_stopped_client() {
    let (_dir, c, l) = fixture();
    let (go, wait) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut a = accept(&l);
        answer(
            &a,
            "/open",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\none\n\r\n",
        );
        wait.recv_timeout(Duration::from_secs(3)).unwrap();
        a.write_all(b"4\r\ntwo\n\r\n0\r\n\r\n").unwrap();
        let mut buf = [0; 1];
        assert_eq!(a.read(&mut buf).unwrap(), 0);
    });
    let mut stream = c.get_lines("/open").unwrap();
    assert_eq!(stream.next().unwrap().unwrap(), "one");
    c.stop().unwrap();
    go.send(()).unwrap();
    assert_eq!(stream.next().unwrap().unwrap(), "two");
    assert!(stream.next().is_none());
    assert!(
        matches!(c.get_raw("/stopped"),Err(ClientError::Io(e)) if e.kind()==ErrorKind::NotConnected)
    );
    handle.join().unwrap();
}

#[test]
fn actual_server() -> anyhow::Result<()> {
    let model = PathBuf::from(std::env::var_os("TEST_TINY").unwrap());
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("preserve.sock");
    let launch = |tag: &str| -> anyhow::Result<LmcppServer> {
        let mut args = ServerArgs::builder()
            .model(model.clone())?
            .ctx_size(4096)
            .cache_ram(0)
            .no_cache_prompt(true)
            .verbosity(1)
            .build();
        args.host = Some(path.to_string_lossy().into_owned());
        args.alias = Some(tag.to_owned());
        Ok(LmcppServerLauncher::builder().server_args(args).load()?)
    };
    let s = launch("first")?;
    let id = s.pid();
    let requests: Vec<_> = (0..8)
        .map(|i| json!({"content":format!("Once upon a time {}", "ogre ".repeat(i+1))}).to_string())
        .collect();
    let expected: Vec<Value> = requests
        .iter()
        .map(|p| {
            serde_json::from_slice(&s.client.post_raw("/tokenize", p.as_bytes()).unwrap()).unwrap()
        })
        .collect();
    assert_ne!(expected[0], expected[1]);
    let gate = Barrier::new(8);
    thread::scope(|scope| {
        for i in 0..8 {
            let (prompt, answer, gate, s) = (&requests[i], &expected[i], &gate, &s);
            scope.spawn(move || {
                gate.wait();
                for _ in 0..20 {
                    let actual: Value = serde_json::from_slice(
                        &s.client.post_raw("/tokenize", prompt.as_bytes()).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(&actual, answer);
                }
            });
        }
    });
    let body=json!({"prompt":"Once upon a time","n_predict":128,"stream":true,"ignore_eos":true,"temperature":0.0}).to_string();
    let mut lines = s.client.post_lines("/completion", body.as_bytes())?;
    assert!(!lines.next().unwrap()?.is_empty());
    assert!(s.props()?.build_info.is_some());
    drop(lines);
    let full = s
        .client
        .post_lines("/completion", body.as_bytes())?
        .collect::<Result<Vec<_>, _>>()?;
    let last = full.iter().rev().find(|s| !s.is_empty()).unwrap();
    let parsed: Value = serde_json::from_str(last.trim_start_matches("data: "))?;
    assert_eq!(parsed["tokens_predicted"], 128);
    let hits = REUSED.load(Relaxed);
    s.props()?;
    assert!(REUSED.load(Relaxed) > hits);
    let stale = STALE.load(Relaxed);
    thread::sleep(Duration::from_secs(6));
    assert!(s.props()?.build_info.is_some());
    assert!(STALE.load(Relaxed) > stale);
    assert_eq!(s.guard.exit_status()?, None);
    let stop_gate = Barrier::new(4);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                stop_gate.wait();
                s.stop().unwrap();
                assert_eq!(s.pid(), id);
                assert!(s.guard.exit_status().unwrap().is_some());
            });
        }
    });
    let status = s.guard.exit_status()?.unwrap();
    assert!(!path.try_exists()? && !s.pidfile_path.try_exists()? && !pid_alive(id)?);
    let next = launch("replacement")?;
    assert!(
        matches!(s.client.get_raw("/props"),Err(ClientError::Io(e)) if e.kind()==ErrorKind::NotConnected)
    );
    s.stop()?;
    assert_eq!(s.pid(), id);
    assert_eq!(s.guard.exit_status()?, Some(status));
    drop(s);
    assert_eq!(next.open_ai_v1_models()?["data"][0]["id"], "replacement");
    let next_pid = next.pid();
    next.stop()?;
    assert!(!path.try_exists()? && !next.pidfile_path.try_exists()? && !pid_alive(next_pid)?);
    println!(
        "Real server: reuse {}, new {}, stale {}, stopped pid {id}, status {status}",
        REUSED.load(Relaxed),
        NEW.load(Relaxed),
        STALE.load(Relaxed)
    );
    Ok(())
}
