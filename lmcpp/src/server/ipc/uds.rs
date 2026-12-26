//! Server IPC – Unix Domain Socket (UDS) client
//! ============================================
//!
//! A tiny **HTTP-over-UDS** client for the server.
//! It transparently handles platform differences (`UnixStream` vs `TcpStream` on
//! Windows), keeps at most one idle connection, enforces read /
//! write time-outs, and understands the subset of HTTP it needs
//! (fixed-length, `chunked`, and `204/304` empty responses).
//!
//! The companion `ServerClient` trait abstracts over transport so the rest of
//! the code base can stay platform-agnostic.

#[cfg(unix)]
use std::os::{
    fd::IntoRawFd,
    unix::{io::FromRawFd, net::UnixStream},
};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
#[cfg(windows)]
use std::{
    net::TcpStream,
    os::windows::io::{FromRawSocket, IntoRawSocket},
};

use socket2::{Domain, SockAddr, Socket, Type};

pub use super::ServerClient;
use super::{Form, Lines, error::*};
use crate::server::handle::RequestTimeout;

#[cfg(unix)]
type IpcStream = UnixStream;

#[cfg(windows)]
type IpcStream = TcpStream;

const JSON: &str = "application/json";
const CRLF: &str = "\r\n";
const NL: &str = "\n";
const UDS_MAX: usize = 91; //  108 incl. NUL byte,  104 on macOS

/// High-level HTTP client that talks to a server process through a
/// **temporary Unix-domain socket**.
///
/// The client:
/// * reuses a single idle connection without queuing other callers,
/// * attaches read/write time-outs, see [`RequestTimeout`], and
/// * limits chunked and error response bodies to **16 MiB** as a defence-in-depth measure.
#[derive(Debug)]
pub struct UdsClient {
    /// Absolute path of the server's socket.
    base_url: PathBuf,
    /// Default time-out of a call.
    timeout: Duration,
    /// Identifier for the server derived from the executable name, schema, and UUID.
    pid_id: String,
    state: Arc<RwLock<SocketState>>,
}

// Counts only actual requests, excluding the socket cleanup probe.
pub static NEW: AtomicUsize = AtomicUsize::new(0);
pub static REUSED: AtomicUsize = AtomicUsize::new(0);
pub static STALE: AtomicUsize = AtomicUsize::new(0);
pub static CLOSED: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
enum SocketState {
    Active(Mutex<Option<(IpcStream, Instant)>>),
    CleanupPending,
    Released,
}

impl UdsClient {
    /// `host` is the path of the socket, by default a new one in the temp directory.
    pub fn new(executable_name: &str, host: Option<&str>, timeout: RequestTimeout) -> Result<Self> {
        debug_assert!(!executable_name.is_empty());
        // The server takes any other ending for a network address, and commas for a list.
        if let Some(host) = host.filter(|host| !host.ends_with(".sock") || host.contains(',')) {
            return Err(ClientError::Setup {
                reason: format!(
                    "host {host:?} must be the path of a socket: ending in `.sock`, without commas"
                ),
            });
        }
        if timeout.0.is_zero() {
            return Err(ClientError::Setup {
                reason: "the request timeout must be longer than zero".into(),
            });
        }
        let (base_url, pid_id) = Self::next_free_id(executable_name, host, 3)?;
        debug_assert!(base_url.as_os_str().len() <= UDS_MAX);

        let client = UdsClient {
            base_url,
            timeout: timeout.0,
            pid_id,
            state: Arc::new(RwLock::new(SocketState::Active(Mutex::new(None)))),
        };
        crate::trace!("Client created: {client}");
        Ok(client)
    }

    /// Sends a request and returns the body of the reply.
    fn send(
        &self,
        verb: &'static str,
        path: &str,
        content_type: &str,
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<Vec<u8>> {
        let stream = self.open_stream(timeout)?;
        match self.send_inner(stream, verb, path, content_type, body) {
            Ok(result) => {
                // Optional debug logging of the entire body.
                #[cfg(debug_assertions)]
                {
                    let pretty = Self::render_body(&result);
                    crate::trace!("{pretty}");
                    println!("{pretty}");
                }
                Ok(result)
            }
            Err(e) => Err(e.or_timeout(timeout)),
        }
    }

    /// Sends a request and returns once the reply starts.
    fn send_for_lines(
        &self,
        verb: &'static str,
        path: &str,
        content_type: &str,
        body: &[u8],
    ) -> Result<Lines> {
        let timeout = self.timeout;
        let start = || {
            let stream = self.open_stream(timeout)?;
            let mut reply = Self::request(stream, verb, path, content_type, body)?;
            if reply.status / 100 != 2 {
                let body = Self::read_body(&mut reply.reader, reply.chunked, reply.content_len)?;
                return Err(ClientError::remote(reply.status, &body));
            }
            debug_assert!(reply.chunked, "the server streams in chunks");
            Ok(BufReader::new(StreamingBody {
                body: Some(ChunkedBody::new(reply.reader)),
                pool: reply.reusable.then(|| Arc::clone(&self.state)),
            })
            .lines())
        };
        let lines = start().map_err(|e| e.or_timeout(timeout))?;
        Ok(Box::new(lines.map(move |line| {
            line.map_err(|e| ClientError::from(e).or_timeout(timeout))
        })))
    }

    /// Sends a request and reads the reply up to its body.
    fn request(
        mut stream: IpcStream,
        verb: &'static str,
        path: &str,
        content_type: &str,
        body: &[u8],
    ) -> Result<Reply> {
        // Prevents header-injection vulnerabilities during development.
        debug_assert!(path.starts_with('/') && !path.contains('\r') && !path.contains('\n'));

        let len = body.len(); // cache for reuse in the header

        // Write the request line and headers in one buffered burst.
        let sent = (|| {
            let mut writer = std::io::BufWriter::new(&mut stream);
            write!(
                writer,
                "{verb} {path} HTTP/1.1{CRLF}\
     Host: localhost{CRLF}\
     Content-Type: {content_type}{CRLF}\
     Content-Length: {len}{CRLF}\
     Connection: keep-alive{CRLF}{CRLF}"
            )?;
            if len > 0 {
                writer.write_all(body)?; // copy payload bytes, if any
            }
            writer.flush() // send everything immediately
        })(); // writer dropped here, releasing its borrow on the stream

        // Set up a buffered reader for the response.
        let mut reader = BufReader::new(stream);

        // Read the status line (e.g. "HTTP/1.1 200 OK\r\n").
        let mut line = String::new();
        match sent {
            // The server rejects a request that is too large without reading all of it.
            Err(e)
                if !matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if !matches!(reader.read_line(&mut line), Ok(1..)) {
                    return Err(e.into());
                }
            }
            sent => {
                sent?;
                reader.read_line(&mut line)?;
            }
        }
        let mut reusable = line.starts_with("HTTP/1.1 ");
        let status: u16 = line
            .split_whitespace()
            .nth(1) // second token is the status code
            .and_then(|s| s.parse().ok())
            .unwrap_or(500); // default to 500 if parsing fails

        // Surfaces a status code outside of HTTP's range.
        debug_assert!((100..=599).contains(&status));

        // Scan headers we care about (Content-Length and Transfer-Encoding).
        let mut content_len: Option<usize> = None;
        let mut chunked = false;
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
            }
            if line == CRLF || line == NL {
                // Blank line marks the end of headers.
                break;
            }

            let header = line.to_ascii_lowercase();
            if let Some(v) = header.strip_prefix("content-length:") {
                let length = v.trim().parse::<usize>().ok();
                reusable &= content_len.is_none() && length.is_some();
                content_len = length;
            } else if header.trim() == "transfer-encoding: chunked" {
                chunked = true;
            } else if let Some(v) = header.strip_prefix("connection:") {
                if v.split(',').any(|t| t.trim() == "close") {
                    reusable = false;
                    CLOSED.fetch_add(1, Ordering::Relaxed);
                }
            } else if header.starts_with("transfer-encoding:") {
                reusable = false;
            }
        }

        // Alerts during testing when a server sends an illegal combination we would mishandle.
        debug_assert!(!(chunked && content_len.is_some()));

        Ok(Reply {
            reusable: reusable && (chunked ^ content_len.is_some()),
            status,
            content_len,
            chunked,
            reader,
        })
    }

    /// Core request/response state machine.  
    fn send_inner(
        &self,
        stream: IpcStream,
        verb: &'static str,
        path: &str,
        content_type: &str,
        body: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        // Use an empty slice when the caller supplies no body.
        let Reply {
            reusable,
            status,
            content_len,
            chunked,
            mut reader,
        } = Self::request(stream, verb, path, content_type, body.unwrap_or_default())?;

        // Build a descriptive ClientError for any non-2xx status.
        if status / 100 != 2 {
            let body = Self::read_body(&mut reader, chunked, content_len)?;
            return Err(ClientError::remote(status, &body));
        }

        let response = if status == 204 || content_len == Some(0) {
            b"null".to_vec()
        } else if let Some(len) = content_len {
            let mut buf = vec![0; len];
            reader.read_exact(&mut buf)?;
            buf
        } else {
            Self::read_body(&mut reader, chunked, content_len)?
        };
        if reusable && status != 204 {
            Self::release(&self.state, reader);
        }
        Ok(response)
    }

    /// Reads an HTTP body, honouring *either* `chunked` transfer encoding
    /// *or* `Content-Length`.  Caps the total at 16 MiB.
    #[inline]
    fn read_body<R: Read>(
        reader: &mut BufReader<R>,
        chunked: bool,
        content_len: Option<usize>,
    ) -> io::Result<Vec<u8>> {
        const MAX_BYTES: u64 = 16 * 1024 * 1024; // upper limit for defence in depth
        let mut body = Vec::new();

        if chunked {
            ChunkedBody::new(reader)
                .take(MAX_BYTES + 1)
                .read_to_end(&mut body)?;
            if body.len() as u64 > MAX_BYTES {
                return Err(io::Error::other(format!(
                    "the reply exceeds the budget of {MAX_BYTES} bytes"
                )));
            }
        } else {
            // Non-chunked: respect Content-Length if present, never exceed MAX_BYTES.
            let limit = content_len
                .map(|n| n as u64)
                .unwrap_or(MAX_BYTES)
                .min(MAX_BYTES);
            reader.take(limit).read_to_end(&mut body)?;
        }

        Ok(body)
    }

    /// Pretty-prints JSON when possible, shows only the size of anything but text.
    #[inline]
    fn render_body(buf: &[u8]) -> String {
        // Try JSON pretty-print first …
        match serde_json::from_slice::<serde_json::Value>(buf) {
            Ok(v) => serde_json::to_string_pretty(&v).unwrap_or_default(),
            // … fallback: other text, or binary such as sound
            Err(_) => match std::str::from_utf8(buf) {
                Ok(text) => text.to_owned(),
                Err(_) => format!("{} bytes", buf.len()),
            },
        }
    }

    /// Takes `host` or picks a unique socket path in the system temp directory, and
    /// *pre-binds* it to check that nothing holds it. A `host` that already
    /// exists is an error: the file may belong to someone else.
    fn next_free_id(
        executable_name: &str,
        host: Option<&str>,
        max_attempts: usize,
    ) -> Result<(PathBuf, String)> {
        debug_assert!(!executable_name.is_empty());
        debug_assert!(max_attempts > 0);

        // absolute, because the server runs in a different directory
        let base_dir = std::path::absolute(std::env::temp_dir())?;

        for _ in 0..max_attempts {
            let uid = uuid::Uuid::new_v4().hyphenated().to_string();
            let endsplit = uid
                .rsplit('-')
                .next()
                .expect("UUID should have at least one part");
            // Now get last part of the UID
            // and append it to the executable name to create a unique socket path.
            let pid_id = sanitize_filename::sanitize(
                format!("{executable_name}_unix_{endsplit}").to_ascii_lowercase(),
            );
            if pid_id.len() > 240 {
                return Err(ClientError::Setup {
                    reason: format!("pid_id \"{pid_id}\" exceeds 240 characters"),
                });
            }
            let path = match host {
                Some(host) => std::path::absolute(host)?,
                None => {
                    base_dir.join(format!("{executable_name}-{endsplit}.sock").to_ascii_lowercase())
                }
            };

            // fail if the path would overflow the platform limit
            if path.as_os_str().len() > UDS_MAX {
                return Err(ClientError::Setup {
                    reason: format!(
                        "UDS path length {} exceeds platform limit of {} bytes",
                        path.as_os_str().len(),
                        UDS_MAX
                    ),
                });
            }

            //  probe the path
            let sock = Socket::new(Domain::UNIX, Type::STREAM, None)?;
            match sock.bind(&SockAddr::unix(&path)?) {
                Ok(_) => {
                    drop(sock); // close FD
                    let _ = std::fs::remove_file(&path);
                    return Ok((path, pid_id));
                }
                Err(ref e) if host.is_none() && e.kind() == io::ErrorKind::AddrInUse => {
                    continue;
                }
                Err(e) => {
                    return Err(ClientError::Setup {
                        reason: format!("Failed to bind to UDS path {path:?}: {e}"),
                    });
                }
            }
        }
        Err(ClientError::Setup {
            reason: format!("could not reserve a free UDS endpoint after {max_attempts} attempts"),
        })
    }

    fn release(state: &RwLock<SocketState>, reader: BufReader<IpcStream>) {
        if reader.buffer().is_empty()
            && let SocketState::Active(idle) = &*state.read().unwrap()
        {
            let mut slot = idle.lock().unwrap();
            if slot.is_none() {
                *slot = Some((reader.into_inner(), Instant::now()));
            }
        }
    }

    fn take_idle(idle: &Mutex<Option<(IpcStream, Instant)>>) -> Option<IpcStream> {
        let (mut stream, since) = idle.lock().unwrap().take()?;
        // Only a live, empty stream is reusable. No request is ever replayed.
        if since.elapsed() < Duration::from_secs(4)
            && stream.set_nonblocking(true).is_ok()
            && matches!(stream.read(&mut [0]), Err(e) if e.kind() == io::ErrorKind::WouldBlock)
            && stream.set_nonblocking(false).is_ok()
        {
            REUSED.fetch_add(1, Ordering::Relaxed);
            return Some(stream);
        }
        STALE.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn open_stream(&self, timeout: Duration) -> io::Result<IpcStream> {
        let deadline = Instant::now() + timeout.min(Duration::from_secs(1));
        let s = loop {
            // Keep shutdown from releasing the path between the check and connect.
            let connection = {
                let state = self.state.read().unwrap_or_else(|e| e.into_inner());
                let SocketState::Active(idle) = &*state else {
                    return Err(io::Error::new(
                        io::ErrorKind::NotConnected,
                        "the server client has stopped",
                    ));
                };
                match Self::take_idle(idle) {
                    Some(stream) => Ok(stream),
                    None => {
                        NEW.fetch_add(1, Ordering::Relaxed);
                        self.connect_stream()
                    }
                }
            };
            match connection {
                // macOS also refuses connections while too many others wait to be accepted.
                Err(e)
                    if cfg!(target_os = "macos")
                        && e.kind() == io::ErrorKind::ConnectionRefused
                        && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(1))
                }
                connected => break connected?,
            }
        };
        // Apply read- and write-side timeouts so a misbehaving peer cannot stall forever.
        s.set_read_timeout(Some(timeout))?;
        s.set_write_timeout(Some(timeout))?;
        Ok(s)
    }

    /// Platform-specific connector that turns a raw FD / SOCKET into an
    /// `IpcStream` implementing `Read + Write`.
    #[cfg(unix)]
    fn connect_stream(&self) -> io::Result<IpcStream> {
        let sock = Socket::new(Domain::UNIX, Type::STREAM, None)?;
        sock.connect(&SockAddr::unix(&self.base_url)?)?;

        // Ensure the OS returned a valid (non-negative) file descriptor
        assert!(
            std::os::fd::AsRawFd::as_raw_fd(&sock) >= 0,
            "connect_stream: received an invalid raw fd"
        );

        // SAFETY: we own the fd, and into_raw_fd hands it to the stream
        Ok(unsafe { UnixStream::from_raw_fd(sock.into_raw_fd()) })
    }

    /// Platform-specific connector that turns a raw FD / SOCKET into an
    /// `IpcStream` implementing `Read + Write`.
    #[cfg(windows)]
    fn connect_stream(&self) -> io::Result<IpcStream> {
        use std::os::windows::io::AsRawSocket;

        let sock = Socket::new(Domain::UNIX, Type::STREAM, None)?;
        sock.connect(&SockAddr::unix(&self.base_url)?)?;

        // winsock uses all-bits-set (usize::MAX) as its INVALID_SOCKET value
        assert!(
            AsRawSocket::as_raw_socket(&sock) != u64::MAX,
            "connect_stream: received an invalid raw socket"
        );

        // SAFETY: we own the SOCKET returned by `sock`; transferring ownership to `TcpStream`
        // gives us a type that already implements `Read`, `Write`, and the timeout setters.
        Ok(unsafe { TcpStream::from_raw_socket(sock.into_raw_socket()) })
    }

    #[cfg(test)]
    pub fn dummy() -> Self {
        let dummy_endpoint = std::env::temp_dir().join("dummy.sock");
        Self {
            base_url: dummy_endpoint,
            timeout: RequestTimeout::default().0,
            pid_id: "dummy_uds_client".to_string(),
            state: Arc::new(RwLock::new(SocketState::Active(Mutex::new(None)))),
        }
    }
}

impl Drop for UdsClient {
    fn drop(&mut self) {
        if let Err(e) = self.stop() {
            crate::error!("Failed to stop UdsClient during drop: {e}");
        }
    }
}

impl std::fmt::Display for UdsClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UdsClient({:#?})", self.base_url)
    }
}

impl ServerClient for UdsClient {
    fn get_raw(&self, path: &str) -> Result<Vec<u8>> {
        self.get_raw_within(path, self.timeout)
    }

    fn get_raw_within(&self, path: &str, timeout: Duration) -> Result<Vec<u8>> {
        self.send("GET", path, JSON, None, timeout.min(self.timeout))
    }

    fn get_lines(&self, path: &str) -> Result<Lines> {
        self.send_for_lines("GET", path, JSON, &[])
    }

    fn post_raw(&self, path: &str, body: &[u8]) -> Result<Vec<u8>> {
        self.send("POST", path, JSON, Some(body), self.timeout)
    }

    fn post_lines(&self, path: &str, body: &[u8]) -> Result<Lines> {
        self.send_for_lines("POST", path, JSON, body)
    }

    fn post_form_raw(&self, path: &str, form: &Form) -> Result<Vec<u8>> {
        self.send(
            "POST",
            path,
            &form.content_type(),
            Some(form.body()),
            self.timeout,
        )
    }

    fn post_form_lines(&self, path: &str, form: &Form) -> Result<Lines> {
        self.send_for_lines("POST", path, &form.content_type(), form.body())
    }

    fn stop(&self) -> Result<()> {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, SocketState::Released) {
            return Ok(());
        }
        *state = SocketState::CleanupPending;
        // A live or missing socket ends our claim on the path, including on later drops.
        if self
            .connect_stream()
            .is_err_and(|e| e.kind() != io::ErrorKind::NotFound)
            && let Err(e) = std::fs::remove_file(&self.base_url)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(e.into());
        }
        *state = SocketState::Released;
        Ok(())
    }

    fn host(&self) -> String {
        self.base_url.to_string_lossy().to_string()
    }

    fn pid_id(&self) -> String {
        self.pid_id.to_string()
    }
}

/// A reply whose body is still to be read.
struct Reply {
    reusable: bool,
    status: u16,
    content_len: Option<usize>,
    chunked: bool,
    reader: BufReader<IpcStream>,
}

// Abandoning a partial stream or seeing an error discards that connection.
struct StreamingBody {
    body: Option<ChunkedBody<BufReader<IpcStream>>>,
    pool: Option<Arc<RwLock<SocketState>>>,
}

impl Read for StreamingBody {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(body) = &mut self.body else {
            return Ok(0);
        };
        let count = match body.read(buf) {
            Ok(n) => n,
            Err(e) => {
                self.body = None;
                return Err(e);
            }
        };
        if body.left.is_none()
            && let Some(done) = self.body.take()
            && let Some(pool) = &self.pool
        {
            UdsClient::release(pool, done.reader);
        }
        Ok(count)
    }
}

/// Decodes the `chunked` transfer encoding while the reply arrives.
struct ChunkedBody<R> {
    reader: R,
    /// Bytes left of the current chunk, `None` after the last chunk.
    left: Option<u64>,
}

impl<R: BufRead> ChunkedBody<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            left: Some(0),
        }
    }
}

impl<R: BufRead> Read for ChunkedBody<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.left == Some(0) {
            // The size is on a line of its own, after the line break that ends the last chunk.
            let mut line = String::new();
            while line.trim().is_empty() {
                if self.reader.read_line(&mut line)? == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            let size = u64::from_str_radix(line.trim(), 16)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            self.left = Some(size).filter(|size| *size > 0);
            if self.left.is_none() {
                line.clear();
                self.reader.read_line(&mut line)?;
                if line != CRLF {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "incomplete chunk terminator",
                    ));
                }
            }
        }
        let Some(left) = &mut self.left else {
            return Ok(0);
        };
        let count = self.reader.by_ref().take(*left).read(buf)?;
        if count == 0 && !buf.is_empty() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        *left -= count as u64;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::{
        io::{Read, Write},
        path::Path,
        thread,
        time::Duration,
    };

    use super::*;
    #[cfg(unix)]
    use crate::server::ipc::ServerClientExt;

    /// ────────────────────────────────────────────────────────────────────────
    /// Tiny one-shot Unix-domain HTTP server used by several scenarios below.
    /// ────────────────────────────────────────────────────────────────────────
    #[cfg(unix)]
    fn spawn_uds_server(path: &Path, response: &[u8], keep_open: bool) -> thread::JoinHandle<()> {
        use std::os::unix::net::UnixListener;

        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).expect("bind test Unix socket");
        let resp = response.to_owned();
        let p = path.to_owned();

        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                // Read the request header so the client can write without SIGPIPE.
                let _ = {
                    let mut buf = [0u8; 512];
                    stream.read(&mut buf).ok()
                };

                stream.write_all(&resp).unwrap();
                stream.flush().unwrap();

                if keep_open {
                    thread::sleep(Duration::from_millis(200));
                }
            }
            let _ = std::fs::remove_file(&p);
        })
    }

    /* ───────────────────────── next_free_endpoint variants ───────────────────────── */

    #[test]
    fn next_free_endpoint_variants() {
        let cases: Vec<(String, bool)> = vec![
            ("unit-core".into(), true),        // happy path
            ("x".repeat(UDS_MAX + 64), false), // guaranteed overflow
        ];

        for (exe, should_succeed) in cases {
            let res = UdsClient::next_free_id(&exe, None, 3);
            if should_succeed {
                let (path, _) = res.expect("expected Ok");
                assert!(
                    std::fs::metadata(&path).is_err(),
                    "socket file should have been cleaned up"
                );
            } else {
                assert!(res.is_err(), "expected Err for oversize path");
            }
        }
    }

    /* ───────────────────────── unified UDS response scenarios ─────────────────────── */

    #[cfg(unix)]
    #[test]
    fn uds_response_scenarios() {
        use serde_json::json;

        struct Case {
            name: &'static str,
            http: String,
            keep_open: bool,
            expect: std::result::Result<serde_json::Value, u16>,
        }

        /* ── canned HTTP responses ── */
        let fixed_body = br#"{"ok":true}"#;
        let fixed_http = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
            fixed_body.len(),
            std::str::from_utf8(fixed_body).unwrap()
        );

        let chunked_body = r#"{"hello":"world"}"#;
        let chunked_http = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            chunked_body.len(),
            chunked_body
        );

        let conn_close_http =
            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned();

        let no_content_http = "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n".to_owned();
        let err_500_http =
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n".to_owned();

        /* ── table of scenarios ── */
        let cases = vec![
            Case {
                name: "fixed_len_ok",
                http: fixed_http,
                keep_open: true,
                expect: Ok(json!({"ok": true})),
            },
            Case {
                name: "chunked_ok",
                http: chunked_http,
                keep_open: false,
                expect: Ok(json!({"hello": "world"})),
            },
            Case {
                name: "conn_close",
                http: conn_close_http,
                keep_open: false,
                expect: Ok(serde_json::Value::Null),
            },
            Case {
                name: "no_content_204",
                http: no_content_http,
                keep_open: false,
                expect: Ok(serde_json::Value::Null),
            },
            Case {
                name: "err_500",
                http: err_500_http,
                keep_open: false,
                expect: Err(500),
            },
        ];

        for case in cases {
            let (sock_path, _) =
                UdsClient::next_free_id(&case.name, None, 3).expect("should get a free path");
            let _srv = spawn_uds_server(&sock_path, case.http.as_bytes(), case.keep_open);

            let mut client = UdsClient::dummy();
            client.base_url = sock_path;

            match case.expect {
                Ok(ref wanted) => {
                    let v: serde_json::Value = client
                        .get::<serde_json::Value>("/")
                        .expect("request should succeed");
                    assert_eq!(&v, wanted, "case `{}` JSON mismatch", case.name);
                }
                Err(code) => {
                    let err = client
                        .get::<serde_json::Value>("/")
                        .expect_err("expected error");
                    match err {
                        ClientError::Remote { code: c, .. } => {
                            assert_eq!(c, code, "case `{}` wrong status code", case.name)
                        }
                        other => panic!("case `{}` wrong error variant: {other:?}", case.name),
                    }
                }
            }
        }
    }

    /* ───────────────────────── grouped “error-path” checks ───────────────────────── */

    #[test]
    fn client_error_paths() {
        // invalid address → connect_stream must error
        let dummy = UdsClient::dummy();
        assert!(dummy.connect_stream().is_err(), "invalid path must error");

        // stop() is idempotent
        let c = UdsClient::dummy();
        c.stop().expect("first stop() must succeed");
        c.stop().expect("second stop() must remain a no-op");
    }

    /* ───────────────────────── render_body helper ───────────────────────── */

    #[test]
    fn render_body_pretty_prints_json_and_survives_binary() {
        let pretty = UdsClient::render_body(br#"{"n":1}"#);
        assert!(
            pretty.contains('\n'),
            "JSON should be pretty-printed (contain newline)"
        );

        let bin = b"\xFFrandom\xFE";
        let rendered = UdsClient::render_body(bin);
        assert_eq!(rendered, "8 bytes", "only the size of a binary body");
    }
}
