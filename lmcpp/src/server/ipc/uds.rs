//! lmcpp Unix-domain socket client
//! ===============================
//!
//! [`UdsClient`] implements [`ServerClient`] over HTTP on a Unix-domain
//! socket, including on Windows. It reads fixed-length and chunked replies.
//! A successful buffered response with status 204 or `Content-Length: 0`
//! becomes JSON `null`.

#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, RwLock},
    time::{Duration, Instant},
};
#[cfg(windows)]
use std::{net::TcpStream, os::windows::io::AsRawHandle};

use socket2::{Domain, SockAddr, Socket, Type};
#[cfg(windows)]
use windows::Win32::{
    Foundation::HANDLE, Storage::FileSystem as fs, System::SystemServices::IO_REPARSE_TAG_AF_UNIX,
};

pub use super::ServerClient;
use super::{Form, Lines, error::*};
use crate::server::{handle::RequestTimeout, persistence::FileId};

#[cfg(unix)]
type IpcStream = UnixStream;

#[cfg(windows)]
type IpcStream = TcpStream;

const JSON: &str = "application/json";
const CRLF: &str = "\r\n";
const NL: &str = "\n";
const UDS_MAX: usize = 91; //  108 incl. NUL byte,  104 on macOS

/// HTTP client bound to one local server. It reuses at most one idle
/// connection and opens another when the first is busy.
///
/// [`RequestTimeout`] limits idle reads and writes. The client buffers at
/// most 16 MiB for error bodies and non-streaming chunked responses.
#[derive(Debug)]
pub struct UdsClient {
    /// Absolute path of the server's socket.
    base_url: PathBuf,
    /// Idle timeout for socket operations.
    timeout: Duration,
    state: Arc<RwLock<SocketState>>,
    socket: OnceLock<SocketFile>,
}

#[derive(Debug)]
enum SocketState {
    Active(Mutex<Option<(IpcStream, Instant)>>),
    CleanupPending,
    Released,
}

/// Identity of the socket observed on a successful connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketId(pub(in crate::server) FileId);

impl SocketId {
    pub(in crate::server) fn endpoint_key(host: &str) -> io::Result<String> {
        if !host.ends_with(".sock") {
            return Ok(host.to_owned());
        }
        let key = Self::normalized(Path::new(host))?;
        #[cfg(windows)]
        let key = key.to_lowercase();
        Ok(key)
    }

    // Only resolve the parent. The socket may not exist, and a symlink in its
    // place must never redirect cleanup to somebody else's socket.
    fn normalized(path: &Path) -> io::Result<String> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid socket path {path:?}"),
            )
        };
        let absolute = std::path::absolute(path)?;
        let parent = absolute.parent().ok_or_else(invalid)?.canonicalize()?;
        let path = parent.join(absolute.file_name().ok_or_else(invalid)?);
        let path = path.to_str().ok_or_else(invalid)?;
        #[cfg(windows)]
        let path = if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{unc}")
        } else {
            path.strip_prefix(r"\\?\").unwrap_or(path).to_owned()
        };
        #[cfg(unix)]
        let path = path.to_owned();
        Ok(path)
    }

    pub(in crate::server) fn at(path: &Path) -> io::Result<Option<Self>> {
        match SocketFile::open(path) {
            Ok(file) => Ok(file.map(|f| f.id)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    // Only a matching, refused endpoint is eligible. Keep live listeners,
    // replacements and indeterminate endpoints untouched.
    pub(in crate::server) fn reclaim(self, path: &Path) -> io::Result<bool> {
        let file = match SocketFile::open(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(true),
            Ok(Some(file)) if file.id == self => file,
            Ok(_) => return Ok(false),
            Err(e) => return Err(e),
        };
        let probe = Socket::new(Domain::UNIX, Type::STREAM, None)?;
        match probe.connect_timeout(&SockAddr::unix(path)?, Duration::from_millis(250)) {
            Ok(()) => Ok(false),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => file.remove(path),
            Err(e) => Err(e),
        }
    }
}

#[derive(Debug)]
struct SocketFile {
    id: SocketId,
    // Keep the inode allocated even on filesystems without a birth time.
    #[cfg(target_os = "linux")]
    _pin: std::fs::File,
}

impl SocketFile {
    #[cfg(unix)]
    fn open(path: &Path) -> io::Result<Option<Self>> {
        use std::os::unix::fs::FileTypeExt;
        #[cfg(target_os = "linux")]
        let pin = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::File::options()
                .read(true)
                .custom_flags(nix::libc::O_PATH | nix::libc::O_NOFOLLOW)
                .open(path)?
        };
        #[cfg(target_os = "linux")]
        let metadata = pin.metadata()?;
        #[cfg(not(target_os = "linux"))]
        let metadata = path.symlink_metadata()?;
        if !metadata.file_type().is_socket() {
            return Ok(None);
        }
        let id = FileId::from_metadata(&metadata);
        // Without a pin, an inode number alone can identify a replacement.
        #[cfg(target_os = "macos")]
        if !id.has_creation_time() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("cannot verify socket identity without a creation time at {path:?}"),
            ));
        }
        Ok(Some(Self {
            id: SocketId(id),
            #[cfg(target_os = "linux")]
            _pin: pin,
        }))
    }

    #[cfg(unix)]
    fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};

        use nix::libc;
        let from = CString::new(from.as_os_str().as_bytes())?;
        let to = CString::new(to.as_os_str().as_bytes())?;
        // SAFETY: Both paths stay NUL-terminated and live through the call.
        #[cfg(target_os = "linux")]
        let result = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        #[cfg(target_os = "macos")]
        let result = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    #[cfg(unix)]
    fn remove(self, path: &Path) -> io::Result<bool> {
        // Unix cannot unlink by handle. Move the entry to a unique name and
        // check what actually moved before deleting it. Never replace a winner.
        let moved = path.with_file_name(format!(".lmcpp-{}", uuid::Uuid::new_v4()));
        if let Err(e) = Self::rename_exclusive(path, &moved) {
            return if e.kind() == io::ErrorKind::NotFound {
                Ok(true)
            } else {
                Err(e)
            };
        }
        let observed = SocketId::at(&moved);
        if matches!(observed, Ok(Some(id)) if id == self.id) {
            std::fs::remove_file(&moved)?;
            return Ok(true);
        }
        Self::rename_exclusive(&moved, path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("could not restore {path:?}, preserved replacement at {moved:?}: {e}"),
            )
        })?;
        observed.map(|_| false)
    }

    #[cfg(windows)]
    fn open(path: &Path) -> io::Result<Option<Self>> {
        use std::os::windows::fs::OpenOptionsExt;
        let file = std::fs::File::options()
            .access_mode(fs::FILE_READ_ATTRIBUTES.0)
            .custom_flags(fs::FILE_FLAG_OPEN_REPARSE_POINT.0)
            .open(path)?;
        Self::inspect(&file)
    }

    #[cfg(windows)]
    fn inspect(file: &std::fs::File) -> io::Result<Option<Self>> {
        let mut tag = fs::FILE_ATTRIBUTE_TAG_INFO::default();
        // SAFETY: The file owns the handle and the buffer matches FileAttributeTagInfo.
        unsafe {
            fs::GetFileInformationByHandleEx(
                HANDLE(file.as_raw_handle()),
                fs::FileAttributeTagInfo,
                (&raw mut tag).cast(),
                std::mem::size_of_val(&tag) as u32,
            )?;
        }
        if tag.ReparseTag != IO_REPARSE_TAG_AF_UNIX {
            return Ok(None);
        }
        Ok(Some(Self {
            id: SocketId(FileId::from_file(file)?),
        }))
    }

    #[cfg(windows)]
    fn remove(self, path: &Path) -> io::Result<bool> {
        use std::os::windows::fs::OpenOptionsExt;
        let file = match std::fs::File::options()
            .access_mode(fs::FILE_READ_ATTRIBUTES.0 | fs::DELETE.0)
            .custom_flags(fs::FILE_FLAG_OPEN_REPARSE_POINT.0)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(true),
            Err(e) => return Err(e),
        };
        if Self::inspect(&file)?.is_none_or(|current| current.id != self.id) {
            return Ok(false);
        }
        let info = fs::FILE_DISPOSITION_INFO { DeleteFile: true };
        // SAFETY: Delete the exact file we inspected using its owned handle
        // and the required disposition buffer.
        unsafe {
            fs::SetFileInformationByHandle(
                HANDLE(file.as_raw_handle()),
                fs::FileDispositionInfo,
                (&raw const info).cast(),
                std::mem::size_of_val(&info) as u32,
            )?;
        }
        Ok(true)
    }
}

impl UdsClient {
    /// Choose a socket path without connecting. With no `host`, the client
    /// uses the nonempty executable name to generate a temporary path.
    ///
    /// The parent directory must exist. The normalized path must end in
    /// `.sock`, contain no commas or NUL bytes and fit in 91 UTF-8 bytes.
    /// Use the path returned by [`ServerClient::host`] when configuring the server.
    pub fn new(executable_name: &str, host: Option<&str>, timeout: RequestTimeout) -> Result<Self> {
        debug_assert!(!executable_name.is_empty());
        if timeout.0.is_zero() || Instant::now().checked_add(timeout.0).is_none() {
            return Err(ClientError::Setup {
                reason: "the request timeout must be positive and within the system clock range"
                    .into(),
            });
        }
        let base_url = Self::endpoint(executable_name, host)?;

        let client = UdsClient {
            base_url,
            timeout: timeout.0,
            socket: OnceLock::new(),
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
        budget: Option<Duration>,
    ) -> Result<Vec<u8>> {
        let stream = self.open_reply(budget)?;
        let timeout = stream.timeout;
        let response = self
            .send_inner(stream, verb, path, content_type, body)
            .map_err(|e| e.or_timeout(timeout))?;
        crate::trace!(bytes = response.len(), "{verb} {path} completed");
        Ok(response)
    }

    /// Sends a request and returns once the reply starts.
    fn send_for_lines(
        &self,
        verb: &'static str,
        path: &str,
        content_type: &str,
        body: &[u8],
        budget: Option<Duration>,
    ) -> Result<Lines> {
        let stream = self.open_reply(budget)?;
        let timeout = stream.timeout;
        let start = || {
            let mut reply = Self::request(stream, verb, path, content_type, body)?;
            if reply.status / 100 != 2 {
                let body = Self::read_body(&mut reply.reader, reply.chunked, reply.content_len)?;
                return Err(ClientError::remote(reply.status, &body));
            }
            debug_assert!(reply.chunked, "the server streams in chunks");
            Ok(BufReader::new(StreamingBody {
                body: Some(ChunkedBody::new(reply.reader)),
                since: Instant::now(),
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
        mut stream: ReplyReader,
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
            let mut writer = std::io::BufWriter::new(&mut stream.socket);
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

    /// Read a buffered reply, returning eligible connections to the idle pool.
    fn send_inner(
        &self,
        stream: ReplyReader,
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
            Self::release(&self.state, reader, Instant::now());
        }
        Ok(response)
    }

    /// Read an error body or a reply without a fixed length, capped at 16 MiB.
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

    fn endpoint(executable_name: &str, host: Option<&str>) -> Result<PathBuf> {
        // The registry must get a chance to reclaim a proven stale endpoint.
        // Never bind and unlink a probe at a caller's socket path.
        let path = match host {
            Some(host) => SocketId::normalized(Path::new(host))?,
            None => {
                let suffix = uuid::Uuid::new_v4().as_u128() & 0xffff_ffff_ffff;
                let name = format!("{executable_name}-{suffix:012x}.sock").to_ascii_lowercase();
                SocketId::normalized(&std::env::temp_dir().join(name))?
            }
        };
        if !path.ends_with(".sock") || path.contains([',', '\0']) {
            return Err(ClientError::Setup {
                reason: format!(
                    "host {path:?} must end in .sock and contain no commas or NUL bytes"
                ),
            });
        }
        if path.len() > UDS_MAX {
            return Err(ClientError::Setup {
                reason: format!(
                    "UDS path length {} exceeds platform limit of {UDS_MAX} bytes",
                    path.len()
                ),
            });
        }
        Ok(path.into())
    }

    fn release(state: &RwLock<SocketState>, reader: BufReader<ReplyReader>, since: Instant) {
        if reader.buffer().is_empty()
            && let SocketState::Active(idle) = &*state.read().unwrap()
        {
            let mut slot = idle.lock().unwrap();
            if slot.is_none() {
                *slot = Some((reader.into_inner().socket, since));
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
            return Some(stream);
        }
        None
    }

    fn open_reply(&self, budget: Option<Duration>) -> Result<ReplyReader> {
        let timeout = budget.unwrap_or(self.timeout).min(self.timeout);
        if timeout.is_zero() {
            return Err(ClientError::Timeout(timeout));
        }
        let deadline = budget
            .map(|limit| {
                Instant::now()
                    .checked_add(limit)
                    .ok_or_else(|| ClientError::Setup {
                        reason: "request budget exceeds the system clock range".into(),
                    })
            })
            .transpose()?;
        let socket = self
            .open_stream(timeout)
            .map_err(|e| ClientError::from(e).or_timeout(timeout))?;
        Ok(ReplyReader {
            socket,
            timeout,
            deadline,
        })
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
                    None => self.connect_stream(timeout),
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

    fn connect_stream(&self, timeout: Duration) -> io::Result<IpcStream> {
        let changed = || io::Error::new(io::ErrorKind::NotConnected, "server socket was replaced");
        let file = SocketFile::open(&self.base_url)?.ok_or_else(changed)?;
        let id = file.id;
        if self.socket_id().is_some_and(|seen| seen != id) {
            return Err(changed());
        }
        let sock = Socket::new(Domain::UNIX, Type::STREAM, None)?;
        sock.connect_timeout(&SockAddr::unix(&self.base_url)?, timeout)?;
        // Reject replacement during connect and races between two first callers
        // before allowing either to send a request through the wrong socket.
        if SocketId::at(&self.base_url)? != Some(id) || self.socket.get_or_init(|| file).id != id {
            return Err(changed());
        }
        #[cfg(unix)]
        let sock = std::os::fd::OwnedFd::from(sock);
        Ok(sock.into())
    }

    #[cfg(test)]
    pub fn dummy() -> Self {
        let dummy_endpoint = std::env::temp_dir().join(format!("{}.sock", uuid::Uuid::new_v4()));
        Self {
            base_url: dummy_endpoint,
            timeout: RequestTimeout::default().0,
            socket: OnceLock::new(),
            state: Arc::new(RwLock::new(SocketState::Active(Mutex::new(None)))),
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
        self.send("GET", path, JSON, None, None)
    }

    fn get_raw_within(&self, path: &str, timeout: Duration) -> Result<Vec<u8>> {
        self.send("GET", path, JSON, None, Some(timeout))
    }

    fn get_lines(&self, path: &str) -> Result<Lines> {
        self.send_for_lines("GET", path, JSON, &[], None)
    }

    fn get_lines_within(&self, path: &str, budget: Duration) -> Result<Option<Lines>> {
        self.send_for_lines("GET", path, JSON, &[], Some(budget))
            .map(Some)
    }

    fn post_raw(&self, path: &str, body: &[u8]) -> Result<Vec<u8>> {
        self.send("POST", path, JSON, Some(body), None)
    }

    fn post_lines(&self, path: &str, body: &[u8]) -> Result<Lines> {
        self.send_for_lines("POST", path, JSON, body, None)
    }

    fn post_form_raw(&self, path: &str, form: &Form) -> Result<Vec<u8>> {
        self.send("POST", path, &form.content_type(), Some(form.body()), None)
    }

    fn post_form_lines(&self, path: &str, form: &Form) -> Result<Lines> {
        self.send_for_lines("POST", path, &form.content_type(), form.body(), None)
    }

    fn stop(&self) -> Result<()> {
        // Only the server that acquired the endpoint calls stop. Dropping a
        // client from a failed competing launch must leave the path alone.
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, SocketState::Released) {
            return Ok(());
        }
        *state = SocketState::CleanupPending;
        if let Some(id) = self.socket_id() {
            if !id.reclaim(&self.base_url)? && SocketId::at(&self.base_url)? == Some(id) {
                return Err(ClientError::Setup {
                    reason: format!("socket {:?} is still listening", self.base_url),
                });
            }
        } else if SocketId::at(&self.base_url)?.is_some() {
            return Err(ClientError::Setup {
                reason: format!(
                    "left socket {:?} in place because its ownership was never established",
                    self.base_url
                ),
            });
        }
        *state = SocketState::Released;
        Ok(())
    }

    fn socket_id(&self) -> Option<SocketId> {
        self.socket.get().map(|file| file.id)
    }

    fn host(&self) -> String {
        self.base_url.to_string_lossy().to_string()
    }
}

// Enforce the deadline below HTTP and SSE framing so pings and partial lines
// cannot restart the startup timer. Regular streams only have an idle timeout.
struct ReplyReader {
    socket: IpcStream,
    timeout: Duration,
    deadline: Option<Instant>,
}

impl Read for ReplyReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(deadline) = self.deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            self.socket
                .set_read_timeout(Some(self.timeout.min(remaining)))?;
        }
        self.socket.read(buf)
    }
}

/// A reply whose body is still to be read.
struct Reply {
    reusable: bool,
    status: u16,
    content_len: Option<usize>,
    chunked: bool,
    reader: BufReader<ReplyReader>,
}

// Abandoning a partial stream or seeing an error discards that connection.
struct StreamingBody {
    body: Option<ChunkedBody<BufReader<ReplyReader>>>,
    /// Start of the reply. The server's idle time doesn't wait for a slow reader.
    since: Instant,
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
            UdsClient::release(pool, done.reader, self.since);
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
    use crate::server::process::tests_helpers::retry_in_use;

    fn stop_closed(client: &UdsClient) -> Result<()> {
        retry_in_use(|e| matches!(e, ClientError::Setup { .. }), || client.stop())
    }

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

    fn stop_listener(listener: Socket) {
        // A concurrent fork can keep the listener open until exec. On Linux,
        // shutdown stops new connections through all copies of the descriptor.
        #[cfg(target_os = "linux")]
        listener.shutdown(std::net::Shutdown::Both).unwrap();
        drop(listener);
    }

    #[test]
    fn startup_deadline_applies_even_when_more_data_is_ready() {
        let client = UdsClient::new("budget", None, RequestTimeout::default()).unwrap();
        let listener = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
        listener
            .bind(&SockAddr::unix(&client.base_url).unwrap())
            .unwrap();
        listener.listen(1).unwrap();
        let mut reply = client.open_reply(Some(Duration::from_secs(5))).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.write_all(b":\n:\n").unwrap();
        let mut ping = [0; 2];
        reply.read_exact(&mut ping).unwrap();
        assert_eq!(&ping, b":\n");
        // Expire the budget between heartbeats without a wall-clock sleep.
        *reply.deadline.as_mut().unwrap() = Instant::now();
        assert_eq!(
            reply.read(&mut ping).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        drop((peer, reply));
        stop_listener(listener);
        stop_closed(&client).unwrap();
    }

    #[test]
    fn fixed_socket_recovery() {
        assert!(UdsClient::endpoint(&"x".repeat(UDS_MAX + 1), None).is_err());
        let path = UdsClient::endpoint("unit-core", None).unwrap();
        let host = path.to_str().unwrap();
        let client = || UdsClient::new("unit-core", Some(host), RequestTimeout::default()).unwrap();
        let bind = || {
            let socket = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
            socket.bind(&SockAddr::unix(&path).unwrap()).unwrap();
            socket
        };
        let alias = path
            .parent()
            .unwrap()
            .join(".")
            .join(path.file_name().unwrap());
        let key = SocketId::endpoint_key(host).unwrap();
        assert_eq!(
            SocketId::endpoint_key(alias.to_str().unwrap()).unwrap(),
            key
        );
        #[cfg(windows)]
        assert_eq!(
            SocketId::endpoint_key(&host.replace("unit-core", "UNIT-CORE")).unwrap(),
            key
        );

        // A socket present before first contact may belong to someone else.
        let losing = client();
        let winner = bind();
        drop(client());
        assert!(
            matches!(losing.stop(), Err(ClientError::Setup { reason }) if reason.contains("unit-core"))
        );
        drop(winner);
        std::fs::remove_file(&path).expect("a competing client removed the winner's socket");

        let listener = bind();
        listener.listen(8).unwrap();
        let owner = client();
        drop(owner.open_stream(Duration::from_secs(1)).unwrap());
        let id = owner.socket_id().unwrap();
        assert!(matches!(owner.stop(), Err(ClientError::Setup { .. })));
        // Model a child holding the listener between fork and exec.
        #[cfg(target_os = "linux")]
        let _inherited = listener.try_clone().unwrap();
        stop_listener(listener);
        assert_eq!(SocketId::at(&path).unwrap(), Some(id));
        stop_closed(&owner).unwrap();
        assert!(!path.try_exists().unwrap());

        let stopped_server = || {
            let owner = client();
            let listener = bind();
            listener.listen(1).unwrap();
            drop(owner.open_stream(Duration::from_secs(1)).unwrap());
            stop_listener(listener);
            owner
        };
        stop_closed(&stopped_server()).unwrap();
        assert!(!path.try_exists().unwrap(), "dead socket was left behind");

        // A new owner has bound the path but may not yet be listening.
        let old = stopped_server();
        let previous = path.with_extension("old");
        std::fs::rename(&path, &previous).unwrap();
        let next = bind();
        assert!(!old.socket_id().unwrap().reclaim(&path).unwrap());
        next.listen(1).unwrap();
        assert_eq!(
            old.open_stream(Duration::from_secs(1)).unwrap_err().kind(),
            io::ErrorKind::NotConnected
        );
        old.stop().unwrap();
        drop(next);
        std::fs::remove_file(&path).expect("old client removed the new socket");
        std::fs::remove_file(previous).unwrap();

        // Swap in an ordinary file after the probe, before the final removal.
        let old = stopped_server();
        let observed = SocketFile::open(&path).unwrap().unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"replacement").unwrap();
        assert!(!observed.remove(&path).unwrap());
        old.stop().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        std::fs::remove_file(path).unwrap();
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
            let sock_path = UdsClient::endpoint(&case.name, None).expect("should get a free path");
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
        assert!(
            dummy.connect_stream(Duration::from_secs(1)).is_err(),
            "invalid path must error"
        );

        // stop() is idempotent
        let c = UdsClient::dummy();
        c.stop().expect("first stop() must succeed");
        c.stop().expect("second stop() must remain a no-op");
    }
}
