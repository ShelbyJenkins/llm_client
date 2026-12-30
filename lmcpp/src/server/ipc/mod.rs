//! lmcpp server IPC
//! ================
//!
//! [`uds::UdsClient`] exchanges HTTP requests over a local Unix-domain socket.
//! Implement [`ServerClient`] to supply a transport to [`crate::LmcppServer::new`].

pub mod error;
pub mod form;
pub mod stream;
pub mod uds;

pub use error::{ClientError, RemoteErrorKind, Result};
pub use form::Form;
pub use stream::ResponseStream;

/// Lines of a streaming reply, without line terminators. Preserve blank lines
/// and event prefixes for [`ResponseStream`].
pub type Lines = Box<dyn Iterator<Item = Result<String>> + Send>;

/// Blocking transport for one server. Multiple threads can issue requests
/// while a reply is streaming. Return [`ClientError::Remote`] for HTTP errors
/// so startup can distinguish a loading server from a failed request.
pub trait ServerClient: std::fmt::Display + std::fmt::Debug + Send + Sync {
    /// Read the complete response body.
    fn get_raw(&self, path: &str) -> Result<Vec<u8>>;
    /// Bound the entire GET by `timeout`. Startup and status probes rely on
    /// this limit even when the server keeps sending data.
    fn get_raw_within(&self, path: &str, timeout: std::time::Duration) -> Result<Vec<u8>>;
    /// Returns once the reply starts. Other calls can go on while the lines arrive.
    fn get_lines(&self, path: &str) -> Result<Lines>;
    /// Bound both opening and reading the stream by one budget, including
    /// heartbeats. The default `Ok(None)` skips the startup memory report.
    fn get_lines_within(&self, _path: &str, _budget: std::time::Duration) -> Result<Option<Lines>> {
        Ok(None)
    }
    /// Send JSON and return the complete response body.
    fn post_raw(&self, path: &str, body: &[u8]) -> Result<Vec<u8>>;
    /// Send JSON requesting a stream and return lines as in [`Self::get_lines`].
    fn post_lines(&self, path: &str, body: &[u8]) -> Result<Lines>;
    /// Send the multipart form and return the complete response body.
    fn post_form_raw(&self, path: &str, form: &Form) -> Result<Vec<u8>>;
    /// Like [`Self::post_lines`]. The form itself has to ask for a stream.
    fn post_form_lines(&self, path: &str, form: &Form) -> Result<Lines>;
    /// Cleanup hook called after child exit. Release only the owned endpoint
    /// and reject further requests. Allow retries after a cleanup error.
    ///
    /// Applications should call [`crate::LmcppServer::stop`], which terminates
    /// the child and serializes calls to this hook, including during drop.
    fn stop(&self) -> Result<()>;
    /// Identity verified on connection, for recovery of a crashed server's socket.
    fn socket_id(&self) -> Option<uds::SocketId> {
        None
    }
    /// Stable endpoint matching the `host` supplied to [`crate::LmcppServer::new`].
    fn host(&self) -> String;
}

/// Import this trait to send typed JSON requests through [`crate::LmcppServer::client`].
/// These low-level calls bypass the handle's request log.
pub trait ServerClientExt: ServerClient {
    /// Decode a GET response as JSON.
    fn get<R: serde::de::DeserializeOwned>(&self, path: &str) -> Result<R> {
        let bytes = self.get_raw(path)?;
        serde_json::from_slice(&bytes).map_err(|e| e.into())
    }

    /// Send a JSON body and decode a JSON response.
    fn post<B: serde::Serialize, R: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<R> {
        let body_bytes = serde_json::to_vec(body)?;
        let response_bytes = self.post_raw(path, &body_bytes)?;
        serde_json::from_slice(&response_bytes).map_err(|e| e.into())
    }

    /// Set `stream` to `true` on a JSON object and decode each response event.
    fn post_stream<B: serde::Serialize, R: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<ResponseStream<R>> {
        let mut body = serde_json::to_value(body)?;
        // Anything but an object is for the server to reject.
        if let Some(fields) = body.as_object_mut() {
            fields.insert("stream".to_owned(), true.into());
        }
        let lines = self.post_lines(path, &serde_json::to_vec(&body)?)?;
        Ok(ResponseStream::new(lines))
    }

    /// Send a multipart form and decode a JSON response.
    fn post_form<R: serde::de::DeserializeOwned>(&self, path: &str, form: &Form) -> Result<R> {
        let bytes = self.post_form_raw(path, form)?;
        serde_json::from_slice(&bytes).map_err(|e| e.into())
    }
}

impl<T: ServerClient + ?Sized> ServerClientExt for T {}
