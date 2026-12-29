pub mod error;
pub mod form;
pub mod stream;
pub mod uds;

pub use error::{ClientError, RemoteErrorKind, Result};
pub use form::Form;
pub use stream::ResponseStream;

/// Lines of a reply that is still arriving.
pub type Lines = Box<dyn Iterator<Item = Result<String>> + Send>;

pub trait ServerClient: std::fmt::Display + std::fmt::Debug + Send + Sync {
    fn get_raw(&self, path: &str) -> Result<Vec<u8>>;
    /// Like [`Self::get_raw`], with a shorter time-out.
    fn get_raw_within(&self, path: &str, timeout: std::time::Duration) -> Result<Vec<u8>>;
    /// Returns once the reply starts. Other calls can go on while the lines arrive.
    fn get_lines(&self, path: &str) -> Result<Lines>;
    /// Bound the entire reply, including heartbeats. Clients without this support
    /// skip the optional startup memory report.
    fn get_lines_within(&self, _path: &str, _budget: std::time::Duration) -> Result<Option<Lines>> {
        Ok(None)
    }
    fn post_raw(&self, path: &str, body: &[u8]) -> Result<Vec<u8>>;
    /// Like [`Self::get_lines`].
    fn post_lines(&self, path: &str, body: &[u8]) -> Result<Lines>;
    fn post_form_raw(&self, path: &str, form: &Form) -> Result<Vec<u8>>;
    /// Like [`Self::post_lines`]. The form itself has to ask for a stream.
    fn post_form_lines(&self, path: &str, form: &Form) -> Result<Lines>;
    /// Release the endpoint after the server exits and reject further calls.
    /// The handle serializes cleanup and retries only after an error.
    fn stop(&self) -> Result<()>;
    /// Identity verified on connection, for recovery of a crashed server's socket.
    fn socket_id(&self) -> Option<uds::SocketId> {
        None
    }
    /// The path of the server's socket.
    fn host(&self) -> String;
}

pub trait ServerClientExt: ServerClient {
    fn get<R: serde::de::DeserializeOwned>(&self, path: &str) -> Result<R> {
        let bytes = self.get_raw(path)?;
        serde_json::from_slice(&bytes).map_err(|e| e.into())
    }

    fn post<B: serde::Serialize, R: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<R> {
        let body_bytes = serde_json::to_vec(body)?;
        let response_bytes = self.post_raw(path, &body_bytes)?;
        serde_json::from_slice(&response_bytes).map_err(|e| e.into())
    }

    /// Like [`Self::post`], but asks the server to stream its reply.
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

    fn post_form<R: serde::de::DeserializeOwned>(&self, path: &str, form: &Form) -> Result<R> {
        let bytes = self.post_form_raw(path, form)?;
        serde_json::from_slice(&bytes).map_err(|e| e.into())
    }
}

impl<T: ServerClient + ?Sized> ServerClientExt for T {}
