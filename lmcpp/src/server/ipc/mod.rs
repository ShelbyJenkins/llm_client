pub mod error;
pub mod stream;
pub mod uds;

pub use error::*;
pub use stream::*;

/// Lines of a reply that is still arriving.
pub type Lines = Box<dyn Iterator<Item = Result<String>> + Send>;

pub trait ServerClient: std::fmt::Display + std::fmt::Debug + Send + Sync {
    fn get_raw(&self, path: &str) -> Result<Vec<u8>>;
    fn post_raw(&self, path: &str, body: &[u8]) -> Result<Vec<u8>>;
    /// Returns once the reply starts. Other calls can go on while the lines arrive.
    fn post_lines(&self, path: &str, body: &[u8]) -> Result<Lines>;
    fn stop(&self) -> Result<()>;
    /// The `host` argument of the server: the path of its socket.
    fn host(&self) -> String;
    /// A unique identifier for the server client. Used to differentiate
    /// and create the file that stores the PID of the server process.
    fn pid_id(&self) -> String;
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
}

impl<T: ServerClient + ?Sized> ServerClientExt for T {}
