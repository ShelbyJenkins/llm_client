#[derive(serde::Serialize, Debug, thiserror::Error)]
pub enum ClientError {
    #[error("I/O error: {0}")]
    #[serde(serialize_with = "crate::error::std_io_error_to_string")]
    Io(#[from] std::io::Error),

    #[error("timed out after {0:?}")]
    Timeout(std::time::Duration),

    #[error("serialization error: {0}")]
    #[serde(serialize_with = "crate::error::std_io_error_to_string")]
    Serde(#[from] serde_json::Error),

    #[error("remote error {code}: {message}")]
    Remote { code: u16, message: String },

    #[error("client setup error: {reason}")]
    Setup { reason: String },
}

impl ClientError {
    /// llama-server explains a failed request with `{"error": {"message": …}}`.
    pub fn remote(code: u16, body: &[u8]) -> Self {
        let message = serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .and_then(|reply| Some(reply["error"]["message"].as_str()?.to_owned()))
            .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned());
        Self::Remote { code, message }
    }

    /// Unix reports the time-out of a socket as `WouldBlock`, Windows as `TimedOut`.
    pub fn or_timeout(self, timeout: std::time::Duration) -> Self {
        use std::io::ErrorKind::{TimedOut, WouldBlock};
        match self {
            Self::Io(e) if matches!(e.kind(), WouldBlock | TimedOut) => Self::Timeout(timeout),
            e => e,
        }
    }
}

pub type Result<T> = std::result::Result<T, ClientError>;
