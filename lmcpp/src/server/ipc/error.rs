//! lmcpp client errors
//! ===================
//!
//! [`ClientError`] distinguishes transport and decoding failures from errors
//! reported by the server, including errors inside a stream.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Debug, thiserror::Error)]
#[non_exhaustive]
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
    Remote {
        code: u16,
        kind: RemoteErrorKind,
        message: String,
    },

    #[error("expected {expected} responses, got {received}")]
    ResponseCount { expected: usize, received: usize },

    #[error("client setup error: {reason}")]
    Setup { reason: String },
}

impl ClientError {
    /// Read `error.type` and `error.message` from a server response.
    /// If the message is missing, the error includes the response body.
    pub fn remote(code: u16, body: &[u8]) -> Self {
        let reply: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
        let error = &reply["error"];
        Self::Remote {
            code,
            kind: RemoteErrorKind::deserialize(&error["type"]).unwrap_or(RemoteErrorKind::Unknown),
            message: error["message"]
                .as_str()
                .map_or_else(|| String::from_utf8_lossy(body).into_owned(), str::to_owned),
        }
    }

    /// Map both Unix `WouldBlock` and Windows `TimedOut` to [`Self::Timeout`].
    pub fn or_timeout(self, timeout: std::time::Duration) -> Self {
        use std::io::ErrorKind::{TimedOut, WouldBlock};
        match self {
            Self::Io(e) if matches!(e.kind(), WouldBlock | TimedOut) => Self::Timeout(timeout),
            e => e,
        }
    }
}

/// The `type` of an error from the server.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemoteErrorKind {
    #[serde(rename = "invalid_request_error")]
    InvalidRequest,
    #[serde(rename = "authentication_error")]
    Authentication,
    #[serde(rename = "server_error")]
    Server,
    #[serde(rename = "not_found_error")]
    NotFound,
    #[serde(rename = "permission_error")]
    Permission,
    /// The model is still loading, or the server is shutting down.
    #[serde(rename = "unavailable_error")]
    Unavailable,
    #[serde(rename = "not_supported_error")]
    NotSupported,
    /// The prompt is too long for the context.
    #[serde(rename = "exceed_context_size_error")]
    ExceedContextSize,
    /// Also for replies without a type, such as code 413.
    #[serde(other)]
    Unknown,
}

pub type Result<T> = std::result::Result<T, ClientError>;
