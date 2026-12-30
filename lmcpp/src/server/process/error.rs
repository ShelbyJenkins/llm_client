//! lmcpp process errors
//! ====================
//!
//! [`ProcessError`] reports failures to register, launch, inspect or stop a server.

#[derive(serde::Serialize, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProcessError {
    #[error("the server registry is still in use or closing")]
    RegistryInUse,

    #[error("server registration failed: {source}")]
    Registration {
        #[source]
        #[serde(serialize_with = "crate::error::std_io_error_to_string")]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    #[error("server endpoint {host:?} is already claimed")]
    EndpointInUse { host: String },

    #[error("server exited during startup ({status}, {source})\n{output}")]
    Startup {
        status: String,
        output: String,
        #[source]
        source: Box<ProcessError>,
    },

    /// Server preparation or an operating system operation failed.
    #[error("failed to {action} process: {source}")]
    CommandFailed {
        action: &'static str,
        #[source]
        #[serde(serialize_with = "crate::error::std_io_error_to_string")]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// The current user lacks permission for the operation.
    #[error("insufficient privilege to {action}: {source}")]
    PermissionDenied {
        action: &'static str,
        #[source]
        #[serde(serialize_with = "crate::error::std_io_error_to_string")]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    /// No live process matched the requested PID or command line.
    #[error("no matching server process found for {query}")]
    NoSuchProcess { query: String },

    /// The listed processes were still running when the termination deadline expired.
    #[error("{operation} exceeded {elapsed:?}; PIDs still running: {leftovers:?}")]
    TerminationTimeout {
        operation: &'static str,
        elapsed: std::time::Duration,
        leftovers: Vec<u32>,
    },
}

pub type Result<T> = std::result::Result<T, ProcessError>;
