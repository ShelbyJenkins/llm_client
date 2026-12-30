//! lmcpp - Local model paths
//! =========================
//!
//! [`LocalModelPath`] is the required model path in [`crate::ServerArgs`].

use std::path::Path;

use cmdstruct::Arg;
use serde::{Deserialize, Serialize};

use crate::{error::LmcppResult, server::types::file::ValidFile};

/// Absolute path to a local model. Construction and deserialization check
/// for a regular file. The server checks the GGUF contents when loading it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
#[repr(transparent)]
pub struct LocalModelPath(ValidFile);

impl LocalModelPath {
    pub fn new(path: impl AsRef<Path>) -> LmcppResult<Self> {
        ValidFile::new(path).map(Self)
    }
}

impl AsRef<Path> for LocalModelPath {
    fn as_ref(&self) -> &Path {
        self.0.as_ref()
    }
}

impl Arg for LocalModelPath {
    fn append_arg(&self, cmd: &mut std::process::Command) {
        cmd.arg(self.as_ref());
    }
}

impl core::fmt::Display for LocalModelPath {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0.display())
    }
}
