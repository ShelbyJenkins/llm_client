use cmdstruct::Arg;
use serde::{Deserialize, Serialize};

use crate::{error::LmcppResult, server::types::file::ValidFile};
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
#[repr(transparent)]
pub struct LocalModelPath(pub ValidFile);

impl LocalModelPath {
    pub fn new(path: impl Into<std::path::PathBuf>) -> LmcppResult<Self> {
        Ok(Self(ValidFile::new(path.into())?))
    }
}

impl Arg for LocalModelPath {
    fn append_arg(&self, cmd: &mut std::process::Command) {
        cmd.arg(&self.0 .0);
    }
}

impl core::fmt::Display for LocalModelPath {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0.display())
    }
}
