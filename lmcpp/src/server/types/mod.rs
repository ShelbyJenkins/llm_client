//! lmcpp - Server options and model memory
//! =======================================
//!
//! [`ServerArgs`] configures a launch. After loading, [`crate::LmcppServer::memory`]
//! returns the server's [`ModelMemory`] report when available.

pub mod file;
pub mod memory;
pub mod model;
pub mod start_args;

pub use file::{AbsolutePath, ValidDir, ValidFile};
pub use memory::{DeviceKind, DeviceMemory, ModelMemory};
pub use model::LocalModelPath;
pub use start_args::{
    ActivationType, CsvValues, DiskCache, DiskCacheBuilder, DraftSampling, HttpAccess,
    HttpAccessBuilder, LayerRange, LoadMode, NumaStrategy, OnOff, OnOffAuto, ReasoningBudget,
    ReasoningFormat, RopeScaling, SamplerOrder, ScaledFile, ServerArgs, ServerArgsBuilder,
    SpecType, SplitMode,
};
