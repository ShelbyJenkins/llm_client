//! lmcpp - Model memory
//! ====================
//!
//! [`LmcppServer::memory`](crate::LmcppServer::memory) reports the context
//! size across all slots and byte counts per device when the server provides them.

use serde::{Deserialize, Serialize};

/// Where llama.cpp put the model when it was loaded. A draft model and the projector for
/// images and audio are not included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMemory {
    /// Context size of all slots together. The server chooses it if `ctx_size` isn't set.
    pub n_ctx: usize,
    pub devices: Vec<DeviceMemory>,
}

/// Bytes the model takes up on one device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemory {
    /// For example `CUDA0`, `Vulkan0`, `MTL0` or `Host`.
    pub name: String,
    #[serde(flatten)]
    pub kind: DeviceKind,
    /// Weights: 0 on every GPU if no layer is on one. Some stay on the host even if all layers
    /// are on a GPU.
    pub model: u64,
    /// The context, which is kept where its layers are unless `no_kv_offload` is set, and the
    /// cache of `moe_cache_mib`.
    pub context: u64,
    /// Buffers for the computation.
    pub compute: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DeviceKind {
    /// Its memory in bytes, `free` with the model loaded.
    #[serde(rename = "device")]
    Gpu { total: u64, free: u64 },
    /// Main memory.
    Host,
    /// Any other kind of memory, such as `CPU_REPACK`: weights rearranged for the CPU.
    BufferType,
}
