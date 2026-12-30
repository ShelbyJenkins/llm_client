//! lmcpp - Server installation and backend selection
//! ================================================
//!
//! Use [`LmcppToolchain`] to manage a server binary or [`RecipeSpec`] to
//! accept the same installation options as the command-line tools.
//!
//! ## Automatic selection
//!
//! On Windows and Linux, automatic selection tries enabled backends in order of
//! CUDA, Vulkan on x64, then CPU. Managed source builds skip Vulkan. An explicit
//! backend or CUDA version disables fallback. macOS uses Metal.
//!
//! If NVIDIA hardware fails CUDA checks, lmcpp warns before trying Vulkan and
//! reports the CUDA error if Vulkan is unavailable. Download, cache and process
//! errors stop the operation. Set `CUDA_VISIBLE_DEVICES=-1` to skip CUDA during
//! automatic selection.
//!
//! Without an NVIDIA GPU, or with CUDA skipped, automatic selection returns an error
//! if Vulkan finds a discrete GPU it can't use, or if the downloaded server doesn't
//! see the GPU. In other cases without working Vulkan, lmcpp warns and uses the CPU.
//! A custom server then chooses its own device, also with a warning. Select CPU
//! explicitly to avoid the error and the warnings.
//!
//! ## Vulkan requirements
//!
//! Vulkan requires a prebuilt server, either the official download or a custom
//! binary. Custom binaries ignore the build mode. For the official download,
//! omit `--mode build` and `--cuda-version`. Compiling lmcpp needs no
//! Vulkan SDK or driver. At runtime, the loader and GPU driver must support
//! Vulkan 1.2 or newer. The GPU needs a compute queue and 16-bit storage buffer
//! access. A software CPU device alone is insufficient. If a GPU is missing,
//! check the driver and `GGML_VK_VISIBLE_DEVICES`. Each index in that list must
//! identify a compatible GPU and appear only once.
//!
//! ## Cache selection and device checks
//!
//! [`validate`](LmcppToolchain::validate) and [`remove`](LmcppToolchain::remove)
//! do not run the server. Automatic cache selection uses
//! the hardware preference, which can differ from the backend used after fallback.
//! To target one cache, specify its backend, tag, mode and CUDA version if applicable.
//! For source builds, select the backend through `--backend` or `compute_backend`.
//! The corresponding CMake switches are reserved.
//!
//! `install` and startup require `llama-server --list-devices` to report a device
//! for the selected CUDA or Vulkan backend. [`LmcppToolchain::prepare`] returns
//! the validated binary and device list for reuse. For a custom binary, the
//! launcher enforces explicit CPU and pins the selected CUDA or Vulkan devices if
//! the binary also lists others. If automatic selection reaches CPU, the custom
//! server handles device selection and receives your device arguments unchanged.
//! Explicit GPU requests require a memory report confirming that the GPU holds
//! model weights.
//!
//! `device("none")` requests CPU only. `gpu_layers(0)` disables weight offload
//! but can still use GPU compute buffers. Both skip the weight check.

mod backend;
pub mod builder;
pub mod cli;
mod cmake;
mod recipe;
mod zip;

#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
pub use builder::CudaVersion;
pub use builder::{
    ArgSet, ComputeBackend, ComputeBackendConfig, InstallMode, InstallStatus,
    LMCPP_SERVER_EXECUTABLE, LmcppToolchain, LmcppToolchainBuilder, LmcppToolchainOutcome,
    PreparedServer, ServerDevice,
};
pub use cli::RecipeSpec;
