//! lmcpp - Toolchain options shared by both CLIs
//! ============================================

use std::path::PathBuf;

use super::*;
use crate::LmcppResult;

#[derive(Debug, clap::Args)]
pub struct RecipeSpec {
    /// Fetch this llama.cpp release instead of the pinned tag.
    #[arg(long)]
    pub repo_tag: Option<String>,

    /// Choose a compute backend available in this build.
    #[arg(long, default_value = "default", value_enum)]
    pub backend: ComputeBackendConfig,

    /// Require a specific CUDA download. Disables automatic fallback.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    #[arg(long, value_enum)]
    pub cuda_version: Option<CudaVersion>,

    /// Build / install strategy.
    #[arg(long, default_value = "download", value_enum)]
    pub mode: InstallMode,

    /// Extra CMake flags for source builds (repeatable). Choose the backend with --backend.
    #[arg(long, num_args = 1, allow_hyphen_values = true)]
    pub build_args: Vec<String>,
}

impl RecipeSpec {
    /// Check the parsed settings and resolve an optional cache root.
    /// Call [`LmcppToolchain::prepare`] to install or reuse the server.
    pub fn into_toolchain(self, root: Option<PathBuf>) -> LmcppResult<LmcppToolchain> {
        let builder = LmcppToolchain::builder()
            .compute_backend(self.backend)
            .maybe_repo_tag(self.repo_tag)
            .build_install_mode(self.mode)
            .build_args(self.build_args)
            .maybe_override_root(root)?;
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let builder = builder.maybe_cuda_version(self.cuda_version);
        builder.build()
    }
}
