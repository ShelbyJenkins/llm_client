use crate::server::toolchain::builder::{ComputeBackendConfig, CudaVersion, LmcppBuildInstallMode};

// Options that uniquely identify *one* variant of the tool‑chain.
// Re‑used (`flatten`ed) by every sub‑command so there is no duplication.
#[derive(Debug, clap::Args)]
pub struct RecipeSpec {
    /// Git tag to fetch; falls back to library default.
    #[arg(long)]
    pub repo_tag: Option<String>,

    /// CPU or CUDA. A Mac always uses Metal.
    #[arg(long, default_value = "default", value_enum)]
    pub backend: ComputeBackendConfig,

    /// CUDA server to download. Defaults to 12, or 13 for RTX 50 on Windows.
    #[arg(long, value_enum)]
    pub cuda_version: Option<CudaVersion>,

    /// Build / install strategy.
    #[arg(long, default_value = "download", value_enum)]
    pub mode: LmcppBuildInstallMode,

    /// Extra CMake flags (repeatable).
    #[arg(long, num_args = 1, allow_hyphen_values = true)]
    pub build_args: Vec<String>,
}
