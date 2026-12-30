//! lmcpp - Server toolchain
//! ========================
//!
//! [`LmcppToolchain`] selects a `llama-server` binary. By default it downloads
//! the pinned release and reuses the installation on later launches. Set
//! [`InstallMode::Build`] to compile from source or pass `custom_bin_path`
//! to use an existing executable outside the cache.
//!
//! [`ComputeBackendConfig`] specifies the requested backend policy.
//! [`PreparedServer::outcome`] reports the selected [`ComputeBackend`].
//!
//! ```rust,no_run
//! use lmcpp::{LmcppResult, LmcppToolchain};
//!
//! # fn main() -> LmcppResult<()> {
//! let toolchain = LmcppToolchain::builder()
//!     .override_root("./llama-cache")?
//!     .build()?;
//! let prepared = toolchain.prepare()?;
//! println!("{}", prepared.outcome().compute_backend);
//! for device in prepared.devices() {
//!     println!("{} {}", device.id, device.description);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Installation cache
//!
//! Installation and validation wait for the same cache entry across threads
//! and processes. Concurrent installers can reuse a matching installation.
//! A conflicting installation can cause the waiting caller to get an error.
//! Removal fails immediately if another operation holds the lock.
//!
//! ```text
//! <cache-root>/                         # e.g. ~/.local/share/llama_cpp on Linux
//!     installations.holobase            # shared across versions
//!     llama_cpp_<tag>_<backend>.lock    # protects inspection and publication
//!     llama_cpp_<tag>_<backend>/        # CUDA downloads add _12 or _13
//!         working_dir/                  # temporary build files
//!         bin/llama-server[.exe]
//! ```
//!
//! The explicit root takes precedence over `LLAMA_CPP_INSTALL_DIR`, then the
//! user data directory. Existing installations recorded only in `state.toml`
//! stay untouched. Use their executable as a custom binary or choose a fresh root.
//! lmcpp owns the contents of its managed `bin` and `working_dir` directories.
//! Replacing either directory or its server can invalidate the cached identities.
//! On Unix the managed cache needs a filesystem that reports creation times.
//!
//! # Command line
//!
//! With Vulkan enabled on x64 Windows or Linux, these commands manage one
//! Vulkan installation.
//!
//! ```text
//! $ lmcpp-toolchain-cli install  --backend vulkan --repo-tag b13805
//! $ lmcpp-toolchain-cli validate --backend vulkan --repo-tag b13805
//! $ lmcpp-toolchain-cli remove   --backend vulkan --repo-tag b13805
//! ```

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use bon::Builder;
use serde::{Deserialize, Serialize};

use super::backend::ServerBackend;
use crate::{
    error::{LmcppError, LmcppResult},
    server::{
        toolchain::recipe::{IfMissing, LmcppRecipe},
        types::file::ValidFile,
    },
};

/// https://github.com/ggml-org/llama.cpp/releases/tag/b13805
/// 2026/12/29
const LLAMA_CPP_DEFAULT_TAG: &str = "b13805";

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub const LMCPP_SERVER_EXECUTABLE: &str = "llama-server";
#[cfg(target_os = "windows")]
pub const LMCPP_SERVER_EXECUTABLE: &str = "llama-server.exe";

/// Validated settings for obtaining a `llama-server` executable.
///
/// [`LmcppToolchainBuilder::build`] and Serde check the configuration without
/// installing a server. Use [`Self::prepare`] to select a binary and devices
/// for model launches, or [`Self::validate`] to inspect an existing installation.
///
/// For saved settings use JSON or TOML. The builder's `compute_backend`
/// setting is named `compute_cfg` in these formats. Omitted fields use
/// builder defaults. Unknown fields and unavailable backend variants are
/// rejected. Numeric enum indices can vary by platform and Cargo features.
#[derive(Serialize, Debug, Clone, Builder)]
#[builder(derive(Debug, Clone), finish_fn(vis = "", name = build_internal))]
pub struct LmcppToolchain {
    /// Additional `-D…` CMake flags to inject verbatim during **source builds**.
    /// Internal scratch space – unique & sorted by definition.
    #[builder(field)]
    build_args: ArgSet,

    /// Use an existing executable. The install mode and cache root are ignored.
    #[builder(into)]
    custom_bin_path: Option<PathBuf>,

    /// Resolve the cache root to an absolute path without creating it.
    #[builder(with = |dir: impl AsRef<Path>| -> LmcppResult<_> {
        let dir = dir.as_ref();
        std::path::absolute(dir).map_err(|e| LmcppError::file_system("make absolute", dir, e))
    })]
    override_root: Option<PathBuf>,

    /// Release tag for managed servers. Defaults to the pinned llama.cpp release.
    /// The tag must be nonempty and contain no path separators.
    #[builder(default = LLAMA_CPP_DEFAULT_TAG.to_string(), into)]
    repo_tag: String,

    /// Desired compute-backend *policy*.  See [`ComputeBackendConfig`] for
    /// platform-specific semantics and fall-back rules.
    #[builder(default, name = compute_backend)]
    compute_cfg: ComputeBackendConfig,

    /// Selects a ready-made CUDA server. Defaults to 12, or 13 for RTX 50 on Windows.
    /// Missing runtime libraries come from the same release. Omit for custom and source builds.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    #[serde(skip_serializing_if = "Option::is_none")]
    cuda_version: Option<CudaVersion>,

    /// Build / install strategy.  See [`InstallMode`].
    #[builder(default, setters(vis = "", name = mode_internal))]
    mode: InstallMode,

    /// Enable llguidance for a source build.
    #[builder(with = || true, default = false)]
    llguidance_enabled: bool,
}

impl Default for LmcppToolchain {
    fn default() -> Self {
        LmcppToolchain::builder()
            .build()
            .expect("Default toolchain should always be available")
    }
}

impl<'de> Deserialize<'de> for LmcppToolchain {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;

        #[derive(Default, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        struct Config {
            build_args: ArgSet,
            custom_bin_path: Option<PathBuf>,
            override_root: Option<PathBuf>,
            repo_tag: Option<String>,
            compute_cfg: ComputeBackendConfig,
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            cuda_version: Option<CudaVersion>,
            // Accept an absent or null version without discarding a requested release.
            #[cfg(not(all(feature = "cuda", any(windows, target_os = "linux"))))]
            #[serde(rename = "cuda_version")]
            _disabled_cuda_version: (),
            mode: InstallMode,
            llguidance_enabled: bool,
        }

        let mut config = Config::deserialize(deserializer)?;
        // Older prebuilt configurations also stored the automatic source flags.
        if config.custom_bin_path.is_some() || config.mode == InstallMode::Download {
            for flag in Self::DEFAULT_BUILD_ARGS {
                config.build_args.remove(flag);
            }
        }
        let builder = Self::builder()
            .maybe_custom_bin_path(config.custom_bin_path)
            .maybe_override_root(config.override_root)
            .map_err(D::Error::custom)?
            .maybe_repo_tag(config.repo_tag)
            .compute_backend(config.compute_cfg)
            .build_install_mode(config.mode)
            .build_args(config.build_args.0);
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let builder = builder.maybe_cuda_version(config.cuda_version);
        if config.llguidance_enabled {
            builder.llguidance_enabled().build()
        } else {
            builder.build()
        }
        .map_err(D::Error::custom)
    }
}

impl LmcppToolchain {
    // ── Server-only CMake flags ────────────────────────────────────────────────

    /// Skip the distributed-compute RPC back-end.
    pub const RPC_OFF: &str = "-DGGML_RPC=OFF";

    /// Omit OpenSSL to remove HTTPS download code (models must be local).
    pub const OPENSSL_OFF: &str = "-DLLAMA_OPENSSL=OFF";

    /// Don't download the web page of the server.
    pub const WEB_UI_OFF: &str = "-DLLAMA_USE_PREBUILT_UI=OFF";

    const DEFAULT_BUILD_ARGS: [&'static str; 3] =
        [Self::OPENSSL_OFF, Self::RPC_OFF, Self::WEB_UI_OFF];

    /// Optional helper for llama-llguidance structured-output; keep off by default.
    pub const LLGUIDANCE_ON: &str = "-DLLAMA_LLGUIDANCE=ON";

    #[cfg(target_os = "macos")]
    pub const METAL_ON: &str = "-DGGML_METAL=ON";
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    pub const CUDA_ARG: &str = "-DGGML_CUDA=ON";

    /// Custom executable as supplied. Its file is checked when the toolchain is used.
    pub fn custom_bin_path(&self) -> Option<&Path> {
        self.custom_bin_path.as_deref()
    }

    /// Explicit cache root, if set. Environment and platform defaults are resolved later.
    pub fn override_root(&self) -> Option<&Path> {
        self.override_root.as_deref()
    }

    pub fn repo_tag(&self) -> &str {
        &self.repo_tag
    }

    pub fn mode(&self) -> InstallMode {
        self.mode
    }

    pub fn llguidance_enabled(&self) -> bool {
        self.llguidance_enabled
    }

    /// Explicit CUDA pin. [`PreparedServer::cuda_version`] also reports automatic selection.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    pub fn cuda_version(&self) -> Option<CudaVersion> {
        self.cuda_version
    }

    /// Perform the same installation and device checks as [`Self::prepare`]
    /// and return only the installation details.
    pub fn run(&self) -> LmcppResult<LmcppToolchainOutcome> {
        Ok(self.prepare()?.outcome)
    }

    /// Install or reuse a server for one or more [`PreparedServer::load`] calls.
    /// CUDA and Vulkan run `llama-server --list-devices` to confirm device availability.
    /// This can replace a managed installation with incompatible build settings.
    pub fn prepare(&self) -> LmcppResult<PreparedServer> {
        let mut custom_devices = None;
        self.with_runtime(|backend| {
            let (outcome, devices, pin_devices) = if let Some(path) = &self.custom_bin_path {
                let outcome = Self::validate_custom_bin_path(path, backend)?;
                let (devices, others) =
                    backend.check_listing(outcome.bin_path(), &mut custom_devices)?;
                (outcome, devices, others)
            } else {
                let (outcome, devices) = self.recipe(backend, IfMissing::Create)?.run()?;
                (outcome, devices, false)
            };
            Ok(PreparedServer {
                outcome,
                devices,
                explicit: self.compute_backend() != ComputeBackendConfig::Default,
                pin_devices,
                #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
                cuda_version: match backend {
                    ServerBackend::DownloadCuda(version) => Some(version),
                    _ => None,
                },
            })
        })
    }

    /// Check an existing installation or custom file without running the binary
    /// or creating cache entries. Waits for an installation in progress.
    ///
    /// Automatic selection uses hardware preference and may differ from the
    /// backend chosen after fallback by [`Self::prepare`]. Set the backend and,
    /// for a CUDA download, its version to target a specific installation.
    pub fn validate(&self) -> LmcppResult<LmcppToolchainOutcome> {
        let backend = self.cache_backend()?;
        if let Some(custom_bin_path) = &self.custom_bin_path {
            return Self::validate_custom_bin_path(custom_bin_path, backend);
        }
        self.recipe(backend, IfMissing::Fail)?.validate()
    }

    /// Delete the managed binary, working directory and installation record.
    /// Uses the same backend selection as [`Self::validate`]. Fails for custom
    /// binaries or a locked entry. The shared database and lock file remain.
    pub fn remove(self) -> LmcppResult<()> {
        if self.custom_bin_path.is_some() {
            return Err(LmcppError::InvalidConfig {
                field: "custom_bin_path",
                reason: "custom binaries are outside the managed cache".into(),
            });
        }
        self.recipe(self.cache_backend()?, IfMissing::Create)?
            .remove()
    }

    /// Requested policy. Pinning a CUDA release implicitly selects CUDA.
    pub fn compute_backend(&self) -> ComputeBackendConfig {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if self.cuda_version.is_some() {
            return ComputeBackendConfig::Cuda;
        }
        self.compute_cfg
    }

    fn with_runtime<T>(
        &self,
        mut try_backend: impl FnMut(ServerBackend) -> LmcppResult<T>,
    ) -> LmcppResult<T> {
        // Automatic selection checks Vulkan only after CUDA.
        #[cfg(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ))]
        if self.compute_cfg == ComputeBackendConfig::Vulkan {
            ServerBackend::vulkan(self)?;
        }
        ServerBackend::select(self, |backend| {
            // A source build can share the cache key with a download.
            if self.mode == InstallMode::Download && self.custom_bin_path.is_none() {
                backend.archive()?;
            }
            try_backend(backend)
        })
    }

    fn cache_backend(&self) -> LmcppResult<ServerBackend> {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if self.compute_backend() == ComputeBackendConfig::Cuda {
            if let Some(version) = self.cuda_version {
                return Ok(ServerBackend::DownloadCuda(version));
            }
            if self.mode == InstallMode::Build || self.custom_bin_path.is_some() {
                return Ok(ServerBackend::LocalCuda);
            }
        }
        ServerBackend::select(self, Ok)
    }

    fn validate_config(&self) -> LmcppResult<()> {
        if self.repo_tag.trim().is_empty() || self.repo_tag.contains(['/', '\\']) {
            return Err(LmcppError::InvalidConfig {
                field: "repo_tag",
                reason: "expected a nonempty tag without path separators".into(),
            });
        }
        #[cfg(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ))]
        if self.compute_cfg == ComputeBackendConfig::Vulkan
            && self.custom_bin_path.is_none()
            && self.mode == InstallMode::Build
        {
            return Err(LmcppError::InvalidConfig {
                field: "mode",
                reason: "Vulkan is prebuilt only. Use download mode or supply a custom binary."
                    .into(),
            });
        }
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if self.cuda_version.is_some()
            && (self.mode != InstallMode::Download
                || self.custom_bin_path.is_some()
                || !matches!(
                    self.compute_cfg,
                    ComputeBackendConfig::Default | ComputeBackendConfig::Cuda
                ))
        {
            return Err(LmcppError::InvalidConfig {
                field: "cuda_version",
                reason: "only managed CUDA downloads support --cuda-version. Omit it or select a CUDA download.".into(),
            });
        }
        for arg in self.build_args.iter() {
            let arg = arg.trim();
            if arg.is_empty() {
                return Err(LmcppError::InvalidConfig {
                    field: "build args",
                    reason: "individual arguments cannot be empty".into(),
                });
            }
            // ArgSet sorts flags, so a separate -D or -U may be anywhere in the set.
            let key = arg.split_once([':', '=']).map_or(arg, |(name, _)| name);
            let key = key
                .strip_prefix("-D")
                .or_else(|| key.strip_prefix("-U"))
                .unwrap_or(key)
                .trim();
            if matches!(key, "GGML_CPU" | "GGML_CUDA" | "GGML_METAL" | "GGML_VULKAN") {
                return Err(LmcppError::InvalidConfig {
                    field: "build args",
                    reason: format!("lmcpp controls {key}. Select the compute backend instead."),
                });
            }
        }
        if (self.custom_bin_path.is_some() || self.mode == InstallMode::Download)
            && (self.llguidance_enabled || !self.build_args.is_empty())
        {
            return Err(LmcppError::InvalidConfig {
                field: "build args",
                reason: "omit CMake flags and llguidance for prebuilt servers".into(),
            });
        }
        Ok(())
    }

    fn source_args(&self) -> ArgSet {
        let mut args = self.build_args.clone();
        args.extend(Self::DEFAULT_BUILD_ARGS.map(String::from));
        if self.llguidance_enabled {
            args.insert(Self::LLGUIDANCE_ON.into());
        }
        args
    }

    fn recipe(&self, backend: ServerBackend, if_missing: IfMissing) -> LmcppResult<LmcppRecipe> {
        LmcppRecipe::new(
            &self.override_root,
            &self.repo_tag,
            backend,
            &self.mode,
            self.source_args(),
            if_missing,
        )
    }

    fn validate_custom_bin_path(
        custom_bin_path: &Path,
        backend: ServerBackend,
    ) -> LmcppResult<LmcppToolchainOutcome> {
        let t0 = std::time::Instant::now();

        let bin_path = ValidFile::new(custom_bin_path)?;

        let executable_name = bin_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| LmcppError::InvalidConfig {
                field: "custom_bin_path",
                reason: "No executable name in custom binary path".into(),
            })?
            .to_string();

        Ok(LmcppToolchainOutcome {
            duration: t0.elapsed(),
            bin_path,
            status: InstallStatus::CustomBinPath,
            repo_tag: "custom_bin_path".to_string(),
            compute_backend: backend.compute_backend(),
            executable_name,
        })
    }
}

use lmcpp_toolchain_builder::{IsUnset, SetMode, State};

impl<S: State> LmcppToolchainBuilder<S> {
    /// Push a single `-D…` CMake flag. Backend switches are reserved for `compute_backend`.
    pub fn build_arg(mut self, arg: impl Into<String>) -> Self {
        self.build_args.insert(arg.into());
        self
    }

    /// Add CMake flags for a source build. Flags are sorted and exact duplicates
    /// are removed. Use a single string for each complete flag, such as `-DNAME=VALUE`.
    pub fn build_args<I, T>(self, args: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<String>,
    {
        args.into_iter().fold(self, |b, a| b.build_arg(a))
    }

    /// Compile from source. Use this for custom CMake flags or platforms
    /// without a prebuilt server, such as ARM Linux. Vulkan requires a prebuilt server.
    pub fn build_from_source(self) -> LmcppToolchainBuilder<SetMode<S>>
    where
        S::Mode: IsUnset,
    {
        self.mode_internal(InstallMode::Build)
    }

    /// Download a ready-made server (the default). Preparation fails if there
    /// is no release archive for the selected platform and backend.
    pub fn download(self) -> LmcppToolchainBuilder<SetMode<S>>
    where
        S::Mode: IsUnset,
    {
        self.mode_internal(InstallMode::Download)
    }

    /// Explicitly set the build / install mode.  The two possibilities are
    /// documented in [`InstallMode`].
    pub fn build_install_mode(self, mode: InstallMode) -> LmcppToolchainBuilder<SetMode<S>>
    where
        S::Mode: IsUnset,
    {
        self.mode_internal(mode)
    }
}

impl<S: lmcpp_toolchain_builder::IsComplete> LmcppToolchainBuilder<S> {
    /// Check the tag, backend, install mode and build flags. Hardware and
    /// binary checks happen when the toolchain is used.
    pub fn build(self) -> LmcppResult<LmcppToolchain> {
        let mut chain = self.build_internal();
        chain.llguidance_enabled |= chain.build_args.remove(LmcppToolchain::LLGUIDANCE_ON);
        chain.validate_config()?;
        Ok(chain)
    }
}

impl std::fmt::Display for LmcppToolchain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        writeln!(f, "LmcppToolchain:")?;
        let mut indented = indenter::indented(f).with_str("   ");
        writeln!(indented, "Repo tag: {}", self.repo_tag)?;
        writeln!(indented, "Compute backend: {:?}", self.compute_backend())?;
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if let Some(cuda) = self.cuda_version {
            writeln!(indented, "CUDA download version: {cuda}")?;
        }
        writeln!(indented, "Mode: {:?}", self.mode)?;
        if self.mode == InstallMode::Build {
            writeln!(indented, "Build args: {:?}", self.source_args())?;
        }
        Ok(())
    }
}

#[derive(Default, Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[repr(transparent)]
pub struct ArgSet(std::collections::BTreeSet<String>);

impl std::ops::Deref for ArgSet {
    type Target = std::collections::BTreeSet<String>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ArgSet {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Strategy that decides **how** we obtain the `llama-server` binary.
#[derive(Default, Serialize, Deserialize, PartialEq, Debug, clap::ValueEnum, Clone, Copy)]
pub enum InstallMode {
    /// Compile *from source* – fails if the host has no C/C++ tool-chain.
    Build,

    /// Download a prebuilt server for the selected platform and backend.
    #[default]
    Download,
}

/// How the server binary was obtained. Reusing an installation preserves its status.
#[derive(Default, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum InstallStatus {
    /// The binary was *downloaded*.
    Installed,

    /// The binary was *built from source*.
    Built,

    /// Nothing was produced yet (fresh cache or after `remove`).
    #[default]
    NotBuiltOrInstalled,

    /// The binary was manually set by the user.
    CustomBinPath,
}

/// A reusable selection of a server binary and devices. [`Self::load`] skips
/// installation and device discovery. Keep the installation in place because
/// this handle holds no cache lock.
#[derive(Debug)]
pub struct PreparedServer {
    outcome: LmcppToolchainOutcome,
    devices: Vec<ServerDevice>,
    pub(in crate::server) explicit: bool,
    pub(in crate::server) pin_devices: bool,
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    cuda_version: Option<CudaVersion>,
}

impl PreparedServer {
    pub fn outcome(&self) -> &LmcppToolchainOutcome {
        &self.outcome
    }

    /// CUDA or Vulkan devices in server order. CPU and Metal skip this probe.
    pub fn devices(&self) -> &[ServerDevice] {
        &self.devices
    }

    /// The release selected for a managed CUDA download, including automatic selection.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    pub fn cuda_version(&self) -> Option<CudaVersion> {
        self.cuda_version
    }
}

#[derive(Debug)]
pub struct ServerDevice {
    /// The identifier accepted by `--device`, such as `Vulkan0`.
    pub id: String,
    pub description: String,
}

/// Installation details from [`LmcppToolchain::run`], [`LmcppToolchain::validate`]
/// or [`PreparedServer::outcome`].
#[derive(Serialize, Debug)]
pub struct LmcppToolchainOutcome {
    /// Time spent on the selected installation or checking the custom path.
    pub duration: Duration,
    /// Release tag for a managed installation, or `"custom_bin_path"` for a custom binary.
    pub repo_tag: String,
    /// How the binary was obtained.
    pub status: InstallStatus,
    /// Selected backend. When automatic selection reaches CPU for a custom
    /// binary, the server can still choose its own devices.
    pub compute_backend: ComputeBackend,
    /// Absolute path to the resulting `llama-server` executable.
    pub bin_path: ValidFile,
    /// The process name of the executable, e.g. `llama-server`.
    pub executable_name: String,
}

impl LmcppToolchainOutcome {
    pub fn bin_path(&self) -> &Path {
        self.bin_path.as_ref()
    }

    pub fn bin_dir(&self) -> &Path {
        self.bin_path()
            .parent()
            .expect("a full path to a file has a parent")
    }
}

impl std::fmt::Display for LmcppToolchainOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        writeln!(f, "LmcppToolchainOutcome:")?;
        let mut indented = indenter::indented(f).with_str("   ");
        writeln!(indented, "Duration: {:?}", self.duration)?;
        writeln!(indented, "Repo tag: {}", self.repo_tag)?;
        writeln!(indented, "Status: {:?}", self.status)?;
        writeln!(indented, "Compute backend: {}", self.compute_backend)?;
        writeln!(indented, "Binary path: {}", self.bin_path.display())
    }
}

/// Major version of the CUDA runtime used by a downloaded server.
#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum CudaVersion {
    #[serde(rename = "12")]
    #[value(name = "12")]
    V12,
    #[serde(rename = "13")]
    #[value(name = "13")]
    V13,
}

#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
impl std::fmt::Display for CudaVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::V12 => "12",
            Self::V13 => "13",
        })
    }
}

/// Desired compute backend as expressed by the *caller*.
///
/// An explicit backend or CUDA version disables automatic fallback.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[non_exhaustive]
pub enum ComputeBackendConfig {
    #[default]
    #[cfg_attr(target_os = "macos", doc = "Use Metal.")]
    #[cfg_attr(
        all(feature = "cuda", any(windows, target_os = "linux")),
        doc = "Prefer CUDA."
    )]
    #[cfg_attr(
        all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ),
        doc = "Try Vulkan before CPU for prebuilt servers."
    )]
    #[cfg_attr(
        all(
            not(feature = "cuda"),
            not(all(feature = "vulkan", target_arch = "x86_64")),
            any(windows, target_os = "linux")
        ),
        doc = "Use CPU."
    )]
    Default,
    /// Force a pure CPU server.
    #[cfg(any(windows, target_os = "linux"))]
    Cpu,
    /// Require CUDA – error out if no NVIDIA GPU is found.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    Cuda,
    /// Require a Vulkan GPU and driver. Prebuilt or custom servers only.
    #[cfg(all(
        feature = "vulkan",
        target_arch = "x86_64",
        any(windows, target_os = "linux")
    ))]
    Vulkan,
}

impl ComputeBackendConfig {
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    pub fn validate_cuda(mode: &InstallMode) -> LmcppResult<ComputeBackend> {
        Self::Cuda.to_backend(mode)
    }

    /// Check hardware and platform support without running a server.
    /// [`LmcppToolchain::prepare`] also checks the server's device list, so automatic
    /// selection can resolve to a different backend there.
    pub fn to_backend(self, mode: &InstallMode) -> LmcppResult<ComputeBackend> {
        LmcppToolchain::builder()
            .compute_backend(self)
            .build_install_mode(*mode)
            .build()?
            .with_runtime(|backend| Ok(backend.compute_backend()))
    }
}

/// Backend selected for a server. Inspect [`crate::LmcppServer::memory`] for
/// the actual placement of model weights after launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ComputeBackend {
    Cpu,
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    Cuda,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(all(
        feature = "vulkan",
        target_arch = "x86_64",
        any(windows, target_os = "linux")
    ))]
    Vulkan,
}

impl std::fmt::Display for ComputeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ComputeBackend::Cpu => write!(f, "CPU"),
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            ComputeBackend::Cuda => write!(f, "CUDA"),
            #[cfg(target_os = "macos")]
            ComputeBackend::Metal => write!(f, "Metal"),
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            ComputeBackend::Vulkan => write!(f, "Vulkan"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Build-arg semantics ──────────────────────────────────────────────────

    /// `build_args` must be lexicographically sorted **and** duplicates removed,
    /// even when the caller injects the same flag several times and the builder
    /// adds its own automatic flags.
    #[test]
    fn build_args_are_sorted_and_deduped() {
        let chain = LmcppToolchain::builder()
            .build_arg("-DGGML_RPC=OFF") // duplicate …
            .build_arg("-DLLAMA_OPENSSL=OFF")
            .build_arg("-DGGML_RPC=OFF") // … to be deduped
            .build_from_source()
            .build()
            .expect("builder must succeed");

        let actual: Vec<_> = chain.source_args().iter().cloned().collect();
        let expected = vec![
            "-DGGML_RPC=OFF".to_string(),
            "-DLLAMA_OPENSSL=OFF".to_string(),
            "-DLLAMA_USE_PREBUILT_UI=OFF".to_string(),
        ];

        assert_eq!(
            actual, expected,
            "builder should sort lexicographically and drop duplicates"
        );
    }

    // ── Validation logic (consolidated) ──────────────────────────────────────

    #[test]
    fn builder_invalid_inputs_error_out() {
        let cases: Vec<(&str, LmcppResult<LmcppToolchain>)> = vec![
            (
                "empty repo_tag",
                LmcppToolchain::builder()
                    .repo_tag("")
                    .build_from_source()
                    .build(),
            ),
            (
                "empty build-arg",
                LmcppToolchain::builder()
                    .build_arg("")
                    .build_from_source()
                    .build(),
            ),
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            (
                "Vulkan source build",
                LmcppToolchain::builder()
                    .compute_backend(ComputeBackendConfig::Vulkan)
                    .build_from_source()
                    .build(),
            ),
            #[cfg(all(
                feature = "cuda",
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            (
                "CUDA version for Vulkan",
                LmcppToolchain::builder()
                    .compute_backend(ComputeBackendConfig::Vulkan)
                    .cuda_version(CudaVersion::V12)
                    .build(),
            ),
        ];

        for (name, res) in cases {
            assert!(res.is_err(), "builder must reject invalid input: {}", name);
        }
    }

    // ── Automatic flag injection (consolidated) ─────────────────────────────
    #[test]
    fn flag_injection_scenarios() {
        struct Scenario {
            name: &'static str,
            chain: LmcppToolchain,
            expect_llg_on: bool,
        }

        let scenarios = vec![
            // defaults: llguidance=false
            Scenario {
                name: "defaults",
                chain: LmcppToolchain::builder()
                    .build_from_source()
                    .build()
                    .expect("defaults"),
                expect_llg_on: false,
            },
            Scenario {
                name: "llguidance ON",
                chain: LmcppToolchain::builder()
                    .llguidance_enabled()
                    .build_from_source()
                    .build()
                    .expect("llguidance ON"),
                expect_llg_on: true,
            },
        ];

        for s in scenarios {
            let flags = s.chain.source_args();
            assert!(
                flags.contains(LmcppToolchain::OPENSSL_OFF),
                "{}: OPENSSL_OFF missing",
                s.name
            );
            assert!(
                flags.contains(LmcppToolchain::RPC_OFF),
                "{}: RPC_OFF missing",
                s.name
            );
            assert_eq!(
                flags.contains(LmcppToolchain::LLGUIDANCE_ON),
                s.expect_llg_on,
                "{}: LLGUIDANCE_ON presence mismatch",
                s.name
            );
        }
    }

    // ── Mode helpers & default value (consolidated) ─────────────────────────

    #[test]
    fn build_install_mode_helpers() {
        assert_eq!(
            LmcppToolchain::builder()
                .build_from_source()
                .build()
                .unwrap()
                .mode,
            InstallMode::Build
        );
        assert_eq!(
            LmcppToolchain::builder().download().build().unwrap().mode,
            InstallMode::Download
        );
        assert_eq!(InstallMode::default(), InstallMode::Download);
    }

    // ── ComputeBackend & Display helpers ────────────────────────

    #[test]
    fn compute_backend_display_strings() {
        assert_eq!(ComputeBackend::Cpu.to_string(), "CPU");
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        assert_eq!(ComputeBackend::Cuda.to_string(), "CUDA");
        #[cfg(target_os = "macos")]
        assert_eq!(ComputeBackend::Metal.to_string(), "Metal");
        #[cfg(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ))]
        assert_eq!(ComputeBackend::Vulkan.to_string(), "Vulkan");
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn compute_backend_config_to_backend_cpu() {
        let cpu = ComputeBackendConfig::Cpu;
        assert_eq!(
            cpu.to_backend(&InstallMode::Build).unwrap(),
            ComputeBackend::Cpu
        );
        let download = cpu.to_backend(&InstallMode::Download);
        if cfg!(target_arch = "x86_64") {
            assert_eq!(download.unwrap(), ComputeBackend::Cpu);
        } else {
            assert!(matches!(
                download,
                Err(LmcppError::BackendUnavailable { .. })
            ));
        }
    }
}
