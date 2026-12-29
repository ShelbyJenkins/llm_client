//! High-level *public* API for obtaining `llama-server`
//! ====================================================
//!
//! This file exposes the **one-stop** interface a caller needs to
//! *download*, *build*, *cache*, *validate*, or *remove* a fully-functional
//! **llama.cpp** server binary.  Everything lower-level lives in
//! `recipe.rs`; consumers should interact **only** with the types re-exported
//! here.
//!
//! # Core abstraction
//!
//! | Type | Purpose |
//! |------|---------|
//! | [`LmcppToolchain`]          | The *fluent builder* capturing every input (repo-tag, backend, build flags, …). |
//! | [`ComputeBackendConfig`]   | Automatic selection or a specific backend. |
//! | [`ComputeBackend`]         | The *resolved* backend chosen after runtime inspection. |
//! | [`InstallMode`]   | Strategy: download a ready-made server, or build one. |
//! | [`LmcppToolchainOutcome`]   | Rich, serialisable summary: status, duration, paths. |
//!
//! Use a named format such as JSON or TOML to share settings across builds.
//! The available backend variants and their numeric indices depend on the
//! target and Cargo features.
//!
//! # Typical lifecycle
//!
//! ```rust,no_run
//! use lmcpp::*;
//!
//! # fn main() -> LmcppResult<()> {
//! let prepared = LmcppToolchain::default().prepare()?;
//! println!("{}", prepared.outcome().compute_backend);
//! for device in prepared.devices() {
//!     println!("{} {}", device.id, device.description);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Concurrency & safety
//!
//! * The underlying recipe enforces **cross-process** and **cross-thread**
//!   exclusivity, so multiple invocations are safe – one that finds the cache
//!   directory locked waits, then uses what the other one installed, or fails
//!   if that has other settings.
//!
//! # Caching layout
//!
//! ```text
//! <cache-root>/                          # e.g. ~/.local/share/llama_cpp on Linux
//! ├── installations.holobase             # shared by all versions in this root
//! ├── llama_cpp_<tag>_<backend>.lock     # protects inspection and publication
//! └── llama_cpp_<tag>_<backend>/          # a downloaded CUDA server adds _12 or _13
//!     ├── working_dir/   # scratch space (ephemeral)
//!     └── bin/           # published artifacts
//!         └── llama-server[.exe]
//! ```
//!
//! Override the root with `.override_root(<PATH>)` or the environment variable
//! `LLAMA_CPP_INSTALL_DIR`. Existing installations recorded only in `state.toml`
//! stay untouched. Use their executable as a custom binary or choose a fresh root.
//! lmcpp owns the contents of its managed `bin` and `working_dir` directories.
//! Replacing either directory or its server can invalidate the cached identities.
//! On Unix the managed cache needs a filesystem that reports creation times.
//!
//! # When to build from source
//!
//! * Platforms without a ready-made server, like ARM Linux.  
//! * Own CMake flags.
//!
//! # CLI parity
//!
//! The crate ships with a tiny companion binary,
//!
//! ```text
//! $ lmcpp-toolchain-cli install  --backend vulkan --repo-tag b13805
//! $ lmcpp-toolchain-cli validate --backend vulkan --repo-tag b13805
//! $ lmcpp-toolchain-cli remove   --backend vulkan --repo-tag b13805
//! ```
//!
//! ensuring the same functionality is available from the shell.
//!
//! ---
//! *You are reading the public interface; if you find yourself needing anything
//! from `recipe.rs`, please open an issue – that code is considered private and
//! may change without notice.*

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

/// Fluent *builder* that captures *all* inputs required to obtain a working
/// `llama-server` executable – either by **building from source** or by
/// **downloading a pre-built artefact**.
///
/// ### Typical lifecycle
///
/// 1.  Call [`LmcppToolchain::builder`] or rely on [`Default`].
/// 2.  Chain any number of setters (`repo_tag`, `compute_backend`, `build_arg`, …).  
/// 3.  Call `build`, then choose an operation.
///     * [`prepare`](Self::prepare) selects a binary and devices for model launches.
///     * [`run`](Self::run) performs the same checks and returns the installation details.
///     * [`validate`](Self::validate) checks a cache entry or custom path without launching it.
///     * [`remove`](Self::remove) deletes a managed cache entry.
#[derive(Serialize, Debug, Clone, Builder)]
#[builder(derive(Debug, Clone), finish_fn(vis = "", name = build_internal))]
pub struct LmcppToolchain {
    /// Additional `-D…` CMake flags to inject verbatim during **source builds**.
    /// Internal scratch space – unique & sorted by definition.
    #[builder(field)]
    build_args: ArgSet,

    /// A custom path to the binary. In this case, the path is validated and returned.
    #[builder(into)]
    custom_bin_path: Option<PathBuf>,

    #[builder(with = |dir: impl AsRef<Path>| -> LmcppResult<_> {
        let dir = dir.as_ref();
        std::path::absolute(dir).map_err(|e| LmcppError::file_system("make absolute", dir, e))
    })]
    override_root: Option<PathBuf>,

    /// The git revision that will be checked out.  Accepts *tags*.
    /// Defaults to `LLAMA_CPP_DEFAULT_TAG`.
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

    /// Toggle the *llguidance* structured-output helper.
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

    pub fn custom_bin_path(&self) -> Option<&Path> {
        self.custom_bin_path.as_deref()
    }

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

    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    pub fn cuda_version(&self) -> Option<CudaVersion> {
        self.cuda_version
    }

    /// Build *or* install (depending on [`self.mode`](LmcppToolchain::mode)) and
    /// return a rich [`LmcppToolchainOutcome`] with timing, status and
    /// binary path.  Waits while another process or thread installs the same
    /// version, and fails if that used other settings.
    pub fn run(&self) -> LmcppResult<LmcppToolchainOutcome> {
        Ok(self.prepare()?.outcome)
    }

    /// Keep the validated binary and its device list for one or more model launches.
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

    /// Validate that a cached build exists *and* its fingerprint matches the
    /// current configuration. Waits for any installation to finish and leaves
    /// the filesystem untouched.
    pub fn validate(&self) -> LmcppResult<LmcppToolchainOutcome> {
        let backend = self.cache_backend()?;
        if let Some(custom_bin_path) = &self.custom_bin_path {
            return Self::validate_custom_bin_path(custom_bin_path, backend);
        }
        self.recipe(backend, IfMissing::Fail)?.validate()
    }

    /// Remove all cached artefacts for the selected `repo_tag` × backend
    /// combination.  Fails while another process or thread holds its lock.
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

    /// Add many flags at once – internally re-uses `build_arg`
    /// so duplicate suppression stays in one place.
    pub fn build_args<I, T>(self, args: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<String>,
    {
        args.into_iter().fold(self, |b, a| b.build_arg(a))
    }

    /// **Build from source** instead of downloading a ready-made server.
    pub fn build_from_source(self) -> LmcppToolchainBuilder<SetMode<S>>
    where
        S::Mode: IsUnset,
    {
        self.mode_internal(InstallMode::Build)
    }

    /// **Download** a ready-made server, the default.  Will error out if the current
    /// platform has no official pre-built binaries.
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

/// Result of the build / install phase recorded on disk and re-read on the next
/// invocation.  Used to detect whether a future run needs to rebuild.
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

/// A snapshot of a successful toolchain run. Keep the installation in place while using it.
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

/// Human-readable summary object returned by [`LmcppToolchain::run`] and
/// [`validate`](LmcppToolchain::validate).  Implements [`std::fmt::Display`] for
/// pretty printing.
#[derive(Serialize, Debug)]
pub struct LmcppToolchainOutcome {
    /// End-to-end wall-clock time spent in the workflow.
    pub duration: Duration,
    /// Git tag that was built or installed.
    pub repo_tag: String,
    /// How the binary was obtained.
    pub status: InstallStatus,
    /// Concrete backend chosen after all fall-backs (never *Default*).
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

/// The *resolved* backend that a recipe was actually built for.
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
