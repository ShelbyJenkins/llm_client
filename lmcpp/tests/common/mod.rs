//! Shared helpers for the full‑stack integration‑test suite.
#![allow(dead_code)]

pub mod endpoints;

use lmcpp::*;

/// Detect at run‑time whether a CUDA‑capable NVIDIA GPU is available.
/// Returns `true` iff NVML initialises and reports ≥ 1 device.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn cuda_available() -> bool {
    nvml_wrapper::Nvml::init()
        .ok()
        .and_then(|nvml| nvml.device_count().ok())
        .map_or(false, |n| n > 0)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
#[allow(dead_code)]
pub fn cuda_available() -> bool {
    false
}

/// Cartesian product of the host's backends with `Build` and `Download`.
///
/// *   CPU on Linux/Windows.<br>
/// *   CUDA only when `cuda_available` is `true` on Linux/Windows.<br>
/// *   Metal on macOS.
pub fn runtime_variants() -> Vec<(ComputeBackendConfig, LmcppBuildInstallMode)> {
    let mut cases = Vec::new();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        if cuda_available() {
            cases.push((ComputeBackendConfig::Cuda, LmcppBuildInstallMode::Build));
            cases.push((ComputeBackendConfig::Cuda, LmcppBuildInstallMode::Download));
        }
        cases.push((ComputeBackendConfig::Cpu, LmcppBuildInstallMode::Build));
        cases.push((ComputeBackendConfig::Cpu, LmcppBuildInstallMode::Download));
    }

    #[cfg(target_os = "macos")]
    {
        cases.push((ComputeBackendConfig::Default, LmcppBuildInstallMode::Build));
        cases.push((
            ComputeBackendConfig::Default,
            LmcppBuildInstallMode::Download,
        ));
    }

    cases
}

pub fn current_server_exe_name(pid: u32) -> String {
    // Query the process list once – cheap enough for test code.
    let sys = sysinfo::System::new_with_specifics(sysinfo::RefreshKind::nothing().with_processes(
        sysinfo::ProcessRefreshKind::nothing().with_exe(sysinfo::UpdateKind::Always),
    ));

    let proc = sys
        .process(sysinfo::Pid::from_u32(pid))
        .expect("launched server PID not present in /proc list");

    // `Process::name()` is already truncated to the kernel’s 15‑char limit
    // on Linux.
    proc.name().to_string_lossy().into_owned()
}

/// Arguments for the GGUF file at `LMCPP_TEST_MODEL`.
pub fn server_args() -> LmcppResult<ServerArgs> {
    let path = std::env::var_os("LMCPP_TEST_MODEL")
        .expect("LMCPP_TEST_MODEL must be the path of a GGUF file");
    Ok(ServerArgs::builder()
        .model(std::path::PathBuf::from(path))?
        .build())
}

pub fn make_server() -> LmcppResult<LmcppServer> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let backend = ComputeBackendConfig::Cpu;
    #[cfg(target_os = "macos")]
    let backend = ComputeBackendConfig::Default;
    let server = LmcppServerLauncher::builder()
        .toolchain(
            LmcppToolChain::builder()
                .compute_backend(backend)
                .build_install_mode(LmcppBuildInstallMode::Build)
                .build()?,
        )
        .server_args(server_args()?)
        .build()
        .load()?;
    assert!(server.memory.is_some(), "no report about the memory");
    Ok(server)
}
