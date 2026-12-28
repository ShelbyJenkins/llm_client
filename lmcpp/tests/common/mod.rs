//! Shared helpers for the full‑stack integration‑test suite.
#![allow(dead_code)]

pub mod endpoints;

use std::path::Path;

use lmcpp::*;

/// Supported installation modes for the available hardware.
pub fn runtime_variants() -> Vec<(ComputeBackendConfig, LmcppBuildInstallMode)> {
    use ComputeBackendConfig::*;
    use LmcppBuildInstallMode::*;

    let mut cases = Vec::new();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        #[cfg(all(feature = "vulkan", target_arch = "x86_64"))]
        if Vulkan.to_backend(&Download).is_ok() {
            cases.push((Vulkan, Download));
        }
        #[cfg(feature = "cuda")]
        for mode in [Build, Download] {
            if matches!(Default.to_backend(&mode), Ok(ComputeBackend::Cuda)) {
                cases.push((Cuda, mode));
            }
        }
        cases.push((Cpu, Build));
        if cfg!(target_arch = "x86_64") {
            cases.push((Cpu, Download));
        }
    }

    #[cfg(target_os = "macos")]
    {
        cases.extend([(Default, Build), (Default, Download)]);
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

// The caller is serialized. All its servers drop before the registry closes.
pub fn isolated(run: impl FnOnce(&Path) -> LmcppResult<()>) -> LmcppResult<()> {
    let root = tempfile::tempdir().unwrap();
    server::open_test_registry(root.path())?;
    let result = run(root.path());
    let closed = shutdown();
    result.and(closed)
}

pub fn make_server(root: &Path) -> LmcppResult<LmcppServer> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let backend = ComputeBackendConfig::Cpu;
    #[cfg(target_os = "macos")]
    let backend = ComputeBackendConfig::Default;
    let server = LmcppServerLauncher::builder()
        .toolchain(
            LmcppToolChain::builder()
                .override_root(root)?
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
