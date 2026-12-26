#![allow(dead_code, reason = "not every benchmark uses all of it")]

use std::net::{Ipv4Addr, SocketAddr, TcpListener};

#[cfg(not(target_os = "macos"))]
use lmcpp::*;

pub struct Machine {
    /// Without anything that tells whose computer it is.
    pub description: String,
    pub memory_bytes: u64,
    pub gpus: usize,
}

impl Machine {
    /// Fails if there is an NVIDIA GPU that doesn't work.
    pub fn detect() -> anyhow::Result<Self> {
        let system = sysinfo::System::new_all();
        let os = sysinfo::System::long_os_version();
        let cpu = system.cpus()[0].brand().trim();
        let memory_bytes = system.total_memory();
        let gib = |bytes: u64| (bytes as f64 / f64::from(1 << 30)).round();

        #[cfg(target_os = "macos")]
        let gpus = [format!("{cpu} GPU")];
        #[cfg(not(target_os = "macos"))]
        let mut gpus = Vec::new();
        // This also tells a computer without NVIDIA GPU from one with a broken driver.
        #[cfg(not(target_os = "macos"))]
        if ComputeBackendConfig::Default.to_backend(&LmcppBuildInstallMode::Download)?
            == ComputeBackend::Cuda
        {
            let nvml = nvml_wrapper::Nvml::init()?;
            for index in 0..nvml.device_count()? {
                let gpu = nvml.device_by_index(index)?;
                let memory = gib(gpu.memory_info()?.total);
                gpus.push(format!("{} {memory} GiB", gpu.name()?));
            }
        }

        let mut parts = vec![
            os.unwrap_or_else(|| std::env::consts::OS.to_owned()),
            cpu.to_owned(),
            format!("{} GiB", gib(memory_bytes)),
        ];
        parts.extend_from_slice(&gpus);
        Ok(Self {
            description: parts.join(", "),
            memory_bytes,
            gpus: gpus.len(),
        })
    }

    /// Only this computer can reach it.
    pub fn free_address() -> std::io::Result<SocketAddr> {
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?.local_addr()
    }
}
