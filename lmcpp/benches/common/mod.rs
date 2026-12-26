//! Shared benchmark setup, outside the timed requests.
#![allow(dead_code, reason = "not every benchmark uses all of it")]

use std::net::{Ipv4Addr, SocketAddr, TcpListener};

use anyhow::Context;
use lmcpp::*;

#[derive(clap::Args)]
pub struct BackendArgs {
    /// Select a backend for lmcpp.
    #[arg(long, default_value = "default", value_enum)]
    pub backend: ComputeBackendConfig,

    /// Require this CUDA release, including with --backend default.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    #[arg(long, value_enum)]
    pub cuda_version: Option<CudaVersion>,
}

impl BackendArgs {
    pub fn automatic(&self) -> bool {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if self.cuda_version.is_some() {
            return false;
        }
        self.backend == ComputeBackendConfig::Default
    }

    pub fn cpu() -> Self {
        #[cfg(any(windows, target_os = "linux"))]
        let backend = ComputeBackendConfig::Cpu;
        #[cfg(target_os = "macos")]
        let backend = ComputeBackendConfig::Default;
        Self {
            backend,
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            cuda_version: None,
        }
    }
}

pub struct Machine {
    /// Without anything that tells whose computer it is.
    pub description: String,
    pub memory_bytes: u64,
    pub server: PreparedServer,
    #[cfg(target_os = "macos")]
    metal: [ServerDevice; 1],
}

impl Machine {
    pub fn detect(args: &BackendArgs) -> anyhow::Result<Self> {
        let builder = LmcppToolChain::builder().compute_backend(args.backend);
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let builder = builder.maybe_cuda_version(args.cuda_version);
        let server = builder.build()?.prepare()?;
        let system = sysinfo::System::new_all();
        let os =
            sysinfo::System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_owned());
        let cpu = system.cpus()[0].brand().trim();
        let memory_bytes = system.total_memory();
        let gib = memory_bytes as f64 / f64::from(1 << 30);
        Ok(Self {
            description: format!("{os}, {cpu}, {gib:.0} GiB"),
            memory_bytes,
            server,
            #[cfg(target_os = "macos")]
            metal: [ServerDevice {
                id: "MTL0".into(),
                description: format!("{cpu} GPU"),
            }],
        })
    }

    pub fn devices(&self) -> &[ServerDevice] {
        #[cfg(target_os = "macos")]
        return &self.metal;
        #[cfg(any(windows, target_os = "linux"))]
        self.server.devices()
    }

    pub fn backend(&self) -> String {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if let Some(version) = self.server.cuda_version() {
            return format!("CUDA {version}");
        }
        self.server.outcome().compute_backend.to_string()
    }

    pub fn describe(device: &ServerDevice) -> String {
        // Free memory varies with other applications and between runs.
        let description = match device.description.rsplit_once(", ") {
            Some((fixed, free)) if free.ends_with(" MiB free)") => format!("{fixed})"),
            _ => device.description.clone(),
        };
        format!("{} {}", device.id, description.replace('|', "/"))
    }

    pub fn used_gpus(&self, server: &LmcppServer) -> anyhow::Result<Vec<&ServerDevice>> {
        let memory = server.memory.as_ref().context("no report on the memory")?;
        memory
            .devices
            .iter()
            .filter(|d| matches!(d.kind, DeviceKind::Gpu { .. }) && d.model > 0)
            .map(|d| {
                self.devices()
                    .iter()
                    .find(|gpu| gpu.id == d.name)
                    .with_context(|| format!("unexpected GPU {} for {}", d.name, self.backend()))
            })
            .collect()
    }

    /// Only this computer can reach it.
    pub fn free_address() -> std::io::Result<SocketAddr> {
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?.local_addr()
    }
}
