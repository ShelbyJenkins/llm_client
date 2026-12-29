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
    metal: String,
}

impl Machine {
    pub fn finish<T>(result: anyhow::Result<T>, cleanup: anyhow::Result<()>) -> anyhow::Result<T> {
        match (result, cleanup) {
            (Err(primary), Err(secondary)) => {
                eprintln!("Cleanup also failed: {secondary:#}");
                Err(primary)
            }
            (Ok(_), Err(error)) => Err(error),
            (result, Ok(())) => result,
        }
    }

    pub fn detect(args: &BackendArgs) -> anyhow::Result<Self> {
        let builder = LmcppToolChain::builder().compute_backend(args.backend);
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let builder = builder.maybe_cuda_version(args.cuda_version);
        let server = builder.build()?.prepare()?;
        let system = sysinfo::System::new_all();
        let os =
            sysinfo::System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_owned());
        let cpu = Self::name(system.cpus()[0].brand());
        let memory_bytes = system.total_memory();
        let gib = (memory_bytes as f64 / f64::from(1 << 30)).round();
        Ok(Self {
            description: format!("{}, {cpu}, {gib} GiB", Self::name(&os)),
            memory_bytes,
            server,
            #[cfg(target_os = "macos")]
            metal: format!("{cpu} GPU"),
        })
    }

    pub fn gpu_count(&self) -> usize {
        #[cfg(target_os = "macos")]
        return 1;
        #[cfg(any(windows, target_os = "linux"))]
        self.server.devices().len()
    }

    // The website splits the machine column on commas.
    fn name(text: &str) -> String {
        text.replace([',', '|'], " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn table_description(&self) -> anyhow::Result<String> {
        let mut machine = self.description.clone();
        #[cfg(target_os = "macos")]
        {
            machine.push_str(", ");
            machine.push_str(&self.metal);
        }
        // A CPU-only run still identifies the same machine as a default run.
        let inventory = if self.server.outcome().compute_backend == ComputeBackend::Cpu {
            LmcppToolChain::default()
                .prepare()
                .inspect_err(|e| eprintln!("Could not identify GPUs for the machine column: {e}"))
                .ok()
        } else {
            None
        };
        for gpu in inventory.as_ref().unwrap_or(&self.server).devices() {
            // --list-devices lists "name (total MiB, available MiB free)".
            let (name, memory) = gpu
                .description
                .rsplit_once(" (")
                .context("missing GPU memory")?;
            let (total, _) = memory
                .split_once(" MiB")
                .context("missing GPU memory in MiB")?;
            let gib = (total.parse::<u64>()? as f64 / 1024.0).round();
            machine.push_str(&format!(", {} {gib} GiB", Self::name(name)));
        }
        Ok(machine)
    }

    pub fn is_vulkan(&self) -> bool {
        #[cfg(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ))]
        return self.server.outcome().compute_backend == ComputeBackend::Vulkan;
        #[cfg(not(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        )))]
        false
    }

    pub fn backend(&self) -> String {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if let Some(version) = self.server.cuda_version() {
            return format!("CUDA {version}");
        }
        self.server.outcome().compute_backend.to_string()
    }

    pub fn describe(&self, id: &str) -> anyhow::Result<String> {
        #[cfg(target_os = "macos")]
        let description = &self.metal;
        #[cfg(any(windows, target_os = "linux"))]
        let description = &self
            .server
            .devices()
            .iter()
            .find(|gpu| gpu.id == id)
            .with_context(|| format!("unexpected GPU {id} for {}", self.backend()))?
            .description;
        // Free memory varies with other applications and between runs.
        let description = match description.rsplit_once(", ") {
            Some((fixed, free)) if free.ends_with(" MiB free)") => format!("{fixed})"),
            _ => description.clone(),
        };
        Ok(format!("{id} {}", description.replace('|', "/")))
    }

    pub fn used_gpus(server: &LmcppServer) -> anyhow::Result<Vec<&str>> {
        let memory = server.memory.as_ref().context("no report on the memory")?;
        Ok(memory
            .devices
            .iter()
            .filter(|d| matches!(d.kind, DeviceKind::Gpu { .. }) && d.model > 0)
            .map(|d| d.name.as_str())
            .collect())
    }

    /// Only this computer can reach it.
    pub fn free_address() -> std::io::Result<SocketAddr> {
        TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?.local_addr()
    }
}
