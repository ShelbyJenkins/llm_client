//! Lmcpp - Server backend selection
//! ================================
//!
//! Resolve the caller's policy before touching the cache. Only downloaded
//! CUDA servers have a release version and can receive runtime libraries.

use std::{
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
use windows::Win32::System::Threading::CREATE_NO_WINDOW;

use wait_timeout::ChildExt;

use super::builder::{ComputeBackend, ComputeBackendConfig, CudaVersion, LmcppBuildInstallMode};
use crate::{
    error::{LmcppError, LmcppResult},
    server::process::output::OutputTail,
};

#[derive(Clone, Copy)]
pub enum ServerBackend {
    Cpu,
    Metal,
    LocalCuda,
    DownloadCuda(CudaVersion),
}

impl ServerBackend {
    pub fn resolve(
        config: ComputeBackendConfig,
        mode: Option<LmcppBuildInstallMode>,
        requested: Option<CudaVersion>,
    ) -> LmcppResult<Self> {
        use ComputeBackendConfig::*;
        match config {
            Cpu => Ok(Self::Cpu),
            Metal => ComputeBackendConfig::validate_metal().map(|_| Self::Metal),
            MetalIfAvailable | Default if cfg!(target_os = "macos") => Ok(Self::Metal),
            MetalIfAvailable => Ok(Self::Cpu),
            Default | Cuda | CudaIfAvailable => Self::cuda(config, mode, requested),
        }
    }

    pub fn compute_backend(self) -> ComputeBackend {
        match self {
            Self::Cpu => ComputeBackend::Cpu,
            Self::Metal => ComputeBackend::Metal,
            Self::LocalCuda | Self::DownloadCuda(_) => ComputeBackend::Cuda,
        }
    }

    pub fn archive(self) -> LmcppResult<&'static str> {
        use std::env::consts::{ARCH, OS};
        match (OS, ARCH, self) {
            ("linux", "x86_64", Self::Cpu) => Ok("ubuntu-x64.tar.gz"),
            ("linux", "x86_64", Self::DownloadCuda(CudaVersion::V12)) => {
                Ok("ubuntu-cuda-12.8-x64.tar.gz")
            }
            ("linux", "x86_64", Self::DownloadCuda(CudaVersion::V13)) => {
                Ok("ubuntu-cuda-13.5-x64.tar.gz")
            }
            ("windows", "x86_64", Self::Cpu) => Ok("win-cpu-x64.zip"),
            ("windows", "x86_64", Self::DownloadCuda(CudaVersion::V12)) => {
                Ok("win-cuda-12.4-x64.zip")
            }
            ("windows", "x86_64", Self::DownloadCuda(CudaVersion::V13)) => {
                Ok("win-cuda-13.5-x64.zip")
            }
            ("macos", "aarch64", Self::Metal) => Ok("macos-arm64.tar.gz"),
            _ => Err(LmcppError::BackendUnavailable {
                what: "Llama.cpp",
                os: OS,
                arch: ARCH,
                reason: format!(
                    "There is no ready-made {} server for this platform, so set the mode to Build",
                    self.compute_backend()
                ),
            }),
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    fn cuda(
        config: ComputeBackendConfig,
        _: Option<LmcppBuildInstallMode>,
        _: Option<CudaVersion>,
    ) -> LmcppResult<Self> {
        if config == ComputeBackendConfig::Cuda {
            return Err(Self::unavailable("CUDA requires Windows or Linux."));
        }
        Ok(Self::Cpu)
    }

    #[cfg(any(windows, target_os = "linux"))]
    fn cuda(
        config: ComputeBackendConfig,
        mode: Option<LmcppBuildInstallMode>,
        requested: Option<CudaVersion>,
    ) -> LmcppResult<Self> {
        use nvml_wrapper::error::NvmlError;

        let nvml = match nvml_wrapper::Nvml::init() {
            Ok(nvml) => nvml,
            Err(
                e @ (NvmlError::LibloadingError(_)
                | NvmlError::LibraryNotFound
                | NvmlError::DriverNotLoaded),
            ) => {
                return Self::no_visible_gpu(config, format!("NVML initialization failed: {e}"));
            }
            Err(e) => {
                return Err(Self::unavailable(format!(
                    "NVML initialization failed: {e}. Check nvidia-smi and restart or repair the NVIDIA driver."
                )));
            }
        };
        let count = nvml.device_count().map_err(|e| {
            Self::unavailable(format!(
                "Could not count NVIDIA devices. Check the driver with nvidia-smi: {e}"
            ))
        })?;
        let mut newest = None;
        for index in 0..count {
            let device = nvml.device_by_index(index).map_err(|e| {
                Self::unavailable(format!(
                    "Could not open NVIDIA device {index}. Check nvidia-smi: {e}"
                ))
            })?;
            let name = device.name().map_err(|e| {
                Self::unavailable(format!(
                    "Could not identify NVIDIA device {index}. Check nvidia-smi: {e}"
                ))
            })?;
            let capability = device.cuda_compute_capability().map_err(|e| {
                Self::unavailable(format!(
                    "Could not read the compute capability of {name}. Check nvidia-smi: {e}"
                ))
            })?;
            newest = newest.max(Some((capability.major, capability.minor, name)));
        }
        let Some((major, minor, name)) = newest else {
            return Self::no_visible_gpu(config, "NVML reported no devices".into());
        };
        let driver = || {
            nvml.sys_driver_version()
                .unwrap_or_else(|e| format!("unknown ({e})"))
        };
        if major < 5 {
            return Err(Self::unavailable(format!(
                "{name} (driver {}) has compute capability {major}.{minor}. Use a GPU with compute capability 5.0 or higher, or explicitly select CPU.",
                driver()
            )));
        }

        match mode {
            None => return Ok(Self::LocalCuda),
            Some(LmcppBuildInstallMode::Build) => {
                if !Command::new("nvcc")
                    .arg("--version")
                    .output()
                    .is_ok_and(|out| out.status.success())
                {
                    return Err(Self::unavailable(format!(
                        "Building for {name} requires nvcc. Install the CUDA toolkit and put nvcc on PATH, or use download mode."
                    )));
                }
                return Ok(Self::LocalCuda);
            }
            Some(LmcppBuildInstallMode::Download) => {}
        }

        let capability = (major, minor);
        let windows_rtx50 = cfg!(windows) && capability == (12, 0);
        let version = requested.unwrap_or(if windows_rtx50 {
            CudaVersion::V13
        } else {
            CudaVersion::V12
        });
        if version == CudaVersion::V12 && windows_rtx50 {
            return Err(Self::unavailable(format!(
                "{name} (driver {}) needs the CUDA 13 server on Windows. Select CUDA 13 or omit --cuda-version.",
                driver()
            )));
        }
        if version == CudaVersion::V13 && capability < (7, 5) {
            return Err(Self::unavailable(format!(
                "{name} (driver {}) has compute capability {major}.{minor}. CUDA 13 requires 7.5 or higher. Select CUDA 12.",
                driver()
            )));
        }

        // Portable kernels require a driver new enough to compile the release's PTX.
        let native = matches!(capability, (8, 6 | 9) | (12, 0));
        let (minimum, driver_to_install) = match (version, native, cfg!(windows)) {
            (CudaVersion::V12, true, true) => (12000, "528.33"),
            (CudaVersion::V12, true, false) => (12000, "525.60.13"),
            (CudaVersion::V12, false, true) => (12040, "551.61"),
            (CudaVersion::V12, false, false) => (12080, "570.26"),
            (CudaVersion::V13, true, _) => (13000, "580"),
            (CudaVersion::V13, false, _) => (13050, "620"),
        };
        let supported = nvml.sys_cuda_driver_version().map_err(|e| {
            Self::unavailable(format!(
                "Could not read CUDA support for {name}. Check nvidia-smi: {e}"
            ))
        })?;
        if supported < minimum {
            return Err(Self::unavailable(format!(
                "{name} has NVIDIA driver {}. Install driver {driver_to_install} or newer for CUDA {}.{} support.",
                driver(),
                minimum / 1000,
                minimum % 1000 / 10
            )));
        }
        Ok(Self::DownloadCuda(version))
    }

    #[cfg(any(windows, target_os = "linux"))]
    fn no_visible_gpu(config: ComputeBackendConfig, reason: String) -> LmcppResult<Self> {
        match Self::nvidia_hardware() {
            Ok(None) if config != ComputeBackendConfig::Cuda => Ok(Self::Cpu),
            Ok(None) => Err(Self::unavailable(format!(
                "{reason}. No NVIDIA GPU detected. Check the hardware or select CPU."
            ))),
            Ok(Some(device)) => Err(Self::unavailable(format!(
                "{reason}, but the operating system reports {device}. Check nvidia-smi, repair or update the NVIDIA driver and restart if needed."
            ))),
            Err(e) => Err(Self::unavailable(format!(
                "{reason}. Could not check for NVIDIA hardware: {e}. Check the driver with nvidia-smi or explicitly select CPU."
            ))),
        }
    }

    #[cfg(windows)]
    fn nvidia_hardware() -> std::io::Result<Option<String>> {
        // The PCI class is available even if the vendor's display driver did not load.
        let system_root = std::env::var_os("SystemRoot")
            .ok_or_else(|| std::io::Error::other("SystemRoot is unset"))?;
        let powershell =
            Path::new(&system_root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
        let output = Command::new(powershell)
            .creation_flags(CREATE_NO_WINDOW.0)
            .args(["-NoProfile", "-NonInteractive", "-Command", r#"
                $ErrorActionPreference = 'Stop'
                $gpu = Get-CimInstance Win32_PnPEntity -Filter "DeviceID LIKE 'PCI\\VEN_10DE%'" -OperationTimeoutSec 8 |
                    Where-Object { $_.Present -ne $false -and ($_.PNPClass -eq 'Display' -or $_.CompatibleID -like 'PCI\VEN_10DE&CC_03*') } |
                    Select-Object -First 1
                if ($gpu) { "$($gpu.Name) ($($gpu.DeviceID))" } else { 'absent' }
            "#])
            .output()?;
        if !output.status.success() {
            return Err(std::io::Error::other(
                String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            ));
        }
        match String::from_utf8_lossy(&output.stdout).trim() {
            "absent" => Ok(None),
            "" => Err(std::io::Error::other(
                "Windows returned no device inventory",
            )),
            device => Ok(Some(device.to_owned())),
        }
    }

    #[cfg(target_os = "linux")]
    fn nvidia_hardware() -> std::io::Result<Option<String>> {
        use std::fs;
        for entry in fs::read_dir("/dev")? {
            let entry = entry?;
            if entry
                .file_name()
                .to_string_lossy()
                .strip_prefix("nvidia")
                .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
            {
                return Ok(Some(entry.path().display().to_string()));
            }
        }
        let gpus = Path::new("/proc/driver/nvidia/gpus");
        if gpus.try_exists()?
            && let Some(entry) = fs::read_dir(gpus)?.next()
        {
            return Ok(Some(entry?.path().display().to_string()));
        }
        let devices = match fs::read_dir("/sys/bus/pci/devices") {
            // Some sandboxes and small VMs have no PCI bus.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            devices => devices?,
        };
        for device in devices {
            let path = device?.path();
            if fs::read_to_string(path.join("vendor"))?.trim() == "0x10de"
                && fs::read_to_string(path.join("class"))?.starts_with("0x03")
            {
                return Ok(Some(format!("NVIDIA display device {}", path.display())));
            }
        }
        Ok(None)
    }

    fn unavailable(reason: impl Into<String>) -> LmcppError {
        LmcppError::BackendUnavailable {
            what: "CUDA",
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            reason: reason.into(),
        }
    }

    pub fn needs_cuda_runtime(self, bin_dir: &Path) -> LmcppResult<bool> {
        let Self::DownloadCuda(version) = self else {
            return Ok(false);
        };
        for library in ["cudart", "cublas", "cublasLt"] {
            let file = if cfg!(windows) {
                format!("{library}64_{version}.dll")
            } else {
                format!("lib{library}.so.{version}")
            };
            let path = bin_dir.join(file);
            match path.metadata() {
                Ok(info) if info.is_file() && info.len() > 0 => {}
                Ok(_) => return Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(true),
                Err(e) => return Err(LmcppError::file_system("inspect CUDA runtime", path, e)),
            }
        }
        Ok(false)
    }

    pub fn check_cuda(server: &Path) -> LmcppResult<()> {
        const PROBE_TIMEOUT: Duration = Duration::from_secs(15);

        let spawn_err = |e| LmcppError::file_system("run llama-server --list-devices", server, e);
        let (reader, writer) = std::io::pipe().map_err(spawn_err)?;
        let mut command = Command::new(server);
        #[cfg(windows)]
        command.creation_flags(CREATE_NO_WINDOW.0);
        command
            .current_dir(server.parent().expect("a server file has a parent"))
            .arg("--list-devices")
            .stdin(Stdio::null())
            .stdout(writer.try_clone().map_err(spawn_err)?)
            .stderr(writer);
        let output = OutputTail::capture(reader);
        let mut child = command.spawn().map_err(spawn_err)?;
        drop(command); // Close our copies of the pipe writers.

        let wait = child.wait_timeout(PROBE_TIMEOUT);
        let Ok(Some(status)) = wait else {
            let reason = match wait.err() {
                Some(e) => format!("could not wait for the probe: {e}"),
                None => format!("timed out after {PROBE_TIMEOUT:?}"),
            };
            let cleanup = match child
                .kill()
                .and_then(|()| child.wait_timeout(Duration::from_secs(1)))
            {
                Ok(Some(_)) => String::new(),
                Ok(None) => format!(" Probe PID {} did not exit.", child.id()),
                Err(e) => format!(" Could not stop probe PID {}: {e}.", child.id()),
            };
            return Err(LmcppError::ServerLaunch(format!(
                "{} --list-devices {reason}.{cleanup} Check nvidia-smi and restart the NVIDIA driver if needed.\n{}",
                server.display(),
                output.last_lines()
            )));
        };
        let output = output.last_lines();
        if !status.success() {
            return Err(LmcppError::ServerLaunch(format!(
                "{} --list-devices failed ({status}).\n{output}",
                server.display()
            )));
        }
        let mut devices = output
            .split_once("Available devices:")
            .into_iter()
            .flat_map(|(_, list)| list.lines());
        let has_cuda = devices.any(|line| {
            let Some((index, name)) = line
                .trim_start()
                .strip_prefix("CUDA")
                .and_then(|device| device.split_once(':'))
            else {
                return false;
            };
            !index.is_empty()
                && index.bytes().all(|b| b.is_ascii_digit())
                && !name.trim().is_empty()
        });
        if has_cuda {
            return Ok(());
        }
        Err(Self::unavailable(format!(
            "{} --list-devices did not confirm a CUDA device ({status}). Check the NVIDIA driver, CUDA runtime libraries and CUDA_VISIBLE_DEVICES.\n{output}",
            server.display()
        )))
    }
}
