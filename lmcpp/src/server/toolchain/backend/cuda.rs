//! Lmcpp - CUDA backend
//! ====================
//!
//! Distinguish absent NVIDIA hardware from a broken driver before selecting a release.

#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::process::Command;

#[cfg(windows)]
use windows::Win32::System::Threading::CREATE_NO_WINDOW;

use super::*;

impl ServerBackend {
    pub const CUDA_PROBE_HINT: &str =
        "Check the NVIDIA driver, CUDA runtime libraries and CUDA_VISIBLE_DEVICES.";

    pub fn cuda(chain: &LmcppToolChain) -> Result<Self, GpuErr> {
        use nvml_wrapper::error::NvmlError;

        // NVML still sees GPUs hidden from the CUDA runtime.
        if chain.backend_policy() == ComputeBackendConfig::Default
            && matches!(
                std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
                Ok("" | "-1")
            )
        {
            return Err(GpuErr::Absent(Self::unavailable(
                "CUDA_VISIBLE_DEVICES hides every GPU",
            )));
        }

        let nvml = match nvml_wrapper::Nvml::init() {
            Ok(nvml) => nvml,
            Err(
                e @ (NvmlError::LibloadingError(_)
                | NvmlError::LibraryNotFound
                | NvmlError::DriverNotLoaded),
            ) => {
                return Err(Self::no_visible_gpu(format!(
                    "NVML initialization failed: {e}"
                )));
            }
            Err(e) => {
                return Err(Self::unusable(format!(
                    "NVML initialization failed: {e}. Check nvidia-smi and restart or repair the NVIDIA driver."
                )));
            }
        };
        let count = nvml.device_count().map_err(|e| {
            Self::unusable(format!(
                "Could not count NVIDIA devices. Check the driver with nvidia-smi: {e}"
            ))
        })?;
        let mut newest = None;
        for index in 0..count {
            let device = nvml.device_by_index(index).map_err(|e| {
                Self::unusable(format!(
                    "Could not open NVIDIA device {index}. Check nvidia-smi: {e}"
                ))
            })?;
            let name = device.name().map_err(|e| {
                Self::unusable(format!(
                    "Could not identify NVIDIA device {index}. Check nvidia-smi: {e}"
                ))
            })?;
            let capability = device.cuda_compute_capability().map_err(|e| {
                Self::unusable(format!(
                    "Could not read the compute capability of {name}. Check nvidia-smi: {e}"
                ))
            })?;
            newest = newest.max(Some((capability.major, capability.minor, name)));
        }
        let Some((major, minor, name)) = newest else {
            return Err(Self::no_visible_gpu("NVML reported no devices".into()));
        };
        let driver = || {
            nvml.sys_driver_version()
                .unwrap_or_else(|e| format!("unknown ({e})"))
        };
        if major < 5 {
            return Err(Self::unusable(format!(
                "{name} (driver {}) has compute capability {major}.{minor}. Use a GPU with compute capability 5.0 or higher, or explicitly select CPU.",
                driver()
            )));
        }

        match chain.custom_bin_path.is_none().then_some(chain.mode) {
            None => return Ok(Self::LocalCuda),
            Some(LmcppBuildInstallMode::Build) => {
                if !Command::new("nvcc")
                    .arg("--version")
                    .output()
                    .is_ok_and(|out| out.status.success())
                {
                    return Err(Self::unusable(format!(
                        "Building for {name} requires nvcc. Install the CUDA toolkit and put nvcc on PATH, or use download mode."
                    )));
                }
                return Ok(Self::LocalCuda);
            }
            Some(LmcppBuildInstallMode::Download) => {}
        }

        let capability = (major, minor);
        let windows_rtx50 = cfg!(windows) && capability == (12, 0);
        let version = chain.cuda_version.unwrap_or(if windows_rtx50 {
            CudaVersion::V13
        } else {
            CudaVersion::V12
        });
        if version == CudaVersion::V12 && windows_rtx50 {
            return Err(Self::unusable(format!(
                "{name} (driver {}) needs the CUDA 13 server on Windows. Select CUDA 13 or omit --cuda-version.",
                driver()
            )));
        }
        if version == CudaVersion::V13 && capability < (7, 5) {
            return Err(Self::unusable(format!(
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
            Self::unusable(format!(
                "Could not read CUDA support for {name}. Check nvidia-smi: {e}"
            ))
        })?;
        if supported < minimum {
            return Err(Self::unusable(format!(
                "{name} has NVIDIA driver {}. Install driver {driver_to_install} or newer for CUDA {}.{} support.",
                driver(),
                minimum / 1000,
                minimum % 1000 / 10
            )));
        }
        Ok(Self::DownloadCuda(version))
    }

    fn no_visible_gpu(reason: String) -> GpuErr {
        match Self::nvidia_hardware() {
            Ok(None) => GpuErr::Absent(Self::unavailable(format!(
                "{reason}. No NVIDIA GPU detected. Check the hardware or select CPU."
            ))),
            Ok(Some(device)) => Self::unusable(format!(
                "{reason}, but the operating system reports {device}. Check nvidia-smi, repair or update the NVIDIA driver and restart if needed."
            )),
            Err(e) => Self::unusable(format!(
                "{reason}. Could not check for NVIDIA hardware: {e}. Check the driver with nvidia-smi or explicitly select CPU."
            )),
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

    fn unusable(reason: String) -> GpuErr {
        GpuErr::Unusable(Self::unavailable(reason))
    }

    fn unavailable(reason: impl Into<String>) -> LmcppError {
        LmcppError::BackendUnavailable {
            what: "CUDA",
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            reason: reason.into(),
        }
    }

    pub fn check_cuda_download(
        version: CudaVersion,
        outcome: &LmcppToolchainOutcome,
    ) -> LmcppResult<ServerCheck> {
        // Without the lock another installer may add the libraries during the probe.
        let incomplete = Self::needs_cuda_runtime(version, outcome.bin_dir())?;
        let e = match Self::DownloadCuda(version).check_devices(outcome.bin_path()) {
            Ok(devices) => return Ok(ServerCheck::Ready(devices)),
            Err(e) => e,
        };
        // The server reports an initialization failure only after loading the libraries.
        if incomplete
            && let LmcppError::BackendUnavailable { reason, .. } = &e
            && !reason.contains("failed to initialize CUDA")
        {
            return Ok(ServerCheck::MissingCudaRuntime(e));
        }
        Err(e)
    }

    fn needs_cuda_runtime(version: CudaVersion, bin_dir: &Path) -> LmcppResult<bool> {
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
}
