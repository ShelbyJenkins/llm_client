//! Lmcpp - Server backend selection
//! ================================
//!
//! Resolve the caller's policy before touching the cache. Only downloaded
//! CUDA servers have a release version and can receive runtime libraries.

#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
mod cuda;
#[cfg(all(
    feature = "vulkan",
    target_arch = "x86_64",
    any(windows, target_os = "linux")
))]
mod vulkan;

use std::path::Path;

use super::builder::*;
use crate::error::{LmcppError, LmcppResult};

/// Why a GPU backend can't be used, and so what automatic selection may do instead.
#[cfg(any(windows, target_os = "linux"))]
#[allow(dead_code)] // Not every backend uses all of them.
pub enum GpuErr {
    /// Nothing to run here. The CPU needs no explanation.
    Absent(LmcppError),
    /// No sign of a capable GPU, but the check can't rule it out. The CPU needs a warning.
    Doubtful(LmcppError),
    /// There is a GPU that should work. Never hide this behind the CPU.
    Unusable(LmcppError),
}

#[cfg(any(windows, target_os = "linux"))]
type GpuCheck = fn(&LmcppToolchain) -> Result<ServerBackend, GpuErr>;

#[cfg(any(windows, target_os = "linux"))]
impl From<GpuErr> for LmcppError {
    fn from(error: GpuErr) -> Self {
        match error {
            GpuErr::Absent(error) | GpuErr::Doubtful(error) | GpuErr::Unusable(error) => error,
        }
    }
}

#[derive(Clone, Copy)]
pub enum ServerBackend {
    #[cfg_attr(target_os = "macos", allow(dead_code))] // Used by recipe tests on macOS.
    Cpu,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    LocalCuda,
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    DownloadCuda(CudaVersion),
    #[cfg(all(
        feature = "vulkan",
        target_arch = "x86_64",
        any(windows, target_os = "linux")
    ))]
    Vulkan,
}

impl ServerBackend {
    /// The GPU backends for automatic selection, best first.
    #[cfg(any(windows, target_os = "linux"))]
    const AUTOMATIC: &[GpuCheck] = &[
        #[cfg(feature = "cuda")]
        Self::cuda,
        #[cfg(all(feature = "vulkan", target_arch = "x86_64"))]
        Self::vulkan,
    ];

    pub fn select<T>(
        chain: &LmcppToolchain,
        mut try_backend: impl FnMut(Self) -> LmcppResult<T>,
    ) -> LmcppResult<T> {
        use ComputeBackendConfig::*;

        match chain.compute_backend() {
            #[cfg(target_os = "macos")]
            Default => try_backend(Self::Metal),
            #[cfg(any(windows, target_os = "linux"))]
            Cpu => try_backend(Self::Cpu),
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            Cuda => try_backend(Self::cuda(chain)?),
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            Vulkan => try_backend(Self::Vulkan),
            #[cfg(any(windows, target_os = "linux"))]
            Default => {
                let custom = chain.custom_bin_path().is_some();
                let mut unusable = None;
                let mut warning = None;
                for check in Self::AUTOMATIC {
                    let error = match check(chain) {
                        Ok(backend) => {
                            let name = backend.compute_backend().to_string();
                            if let Some(error) = &unusable {
                                eprintln!("{error}\nTrying {name} instead.");
                            }
                            match try_backend(backend) {
                                // Only device unavailability permits a retry. Installation and process
                                // errors propagate.
                                Err(error @ LmcppError::BackendUnavailable { what, .. })
                                    if what == name =>
                                {
                                    GpuErr::Unusable(error)
                                }
                                result => return result,
                            }
                        }
                        Err(error) => error,
                    };
                    match error {
                        GpuErr::Absent(_) => {}
                        // A custom server may use the same GPU another way, for example with ROCm.
                        GpuErr::Unusable(
                            error @ LmcppError::BackendUnavailable { what: "Vulkan", .. },
                        ) if custom => warning = Some(error),
                        GpuErr::Unusable(error) if unusable.is_none() => unusable = Some(error),
                        GpuErr::Unusable(error) | GpuErr::Doubtful(error) => warning = Some(error),
                    }
                }
                if let Some(error) = unusable {
                    if let Some(warning) = warning {
                        crate::debug!("{warning}");
                    }
                    return Err(error);
                }
                if let Some(warning) = warning {
                    let fallback = if custom {
                        "Leaving device selection to the custom server."
                    } else {
                        "Using CPU instead."
                    };
                    eprintln!("{warning}\n{fallback}");
                }
                try_backend(Self::Cpu)
            }
        }
    }

    pub fn compute_backend(self) -> ComputeBackend {
        match self {
            Self::Cpu => ComputeBackend::Cpu,
            #[cfg(target_os = "macos")]
            Self::Metal => ComputeBackend::Metal,
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            Self::LocalCuda | Self::DownloadCuda(_) => ComputeBackend::Cuda,
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            Self::Vulkan => ComputeBackend::Vulkan,
        }
    }

    pub fn archive(self) -> LmcppResult<&'static str> {
        use std::env::consts::{ARCH, OS};
        match (OS, ARCH, self) {
            ("linux", "x86_64", Self::Cpu) => Ok("ubuntu-x64.tar.gz"),
            ("windows", "x86_64", Self::Cpu) => Ok("win-cpu-x64.zip"),
            #[cfg(target_os = "macos")]
            ("macos", "aarch64", Self::Metal) => Ok("macos-arm64.tar.gz"),
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            (_, "x86_64", Self::DownloadCuda(version)) => Ok(match (cfg!(windows), version) {
                (true, CudaVersion::V12) => "win-cuda-12.4-x64.zip",
                (true, CudaVersion::V13) => "win-cuda-13.5-x64.zip",
                (false, CudaVersion::V12) => "ubuntu-cuda-12.8-x64.tar.gz",
                (false, CudaVersion::V13) => "ubuntu-cuda-13.5-x64.tar.gz",
            }),
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            (_, _, Self::Vulkan) => Ok(if cfg!(windows) {
                "win-vulkan-x64.zip"
            } else {
                "ubuntu-vulkan-x64.tar.gz"
            }),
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

    pub fn check_installation(self, outcome: &LmcppToolchainOutcome) -> LmcppResult<ServerCheck> {
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        if let Self::DownloadCuda(version) = self {
            return Self::check_cuda_download(version, outcome);
        }
        self.check_devices(outcome.bin_path())
            .map(ServerCheck::Ready)
    }

    pub fn check_devices(self, server: &Path) -> LmcppResult<Vec<ServerDevice>> {
        Ok(self.check_listing(server, &mut None)?.0)
    }

    // A custom server can satisfy either GPU choice with a single --list-devices call.
    // Also tells whether the server may use devices of other backends.
    pub fn check_listing(
        self,
        _server: &Path,
        _listing: &mut Option<String>,
    ) -> LmcppResult<(Vec<ServerDevice>, bool)> {
        match self {
            Self::Cpu => Ok((Vec::new(), true)),
            #[cfg(target_os = "macos")]
            Self::Metal => Ok((Vec::new(), false)),
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            Self::LocalCuda | Self::DownloadCuda(_) => {
                Self::probe(_server, "CUDA", Self::CUDA_PROBE_HINT, _listing)
            }
            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            Self::Vulkan => Self::probe(_server, "Vulkan", Self::VULKAN_PROBE_HINT, _listing),
        }
    }

    #[cfg(all(
        any(windows, target_os = "linux"),
        any(feature = "cuda", all(feature = "vulkan", target_arch = "x86_64"))
    ))]
    fn probe(
        server: &Path,
        backend: &'static str,
        hint: &str,
        listing: &mut Option<String>,
    ) -> LmcppResult<(Vec<ServerDevice>, bool)> {
        let output = match listing {
            Some(output) => output,
            None => listing.insert(Self::list_devices(server, hint)?),
        };
        // --list-devices prints a heading followed by indented device rows or "(none)".
        let mut lines = output.lines();
        if !lines.any(|line| line.trim() == "Available devices:") {
            return Err(LmcppError::ServerLaunch(format!(
                "{} --list-devices returned no device listing. {hint}\n{output}",
                server.display()
            )));
        }
        let mut listed = false;
        let mut devices = Vec::new();
        let mut others = false;
        for row in lines.map_while(|line| line.strip_prefix(' ')) {
            let row = row.trim();
            if row == "(none)" {
                listed = true;
                break;
            }
            let Some((id, name)) = row.split_once(':') else {
                break;
            };
            let kind = id.trim_end_matches(|c: char| c.is_ascii_digit());
            if kind.is_empty() || id.contains(char::is_whitespace) || name.trim().is_empty() {
                continue;
            }
            listed = true;
            if kind != id && kind == backend {
                devices.push(ServerDevice {
                    id: id.to_owned(),
                    description: name.trim().to_owned(),
                });
            } else {
                others = true;
            }
        }
        if !devices.is_empty() {
            return Ok((devices, others));
        }
        if !listed {
            return Err(LmcppError::ServerLaunch(format!(
                "{} --list-devices returned an invalid device listing. {hint}\n{output}",
                server.display()
            )));
        }
        Err(LmcppError::BackendUnavailable {
            what: backend,
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            reason: format!(
                "{} --list-devices did not confirm a {backend} device. {hint}\n{output}",
                server.display()
            ),
        })
    }

    #[cfg(all(
        any(windows, target_os = "linux"),
        any(feature = "cuda", all(feature = "vulkan", target_arch = "x86_64"))
    ))]
    fn list_devices(server: &Path, hint: &str) -> LmcppResult<String> {
        #[cfg(windows)]
        use std::os::windows::process::CommandExt;
        use std::{
            process::{Command, Stdio},
            time::Duration,
        };

        use wait_timeout::ChildExt;
        #[cfg(windows)]
        use windows::Win32::System::Threading::CREATE_NO_WINDOW;

        use crate::server::process::output::OutputTail;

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
                "{} --list-devices {reason}.{cleanup} {hint}\n{}",
                server.display(),
                output.last_lines()
            )));
        };
        let output = output.last_lines();
        if !status.success() {
            return Err(LmcppError::ServerLaunch(format!(
                "{} --list-devices failed ({status}). {hint}\n{output}",
                server.display()
            )));
        }
        Ok(output)
    }
}

pub enum ServerCheck {
    Ready(Vec<ServerDevice>),
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    MissingCudaRuntime(LmcppError),
}
