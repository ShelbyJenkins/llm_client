//! lmcpp server launcher
//! =====================
//!
//! Use [`LmcppServerLauncher`] to prepare a binary and load a model in one call.
//! For repeated launches, prepare the binary once with [`LmcppToolchain::prepare`]
//! and call [`PreparedServer::load`] for each model.

use bon::Builder;

use crate::{
    LmcppServer,
    error::{LmcppError, LmcppResult},
    server::{
        handle::{LoadBudget, RequestTimeout, RetryDelay},
        ipc::{ServerClient, uds::UdsClient},
        toolchain::builder::{ComputeBackend, InstallStatus, LmcppToolchain, PreparedServer},
        types::{DeviceKind, ServerArgs, SplitMode},
    },
};

/// Settings for launching a local `llama-server` and waiting for the requested model.
///
/// Supply [`ServerArgs`] through [`Self::builder`]. Call `load()` on the builder
/// to start a server immediately, or `build()` to reuse the settings.
///
/// Concurrent launches can share the installation cache through cross-process
/// locks. Each server needs its own socket. Omitting `host` gives each launch
/// a fresh path in the temporary directory.
#[derive(Debug, Clone, Builder)]
#[non_exhaustive]
pub struct LmcppServerLauncher {
    /// Select a cached, downloaded, locally built or custom binary.
    #[builder(default = LmcppToolchain::default())]
    pub toolchain: LmcppToolchain,

    /// Local model and command-line settings for the child process.
    pub server_args: ServerArgs,

    /// Time for startup checks after spawning, 45 seconds by default.
    #[builder(default, into)]
    pub load_budget: LoadBudget,

    /// Delay between startup probes, 100 milliseconds by default.
    #[builder(default, into)]
    pub retry_delay: RetryDelay,

    /// Maximum wait for activity during a call, by default 180 seconds.
    #[builder(default, into)]
    pub request_timeout: RequestTimeout,

    /// Record inference calls made through the handle. Raw client calls and
    /// requests from other programs bypass this log. Off by default.
    pub request_log: Option<crate::RequestLog>,
}

impl<S> LmcppServerLauncherBuilder<S>
where
    S: lmcpp_server_launcher_builder::IsComplete,
{
    /// Build the settings and call [`LmcppServerLauncher::load`].
    pub fn load(self) -> LmcppResult<LmcppServer> {
        self.build().load()
    }
}

impl LmcppServerLauncher {
    /// Prepare the binary, spawn a new process and block until the model is ready.
    ///
    /// Checks the server settings and durations before preparing the toolchain.
    /// Each duration must be positive and fit the system clock. Installation
    /// and cleanup can take additional time outside the [`LoadBudget`].
    pub fn load(&self) -> LmcppResult<LmcppServer> {
        LmcppServer::validate_timing(
            self.load_budget,
            self.retry_delay,
            Some(self.request_timeout),
        )?;
        self.server_args.validate()?;
        let prepared = self.toolchain.prepare()?;
        crate::info!(
            "Toolchain:{}\nResult:{}",
            self.toolchain,
            prepared.outcome()
        );
        let mut server = prepared.load(
            self.server_args.clone(),
            self.load_budget,
            self.retry_delay,
            self.request_timeout,
        )?;
        if let Some(log) = &self.request_log {
            server.recording = Some(Box::new(crate::recording::Recording::new(
                log.clone(),
                prepared.outcome(),
                &self.server_args,
            )));
        }
        Ok(server)
    }
}

impl PreparedServer {
    /// Launch the selected binary without repeating installation or device discovery.
    ///
    /// Timing follows [`LmcppServerLauncher::load`]. If an explicit backend selects
    /// GPUs and offload is enabled, startup must confirm GPU weights in the memory report.
    pub fn load(
        &self,
        mut server_args: ServerArgs,
        load_budget: LoadBudget,
        retry_delay: RetryDelay,
        request_timeout: RequestTimeout,
    ) -> LmcppResult<LmcppServer> {
        LmcppServer::validate_timing(load_budget, retry_delay, Some(request_timeout))?;
        let outcome = self.outcome();
        let backend = outcome.compute_backend;
        let tensor = matches!(server_args.split_mode, Some(SplitMode::Tensor));
        let cpu_only = backend == ComputeBackend::Cpu
            && (self.explicit || outcome.status != InstallStatus::CustomBinPath);
        let selected = if cpu_only || !self.devices().is_empty() {
            self.select_devices(&mut server_args, tensor)?
        } else {
            // Metal and unrecognized custom backends handle device selection themselves.
            Vec::new()
        };
        let require_gpu =
            self.explicit && !selected.is_empty() && server_args.gpu_layers != Some(0);
        let client = UdsClient::new(
            &outcome.executable_name,
            server_args.host.as_deref(),
            request_timeout,
        )?;
        server_args.host = Some(client.host());

        let server = LmcppServer::new(
            outcome.bin_path().to_path_buf(),
            outcome.bin_dir().to_path_buf(),
            server_args,
            load_budget,
            retry_delay,
            Box::new(client),
        )?;

        let mut weights = server
            .memory()
            .into_iter()
            .flat_map(|m| &m.devices)
            .filter(|d| matches!(d.kind, DeviceKind::Gpu { .. }) && d.model > 0)
            .peekable();
        if require_gpu && weights.peek().is_none() {
            return Err(server.failed_start(LmcppError::ServerLaunch(format!(
                "Could not confirm model weights on {backend}. Check the server's memory report, selected devices and offload settings."
            ))));
        }
        for device in weights {
            let id = device.name.as_str();
            // The server can hide the individual GPU IDs in tensor mode, even on one GPU.
            let meta = tensor
                && !selected.is_empty()
                && (id.eq_ignore_ascii_case("Meta()")
                    || id.eq_ignore_ascii_case(&format!("Meta({})", selected.join(","))));
            if cpu_only
                || (!self.devices().is_empty()
                    && !selected.iter().any(|name| name.eq_ignore_ascii_case(id))
                    && !meta)
            {
                return Err(server.failed_start(LmcppError::ServerLaunch(format!(
                    "Unexpected model weights on {id} for {backend} with devices {selected:?}."
                ))));
            }
        }
        Ok(server)
    }

    fn select_devices(&self, args: &mut ServerArgs, tensor: bool) -> LmcppResult<Vec<&str>> {
        let backend = self.outcome().compute_backend;
        let Some(ids) = args.device.as_deref() else {
            let ids: Vec<_> = self.devices().iter().map(|d| d.id.as_str()).collect();
            // Pin the prepared backend if a custom server may have others. Don't do it otherwise:
            // llama.cpp only leaves out integrated GPUs if no device is given.
            if self.pin_devices || tensor {
                args.device = Some(if ids.is_empty() {
                    "none".into()
                } else {
                    ids.join(",")
                });
            }
            return Ok(ids);
        };
        let mut selected = Vec::new();
        if ids != "none" {
            for id in ids.split(',') {
                let Some(device) = self
                    .devices()
                    .iter()
                    .find(|d| d.id.eq_ignore_ascii_case(id))
                else {
                    return Err(LmcppError::InvalidConfig {
                        field: "device",
                        reason: format!(
                            "{id:?} is unavailable for {backend}. Check llama-server --list-devices or use none for CPU."
                        ),
                    });
                };
                if selected.contains(&device.id.as_str()) {
                    return Err(LmcppError::InvalidConfig {
                        field: "device",
                        reason: format!("device {id} was selected more than once"),
                    });
                }
                selected.push(device.id.as_str());
            }
        }
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {

    use crate::*;

    #[test]
    #[ignore]
    fn launch_example() -> LmcppResult<()> {
        let server = LmcppServerLauncher::builder()
            .server_args(ServerArgs::builder().default_model()?.build())
            .load()?;

        let res = server.completion(
            CompletionRequest::builder()
                .prompt("Tell me a joke about Rust.")
                .n_predict(128),
        )?;
        println!("Completion response: {:#?}", res.content);
        Ok(())
    }
}
