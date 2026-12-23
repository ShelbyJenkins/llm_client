//! Server – Builder
//! =================
//!
//! High‑level entry‑point that orchestrates the
//! **compile → spawn → connect → handle** lifecycle of a `llama.cpp` server.
//! For complete semantics see [`LmcppServerLauncher`].

use bon::Builder;

use crate::{
    LmcppServer,
    error::{LmcppError, LmcppResult},
    server::{
        handle::{LoadBudget, RequestTimeout, RetryDelay},
        ipc::{ServerClient, uds::UdsClient},
        toolchain::builder::LmcppToolChain,
        types::start_args::ServerArgs,
    },
};

/// Fluent one‑shot *builder & bootstrapper* that
///
/// 1. **Builds / validates** a `llama‑server` binary through [`LmcppToolChain`].  
/// 2. **Picks the Unix socket**: `host`, or a new one in the temp directory.  
/// 3. **Spawns or attaches** to the process and blocks until the model
///    reaches the `RunningModel` state, mirroring the server’s internal
///    state‑machine (`Loading` → `RunningModel` → `ErrorOrOffline`).
///
/// ### Deterministic budgets
/// * **`LoadBudget`**     – max time to map weights & build a KV‑cache.  
/// * **`RetryDelay`**     – polling cadence for `/health` & `/props`.  
/// * **`RequestTimeout`** – longest wait for the server during a call.
///
/// ### Concurrency & safety
/// [`LmcppToolChain::run`] uses **cross‑process locks** on the cache
/// directory, so multiple threads—or even distinct programs—may call
/// [`load`](Self::load) concurrently without corrupting the build cache.
///
/// ### Related modules
/// * **Server – Handle** – runtime health & state semantics.  
/// * **Server Types**    – CLI surface forwarded through [`ServerArgs`].  
/// * **Tool‑chain**      – binary discovery, build, and install logic.  
#[derive(Debug, Clone, Builder)]
pub struct LmcppServerLauncher {
    /// Tool‑chain that guarantees a valid `llama‑server` binary
    /// (builds, installs, or re‑uses a cached one).
    #[builder(default = LmcppToolChain::default())]
    pub toolchain: LmcppToolChain,

    /// Strongly‑typed CLI configuration forwarded verbatim to the server
    /// process (e.g. `model`, `host`).
    pub server_args: ServerArgs,

    /// Upper bound on time spent mapping model weights and creating the
    /// KV‑cache (mirrors the `Loading` → `RunningModel` transition).
    #[builder(default, into)]
    pub load_budget: LoadBudget,

    /// Polling interval for health probes while waiting for the model to
    /// become ready.
    #[builder(default, into)]
    pub retry_delay: RetryDelay,

    /// How long a call may go without a sign of life from the server, by default 180
    /// seconds. A reply that isn't streamed has to be complete within that time.
    #[builder(default, into)]
    pub request_timeout: RequestTimeout,
}

impl<S> LmcppServerLauncherBuilder<S>
where
    S: lmcpp_server_launcher_builder::IsComplete,
{
    /// Compile (or reuse) the binary, spawn / attach,
    /// and block until the model is healthy.  
    /// Returns a fully‑initialised [`LmcppServer`] handle.
    pub fn load(self) -> LmcppResult<LmcppServer> {
        self.build().load()
    }
}

impl LmcppServerLauncher {
    /// Compile (or reuse) the binary, spawn / attach,
    /// and block until the model is healthy.  
    /// Returns a fully‑initialised [`LmcppServer`] handle.
    pub fn load(&self) -> LmcppResult<LmcppServer> {
        let toolchain_result = self.toolchain.run()?;
        let msg = format!("Toolchain:{}\nResult:{}", self.toolchain, toolchain_result,);
        if toolchain_result.error.is_some() || toolchain_result.bin_path().is_none() {
            eprintln!("{msg}");
            crate::error!(msg);
            return Err(LmcppError::BuildFailed(msg));
        }

        let bin_path = match toolchain_result.bin_path() {
            Some(path) => path.to_path_buf(),
            None => {
                eprintln!("{msg}");
                crate::error!(msg);
                return Err(LmcppError::BuildFailed(
                    "Toolchain did not produce a binary path".to_string(),
                ));
            }
        };
        let bin_dir = match toolchain_result.bin_dir() {
            Some(path) => path.to_path_buf(),
            None => {
                eprintln!("{msg}");
                crate::error!(msg);
                return Err(LmcppError::BuildFailed(
                    "Toolchain did not produce a binary directory".to_string(),
                ));
            }
        };
        println!("{msg}");
        crate::info!(msg);
        let executable_name = toolchain_result.executable_name.clone();

        let mut server_args = self.server_args.clone();
        let client = UdsClient::new(
            &executable_name,
            server_args.host.as_deref(),
            self.request_timeout,
        )?;
        server_args.host = Some(client.host());

        LmcppServer::new(
            bin_path,
            bin_dir,
            server_args,
            self.load_budget.clone(),
            self.retry_delay.clone(),
            Box::new(client),
        )
    }
}

#[cfg(test)]
mod tests {

    use crate::*;

    #[test]
    #[ignore]
    fn gpt_oss_demo() -> LmcppResult<()> {
        // We need gpt-oss-20b to run this test.
        let server = LmcppServerLauncher::builder()
            .server_args(
                ServerArgs::builder()
                    .default_model()?
                    .reasoning_format(ReasoningFormat::None)
                    .build(),
            )
            .load()?;

        let res = server.completion(
            CompletionRequest::builder()
                .prompt("Tell me a joke about Rust.")
                .n_predict(256),
        )?;
        let content = res.content.unwrap();
        assert!(
            content.contains("Rust is like a well-typed joke: it takes a while to get it, but when you do, it's solid!"),
            "Expected funny, got: {content}"
        );
        server.stop()?;
        Ok(())
    }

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
