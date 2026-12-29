//! Server – Handle
//! ==============
//!
//! Runtime handle for a **llama.cpp** server process started by this crate.  
//! The handle owns the child process and exposes a typed client so the rest of
//! the crate can talk to the model without caring how it was launched.
//!
//! ## Core ideas
//! * **Process isolation** – the server lives in a separate process, keeping
//!   crashes and memory leaks away from the host application.
//! * **Deterministic boot** – we distinguish _loading_, _running_ and
//!   _unhealthy/offline_ states and fail fast when the wrong model is seen.
//! * **Time budgets** – callers choose how patient to be for model loading and
//!   individual polling retries.
//!
//! Dropping [`LmcppServer`] stops the external process automatically.

use std::{
    path::PathBuf,
    thread::sleep,
    time::{Duration, Instant},
};

use crate::{
    error::{LmcppError, LmcppResult},
    server::{
        ipc::{ResponseStream, ServerClient, error::ClientError},
        process::{ProcessError, guard::ServerProcessGuard},
        types::{memory::ModelMemory, start_args::ServerArgs},
    },
};

/// Observable state of a llama.cpp server obtained via `/health` and `/props`.
#[derive(PartialEq, Debug)]
pub enum ServerStatus {
    /// Model is ready to serve requests.  
    /// Inner string = model filename, lower‑cased.
    RunningModel(String),
    /// HTTP 503: the server is still mapping weights into memory.
    Loading,
    /// Unreachable or fatally mis‑configured server.  
    /// Contains a human‑readable diagnostic message.
    ErrorOrOffline(String),
}

/// Time available after spawning for health, model, web UI and memory checks.
/// A late memory report leaves `memory` empty. Explicit GPU offload still
/// requires confirmation that the weights reached the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct LoadBudget(pub std::time::Duration);

impl Default for LoadBudget {
    fn default() -> Self {
        LoadBudget(Duration::from_secs(45))
    }
}

impl From<std::time::Duration> for LoadBudget {
    fn from(value: std::time::Duration) -> Self {
        LoadBudget(value)
    }
}

/// Back‑off applied between repeated health probes during start‑up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RetryDelay(pub std::time::Duration);

impl Default for RetryDelay {
    fn default() -> Self {
        RetryDelay(Duration::from_millis(100))
    }
}

impl From<std::time::Duration> for RetryDelay {
    fn from(value: std::time::Duration) -> Self {
        RetryDelay(value)
    }
}

/// Longest wait for a sign of life from the server during a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RequestTimeout(pub std::time::Duration);

impl Default for RequestTimeout {
    fn default() -> Self {
        RequestTimeout(Duration::from_secs(180))
    }
}

impl From<std::time::Duration> for RequestTimeout {
    fn from(value: std::time::Duration) -> Self {
        RequestTimeout(value)
    }
}

/// Handle representing a live llama.cpp server process.
///
/// *Owns* a [`ServerProcessGuard`] to shut the process down and a boxed
/// [`ServerClient`] to talk to it.
///
/// # Equality & Hashing
/// Two handles compare equal when they have the same launch ID and model name.
#[derive(Debug)]
pub struct LmcppServer {
    /// Guarantees the external process is killed when the handle is dropped.
    pub guard: ServerProcessGuard,
    /// Low‑level client bound to the server’s socket.
    pub client: Box<dyn ServerClient>,
    /// Model filename the caller expects to be loaded.
    pub model_name: String,
    /// Where the model weights are stored. `None` if the server didn't provide
    /// a readable report within the remaining load budget.
    pub memory: Option<ModelMemory>,
    pub(crate) recording: Option<Box<crate::recording::Recording>>,
}

impl LmcppServer {
    /// Spawn a new llama.cpp server and wait
    /// until the desired model is fully loaded.
    ///
    /// * `bin_path` / `bin_dir` – absolute path to the executable and its
    ///   directory.
    /// * `server_args` – command‑line arguments of the server.
    /// * `load_budget` – time‑limit for model *loading* after the binary runs.
    /// * `retry_delay` – interval between `/health` polls.
    /// * `client` – client of the socket the server will listen on.
    ///
    /// # Errors
    /// * [`LmcppError::InvalidConfig`] for malformed model specs.
    /// * [`LmcppError::ServerLaunch`] if the server fails to start the correct
    ///   model within the given budget.
    pub fn new(
        bin_path: PathBuf,
        bin_dir: PathBuf,
        mut server_args: ServerArgs,
        load_budget: LoadBudget,
        retry_delay: RetryDelay,
        client: Box<dyn ServerClient>,
    ) -> LmcppResult<Self> {
        if server_args.host.as_deref() != Some(client.host().as_str()) {
            return Err(LmcppError::InvalidConfig {
                field: "host",
                reason: "server and client must use the same endpoint".into(),
            });
        }

        let path = &server_args.model.0;
        let model_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .ok_or_else(|| LmcppError::InvalidConfig {
                field: "model",
                reason: format!("Model path `{}` has no UTF-8 filename", path.display()),
            })?;

        // The server splits the alias at commas.
        server_args
            .alias
            .get_or_insert_with(|| model_name.replace(',', "_"));

        // On Windows llama-server enables address reuse. Check the address here and keep
        // competing lmcpp launches out until the child is ready. Elsewhere it refuses an
        // occupied address itself, and on macOS a server that another thread starts during
        // the check could inherit the listener and keep the port.
        #[cfg(windows)]
        let _http_launch = server_args
            .http
            .map(|http| Self::reserve_http_launch((http.ip, http.port.get()).into()))
            .transpose()?;

        // Probing before socket reservation could bind this client to the previous server.
        if !client.host().ends_with(".sock")
            && matches!(
                Self::server_status(
                    client.as_ref(),
                    Duration::ZERO,
                    Duration::from_millis(500),
                    retry_delay.0
                ),
                ServerStatus::Loading | ServerStatus::RunningModel(_)
            )
        {
            return Err(ProcessError::EndpointInUse {
                host: client.host(),
            }
            .into());
        }

        let mut server = Self {
            guard: ServerProcessGuard::new(&bin_path, &bin_dir, &server_args)?,
            client,
            model_name,
            memory: None,
            recording: None,
        };
        let started = server
            .start_up_loop(load_budget, retry_delay)
            .and_then(|deadline| {
                let remaining = || deadline.saturating_duration_since(Instant::now());
                if server_args.http.is_some_and(|http| http.web_ui) {
                    Self::check_web_ui(server.client.as_ref(), remaining())?;
                }
                match Self::model_memory(server.client.as_ref(), remaining()) {
                    Err(LmcppError::Client(ClientError::Timeout(_))) => Ok(None),
                    result => result,
                }
            });
        match started {
            Ok(memory) => server.memory = memory,
            Err(error) => return Err(server.failed_start(error)),
        }
        crate::trace!("Started LmcppServer: {server}");
        Ok(server)
    }

    pub(in crate::server) fn failed_start(&self, mut error: LmcppError) -> LmcppError {
        let cleanup = self.stop();
        if let LmcppError::ServerLaunch(reason) = &mut error {
            if let Err(e) = cleanup {
                reason.push_str(&format!("\nServer cleanup also failed: {e}"));
            }
            reason.push_str("\nThe end of the server's log:\n");
            reason.push_str(&self.guard.last_output());
        } else if let Err(e) = cleanup {
            crate::error!("Server cleanup also failed: {e}");
        }
        error
    }

    #[cfg(windows)]
    fn reserve_http_launch(
        address: std::net::SocketAddr,
    ) -> LmcppResult<std::os::windows::io::OwnedHandle> {
        use std::{
            net::TcpListener,
            os::windows::io::{FromRawHandle, OwnedHandle},
        };

        use windows::{
            Win32::{
                Foundation::{ERROR_ALREADY_EXISTS, GetLastError},
                System::Threading::CreateMutexW,
            },
            core::HSTRING,
        };

        // Only the existence of the named object matters. Its last handle releases the name.
        let name = HSTRING::from(format!(r"Global\lmcpp-http-{address}"));
        // SAFETY: name stays alive through the call. The returned handle is uniquely owned.
        let (reservation, exists) = unsafe {
            let handle = CreateMutexW(None, false, &name).map_err(|e| {
                LmcppError::ServerLaunch(format!("Cannot reserve HTTP address {address}: {e}"))
            })?;
            let exists = GetLastError() == ERROR_ALREADY_EXISTS;
            (OwnedHandle::from_raw_handle(handle.0), exists)
        };
        if exists {
            return Err(LmcppError::ServerLaunch(format!(
                "HTTP address {address} is already in use"
            )));
        }
        TcpListener::bind(address).map_err(|e| {
            LmcppError::ServerLaunch(if e.kind() == std::io::ErrorKind::AddrInUse {
                format!("HTTP address {address} is already in use")
            } else {
                format!("Cannot bind HTTP address {address}: {e}")
            })
        })?;
        Ok(reservation)
    }

    /// Low‑level polling loop used by [`LmcppServer::new`]; returns once the
    /// server is **healthy and running the expected model** or a hard error
    /// occurs.
    fn start_up_loop(
        &mut self,
        load_budget: LoadBudget,
        retry_delay: RetryDelay,
    ) -> LmcppResult<Instant> {
        let client = self.client.as_ref();
        let guard = &mut self.guard;
        let model_name = &self.model_name;
        let overall_budget = load_budget.0;
        let retry_delay = retry_delay.0;
        let deadline = Instant::now().checked_add(overall_budget).ok_or_else(|| {
            LmcppError::InvalidConfig {
                field: "load_budget",
                reason: "load budget exceeds the system clock range".into(),
            }
        })?;
        let remaining = || deadline.saturating_duration_since(Instant::now());
        let mut recorded = false;
        while Instant::now() < deadline {
            let status = Self::probe_status(
                client,
                Duration::ZERO,
                || remaining().min(Duration::from_secs(3)),
                retry_delay,
            );
            if let Some(exit) = guard.exit_status()? {
                return Err(LmcppError::ServerLaunch(format!(
                    "Server failed to start ({exit})"
                )));
            }
            if !recorded && let Some(id) = client.socket_id() {
                guard.record_socket(id)?;
                recorded = true;
            }
            match status {
                ServerStatus::RunningModel(running_model_name)
                    if model_ids_match(&running_model_name, model_name) =>
                {
                    return Ok(deadline);
                }

                ServerStatus::RunningModel(other) => {
                    return Err(LmcppError::ServerLaunch(format!(
                        "Server started with wrong model. Expected {}, got {}",
                        model_name, other
                    )));
                }

                // The socket may open late while Metal compiles shaders.
                ServerStatus::Loading | ServerStatus::ErrorOrOffline(_) => (),
            }
            sleep(retry_delay.min(remaining()));
        }
        Err(LmcppError::ServerLaunch(format!(
            "Timed out after {overall_budget:?} waiting for model to load"
        )))
    }

    fn check_web_ui(client: &dyn ServerClient, budget: Duration) -> LmcppResult<()> {
        match client.get_raw_within("/", budget) {
            Err(ClientError::Remote { code: 404, .. }) => Err(LmcppError::ServerLaunch(
                "This server doesn't include the web UI. Downloaded servers do, servers that lmcpp builds itself don't."
                    .into(),
            )),
            // Mostly 415, because lmcpp doesn't ask for gzip.
            Ok(_) | Err(ClientError::Remote { .. }) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// The server repeats its last event to a new client, and only the one after loading says
    /// where the model is. It notices up to a second later that the client has left, and only
    /// then can it stop.
    fn model_memory(
        client: &dyn ServerClient,
        budget: Duration,
    ) -> LmcppResult<Option<ModelMemory>> {
        let events = match client.get_lines_within("/models/sse", budget) {
            Ok(None) | Err(ClientError::Remote { code: 404, .. }) => return Ok(None),
            Ok(Some(lines)) => ResponseStream::<serde_json::Value>::new(lines),
            Err(e) => return Err(e.into()),
        };
        for event in events {
            let mut event = event?;
            let Some(data) = event.get_mut("data") else {
                return Ok(None);
            };
            if data["status"] != "loading" {
                // A report lmcpp can't read doesn't stop the launch.
                return Ok(data
                    .get_mut("memory")
                    .and_then(|memory| serde_json::from_value(memory.take()).ok()));
            }
        }
        Ok(None)
    }

    /// Stop the process and release its socket before returning.
    /// Further requests through this handle fail even if another server reuses the path.
    ///
    /// A busy writer defers registration cleanup. The first stop can wait for disk I/O
    /// or internal database synchronization. Drop only shuts down the child and socket.
    pub fn stop(&self) -> LmcppResult<()> {
        let claim = self.guard.terminate()?;
        // Keep recovery evidence if the socket could not be released.
        self.client.stop()?;
        if let Some(claim) = claim {
            claim.release()?;
        }
        Ok(())
    }

    /// Probe translating the current `/health` + `/props` responses
    /// into a [`ServerStatus`] value.
    pub fn status(&self) -> ServerStatus {
        Self::server_status(
            self.client.as_ref(),
            Duration::from_millis(1000),
            Duration::from_millis(100),
            Duration::from_millis(100),
        )
    }

    /// Probe `/health` and `/props` with retries until `total_budget`
    /// is exhausted. An answer always gets at least `answer_time`.
    ///
    /// Returns a [`ServerStatus`] snapshot.
    pub fn server_status(
        client: &dyn ServerClient,
        total_budget: Duration,
        answer_time: Duration,
        retry_delay: Duration,
    ) -> ServerStatus {
        Self::probe_status(client, total_budget, || answer_time, retry_delay)
    }

    fn probe_status(
        client: &dyn ServerClient,
        total_budget: Duration,
        answer_time: impl Fn() -> Duration,
        retry_delay: Duration,
    ) -> ServerStatus {
        /// Nothing else, so that a setting lmcpp can't read doesn't stop the launch.
        #[derive(serde::Deserialize)]
        struct Props {
            model_path: Option<PathBuf>,
        }

        debug_assert!(
            retry_delay > Duration::ZERO,
            "Retry delay must be greater than zero"
        );
        let retry_delay = retry_delay.min(total_budget);
        let Some(deadline) = Instant::now().checked_add(total_budget) else {
            return ServerStatus::ErrorOrOffline(
                "Status budget exceeds the system clock range".into(),
            );
        };
        let time_left = || {
            deadline
                .saturating_duration_since(Instant::now())
                .max(answer_time())
        };
        loop {
            match client.get_raw_within("/health", time_left()) {
                // ── 200 OK ────────────────────────────────────────────────────────
                Ok(_) => break,
                Err(e) => {
                    if let ClientError::Remote { code: 503, .. } = &e {
                        return ServerStatus::Loading;
                    }
                    if Instant::now() >= deadline {
                        return ServerStatus::ErrorOrOffline(format!(
                            "Health check failed after {:?}: {e:?}",
                            total_budget
                        ));
                    }
                    crate::trace!("Health check failed, retrying in {retry_delay:?}");
                    sleep(retry_delay);
                }
            }
        }
        loop {
            // single-shot probe; no internal loop
            let props = client
                .get_raw_within("/props", time_left())
                .and_then(|body| Ok(serde_json::from_slice::<Props>(&body)?));
            match props {
                Ok(props) => {
                    let path = match &props.model_path {
                        Some(p) => p,
                        None => {
                            return ServerStatus::ErrorOrOffline(
                                "No model path in /props response".to_string(),
                            );
                        }
                    };
                    let file_osstr = match path.file_name() {
                        Some(f) => f,
                        None => {
                            return ServerStatus::ErrorOrOffline(format!(
                                "Model path `{}` has no filename component",
                                path.display()
                            ));
                        }
                    };

                    let file_str = match file_osstr.to_str() {
                        Some(s) => s,
                        None => {
                            return ServerStatus::ErrorOrOffline(format!(
                                "Model path `{}` is not valid UTF-8",
                                path.display()
                            ));
                        }
                    };

                    let model_name = file_str.to_ascii_lowercase();

                    return ServerStatus::RunningModel(model_name);
                }
                // any error: retry if time remains
                Err(e) => {
                    if Instant::now() >= deadline {
                        return ServerStatus::ErrorOrOffline(format!(
                            "Health check failed after {:?}: {e:?}",
                            total_budget
                        ));
                    }
                    crate::trace!("Model properties unavailable, retrying in {retry_delay:?}");
                    sleep(retry_delay);
                }
            }
        }
    }

    /// The PID assigned at launch, even after `stop()`. The OS may reuse it.
    pub fn pid(&self) -> u32 {
        self.guard.pid()
    }

    #[cfg(test)]
    pub fn dummy() -> Self {
        Self {
            guard: ServerProcessGuard::dummy(),
            client: Box::new(super::ipc::uds::UdsClient::dummy()),
            model_name: "dummy_model".into(),
            memory: None,
            recording: None,
        }
    }
}

impl Drop for LmcppServer {
    fn drop(&mut self) {
        // Never call stop() here. The database may be unavailable.
        if self.guard.terminate().is_ok()
            && let Err(e) = self.client.stop()
        {
            crate::error!("Failed to release server socket: {e}");
        }
    }
}

impl PartialEq for LmcppServer {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.guard.launch_id() == other.guard.launch_id() && self.model_name == other.model_name
    }
}

impl Eq for LmcppServer {}

impl std::hash::Hash for LmcppServer {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.guard.launch_id().hash(state);
        self.model_name.hash(state);
    }
}

impl std::fmt::Display for LmcppServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "LmcppServer {{ {}, model: {} }}",
            self.client, self.model_name
        )
    }
}

/// Decide whether two user‑supplied model identifiers refer to the **same**
/// model file.
///
/// The comparison is tolerant to:
/// * differing case (`Gemma-2B` vs `gemma-2b`);
/// * inserted/removed “gguf” tokens;
/// * different non‑alphanumeric separators (`-`, `_`, `:`);
/// * presence/absence of the final extension (`.gguf`, `.gguf:q4_k_m` …).
///
/// After canonicalisation the function:
/// * returns `true` on exact equality, **or**
/// * performs a longest‑common‑substring check and returns `true` when at
///   least 75 % of the **shorter** canonical string matches.
///
/// Intended for noisy inputs coming from CLIs or remote APIs.
pub fn model_ids_match(a: &str, b: &str) -> bool {
    debug_assert!(
        !a.is_empty() && !b.is_empty(),
        "Model identifiers must not be empty"
    );
    // --- canonicalise ------------------------------------------------------
    let canonicalise = |s: &str| {
        let stem = s.rsplit_once('.').map_or(s, |(prefix, _)| prefix);

        let mut out = String::with_capacity(stem.len());
        let mut last_us = false; // previous char was '_'
        for ch in stem.chars().map(|c| c.to_ascii_lowercase()) {
            // skip “gguf”
            if out.ends_with("ggu") && ch == 'f' {
                out.truncate(out.len() - 3); // drop the preceding "ggu"
                last_us = out.ends_with('_');
                continue;
            }

            let mapped = if ch.is_ascii_alphanumeric() { ch } else { '_' };
            if mapped == '_' && last_us {
                continue; // collapse duplicates
            }
            last_us = mapped == '_';
            out.push(mapped);
        }
        // trim leading/trailing '_'
        out.trim_matches('_').to_string()
    };

    let ca = canonicalise(a);
    let cb = canonicalise(b);
    if ca == cb {
        return true;
    }

    // --- approximate match (≥ 75 % LCS) ------------------------------------
    let (short, long) = if ca.len() <= cb.len() {
        (&ca, &cb)
    } else {
        (&cb, &ca)
    };
    let min_match = (short.len() * 75).div_ceil(100);

    // O(n²) scan – fine for short identifiers
    for len in (min_match..=short.len()).rev() {
        for i in 0..=short.len() - len {
            if long.contains(&short[i..i + len]) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::hash::Hasher;

    use super::*;

    // ──────────────────────────────────────────────────────────────────────
    //   model_ids_match – table‑driven
    // ──────────────────────────────────────────────────────────────────────
    #[test]
    fn model_ids_match_cases() {
        let cases = [
            ("Gemma-3B-It-Q4_K_M.gguf", "gemma_3b_it_q4-k-m", true),
            (
                "google_gemma-3-1b-it-qat-GGUF:q4_k_m",
                "google_gemma-3-1b-it-qat-Q4_K_M.gguf",
                true,
            ),
            ("alpaca.gguf", "gemma_3b.gguf", false),
            (
                "Llama-3-8B-Instruct:q4_k_m",
                "llama-3_8b-instruct.Q4_K_M.gguf",
                true,
            ),
            ("Llama-3-8B-Instruct", "llama-3-8b-instruct.gguf", true),
            (
                "Mixtral-8x22B-Instruct-v0.1:q4_k_m",
                "mixtral-8x22b-instruct-v0_1.Q4_K_M.gguf",
                true,
            ),
            (
                "Mixtral-8x22B-Instruct-v0.1",
                "mixtral-8x22b-instruct-v0_1.Q4_K_M.gguf",
                true,
            ),
            (
                "Qwen2-72B-Instruct:q4_k_m",
                "qwen2-72b-instruct.q4_k_m.GGUF",
                true,
            ),
            (
                "Phi-3-mini-4k-instruct",
                "phi-3-mini-4k-instruct.Q8_0.gguf",
                true,
            ),
            (
                "Llama-3-8B-Instruct",
                "mixtral-8x22b-instruct-v0_1.Q4_K_M.gguf",
                false,
            ),
        ];
        for (a, b, expect) in cases {
            assert_eq!(model_ids_match(a, b), expect, "({a}, {b})");
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // PartialEq / Hash semantics
    // ──────────────────────────────────────────────────────────────────────
    #[test]
    fn lmcpp_server_inequality_and_hash() {
        use std::collections::hash_map::DefaultHasher;

        let a = LmcppServer::dummy();
        let mut b = LmcppServer::dummy();
        b.model_name = "different".into();

        assert_ne!(a, b);

        let mut h1 = DefaultHasher::new();
        let mut h2 = DefaultHasher::new();
        std::hash::Hash::hash(&a, &mut h1);
        std::hash::Hash::hash(&b, &mut h2);
        assert_ne!(h1.finish(), h2.finish());
    }
}
