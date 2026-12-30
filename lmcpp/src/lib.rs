//! # lmcpp
//!
//! Run [llama.cpp's `llama-server`](https://github.com/ggml-org/llama.cpp/tree/b13805/tools/server) from Rust.
//! Pass a local GGUF file to [`ServerArgs::builder`]. On the first launch,
//! [`LmcppServerLauncher`] selects a backend and caches the server binary.
//! Later launches reuse it. The default download is
//! [llama.cpp nightly b13805](https://github.com/ggml-org/llama.cpp/releases/tag/b13805).
//! To pin another release, use `LmcppToolchain::builder().repo_tag("b13368")`
//! or pass `--repo-tag b13368` to the CLI.
//!
//! [Website](https://shelbyjenkins.github.io/llm_client/) |
//! [API reference](https://docs.rs/lmcpp/0.2.0/lmcpp/) |
//! [Upgrading from 0.1](#upgrading-from-01) |
//! [crates.io](https://crates.io/crates/lmcpp) |
//! [GitHub](https://github.com/ShelbyJenkins/llm_client)
//!
//! ## Quick start
//!
//! Building lmcpp requires Rust 1.92 or newer and a C compiler. The default build
//! supports CPU, CUDA and Vulkan on x64 Windows and Linux, and Metal on Apple silicon.
//! If your application stores data with `rkyv` 0.8, read [Compatibility](#compatibility)
//! before adding lmcpp.
//!
//! ```sh
//! cargo add lmcpp@0.2
//! ```
//!
//! Replace the model path with a GGUF file on your computer.
//!
//! ```rust,no_run
//! use lmcpp::*;
//!
//! fn main() -> LmcppResult<()> {
//!     run().and(lmcpp::shutdown())
//! }
//!
//! fn run() -> LmcppResult<()> {
//!     let args = ServerArgs::builder()
//!         .model("/path/to/model.gguf")?
//!         .build();
//!     let server = LmcppServerLauncher::builder()
//!         .server_args(args)
//!         .load()?;
//!
//!     let reply = server.completion(
//!         CompletionRequest::builder()
//!             .prompt("Three facts about Rust:\n1.")
//!             .n_predict(64),
//!     );
//!     let stopped = server.stop();
//!
//!     if let Some(text) = reply?.content {
//!         println!("{text}");
//!     }
//!     stopped
//! }
//! ```
//!
//! Call [`stop()`](LmcppServer::stop) on each server, then [`lmcpp::shutdown()`](shutdown)
//! once at application exit. The example stops the child even if the request
//! fails. Passing `shutdown()` to `Result::and` runs it on either outcome and
//! preserves the first error.
//!
//! Dropping a server terminates the child and defers registration cleanup.
//! After a crash, lmcpp can reclaim a fixed socket if it recorded the socket's
//! identity. Otherwise it reports the path. Check that no listener owns the
//! socket before removing it.
//!
//! ## Command-line tools
//!
//! Install both tools and start a server with your own model. Press Ctrl-C to stop it.
//!
//! ```sh
//! cargo install lmcpp --version 0.2.0 --locked
//! lmcpp-server-cli -m /path/to/model.gguf
//! ```
//!
//! The server CLI prints the socket path and waits for Ctrl-C or server exit.
//! `lmcpp-server-cli pids` lists server processes. `lmcpp-toolchain-cli` installs,
//! validates and removes cached binaries. Set `LLAMA_CPP_INSTALL_DIR` to share a
//! custom cache location between Rust and both tools. Use the Rust launcher to
//! record requests and the CLI to [report on an existing log](#per-model-reports).
//!
//! ## Talking to the server
//!
//! [`LmcppServer`] uses a Unix-domain socket, including on Windows. Each server
//! gets its own socket by default. Configure [`HttpAccess`] with
//! `ServerArgs::builder().http(...)` if another program needs a TCP port.
//! HTTP defaults to loopback and has no API key.
//!
//! All launcher durations must be positive. The default `load_budget` starts
//! after spawning and allows 45 seconds for startup. The server CLI uses 120
//! seconds. `request_timeout` limits inactivity during a call to 180 seconds by
//! default. Use [`status()`](LmcppServer::status) to probe `/health` and `/props`.
//!
//! ### Streaming
//!
//! Pass a completion builder directly or call `.build()` to reuse a request by
//! reference. Opening a [`ResponseStream`] and reading each piece can both fail.
//! Dropping the stream closes the connection.
//!
//! ```rust,no_run
//! use lmcpp::{CompletionRequest, LmcppResult, LmcppServer};
//!
//! fn stream(server: &LmcppServer) -> LmcppResult<()> {
//!     let request = CompletionRequest::builder().prompt("Once upon a time").n_predict(64);
//!     for piece in server.completion_stream(request)? {
//!         if let Some(text) = piece?.content {
//!             print!("{text}");
//!         }
//!     }
//!     Ok(())
//! }
//! ```
//!
//! For multiple answers, pass a `NonZeroU32` to [`completions_stream()`](LmcppServer::completions_stream).
//! The pieces can interleave. Group them by `index`. The answer count cannot
//! exceed the server's parallel slots.
//!
//! ### Endpoints
//!
//! See the [endpoint reference](https://docs.rs/lmcpp/0.2.0/lmcpp/client/#endpoints)
//! for routes, request types and results. Native methods such as `completion`
//! accept typed requests. OpenAI-compatible chat and Anthropic messages accept
//! `&serde_json::Value`.
//!
//! Set `metrics_endpoint(true)` for server metrics, `reranking(true)` for a
//! reranking model and `slot_save_path(...)` for slot management. Server metrics
//! are separate from the [local request log](#recording-requests-locally).
//!
//! ### Grouped embeddings and prompt caching
//!
//! Launch an embedding model with `.embeddings_only(true).pooling(Pooling::Mean)`.
//! CLS and last pooling also support groups. Specify half-open ranges in one
//! input. Offsets count tokens by default. This example selects the UTF-8 byte
//! ranges for Paris and Berlin and returns one vector for each city.
//!
//! ```rust,no_run
//! use lmcpp::{EmbeddingsRequest, LmcppResult, LmcppServer, PoolUnit};
//!
//! fn embed_places(server: &LmcppServer) -> LmcppResult<Vec<Vec<f32>>> {
//!     let request = EmbeddingsRequest::builder()
//!         .input("Paris and Berlin")
//!         .pool_unit(PoolUnit::Byte)
//!         .pool_groups(vec![vec![[0, 5]], vec![[10, 16]]])
//!         .build()?;
//!     Ok(server.embedding(request)?.embedding)
//! }
//! ```
//!
//! Use b13805 or a compatible server. Some older builds, including b13368,
//! silently pool the entire input. lmcpp rejects a grouped reply with the wrong
//! vector layout as `InvalidConfig` for `pool_groups`.
//!
//! Set `.cache_disk(...)` on the server arguments to a [`DiskCache`] to save
//! prompts evicted from RAM across restarts. This experimental feature requires
//! the RAM cache. Choose a private directory because the files contain readable
//! prompt tokens. The launcher creates the directory if needed. Set `max_size_mib`
//! to limit disk usage. The default is unlimited.
//!
//! ## Recording requests locally
//!
//! Recording is off by default. Pass a clone of a [`RequestLog`] to the launcher
//! to record calls through that Rust handle, including tokenization and
//! detokenization. Direct HTTP requests, calls through `server.client()` and
//! health checks bypass the recorder.
//!
//! ```rust,no_run
//! use lmcpp::*;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let log = RequestLog::open("requests.holobase")?;
//!     let result = run(&log);
//!     let shutdown = lmcpp::shutdown();
//!     let close = log.close();
//!     result?;
//!     shutdown?;
//!     close?;
//!     Ok(())
//! }
//!
//! fn run(log: &RequestLog) -> Result<(), Box<dyn std::error::Error>> {
//!     let labeled = log.clone()
//!         .with_model_label("small-demo")
//!         .with_hardware_label("desktop");
//!     let server = LmcppServerLauncher::builder()
//!         .server_args(ServerArgs::builder().model("model.gguf")?.build())
//!         .request_log(labeled)
//!         .load()?;
//!     let request = CompletionRequest::builder().prompt("Once upon a time").n_predict(64);
//!     let reply = server.completion(request);
//!     let stopped = server.stop();
//!     eprintln!("{}", log.report()?);
//!     log.export_jsonl(std::io::stdout().lock())?;
//!     reply?;
//!     stopped?;
//!     Ok(())
//! }
//! ```
//!
//! [`export_jsonl`](RequestLog::export_jsonl) writes the full snapshot, one
//! `lmcpp.request.v1` record per line. Use [`for_each`](RequestLog::for_each)
//! to read [`RequestMetrics`] values in commit order. Each call takes a new
//! snapshot. Use `request_id` to deduplicate overlapping exports.
//!
//! **Keep the Holobase file private.** It maps the canonical model path, file
//! size and modification time to a random `model_id` within that log. Moving or
//! touching a file can change its ID. No model contents are hashed. Older rows
//! and files with missing metadata can lack a model ID.
//!
//! Exports exclude the lookup, prompts, replies and error messages. Choose public
//! labels carefully because both labels are exported verbatim. Without a nonblank
//! hardware label, `log_id` identifies the log even after a move to another machine.
//! The recorder never submits data automatically.
//!
//! Finish or drop streams before reporting. Client timings include pauses between
//! reads. Dropping a stream before all answers finish records `abandoned`.
//! Reaching the end without all final markers records `incomplete`. Keep `stop`,
//! `index` and `timings` when filtering native `response_fields`.
//!
//! The writer queues up to 1,024 samples. A full queue drops samples without
//! failing inference. [`flush()`](RequestLog::flush) waits for earlier writes
//! and reports any loss since opening. Check `log.dropped()` for the count.
//! Drop servers and streams before closing the log. If clones remain,
//! `log.try_close()` returns the handle in [`TryCloseErr::InUse`] for a retry.
//! The file grows until you rotate it.
//!
//! ### Per-model reports
//!
//! [`log.report()?`](RequestLog::report) includes earlier writes queued by the
//! handle and its clones. [`RequestReport::read`] and the CLI read committed
//! records from an existing log without starting a server.
//!
//! ```rust,no_run
//! use lmcpp::RequestReport;
//!
//! fn main() -> std::io::Result<()> {
//!     let report = RequestReport::read("requests.holobase")?;
//!     println!("Recorded calls = {}", report.request_count());
//!     for model in report.models() {
//!         if let Some(rate) = model.mean_tps {
//!             println!(
//!                 "{} averaged {rate:.1} tok/s (measured calls = {})",
//!                 model.name, model.measured_count
//!             );
//!         }
//!     }
//!     Ok(())
//! }
//! ```
//!
//! ```sh
//! lmcpp-server-cli report requests.holobase
//! lmcpp-server-cli report requests.holobase --json
//! ```
//!
//! [`request_count()`](RequestReport::request_count) counts all recorded calls.
//! [`models()`](RequestReport::models) separates model ID and size, hardware
//! label or log ID, backend, context size and software versions. Without a model
//! ID, the report groups by model label or, if absent, by server session.
//!
//! Only completed calls with individual timings, positive decode time and at
//! least two generated tokens per answer contribute to rates and latency.
//! The first token of each answer comes from prompt processing. Each remaining
//! token counts as one decode step.
//!
//! - `mean_tps` averages per-request rates, giving every measured request equal weight.
//! - `pooled_tps` divides total decode steps by total server decode time.
//! - `lmcpp.report.v1` uses `null` for unavailable measurements.
//!
//! ## Supported platforms
//!
//! | Platform | CPU | CUDA | Vulkan | Metal |
//! |----------|-----|------|--------|-------|
//! | Linux x64 | Download or build | Download or build | Download | - |
//! | Windows x64 | Download or build | Download or build | Download | - |
//! | macOS ARM64 | - | - | - | Download or build |
//!
//! ### Cargo features
//!
//! macOS always uses Metal. On Windows and Linux, CPU support is unconditional
//! and the default features enable `cuda` (NVML) and `vulkan` (ash).
//! From a checkout of the repository you can build each combination.
//!
//! ```sh
//! cargo build -p lmcpp                                          # CPU + CUDA + Vulkan
//! cargo build -p lmcpp --no-default-features                    # CPU only
//! cargo build -p lmcpp --no-default-features --features cuda    # CPU + CUDA
//! cargo build -p lmcpp --no-default-features --features vulkan  # CPU + Vulkan
//! ```
//!
//! As a dependency, set `default-features = false` and list the GPU features you
//! want, e.g. `features = ["vulkan"]`. Disabled backends disappear from the Rust
//! enums and CLI choices. Only CUDA builds expose `CudaVersion` and `--cuda-version`.
//! An explicit CUDA version requires a managed CUDA download. Omit `cuda_version`
//! from serialized configurations shared with builds that disable CUDA.
//!
//! ### Selecting a backend
//!
//! On Windows and Linux, the default tries enabled backends in order of
//! preference. CUDA comes first, then Vulkan on x64, then CPU. Source builds
//! skip Vulkan. macOS uses Metal. An explicit backend or CUDA version disables
//! fallback. Selecting CPU or Vulkan skips NVML.
//!
//! Download, cache and process errors stop the operation. An unusable GPU
//! can also stop automatic selection. On Windows and Linux, select CPU
//! explicitly to skip GPU detection. The Vulkan examples require the `vulkan`
//! feature on x64 Windows or Linux.
//!
//! ```sh
//! lmcpp-toolchain-cli install --backend vulkan
//! lmcpp-server-cli --backend vulkan -m /path/to/local/model.gguf
//! ```
//!
//! ```rust,no_run
//! use lmcpp::{ComputeBackendConfig, LmcppResult, LmcppToolchain};
//!
//! fn main() -> LmcppResult<()> {
//! #   #[cfg(all(feature = "vulkan", target_arch = "x86_64", any(windows, target_os = "linux")))]
//! #   {
//!     let toolchain = LmcppToolchain::builder()
//!         .compute_backend(ComputeBackendConfig::Vulkan)
//!         .build()?;
//!     let prepared = toolchain.prepare()?;
//!     println!("{:?}", prepared.devices());
//! #   }
//!     Ok(())
//! }
//! ```
//!
//! Vulkan needs a prebuilt binary and a compatible driver at runtime.
//! Explicit GPU selection checks that the server reports model weights on the
//! GPU unless you disable weight offload. See [backend selection](https://docs.rs/lmcpp/0.2.0/lmcpp/server/toolchain/#automatic-selection)
//! for fallback rules, device checks and cache selection.
//!
//! ## Compatibility
//!
//! lmcpp uses Holobase to track installations and running servers. Holobase enables
//! `unaligned`, `little_endian` and `pointer_width_32` on `rkyv` 0.8, even with
//! lmcpp's default features disabled. Cargo combines these features with those of
//! other users of the same `rkyv` version. Conflicting options such as `aligned`
//! can prevent compilation. Changing the [archive format](https://docs.rs/rkyv/0.8.18/rkyv/#format-control)
//! can make previously saved data unreadable or cause it to be misread.
//! Check your format and migrate existing data with the old reader before upgrading.
//!
//! ### Upgrading from 0.1
//!
//! - Supply a local GGUF with `.model(path)?` in place of `.hf_repo(...)` or a URL.
//!   `ServerArgs.model` is now a required `LocalModelPath`. Saved configurations must
//!   include a `model` field pointing to an existing file.
//! - The server CLI takes `-m PATH`. The old `-l`, `-u`, default model and `--webui`
//!   options are gone. For the web UI, pass an `HttpAccess` with a port and
//!   `web_ui` enabled to `ServerArgs::builder().http(...)` and use a downloaded server.
//! - Rename `LmcppToolChain` to `LmcppToolchain`, `LmcppBuildInstallMode` to
//!   `InstallMode` and `LmcppBuildInstallStatus` to `InstallStatus`. Use
//!   `InstallMode::Build` for source builds and `InstallMode::Download` (the default)
//!   for prebuilt servers. Replace `BuildOrInstall` with an explicit choice.
//!   For example, `LmcppToolchain::builder().build_from_source().build()?`
//!   selects a source build, which requires CMake and a C++ compiler.
//!   Read toolchain settings through methods such as `repo_tag()` and `mode()`.
//! - Previous `state.toml` records stay untouched. If an old installation occupies
//!   the same tag and backend, set `LLAMA_CPP_INSTALL_DIR` to a fresh directory
//!   or pass the existing executable to `custom_bin_path`. On Unix the managed
//!   cache needs a filesystem that reports creation times.
//! - Include a fallback arm when matching backends or errors. Available backends
//!   depend on platform and features. `ComputeBackend::Metal` and
//!   `LmcppToolchain::METAL_ON` are macOS-only.
//!   Use `ComputeBackendConfig::Default` on macOS. Exchange settings as JSON or
//!   TOML because numeric enum indices can differ between builds.
//! - Use the builders for server options and requests. Access server state through
//!   `host()`, `model_name()`, `memory()`, `exit_status()` and `last_output()`.
//!   Pass `server.client()` to [`LmcppServer::server_status`] with a total budget,
//!   minimum answer time and retry delay. Custom [`ServerClient`](server::ipc::ServerClient)
//!   implementations can provide `get_lines_within` for the memory report.
//! - Import process helpers from [`lmcpp::server::process`](server::process),
//!   path types from [`lmcpp::server::types`](server::types) and CLI options from
//!   [`lmcpp::server::toolchain`](server::toolchain). Request provider traits
//!   live in their endpoint modules under [`lmcpp::client`](client).
//! - Pass checked token IDs with `.prompt(TokenIds::new(ids)?)` for completion
//!   or `.tokens(ids)?` for detokenization. `LoraAdapter` and `LoadedLoraAdapter`
//!   use `i32` IDs.
//! - On `CompletionRequest` use `.n_predict(64)` with a `u32` up to `i32::MAX`.
//!   [`PredictionLimit::Unlimited`] sends `-1`, which inherits the server limit
//!   on b13805. The `ServerArgs` builder takes an `i64` from `-1` through
//!   `i32::MAX` for `n_predict`.
//! - Choose `.grammar(...)` or `.json_schema(...)` on the completion builder.
//!   [`CompletionConstraint`] keeps the two options mutually exclusive.
//! - Construct embeddings with `EmbeddingsRequest::builder().input(text).build()?`.
//!   Read the settings with `input()`, `pool_groups()` and `pool_unit()`.
//! - Use [`ServerArgs::validate`] and [`CompletionRequest::validate`] for early
//!   checks. The launcher checks model files and options before installation.
//!   Unexpected counts for blocking batches or ungrouped embeddings return
//!   `LmcppError::Client(ClientError::ResponseCount { .. })`.
//!
//! ## Testing and benchmarks
//!
//! From a checkout, set `LMCPP_TEST_MODEL` to a local GGUF file to run the real-server
//! tests with temporary toolchains and registries. These tests download and build llama.cpp.
//!
//! ```sh
//! cargo test --features integration-tests --test process --test multiple --test workflow
//! ```
//!
//! On Windows, the throughput benchmark requires Rust 1.100 or newer to manage
//! the optional mistral.rs process.
//!
//! Both benchmarks accept `--backend` and, with CUDA enabled, `--cuda-version`.
//! They report the resolved backend and the devices holding model weights.
//! Throughput marks Vulkan in the device column and skips `--mistralrs` for
//! Vulkan runs. Other GPU rows use CUDA or, on a Mac, Metal.
//!
//! ```sh
//! cargo bench --bench throughput -- --backend vulkan --device one-gpu /path/to/model.gguf
//! cargo bench --bench throughput -- --backend cuda --cuda-version 13 /path/to/model.gguf
//! cargo bench --bench transport -- --backend cpu /path/to/model.gguf
//! ```
//!
//! By default, throughput measures one GPU, all GPUs when several are visible,
//! and a shorter CPU workload. An explicit backend or CUDA version limits the
//! run to that backend. Use `--output` to append to a separate Markdown file
//! instead of `lmcpp/benches/RESULTS.md`. The optional `--mistralrs` comparison
//! supports CPU, CUDA and Metal.
//!
//! Use `--jsonl results.jsonl` in place of `--output` for machine-readable
//! throughput runs. Each `lmcpp.throughput.v1` line is a
//! `lmcpp::benchmark::ThroughputRecord` with hardware, model filename, workload
//! and either raw client timings or a failure. Compare matching workloads and
//! keep these controlled runs separate from ordinary request logs.

#[allow(unused_imports)]
use tracing::{Level, debug, error, info, span, trace, warn};

pub mod benchmark;
pub mod client;
pub mod error;
pub mod recording;
pub mod server;

pub use client::{
    chat_control::ReasoningEnd,
    detokenize::{DetokenizeRequest, DetokenizeResponse},
    embeddings::{
        EmbeddingInput, EmbeddingResponse, EmbeddingsRequest, EmbeddingsResponse, PoolUnit,
    },
    infill::{InfillRequest, InputExtra},
    lora_adapters::{AloraInvocation, LoadedLoraAdapter},
    metrics::MetricsResponse,
    props::{Modalities, PropsResponse},
    rerank::{
        RerankDocuments, RerankInput, RerankRequest, RerankResponse, RerankResult, RerankUsage,
    },
    slots::{
        EraseSlotResponse, RestoreSlotResponse, RestoreSlotTimings, SaveSlotResponse,
        SaveSlotTimings, Slot, SlotNextToken, SlotTask,
    },
    tokenize::{TokenOutput, TokenPiece, TokenizeRequest, TokenizeResponse},
    transcription::{TranscriptionRequest, TranscriptionTemperature},
    types::{
        completion::{
            CompletionConstraint, CompletionRequest, CompletionResponse, PredictionLimit,
            PromptProgress, ReasoningLimit, Timings, TokenProbability, TopTokenProbability,
        },
        generation_settings::{
            GenerationSettings, LoraAdapter, MediaPrompt, Pooling, Prompt, Sampler, SamplingParams,
            TokenIds,
        },
    },
};
pub use error::{LmcppError, LmcppResult};
pub use recording::{
    AnswerMetrics, Endpoint, ModelStats, RequestLog, RequestMetrics, RequestOutcome, RequestReport,
    RequestSchema, TryCloseErr,
};
#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
pub use server::toolchain::CudaVersion;
pub use server::{
    builder::LmcppServerLauncher,
    handle::{LmcppServer, LoadBudget, RequestTimeout, RetryDelay, ServerStatus},
    ipc::{ClientError, ResponseStream},
    process::ProcessError,
    shutdown,
    toolchain::{
        ComputeBackend, ComputeBackendConfig, InstallMode, InstallStatus, LmcppToolchain,
        LmcppToolchainOutcome, PreparedServer, ServerDevice,
    },
    types::{
        ActivationType, CsvValues, DeviceKind, DeviceMemory, DiskCache, DraftSampling, HttpAccess,
        LayerRange, LoadMode, LocalModelPath, ModelMemory, NumaStrategy, OnOff, OnOffAuto,
        ReasoningBudget, ReasoningFormat, RopeScaling, SamplerOrder, ScaledFile, ServerArgs,
        SpecType, SplitMode,
    },
};
