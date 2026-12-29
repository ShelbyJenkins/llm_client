//! Server Types – Server CLI Arguments
//! ===========================
//!
//! This module defines the command‑line arguments that `lmcpp` passes to the
//! inference server, and their builder.
//!
//! ## Key concepts
//! * **`ServerArgs`** – a single struct of the CLI flags / options that `lmcpp`
//!   passes to the server.  It derives [`cmdstruct::Command`] so it can
//!   populate the server start Command directly, **and** [`bon::Builder`] so it
//!   can be built fluently in code.
//! * **Type‑state builder** – `ServerArgsBuilder` encodes invariants (e.g. “a
//!   *model path* **must** be provided”) at compile time.  The
//!   generic `State` parameter tracks whether each required field is set;
//!   calling `.build()` is only possible when the state implements
//!   `IsComplete`.
//! * **CLI ↔ runtime symmetry** – every field is serialisable with `serde` so a
//!   parsed `ServerArgs` can be logged, persisted, or forwarded to another
//!   process without loss of information.
//!
//! ## Feature highlights
//! * **Builder ergonomics** with automatic `into()` on `String` inputs,
//!   dramatically reducing boilerplate in higher‑level code.
//! * **Compile‑time safety**: attempting to call `.build()` without setting a
//!   model path fails to compile – a misuse caught before the program runs.

use std::{
    fmt::{self, Display},
    net::{IpAddr, Ipv4Addr},
    num::{NonZeroU16, NonZeroU32, NonZeroU64},
    ops::Not,
    path::{Path, PathBuf},
};

use bon::Builder;
use cmdstruct::{Arg, Command};
use serde::{Deserialize, Serialize};

use super::{file::*, model::*};
use crate::{
    client::types::generation_settings::{Pooling, Sampler},
    error::{LmcppError, LmcppResult},
};

#[derive(Serialize, Deserialize, Debug, Clone, Command, Builder)]
#[builder(derive(Debug, Clone), on(String, into))]
#[command(executable = "overwritten_at_runtime")]
#[non_exhaustive]
pub struct ServerArgs {
    // ──────────────── Model selection ─────────────────
    /// Path to the local model file (GGUF format).
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { LocalModelPath::new(path) })]
    #[arg(option = "-m")]
    pub model: LocalModelPath,

    /// Other files of a split model, if they are not next to `model`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |files: impl IntoIterator<Item = impl AsRef<Path>>| -> LmcppResult<_> {
        files.into_iter().map(ValidFile::new).collect()
    })]
    #[arg(option = "--shard")]
    pub shards: Option<CsvValues<ValidFile>>,

    // ────────────────── Server identity / binding ───────────────────
    /// Custom alias to identify the model instance. This name may appear in the
    /// REST API (for example, in `/props` and `/v1/models`) to tag which model is
    /// running (default: the model's path).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-a")]
    pub alias: Option<String>,

    /// Path of the UNIX socket for the server to listen on, ending in `.sock` (default: a
    /// new one in the temp directory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,

    /// Lets other programs and browsers connect to the server over HTTP (default: they
    /// can't). lmcpp itself keeps using the socket.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http: Option<HttpAccess>,

    /// Informational tags, shown by `/v1/models`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--tags")]
    pub tags: Option<Vec<String>>,

    // ─────────────────── Endpoint feature flags ─────────────────────
    /// Run in embedding mode. This enables the embedding generation
    /// endpoint (e.g., `/embeddings`) and should be used with models intended for
    /// embedding tasks.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--embedding")]
    pub embeddings_only: bool,

    /// Enable the reranking endpoint. When set, the server provides an endpoint to
    /// score or rerank inputs (e.g., `/rerank`), using a model fine-tuned for ranking
    /// tasks.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--reranking")]
    pub reranking: bool,

    /// Enable the Prometheus-compatible metrics endpoint (`/metrics`). This allows
    /// scraping runtime metrics (like token counts and throughput) for monitoring
    /// purposes.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--metrics")]
    pub metrics_endpoint: bool,

    /// Turn off the `/slots` endpoint.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-slots")]
    pub no_slots: bool,

    /// Let `POST /props` succeed; llama.cpp does not change any setting through it yet.
    /// `GET /props` works without this.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--props")]
    pub props_endpoint: bool,

    /// Directory path where slot state (KV cache for each conversation slot) will be
    /// saved. If specified, the server can persist and restore session states from
    /// this location (default is not to save slots).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--slot-save-path")]
    pub slot_save_path: Option<AbsolutePath>,

    // ───────────────────── Logging & verbosity ─────────────────────
    /// Path to a log file. If set, log messages will be written to this file. (If not
    /// set, logs are output to standard error or as configured).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--log-file")]
    pub log_file: Option<AbsolutePath>,

    /// Colored log output. This will use ANSI color codes in log messages for
    /// easier reading (default `Auto`: only when the output is a terminal).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--log-colors")]
    pub log_colors: Option<OnOffAuto>,
    // Passed after the two options above, because they turn the log on again.
    /// Completely disable logging. No log output will be produced (either to console
    /// or file) when this flag is set.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--log-disable")]
    pub log_disable: bool,

    /// Shorthand for maximum verbosity logging. Using `-v` (or `--verbose`) will
    /// set the log verbosity to the highest level, causing all debug and trace
    /// messages to be emitted.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "-v")]
    pub verbose: bool,

    /// Set a specific verbosity level (log level threshold). Messages more verbose
    /// than this level will be suppressed. For example, `verbosity = 2` shows only
    /// warnings and errors (default 3, which adds info).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-lv")]
    pub verbosity: Option<u8>,

    /// Leave the prefix out of log messages.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-log-prefix")]
    pub no_log_prefix: bool,

    /// Leave the timestamps out of log messages.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-log-timestamps")]
    pub no_log_timestamps: bool,

    /// Write the log to standard output, as one JSON object per line.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--log-jsonl")]
    pub log_jsonl: bool,

    /// Save every prompt to this directory, for debugging.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--log-prompts-dir")]
    pub log_prompts_dir: Option<AbsolutePath>,

    /// Number of threads to use for model inference (text generation). Setting this
    /// can optimize performance: e.g., use more threads for better throughput.
    /// If not set, the number of physical (performance) cores; `0` means all hardware
    /// threads.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-t")]
    pub threads: Option<u64>,

    /// Number of threads to use for the prompt processing and batching stage. This
    /// typically covers initial prompt evaluation. Defaults to the
    /// same as `threads` if not set.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-tb")]
    pub threads_batch: Option<u64>,

    // ────────────────── CPU affinity & priority ───────────────────
    /// CPU affinity mask for pinning threads, given as a hexadecimal bitmask. This
    /// lets you specify exact CPU cores to use (e.g., `"0x3f"` to allow cores 0–5).
    /// It complements `cpu_range` for fine-grained control.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-C")]
    pub cpu_mask: Option<String>,

    /// CPU affinity range for threads, specified as `low-high`. Example: `0-3` to
    /// restrict threads to CPUs 0 through 3. Complements `cpu_mask` (only one or the
    /// other is typically used).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-Cr")]
    pub cpu_range: Option<String>,

    /// Enforce strict CPU placement according to the mask/range. If enabled, threads
    /// will be bound strictly to the specified cores and not scheduled elsewhere
    /// (useful for performance isolation). Accepts 0 or 1.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cpu-strict")]
    pub cpu_strict: Option<u8>,

    /// Set the process/threads scheduling priority (niceness level). Values:
    /// -1 = low, 0 = normal, 1 = medium, 2 = high, 3 = realtime. Higher values give the server
    /// more CPU time (use with care, realtime may require privileges).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--prio")]
    pub prio: Option<i8>,

    /// Polling level for threads (0–100). This controls how actively threads spin
    /// waiting for work: 0 means no polling (yielding to OS), 100 means continuous
    /// busy-wait. The default is 50 (balanced).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--poll")]
    pub poll: Option<u8>,

    /// CPU affinity mask for batch/prompt threads, in hex format. Only used if
    /// `threads_batch` is set (then no mask by default), else batch threads take the
    /// settings of the main threads.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-Cb")]
    pub cpu_mask_batch: Option<String>,

    /// CPU affinity range for batch threads. Specifies allowed CPUs (e.g., `4-7` for
    /// batch threads to run on cores 4–7). Only used if `threads_batch` is set (then
    /// no range by default).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-Crb")]
    pub cpu_range_batch: Option<String>,

    /// Strict CPU affinity for batch threads. If 1, batch/prompt threads will
    /// strictly adhere to `cpu_mask_batch`/`cpu_range_batch` settings. Only used if
    /// `threads_batch` is set (default 0).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cpu-strict-batch")]
    pub cpu_strict_batch: Option<u8>,

    /// Scheduling priority for batch threads. Uses the same scale as `prio` (0=normal
    /// up to 3=realtime). Only used if `threads_batch` is set (default 0).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--prio-batch")]
    pub prio_batch: Option<u8>,

    /// Polling level for batch threads, on the same scale as `poll`. Only used if
    /// `threads_batch` is set (default 50).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--poll-batch")]
    pub poll_batch: Option<u8>,

    // ─────────────────── Context & batching params ─────────────────
    /// The context size (in tokens) for the model. This is the maximum combined length
    /// of prompt and generated output. If not set, the model’s native context length,
    /// which `fit` may lower; `0` keeps the full length.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--ctx-size")]
    pub ctx_size: Option<u64>,

    /// Most requests to work on at the same time, further ones wait (default 1). If set,
    /// `ctx_size` is divided among them, so each can use only its share.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel: Option<NonZeroU64>,

    /// Logical maximum batch size (number of tokens processed in one forward pass).
    /// This affects how many tokens are evaluated simultaneously. A higher batch size
    /// can improve throughput but uses more memory (default 2048).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--batch-size")]
    pub batch_size: Option<u64>,

    /// Physical micro-batch size. This is the chunk size for splitting the batch into
    /// smaller parts for actual computation. A smaller `ubatch_size` reduces peak
    /// memory usage by processing the batch in pieces (default 512).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--ubatch-size")]
    pub ubatch_size: Option<u64>,

    /// Most tokens to generate for requests that don't set `n_predict` (default `-1`: no
    /// limit).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--predict")]
    pub n_predict: Option<i64>,

    /// Prompt tokens that a context shift keeps, for requests that don't set `n_keep`
    /// (default 0, `-1` = all).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--keep")]
    pub n_keep: Option<i64>,

    /// Adjust options that are not set, such as the context size, to the free memory of
    /// the devices (default `On`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--fit")]
    pub fit: Option<OnOff>,

    /// MiB that `fit` leaves free: one value for every device or a comma-separated list
    /// (default 1024).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--fit-target")]
    pub fit_target: Option<String>,

    /// Smallest context size that `fit` may choose (default 4096).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--fit-ctx")]
    pub fit_ctx: Option<u64>,

    // ───────────────────── Feature toggles ────────────────────────
    /// Flash Attention, an optimized attention mechanism. Improves speed and
    /// memory for supported models/hardware (default `Auto`: used if the model and
    /// backends support it).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--flash-attn")]
    pub flash_attn: Option<OnOffAuto>,

    /// Turn off llama.cpp's internal performance counters. The `timings` that the
    /// server reports are not affected.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-perf")]
    pub no_perf: bool,

    /// Do not process escape sequences such as `\n` or `\t` in `reverse_prompt` and
    /// `dry_sequence_breakers`. Requests are not affected.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-escape")]
    pub no_escape: bool,

    // ─────────────────────── RoPE scaling ────────────────────────
    /// Method for RoPE (Rotary Position Embedding) scaling to extend context length.
    /// Options are: `"none"` (never scale), `"linear"` (NTK linear
    /// scaling), or `"yarn"` (YaRN scaling). By default, if not specified, linear
    /// scaling is used unless the model defines otherwise.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--rope-scaling")]
    pub rope_scaling: Option<RopeScaling>,

    /// RoPE context scaling factor. A value > 1 increases the effective context
    /// length by that factor (for linear scaling). For example, 2.0 would double the
    /// context length if using linear NTK scaling.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--rope-scale")]
    pub rope_scale: Option<f32>,

    /// Base frequency for RoPE. This is used in NTK-aware scaling methods to adjust
    /// how positional frequencies are initialized. If not set, the model's built-in
    /// base frequency is used.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--rope-freq-base")]
    pub rope_freq_base: Option<f32>,

    /// Frequency scaling factor for RoPE (used in NTK-aware context extension). This
    /// effectively multiplies the rotation frequency by the given factor (below 1, angles
    /// change more slowly), extending context by factor 1/`rope_freq_scale`.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--rope-freq-scale")]
    pub rope_freq_scale: Option<f32>,

    // ─────────────────────── YaRN tuning ─────────────────────────
    /// Original context size of the model for YaRN scaling. Set this to the model's
    /// trained context length if you want to override automatic detection. 0 means
    /// use the model's default training context size.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--yarn-orig-ctx")]
    pub yarn_orig_ctx: Option<u64>,

    /// YaRN extrapolation mix factor. Controls how new positional embeddings are
    /// interpolated vs extrapolated. `-1.0` uses the model's default. `0.0` means full
    /// interpolation (no true extrapolation), and higher values blend in more
    /// extrapolation.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--yarn-ext-factor")]
    pub yarn_ext_factor: Option<f32>,

    /// YaRN attention scaling factor. Adjusts the magnitude of attention for extended
    /// context (e.g., scaling by √t). Default: the model's, usually 1.0. Not used if
    /// `yarn_ext_factor` is above 0, as it is by default with YaRN.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--yarn-attn-factor")]
    pub yarn_attn_factor: Option<f32>,

    /// YaRN beta slow (α) parameter. Corresponds to the high-dimension correction
    /// term for extended context. Default 1.0 (no change); adjusting this affects how
    /// the slower components of positional encoding are corrected.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--yarn-beta-slow")]
    pub yarn_beta_slow: Option<f32>,

    /// YaRN beta fast (β) parameter. Controls the low-dimension correction term for
    /// extended context. Default 32.0; tuning this can affect how the faster-changing
    /// positional components are handled.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--yarn-beta-fast")]
    pub yarn_beta_fast: Option<f32>,

    // ─────────────── KV-cache & memory / NUMA ────────────────────
    #[builder(default)]
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    /// Keep the KV (key/value) cache in main memory instead of offloading it to the GPU.  
    #[arg(flag = "--no-kv-offload")]
    pub no_kv_offload: bool,

    /// Map sparse attention keys and values to a file in this directory.
    /// Requires a supported model on Linux or macOS. Created at launch if missing.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--kv-offload-dir")]
    pub kv_offload_dir: Option<AbsolutePath>,

    // Reject a configured directory on platforms where the server cannot map the cache.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    #[doc(hidden)]
    #[builder(skip)]
    #[serde(skip_serializing, rename = "kv_offload_dir")]
    _disabled_kv_offload_dir: Option<()>,

    /// Activation precision. The server uses f32 where the model or device lacks bf16 support.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--act-type")]
    pub act_type: Option<ActivationType>,

    /// Data type to use for the **key** part of the KV cache. Options include `f32`,
    /// `f16`, `bf16` (and various quantized types like `q4_0`, `q5_1`, etc.). Using
    /// lower precision or quantized types can save memory at some accuracy cost.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cache-type-k")]
    pub cache_type_k: Option<String>,

    /// Data type for the **value** part of the KV cache. Supports the same options as
    /// `cache_type_k` (floating point or quantized types). Default is `f16` unless
    /// changed. Using quantized values reduces memory usage.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cache-type-v")]
    pub cache_type_v: Option<String>,

    /// Keep the whole cache for models with sliding window attention.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--swa-full")]
    pub swa_full: bool,

    /// Most context checkpoints to keep (default 32).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--ctx-checkpoints")]
    pub ctx_checkpoints: Option<u64>,

    /// Fewest tokens between two context checkpoints (default 8192).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--checkpoint-min-step")]
    pub checkpoint_min_step: Option<u64>,

    /// MiB of memory for keeping earlier prompts (default 8192, 0 for decision models;
    /// `0` = off, `-1` = no limit).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cache-ram")]
    pub cache_ram: Option<i64>,

    /// Persist prompts evicted from RAM across restarts. Requires the RAM cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cache-disk")]
    pub cache_disk: Option<DiskCache>,

    /// Don't reuse the last prompt for requests that don't set `cache_prompt`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-cache-prompt")]
    pub no_cache_prompt: bool,

    /// How the model file is loaded into memory (default `Auto`: memory-mapped, unless
    /// a device does not support it).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--load-mode")]
    pub load_mode: Option<LoadMode>,

    /// Read tensors such as per-layer embeddings from disk when needed, instead of
    /// keeping them in memory (default `Auto`: only those above 4 GiB).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--lazy-mode")]
    pub lazy_mode: Option<OnOffAuto>,

    /// Don't rearrange the weights for faster computation on the CPU.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-repack")]
    pub no_repack: bool,

    /// Bypass the host buffer, so that extra buffers can be used.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-host")]
    pub no_host_buffer: bool,

    /// Strategy for NUMA (Non-Uniform Memory Access) optimizations on multi-node
    /// systems. Options: `"distribute"` (spread threads across NUMA nodes evenly),
    /// `"isolate"` (bind all threads to the initial NUMA node), `"numactl"` (use CPU
    /// placement from `numactl`). Use to improve performance on multi-socket servers.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--numa")]
    pub numa: Option<NumaStrategy>,

    // ────────────────── GPU off-load control ─────────────────────
    /// Specify the device(s) for GPU offloading. Provide a comma-separated list of
    /// device identifiers (e.g. `"CUDA0"`, `"Vulkan0"` or `"MTL0"`). Use
    /// `llama-server --list-devices` or [`crate::PreparedServer::devices`] for CUDA
    /// and Vulkan IDs. `"none"` means use CPU only.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--device")]
    pub device: Option<String>,

    /// **Advanced:** Override the buffer type of certain model tensors. Accepts a list of
    /// `<tensor name pattern>=<buffer type>` overrides. For example,
    /// this could be used to force certain layers to use CPU memory. (*Note:* Use only
    /// if you understand the model's internals; not commonly needed).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--override-tensor")]
    pub override_tensor: Option<Vec<String>>,

    /// Number of transformer layers to offload to the GPU. For example, `gpu_layers = 20`
    /// will place the last 20 layers (the output layer counts as one) on the GPU (or spread
    /// across GPUs) and keep the rest on CPU. Use this to fit large models partially on GPU.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--gpu-layers")]
    pub gpu_layers: Option<u64>,

    /// Keep all expert weights of a mixture-of-experts model on the CPU.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--cpu-moe")]
    pub cpu_moe: bool,

    /// Keep the expert weights of the first N layers on the CPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--n-cpu-moe")]
    pub n_cpu_moe: Option<u64>,

    /// Keep the dense feed-forward weights of the first N layers on the CPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--n-cpu-ffn")]
    pub n_cpu_ffn: Option<u64>,

    /// GPU memory in MiB for caching expert weights that are kept on the CPU (default 0:
    /// off). Only for models that have some.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--moe-cache-mib")]
    pub moe_cache_mib: Option<u64>,

    /// Host RAM in MiB for expert weights read from disk. A positive value requires
    /// a nonzero `moe_cache_mib` or `moe_cache_fit`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--moe-cache-host-mib")]
    pub moe_cache_host_mib: Option<u32>,

    /// Choose unset expert placement, cache, loading, thread and batch settings
    /// from the available memory and CPUs.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--moe-cache-fit")]
    pub moe_cache_fit: bool,

    /// Share of the experts missing in a full cache that the CPU computes itself, from 0
    /// to 1 (default 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--moe-cache-cpu-share")]
    pub moe_cache_cpu_share: Option<f32>,

    /// Mode for splitting the model across multiple GPUs. Options: `"none"` (all on
    /// one GPU), `"layer"` (divide model layers among GPUs, splitting the KV cache as
    /// needed), `"row"` (split tensors within layers by rows across GPUs), `"tensor"`
    /// (split tensors and the KV cache, experimental). Default is `layer` when
    /// multi-GPU is used.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--split-mode")]
    pub split_mode: Option<SplitMode>,

    /// Specify fractions of the model to allocate to each GPU when using multiple
    /// GPUs. Provide a comma-separated list of relative proportions for each GPU.
    /// E.g., `"3,1"` to allocate 75% of layers to GPU0 and 25% to GPU1 (total ratio).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--tensor-split")]
    pub tensor_split: Option<String>,

    /// Index of the primary GPU. When `split_mode` is "none", this GPU is used for the
    /// entire model. When using row-splitting, this GPU also handles intermediate
    /// results and the KV cache. Default is 0 (the first GPU).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--main-gpu")]
    pub main_gpu: Option<u32>,

    /// Don't offload operations on tensors in main memory to the GPU.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-op-offload")]
    pub no_op_offload: bool,

    /// Verify the model's tensor values after loading. If enabled, the server will
    /// check for invalid values (NaNs, infinities) in model tensors and report any
    /// anomalies. Useful to detect corrupted model files.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--check-tensors")]
    pub check_tensors: bool,

    /// **Advanced:** Override a model metadata key-value pair. Format:
    /// `key=type:value`. For example, `--override-kv tokenizer.ggml.add_bos_token=bool:false`
    /// can override whether a beginning-of-stream token is added.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    #[arg(option = "--override-kv")]
    pub override_kv: Option<CsvValues>,

    // ─────────────── LoRA / control-vector loading ────────────────
    /// Paths of LoRA adapter files to load. LoRA adapters apply learned weight
    /// deltas to the model to fine-tune it.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |files: impl IntoIterator<Item = impl AsRef<Path>>| -> LmcppResult<_> {
        files.into_iter().map(ValidFile::new).collect()
    })]
    #[arg(option = "--lora")]
    pub lora: Option<CsvValues<ValidFile>>,

    /// LoRA adapters, each with a scale. Their paths can't contain a colon, so this can't
    /// be used on Windows.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |files: impl IntoIterator<Item = (impl AsRef<Path>, f32)>| -> LmcppResult<_> {
        files.into_iter().map(ScaledFile::try_from).collect()
    })]
    #[arg(option = "--lora-scaled")]
    pub lora_scaled: Option<CsvValues<ScaledFile>>,

    /// Path to a control vector file to add to the model. Control vectors are like
    /// trainable prompts or biases that can steer model behavior (for example, style
    /// or content filtering cues). Multiple control vectors can be added.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |files: impl IntoIterator<Item = impl AsRef<Path>>| -> LmcppResult<_> {
        files.into_iter().map(ValidFile::new).collect()
    })]
    #[arg(option = "--control-vector")]
    pub control_vector: Option<CsvValues<ValidFile>>,

    /// Control vectors, each with a scale. Their paths can't contain a colon, so this can't
    /// be used on Windows.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |files: impl IntoIterator<Item = (impl AsRef<Path>, f32)>| -> LmcppResult<_> {
        files.into_iter().map(ScaledFile::try_from).collect()
    })]
    #[arg(option = "--control-vector-scaled")]
    pub control_vector_scaled: Option<CsvValues<ScaledFile>>,

    /// Layers to apply the control vectors to.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--control-vector-layer-range")]
    pub control_vector_layer_range: Option<LayerRange>,

    // ─────────────────── Inference-mode toggles ───────────────────
    /// Drop the oldest tokens when the context is full, instead of stopping.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--context-shift")]
    pub context_shift: bool,

    /// Allow special tokens to be generated in the output. Special tokens (like
    /// end-of-sequence or control codes) are usually prevented from appearing in
    /// normal text output. Enabling this allows them to appear (if the model would
    /// generate them).  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "-sp")]
    pub special_tokens: bool,

    /// Skip the initial warm-up run. By default, the server might run a dummy
    /// inference on startup to allocate buffers and optimize cache usage. Using
    /// `--no-warmup` prevents this extra initial pass, reducing startup time.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-warmup")]
    pub no_warmup: bool,

    /// Build infill prompts in SPM order (Suffix-Prefix-Middle), which some models prefer,
    /// instead of the default Prefix-Suffix-Middle.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--spm-infill")]
    pub spm_infill: bool,

    /// Pooling strategy for embedding vectors.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--pooling")]
    pub pooling: Option<Pooling>,

    /// How to normalize embeddings: `-1` = not at all, `0` = by the largest absolute
    /// value to the int16 range, `1` = taxicab, `2` = euclidean (default), above = p-norm.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--embd-normalize")]
    pub embd_normalize: Option<i32>,

    // ──────────────────── Sampling defaults ──────────────────────
    // For requests that don't set the field of the same name in `SamplingParams` or
    // `CompletionRequest`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |samplers: Vec<Sampler>| SamplerOrder(samplers))]
    #[arg(option = "--samplers")]
    pub samplers: Option<SamplerOrder>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--seed")]
    pub seed: Option<u32>,

    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--ignore-eos")]
    pub ignore_eos: bool,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--temp")]
    pub temperature: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--top-k")]
    pub top_k: Option<i32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--top-p")]
    pub top_p: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--min-p")]
    pub min_p: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--top-nsigma")]
    pub top_n_sigma: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--typical")]
    pub typical_p: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dynatemp-range")]
    pub dynatemp_range: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dynatemp-exp")]
    pub dynatemp_exponent: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--repeat-penalty")]
    pub repeat_penalty: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--repeat-last-n")]
    pub repeat_last_n: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--presence-penalty")]
    pub presence_penalty: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--frequency-penalty")]
    pub frequency_penalty: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dry-multiplier")]
    pub dry_multiplier: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dry-base")]
    pub dry_base: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dry-allowed-length")]
    pub dry_allowed_length: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dry-penalty-last-n")]
    pub dry_penalty_last_n: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--dry-sequence-breaker")]
    pub dry_sequence_breakers: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--xtc-probability")]
    pub xtc_probability: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--xtc-threshold")]
    pub xtc_threshold: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--adaptive-target")]
    pub adaptive_target: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--adaptive-decay")]
    pub adaptive_decay: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--mirostat")]
    pub mirostat: Option<u8>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--mirostat-ent")]
    pub mirostat_tau: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--mirostat-lr")]
    pub mirostat_eta: Option<f32>,

    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--backend-sampling")]
    pub backend_sampling: bool,

    /// Each as `TOKEN_ID+BIAS` or `TOKEN_ID-BIAS`, for example `15043+1`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--logit-bias")]
    pub logit_bias: Option<Vec<String>>,

    /// Choose at most one of `grammar`, `grammar_file`, `json_schema` or `json_schema_file`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--grammar")]
    pub grammar: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "--grammar-file")]
    pub grammar_file: Option<ValidFile>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--json-schema")]
    pub json_schema: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "--json-schema-file")]
    pub json_schema_file: Option<ValidFile>,

    /// Default for `stop`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reverse-prompt")]
    pub reverse_prompt: Option<Vec<String>>,

    // ─────────────── Multimodal projector flags ───────────────────
    /// Path to a multimodal projector file (usually a GGUF file) for enabling
    /// vision or audio input. This is required for multimodal models that accept
    /// images or audio.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "--mmproj")]
    pub mmproj: Option<ValidFile>,

    /// Has no effect with local model files: it only stops llama.cpp from downloading
    /// a projector. A given `mmproj` is still loaded.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-mmproj")]
    pub no_mmproj: bool,

    /// Do not offload the multimodal projector to the GPU. By default, if a projector
    /// is used and a GPU is available, the projector model runs on the GPU. This flag
    /// keeps the projector on the CPU (which may be needed on GPUs with limited VRAM).  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-mmproj-offload")]
    pub no_mmproj_offload: bool,

    /// Device for the projector, `none` = CPU (default: as `device`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--mmproj-device")]
    pub mmproj_device: Option<String>,

    /// Fewest tokens for an image, for models with dynamic resolution (default: from the
    /// model).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--image-min-tokens")]
    pub image_min_tokens: Option<u64>,

    /// Most tokens for an image, for models with dynamic resolution (default: from the
    /// model).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--image-max-tokens")]
    pub image_max_tokens: Option<u64>,

    /// Most image tokens to encode at once (default 1024).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--mtmd-batch-max-tokens")]
    pub mtmd_batch_max_tokens: Option<u64>,

    /// Frames to take from each second of a video (default 4).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--video-fps")]
    pub video_fps: Option<f32>,

    /// Milliseconds between the timestamps added to a video (default 5000).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--video-timestamp-interval")]
    pub video_timestamp_interval: Option<u64>,

    /// Directory with `ffmpeg` and `ffprobe` (default: search `PATH`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--video-ffmpeg-dir")]
    pub video_ffmpeg_dir: Option<AbsolutePath>,

    /// Directory that requests may load files from with `file://` URLs (default: none).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--media-path")]
    pub media_path: Option<AbsolutePath>,

    /// Let requests load media from local and private network addresses.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--media-allow-private-urls")]
    pub media_allow_private_urls: bool,

    /// Language of generated speech, as an ISO 639-1 code.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--tts-lang")]
    pub tts_lang: Option<String>,

    /// Voice of generated speech; the names depend on the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--tts-voice")]
    pub tts_voice: Option<String>,

    // ───────────────── Chat template & reasoning ──────────────────
    /// JSON string of parameters to pass to the chat template system. Use this to
    /// provide additional context or options for a Jinja-based chat template. For
    /// example: `{"key":"value"}`. To turn thinking on or off, use `reasoning` instead.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--chat-template-kwargs")]
    pub chat_template_kwargs: Option<String>,

    /// Don't use the Jinja template engine for chats.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-jinja")]
    pub no_jinja: bool,

    /// Add tool-choice hints to chat prompts by default (on).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--prompt-hints")]
    pub prompt_hints: Option<OnOff>,

    /// Select how the server handles `<think> … </think>` tags in model
    /// output.  
    ///  
    /// * **`deepseek`** (default) – extracts the text inside the tags and
    ///   places it in `message.reasoning_content`, leaving the visible
    ///   reply in `message.content`.  
    /// * **`none`** – leaves the tags intact in `message.content` and skips
    ///   the extra field.  
    ///
    /// Corresponds to the CLI flag `--reasoning-format <value>`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reasoning-format")]
    pub reasoning_format: Option<ReasoningFormat>,

    /// Most tokens to spend on thinking (default: no limit).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reasoning-budget")]
    pub reasoning_budget: Option<ReasoningBudget>,

    /// Text to insert when `reasoning_budget` is used up.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reasoning-budget-message")]
    pub reasoning_budget_message: Option<String>,

    /// Whether models think before they answer in chats (default `Auto`: as the chat
    /// template decides).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reasoning")]
    pub reasoning: Option<OnOffAuto>,

    /// Effort passed to the chat template, such as `low`, `medium` or `high`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--reasoning-effort")]
    pub reasoning_effort: Option<String>,

    /// Keep only the thinking of the last answer in a chat, if the chat template supports
    /// it.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-reasoning-preserve")]
    pub no_reasoning_preserve: bool,

    /// Chat template to use instead of the model's: a Jinja template or `chatml`. Names of
    /// other built-in templates, such as `vicuna`, need `no_jinja`.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--chat-template")]
    pub chat_template: Option<String>,

    /// Path to a file containing a chat template (generally in Jinja format). The
    /// file's content will be used to structure chat prompts. This
    /// overrides any built-in template from the model metadata.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "--chat-template-file")]
    pub chat_template_file: Option<ValidFile>,

    /// Do not automatically prefill an assistant response. Normally, if the last turn
    /// in a conversation is by the assistant and is incomplete, the server might
    /// continue generating (prefill) that assistant answer on the next request. This
    /// flag treats an unfinished assistant turn as complete, so the next request will
    /// not append to it.  
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-prefill-assistant")]
    pub no_prefill_assistant: bool,

    /// Return thinking and tool calls of chats as plain text in `content`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--skip-chat-parsing")]
    pub skip_chat_parsing: bool,

    /// Treat special tokens in user messages of chats as plain text. This is no
    /// protection against prompt injection and does not work with `no_jinja`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-chat-input-special")]
    pub no_chat_input_special: bool,

    // ───────────────────── Networking & I/O ───────────────────────
    /// Timeout for network read/write operations, in seconds. This applies to how
    /// long the server will wait on a client connection for data or for sending data
    /// before giving up. Default is 3600 seconds (1 hour).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-to")]
    pub timeout: Option<u64>,

    /// Number of threads dedicated to handling HTTP requests. This is separate from
    /// the inference threads. By default it is chosen automatically (based on the number of
    /// CPU cores and `parallel`).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--threads-http")]
    pub threads_http: Option<u64>,

    /// Unload the model after this many seconds without a request; the next one loads it
    /// again. The server doesn't accept 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--sleep-idle-seconds")]
    pub sleep_idle_seconds: Option<u32>,

    /// Seconds between pings while streaming (default 30, `-1` = none).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--sse-ping-interval")]
    pub sse_ping_interval: Option<i64>,

    /// Smallest chunk of tokens to reuse from the cached prompt after the common prefix, by
    /// shifting the KV cache; the common prefix is reused without this. Needs prompt
    /// caching. Default 0 disables this feature.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--cache-reuse")]
    pub cache_reuse: Option<u64>,

    // ─────────────────────── Slot management ──────────────────────
    /// Similarity threshold for reusing an existing slot (conversation state). When
    /// a new request comes in, its prompt is compared to existing slots' prompts; if
    /// the similarity is above this value, the server may use that slot to continue
    /// the conversation. Ranges 0.0 (disable) to 1.0. Default is
    /// 0.1 (10% similar).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-sps")]
    pub slot_prompt_similarity: Option<f32>,

    // ───────────── Speculative-decoding (draft model) ─────────────
    /// Maximum number of tokens to generate with the draft model for speculative
    /// decoding. The draft model will predict up to this many tokens ahead; the main
    /// model then validates or refines them. A higher value can speed up generation
    /// but might introduce more divergence (default 3).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-n-max")]
    pub draft_max: Option<u64>,

    /// Minimum number of draft tokens to use in speculative decoding. A shorter draft is
    /// discarded. Default 0 means no minimum.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-n-min")]
    pub draft_min: Option<u64>,

    /// Probability threshold for draft token acceptance (for speculative decoding).
    /// The draft model's predicted token is accepted greedily if its probability is
    /// above this value. Default is 0.0.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--draft-p-min")]
    pub draft_p_min: Option<f32>,

    /// Device specification for the draft model. Similar format to `--device`, you
    /// can specify which GPU(s) (or `none`) to use for the smaller draft model. This
    /// allows running the draft model on a different device than the main model if
    /// desired.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-devd")]
    pub device_draft: Option<String>,

    /// Number of layers of the draft model to offload to GPU. If the draft model is
    /// also large, you can decide how many of its layers to keep in VRAM. Default is
    /// `auto`; `0` is CPU-only.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-ngld")]
    pub gpu_layers_draft: Option<u32>,

    /// Path to a draft model file (GGUF) to use for speculative decoding. The
    /// draft model should be a smaller, faster model related to the main model (e.g.,
    /// distilled version) used to generate candidate tokens ahead of the main model.  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "-md")]
    pub model_draft: Option<ValidFile>,

    /// Data type for the **key** cache of the draft model. Similar to `cache_type_k`
    /// but applies to the draft model's KV cache. Adjusting this can save memory for
    /// the draft model (default f16).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-ctkd")]
    pub cache_type_k_draft: Option<String>,

    /// Data type for the **value** cache of the draft model. Use this to quantize or
    /// change precision of the draft model's value cache, analogous to `cache_type_v`
    /// for the main model (default f16).  
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "-ctvd")]
    pub cache_type_v_draft: Option<String>,

    /// Threads for generating with the draft model (default: as `threads`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-threads")]
    pub threads_draft: Option<u64>,

    /// Threads for reading the prompt with the draft model (default: as `threads_batch`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-threads-batch")]
    pub threads_batch_draft: Option<u64>,

    /// Physical batch size of the draft model (default: as `ubatch_size`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-n-ubatch")]
    pub ubatch_size_draft: Option<u64>,

    /// Like `override_tensor`, for the draft model.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-override-tensor")]
    pub override_tensor_draft: Option<Vec<String>>,

    /// Like `cpu_moe`, for the draft model.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--spec-draft-cpu-moe")]
    pub cpu_moe_draft: bool,

    /// Like `n_cpu_moe`, for the draft model.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-n-cpu-moe")]
    pub n_cpu_moe_draft: Option<u64>,

    /// How the draft model picks tokens (default `Greedy`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-draft-sampling")]
    pub draft_sampling: Option<DraftSampling>,

    /// Don't sample the draft on the device that runs the draft model.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--no-spec-draft-backend-sampling")]
    pub no_draft_backend_sampling: bool,

    /// Ways to guess tokens in advance (default: none). An ordinary `model_draft` needs
    /// `DraftSimple`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-type")]
    pub spec_type: Option<Vec<SpecType>>,

    /// Guess tokens in advance with the settings that llama.cpp suggests.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    #[arg(flag = "--spec-default")]
    pub spec_default: bool,

    /// `NgramMod`: tokens to look up (default 24).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-mod-n-match")]
    pub spec_ngram_mod_n_match: Option<u64>,

    /// `NgramMod`: fewest tokens to guess (default 48).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-mod-n-min")]
    pub spec_ngram_mod_n_min: Option<u64>,

    /// `NgramMod`: most tokens to guess (default 64).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-mod-n-max")]
    pub spec_ngram_mod_n_max: Option<u64>,

    /// `NgramSimple`: tokens to look up (default 12).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-simple-size-n")]
    pub spec_ngram_simple_size_n: Option<u64>,

    /// `NgramSimple`: tokens to guess (default 48).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-simple-size-m")]
    pub spec_ngram_simple_size_m: Option<u64>,

    /// `NgramSimple`: has no effect, llama.cpp ignores it.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-simple-min-hits")]
    pub spec_ngram_simple_min_hits: Option<u64>,

    /// `NgramMapK`: tokens to look up (default 12).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k-size-n")]
    pub spec_ngram_map_k_size_n: Option<u64>,

    /// `NgramMapK`: tokens to guess (default 48).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k-size-m")]
    pub spec_ngram_map_k_size_m: Option<u64>,

    /// `NgramMapK`: has no effect, llama.cpp ignores it.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k-min-hits")]
    pub spec_ngram_map_k_min_hits: Option<u64>,

    /// `NgramMapK4v`: tokens to look up (default 12).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k4v-size-n")]
    pub spec_ngram_map_k4v_size_n: Option<u64>,

    /// `NgramMapK4v`: tokens to guess (default 48).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k4v-size-m")]
    pub spec_ngram_map_k4v_size_m: Option<u64>,

    /// `NgramMapK4v`: matches needed for a guess (default 1).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-ngram-map-k4v-min-hits")]
    pub spec_ngram_map_k4v_min_hits: Option<u64>,

    /// `NgramCache`: file to look tokens up in, never changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |file: impl AsRef<Path>| -> LmcppResult<_> { ValidFile::new(file) })]
    #[arg(option = "--lookup-cache-static")]
    pub lookup_cache_static: Option<ValidFile>,

    /// `NgramCache`: file to look tokens up in, updated when the server unloads the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    #[arg(option = "--lookup-cache-dynamic")]
    pub lookup_cache_dynamic: Option<AbsolutePath>,

    /// Only for benchmarks: pretend that this many tokens are accepted at a time on
    /// average.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-synth-len")]
    pub spec_synth_len: Option<f64>,

    /// Only for benchmarks: comma-separated rates at which to pretend that the first,
    /// second, … guess is accepted.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[arg(option = "--spec-synth-rates")]
    pub spec_synth_rates: Option<String>,
}

impl ServerArgs {
    /// Check model files, launch limits and conflicting options without creating directories.
    /// The launcher repeats these checks on the final settings before spawning.
    pub fn validate(&self) -> LmcppResult<()> {
        // A saved launch configuration may outlive the files it references.
        ValidFile::new(&self.model)?;
        if let Some(shards) = &self.shards {
            for shard in &shards.0 {
                ValidFile::new(shard)?;
            }
        }
        for (field, value) in [
            ("n_predict", self.n_predict),
            ("n_keep", self.n_keep),
            ("cache_ram", self.cache_ram),
            ("sse_ping_interval", self.sse_ping_interval),
        ] {
            if let Some(n) = value
                && !(-1..=i64::from(i32::MAX)).contains(&n)
            {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: format!("expected -1 or a nonnegative 32-bit integer, got {n}"),
                });
            }
        }

        // These sizes are parsed as signed ints by llama-server.
        let disk = self.cache_disk.as_ref();
        for (field, value) in [
            ("threads", self.threads),
            ("threads_batch", self.threads_batch),
            ("threads_http", self.threads_http),
            ("timeout", self.timeout),
            ("sleep_idle_seconds", self.sleep_idle_seconds.map(u64::from)),
            ("ctx_size", self.ctx_size),
            ("parallel", self.parallel.map(NonZeroU64::get)),
            ("batch_size", self.batch_size),
            ("ubatch_size", self.ubatch_size),
            ("gpu_layers", self.gpu_layers),
            ("draft_min", self.draft_min),
            ("draft_max", self.draft_max),
            ("image_min_tokens", self.image_min_tokens),
            ("image_max_tokens", self.image_max_tokens),
            ("moe_cache_mib", self.moe_cache_mib),
            ("moe_cache_host_mib", self.moe_cache_host_mib.map(u64::from)),
            (
                "cache_disk.max_size_mib",
                disk.and_then(|d| d.max_size_mib)
                    .map(|n| u64::from(n.get())),
            ),
            (
                "cache_disk.min_tokens",
                disk.and_then(|d| d.min_tokens).map(u64::from),
            ),
        ] {
            if let Some(n) = value
                && n > i32::MAX as u64
            {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: format!("must fit in a signed 32-bit integer, got {n}"),
                });
            }
        }
        if self.moe_cache_host_mib.unwrap_or(0) > 0
            && self.moe_cache_mib.unwrap_or(0) == 0
            && !self.moe_cache_fit
        {
            return Err(LmcppError::InvalidConfig {
                field: "moe_cache_host_mib",
                reason: "requires a nonzero moe_cache_mib or moe_cache_fit".into(),
            });
        }
        for (field, value) in [
            ("moe_cache_cpu_share", self.moe_cache_cpu_share),
            ("draft_p_min", self.draft_p_min),
            ("slot_prompt_similarity", self.slot_prompt_similarity),
        ] {
            if value.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: "must be between 0 and 1".into(),
                });
            }
        }
        if self.sleep_idle_seconds == Some(0) {
            return Err(LmcppError::InvalidConfig {
                field: "sleep_idle_seconds",
                reason: "must be positive".into(),
            });
        }
        if disk.is_some() && self.cache_ram == Some(0) {
            return Err(LmcppError::InvalidConfig {
                field: "cache_disk",
                reason: "requires the RAM cache, but cache_ram is 0".into(),
            });
        }
        for (field, min, max) in [
            ("draft_min", self.draft_min, self.draft_max),
            (
                "image_min_tokens",
                self.image_min_tokens,
                self.image_max_tokens,
            ),
        ] {
            if let (Some(min), Some(max)) = (min, max)
                && min > max
            {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: format!("minimum {min} exceeds maximum {max}"),
                });
            }
        }
        // The server silently uses the last of these flags.
        let mut constraints = [
            ("grammar", self.grammar.is_some()),
            ("grammar_file", self.grammar_file.is_some()),
            ("json_schema", self.json_schema.is_some()),
            ("json_schema_file", self.json_schema_file.is_some()),
        ]
        .into_iter()
        .filter_map(|(name, set)| set.then_some(name));
        if let (Some(first), Some(field)) = (constraints.next(), constraints.next()) {
            return Err(LmcppError::InvalidConfig {
                field,
                reason: format!("cannot be combined with {first}"),
            });
        }
        if self.chat_template.is_some() && self.chat_template_file.is_some() {
            return Err(LmcppError::InvalidConfig {
                field: "chat_template_file",
                reason: "cannot be combined with chat_template".into(),
            });
        }
        Ok(())
    }

    pub(in crate::server) fn prepare(&self) -> LmcppResult<()> {
        self.validate()?;
        if let Some(disk) = &self.cache_disk {
            ValidDir::new(&disk.directory)?;
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(dir) = &self.kv_offload_dir {
            ValidDir::new(dir)?;
        }
        Ok(())
    }
}

#[cfg(test)]
use server_args_builder::{IsUnset, SetModel, State};

#[cfg(test)]
impl<S: State> ServerArgsBuilder<S> {
    /// Uses the GGUF file at `LMCPP_TEST_MODEL`.
    pub fn default_model(self) -> LmcppResult<ServerArgsBuilder<SetModel<S>>>
    where
        S::Model: IsUnset,
    {
        let path = std::env::var_os("LMCPP_TEST_MODEL")
            .expect("LMCPP_TEST_MODEL must be the path of a GGUF file");
        self.model(std::path::PathBuf::from(path))
    }
}

/// Where the server listens for other programs, in addition to lmcpp's socket.
///
/// There is no API key: anyone who can reach the address can use the server. Web pages from
/// other sites are refused, and on a loopback address also requests whose `Host` is a name
/// other than `localhost`.
///
/// Requests from outside share the [`ServerArgs::parallel`] slots with lmcpp's own, so they
/// can delay each other.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, Builder)]
pub struct HttpAccess {
    /// Address to listen on (default `127.0.0.1`, which only this computer can reach).
    #[serde(default = "HttpAccess::localhost")]
    #[builder(default = HttpAccess::localhost(), into)]
    pub ip: IpAddr,

    /// The launch fails if the address is already in use. Avoid overlapping a wildcard
    /// address with a specific IP on the same port, which some systems allow.
    pub port: NonZeroU16,

    /// Serve llama.cpp's chat page at `/` (default off). The browser stores the chats, separately
    /// for each address and port.
    ///
    /// Downloaded servers include the page, servers that lmcpp builds itself don't. The
    /// launch fails if it is missing.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub web_ui: bool,
}

impl HttpAccess {
    fn localhost() -> IpAddr {
        Ipv4Addr::LOCALHOST.into()
    }
}

/// Experimental disk prompt cache. Its file format can change between server releases.
/// Anyone with access to the cache can recover the prompts from the stored tokens.
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
pub struct DiskCache {
    /// Directory for cached prompts, created at launch if missing.
    #[builder(with = |path: impl AsRef<Path>| -> LmcppResult<_> { AbsolutePath::new(path) })]
    pub directory: AbsolutePath,

    /// Evict the least recently used files above this limit in MiB (default unlimited).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_size_mib: Option<NonZeroU32>,

    /// Minimum tokens to save or recover from a prompt (default 1024).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_tokens: Option<u32>,
}

impl Arg for DiskCache {
    fn append_arg(&self, command: &mut std::process::Command) {
        self.directory.append_arg(command);
        if let Some(limit) = self.max_size_mib {
            limit.get().append_option("--cache-disk-max-size", command);
        }
        self.min_tokens
            .append_option("--cache-disk-min-tokens", command);
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum ActivationType {
    F32,
    Bf16,
}

impl Arg for ActivationType {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
        });
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")] // "none", "linear", "yarn"
pub enum RopeScaling {
    None,
    Linear,
    Yarn,
}

impl Arg for RopeScaling {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for RopeScaling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use RopeScaling::*;
        f.write_str(match self {
            None => "none",
            Linear => "linear",
            Yarn => "yarn",
        })
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum NumaStrategy {
    Distribute,
    Isolate,
    Numactl,
}

impl Arg for NumaStrategy {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for NumaStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self).map(|_| ())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum SplitMode {
    None,
    Layer,
    Row,
    Tensor,
}

impl Arg for SplitMode {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for SplitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self).map(|_| ())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    None,
    Deepseek,
    Auto,
}

impl Arg for ReasoningFormat {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for ReasoningFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self).map(|_| ())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningBudget {
    None,      // 0
    Unlimited, // -1
    Tokens(u32),
}

impl Arg for ReasoningBudget {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for ReasoningBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ReasoningBudget::*;
        match self {
            None => f.write_str("0"),
            Unlimited => f.write_str("-1"),
            Tokens(tokens) => write!(f, "{tokens}"),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum OnOffAuto {
    On,
    Off,
    Auto,
}

impl Arg for OnOffAuto {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string().to_lowercase());
    }
}

impl Display for OnOffAuto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self).map(|_| ())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum LoadMode {
    Auto,
    /// Load the whole model upfront, without memory-mapping it (was `no_mmap`).
    None,
    /// Memory-map the file, so parts of the model are loaded on demand.
    Mmap,
    /// Keep the model in RAM, without memory-mapping it (was `mlock` with `no_mmap`).
    Mlock,
    /// Memory-map the file and keep the model in RAM (was `mlock`).
    #[serde(rename = "mmap+mlock")]
    MmapMlock,
    /// Read the file with direct I/O, if available.
    Dio,
}

impl Arg for LoadMode {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(self.to_string());
    }
}

impl Display for LoadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use LoadMode::*;
        f.write_str(match self {
            Auto => "auto",
            None => "none",
            Mmap => "mmap",
            Mlock => "mlock",
            MmapMlock => "mmap+mlock",
            Dio => "dio",
        })
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum OnOff {
    On,
    Off,
}

impl Arg for OnOff {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(match self {
            OnOff::On => "on",
            OnOff::Off => "off",
        });
    }
}

/// Both ends are included.
#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub struct LayerRange {
    pub start: u32,
    pub end: u32,
}

impl Arg for LayerRange {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.args([self.start.to_string(), self.end.to_string()]);
    }
}

/// Values of an option that the server splits at commas. Each is quoted, so it can contain them.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(transparent)]
pub struct CsvValues<T = String>(pub Vec<T>);

impl From<Vec<String>> for CsvValues {
    fn from(values: Vec<String>) -> Self {
        Self(values)
    }
}

impl<T> FromIterator<T> for CsvValues<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        Self(values.into_iter().collect())
    }
}

impl<T: Display> Arg for CsvValues<T> {
    fn append_arg(&self, command: &mut std::process::Command) {
        let quoted: Vec<_> = self
            .0
            .iter()
            .map(|value| format!("\"{}\"", value.to_string().replace('"', "\"\"")))
            .collect();
        command.arg(quoted.join(","));
    }

    fn append_option(&self, name: &str, command: &mut std::process::Command) {
        if !self.0.is_empty() {
            self.append_arg(command.arg(name));
        }
    }
}

/// A file and how strongly to apply it, from a pair like `("style.gguf", 0.5)`.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(try_from = "(PathBuf, f32)")]
pub struct ScaledFile(ValidFile, f32);

impl<P: AsRef<Path>> TryFrom<(P, f32)> for ScaledFile {
    type Error = LmcppError;

    fn try_from((file, scale): (P, f32)) -> LmcppResult<Self> {
        let file = ValidFile::new(file)?;
        // The server splits `FILE:SCALE` at every colon.
        if file.to_string().contains(':') {
            return Err(LmcppError::InvalidConfig {
                field: "scaled file",
                reason: format!("The path `{file}` contains a colon"),
            });
        }
        Ok(Self(file, scale))
    }
}

impl Display for ScaledFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.0, self.1)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SamplerOrder(pub Vec<Sampler>);

impl Arg for SamplerOrder {
    fn append_arg(&self, command: &mut std::process::Command) {
        let names: Vec<_> = self.0.iter().map(Sampler::to_string).collect();
        command.arg(names.join(";"));
    }
}

/// `Draft…` types guess with a draft model or with extra layers of the model,
/// `Ngram…` types with the text so far.
#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "kebab-case")]
pub enum SpecType {
    DraftSimple,
    DraftEagle3,
    DraftMtp,
    DraftDflash,
    DraftDflash2,
    DraftDspark,
    DraftLilicorr,
    NgramSimple,
    NgramMapK,
    NgramMapK4v,
    NgramMod,
    NgramCache,
}

impl Arg for SpecType {
    fn append_arg(&self, command: &mut std::process::Command) {
        use SpecType::*;
        command.arg(match self {
            DraftSimple => "draft-simple",
            DraftEagle3 => "draft-eagle3",
            DraftMtp => "draft-mtp",
            DraftDflash => "draft-dflash",
            DraftDflash2 => "draft-dflash2",
            DraftDspark => "draft-dspark",
            DraftLilicorr => "draft-lilicorr",
            NgramSimple => "ngram-simple",
            NgramMapK => "ngram-map-k",
            NgramMapK4v => "ngram-map-k4v",
            NgramMod => "ngram-mod",
            NgramCache => "ngram-cache",
        });
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum DraftSampling {
    /// Take the most likely token.
    Greedy,
    /// Draw a token, which the model then accepts or rejects by its own odds.
    Probabilistic,
}

impl Arg for DraftSampling {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(match self {
            DraftSampling::Greedy => "greedy",
            DraftSampling::Probabilistic => "probabilistic",
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_args_require_a_local_model() -> anyhow::Result<()> {
        let old = r#"{"hf_repo":"owner/repo"}"#;
        let error = serde_json::from_str::<ServerArgs>(old).unwrap_err();
        assert!(
            error.to_string().contains("missing field `model`"),
            "{error}"
        );

        let file = tempfile::NamedTempFile::new()?;
        let args = ServerArgs::builder().model(file.path())?.build();
        let saved = serde_json::to_value(&args)?;
        assert_eq!(saved["model"], serde_json::json!(file.path()));
        assert_eq!(
            serde_json::from_value::<ServerArgs>(saved)?.model,
            args.model
        );
        Ok(())
    }
}
