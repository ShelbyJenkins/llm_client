//! lmcpp – `llama.cpp`'s [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) for Rust
//! =============================================================================================================
//!
//! ## Fully Managed
//! - **Automated Toolchain** – Downloads, builds, and manages the `llama.cpp` toolchain with [`LmcppToolChain`].  
//! - **Supported Platforms** – Linux, macOS, and Windows with CPU, CUDA, and Metal support.  
//! - **Multiple Versions** – Each release tag and backend is cached separately, allowing you to install multiple versions of `llama.cpp`.
//!
//! ## Blazing Fast UDS
//! - **UDS IPC** – Integrates with `llama-server`’s Unix-domain-socket support on Linux, macOS, and Windows.  
//! - **Fast!** – Is it faster than HTTP? Yes. Is it *measurably* faster? Maybe.
//! - **HTTP Too** – Other programs and browsers can connect to the same server over a port, optionally with `llama.cpp`’s web UI, see [`HttpAccess`].
//!
//! ## Fully Typed / Fully Documented
//! - **Server Args** – `llama-server` arguments implemented by [`ServerArgs`].  
//! - **Endpoints** – Typed requests and responses, or plain `serde_json::Value`, see the table below.
//! - **Good Docs** – Every parameter was researched to improve upon the original `llama-server` documentation.
//!
//! ## CLI Tools
//! - **`lmcpp-toolchain-cli`** – Manage the `llama.cpp` toolchain: download, build, cache.  
//! - **`lmcpp-server-cli`**    – Start, stop, and list servers.  
//!
//! ---
//!
//! ```rust,no_run
//! use lmcpp::*;
//!
//! fn main() -> LmcppResult<()> {
//!     let server = LmcppServerLauncher::builder()
//!         .server_args(
//!             ServerArgs::builder()
//!                 .model("/path/to/local/model.gguf")?
//!                 .build(),
//!         )
//!         .load()?;
//!
//!     let res = server.completion(
//!         CompletionRequest::builder()
//!             .prompt("Tell me a joke about Rust.")
//!             .n_predict(64),
//!     )?;
//!
//!     println!("Completion response: {:#?}", res.content);
//!     Ok(())
//! }
//! ```
//!
//! ```sh,no_run
//! # With a local model:
//! cargo run --bin lmcpp-server-cli -- -m /path/to/local/model.gguf
//! ```
//!
//! ---
//!
//! ## How It Works
//!
//! ```text
//! Your Rust App
//!       │
//!       ├─→ LmcppToolChain        (downloads / builds / caches)
//!       │         ↓
//!       ├─→ LmcppServerLauncher   (spawns & monitors)
//!       │         ↓
//!       └─→ LmcppServer           (typed handle over UDS)
//!                 │
//!                 ├─→ completion()       → text generation
//!                 └─→ other endpoints    → stuff
//! ```
//!
//! ---
//!
//! ### Endpoints ⇄ Typed Helpers
//! | HTTP Route          | Helper on `LmcppServer` | Request type            | Response type          |
//! |---------------------|-------------------------|-------------------------|------------------------|
//! | `POST /completion`  | `completion()`          | [`CompletionRequest`]   | [`CompletionResponse`] |
//! | `POST /completion`  | `completions()`         | [`CompletionRequest`]   | [`Vec<CompletionResponse>`] |
//! | `POST /infill`      | `infill()`              | [`InfillRequest`]       | [`CompletionResponse`] |
//! | `POST /embedding`   | `embedding()`           | [`EmbeddingsRequest`]   | [`EmbeddingResponse`]  |
//! | `POST /embeddings`  | `embeddings()`          | [`EmbeddingsRequest`]   | [`EmbeddingsResponse`] |
//! | `POST /rerank`      | `rerank()`              | [`RerankRequest`]       | [`RerankResponse`]     |
//! | `POST /tokenize`    | `tokenize()`            | [`TokenizeRequest`]     | [`TokenizeResponse`]   |
//! | `POST /detokenize`  | `detokenize()`          | [`DetokenizeRequest`]   | [`DetokenizeResponse`] |
//! | `POST /apply-template` | `apply_template()`  | [`serde_json::Value`]   | `String`               |
//! | `GET  /props`       | `props()`               | –                       | [`PropsResponse`]      |
//! | `GET  /lora-adapters` | `lora_adapters()`    | –                       | [`LoadedLoraAdapter`]s |
//! | `POST /lora-adapters` | `set_lora_adapters()` | [`LoraAdapter`]s       | –                      |
//! | `GET  /metrics`     | `metrics()`             | –                       | [`MetricsResponse`]    |
//! | `GET  /slots`       | `slots()`               | –                       | [`Slot`]               |
//! | `POST /slots/{id}`  | `save_slot()`, `restore_slot()`, `erase_slot()` | – | [`SaveSlotResponse`], [`RestoreSlotResponse`], [`EraseSlotResponse`] |
//! | *custom*            | `status()` ¹            | –                       | [`ServerStatus`]       |
//! | *Open AI*           | `open_ai_v1_*()`        | mostly [`serde_json::Value`] | mostly [`serde_json::Value`] |
//! | `POST /v1/audio/transcriptions` | `open_ai_v1_audio_transcriptions()` | [`TranscriptionRequest`] | [`serde_json::Value`] |
//! | *Anthropic*         | `anthropic_v1_*()`      | [`serde_json::Value`]   | mostly [`serde_json::Value`]  |
//! | `POST /v1/systemone` | `v1_systemone()`       | [`serde_json::Value`]   | [`serde_json::Value`]  |
//!
//! ¹ Internal helper for server health.
//!
//! `completion_stream()`, `completions_stream()`, `infill_stream()`, `open_ai_v1_*_stream()`
//! and `anthropic_v1_messages_stream()` return the reply piece by piece, as a [`ResponseStream`].
//!
//! ---
//! ## Supported Platforms
//! | Platform   | CPU | CUDA | Metal | Binary Sources       |
//! |------------|-----|------|-------|----------------------|
//! | Linux x64  | ✅ | ✅ | –  | Pre-built + Source |
//! | macOS ARM  | – | –  | ✅ | Pre-built + Source |
//! | Windows x64| ✅ | ✅ | –  | Pre-built + Source |
//!
//! ---

#[allow(unused_imports)]
use tracing::{Level, debug, error, info, span, trace, warn};

pub mod client;
pub mod error;
pub mod server;

pub use client::{
    chat_control::*,
    completion::*,
    detokenize::*,
    embeddings::*,
    infill::*,
    lora_adapters::*,
    metrics::*,
    props::*,
    rerank::*,
    slots::*,
    tokenize::*,
    transcription::*,
    types::{completion::*, generation_settings::*},
};
pub use error::{LmcppError, LmcppResult};
pub use server::{builder::*, handle::*, ipc::ResponseStream, process::*, toolchain::*, types::*};
