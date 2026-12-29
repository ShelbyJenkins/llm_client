<!-- PROJECT SHIELDS -->
<!--
*** I'm using markdown "reference style" links for readability.
*** Reference links are enclosed in brackets [ ] instead of parentheses ( ).
*** See the bottom of this document for the declaration of the reference variables
*** for contributors-url, forks-url, etc. This is an optional, concise syntax you may use.
*** https://www.markdownguide.org/basic-syntax/#reference-style-links
-->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
<!-- [![LinkedIn][linkedin-shield]][linkedin-url] -->
[llm_client will return](#what-happened-to-llm_client)
<!-- cargo-rdme start -->

lmcpp – `llama.cpp`'s [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) for Rust
=============================================================================================================

## Fully Managed
- **Automated Toolchain** – Downloads, builds, and manages the `llama.cpp` toolchain with [`LmcppToolChain`].
- **Supported Platforms** – CPU, CUDA and Vulkan on Linux and Windows, and Metal on macOS.
- **Multiple Versions** – Each release tag and backend is cached separately, allowing you to install multiple versions of `llama.cpp`.

## Blazing Fast UDS
- **UDS IPC** – Integrates with `llama-server`’s Unix-domain-socket support on Linux, macOS, and Windows.
- **Fast!** – Is it faster than HTTP? Yes. Is it *measurably* faster? Maybe.
- **HTTP Too** – Other programs and browsers can connect to the same server over a port, optionally with `llama.cpp`’s web UI, see [`HttpAccess`].

## Fully Typed / Fully Documented
- **Server Args** – `llama-server` arguments implemented by [`ServerArgs`].
- **Endpoints** – Typed requests and responses, or plain `serde_json::Value`, see the table below.
- **Good Docs** – Every parameter was researched to improve upon the original `llama-server` documentation.

## CLI Tools
- **`lmcpp-toolchain-cli`** – Manage the `llama.cpp` toolchain: download, build, cache.
- **`lmcpp-server-cli`**    – Start, stop, and list servers.

---

```rust
use lmcpp::*;

fn main() -> LmcppResult<()> {
    let server = LmcppServerLauncher::builder()
        .server_args(
            ServerArgs::builder()
                .model("/path/to/local/model.gguf")?
                .build(),
        )
        .load()?;

    let res = server.completion(
        CompletionRequest::builder()
            .prompt("Tell me a joke about Rust.")
            .n_predict(64),
    )?;

    println!("Completion response: {:#?}", res.content);
    server.stop()?;
    lmcpp::shutdown()
}
```

Stop each server before calling `lmcpp::shutdown()` once at application exit.
Dropping a server terminates its child and leaves registration cleanup to a later launch.

```sh
cargo run --bin lmcpp-server-cli -- -m /path/to/local/model.gguf
```

---

## How It Works

```text
Your Rust App
      │
      ├─→ LmcppToolChain        (downloads / builds / caches)
      │         ↓
      ├─→ LmcppServerLauncher   (spawns & monitors)
      │         ↓
      └─→ LmcppServer           (typed handle over UDS)
                │
                ├─→ completion()       → text generation
                └─→ other endpoints    → stuff
```

---

### Endpoints ⇄ Typed Helpers
| HTTP Route          | Helper on `LmcppServer` | Request type            | Response type          |
|---------------------|-------------------------|-------------------------|------------------------|
| `POST /completion`  | `completion()`          | [`CompletionRequest`]   | [`CompletionResponse`] |
| `POST /completion`  | `completions()`         | [`CompletionRequest`]   | [`Vec<CompletionResponse>`] |
| `POST /infill`      | `infill()`              | [`InfillRequest`]       | [`CompletionResponse`] |
| `POST /embedding`   | `embedding()`           | [`EmbeddingsRequest`]   | [`EmbeddingResponse`]  |
| `POST /embeddings`  | `embeddings()`          | [`EmbeddingsRequest`]   | [`EmbeddingsResponse`] |
| `POST /rerank`      | `rerank()`              | [`RerankRequest`]       | [`RerankResponse`]     |
| `POST /tokenize`    | `tokenize()`            | [`TokenizeRequest`]     | [`TokenizeResponse`]   |
| `POST /detokenize`  | `detokenize()`          | [`DetokenizeRequest`]   | [`DetokenizeResponse`] |
| `POST /apply-template` | `apply_template()`  | [`serde_json::Value`]   | `String`               |
| `GET  /props`       | `props()`               | –                       | [`PropsResponse`]      |
| `GET  /lora-adapters` | `lora_adapters()`    | –                       | [`LoadedLoraAdapter`]s |
| `POST /lora-adapters` | `set_lora_adapters()` | [`LoraAdapter`]s       | –                      |
| `GET  /metrics`     | `metrics()`             | –                       | [`MetricsResponse`]    |
| `GET  /slots`       | `slots()`               | –                       | [`Slot`]               |
| `POST /slots/{id}`  | `save_slot()`, `restore_slot()`, `erase_slot()` | – | [`SaveSlotResponse`], [`RestoreSlotResponse`], [`EraseSlotResponse`] |
| *custom*            | `status()` ¹            | –                       | [`ServerStatus`]       |
| *Open AI*           | `open_ai_v1_*()`        | mostly [`serde_json::Value`] | mostly [`serde_json::Value`] |
| `POST /v1/audio/transcriptions` | `open_ai_v1_audio_transcriptions()` | [`TranscriptionRequest`] | [`serde_json::Value`] |
| *Anthropic*         | `anthropic_v1_*()`      | [`serde_json::Value`]   | mostly [`serde_json::Value`]  |
| `POST /v1/systemone` | `v1_systemone()`       | [`serde_json::Value`]   | [`serde_json::Value`]  |

¹ Internal helper for server health.

`completion_stream()`, `completions_stream()`, `infill_stream()`, `open_ai_v1_*_stream()`
and `anthropic_v1_messages_stream()` return the reply piece by piece, as a [`ResponseStream`].

---
## Supported platforms

| Platform | CPU | CUDA | Vulkan | Metal |
|----------|-----|------|--------|-------|
| Linux x64 | Download or build | Download or build | Download | - |
| Windows x64 | Download or build | Download or build | Download | - |
| macOS ARM64 | - | - | - | Download or build |

### Cargo features

macOS always uses Metal. On Windows and Linux, CPU support is unconditional
and the default features enable `cuda` (NVML) and `vulkan` (ash).

```sh
cargo build -p lmcpp                                          # CPU + CUDA + Vulkan
cargo build -p lmcpp --no-default-features                    # CPU only
cargo build -p lmcpp --no-default-features --features cuda    # CPU + CUDA
cargo build -p lmcpp --no-default-features --features vulkan  # CPU + Vulkan
```

As a dependency, set `default-features = false` and list the GPU features you
want, e.g. `features = ["vulkan"]`. Disabled backends disappear from the Rust
enums and CLI choices. Only CUDA builds expose `CudaVersion` and `--cuda-version`.
An explicit CUDA version requires a managed CUDA download. Omit `cuda_version`
from serialized configurations shared with builds that disable CUDA.

When upgrading, update exhaustive matches on `ComputeBackendConfig` and
`ComputeBackend` for Vulkan. `ComputeBackend::Metal` and `LmcppToolChain::METAL_ON`
are macOS-only. Use `ComputeBackendConfig::Default` on macOS. Exchange settings
as JSON or TOML because numeric enum indices can differ between builds.

### Selecting a backend

On Windows and Linux, the default tries enabled backends in order of
preference. CUDA comes first, then Vulkan on x64, then CPU. Source builds
skip Vulkan. macOS uses Metal. An explicit backend or CUDA version disables
fallback. Selecting CPU or Vulkan skips NVML.

If NVIDIA hardware fails CUDA checks, lmcpp warns before trying Vulkan and
reports the CUDA error if Vulkan is unavailable. Download, cache and process
errors stop the operation. Set `CUDA_VISIBLE_DEVICES=-1` to skip CUDA during
automatic selection.

Without an NVIDIA GPU, or with CUDA skipped, automatic selection returns an error
if Vulkan finds a discrete GPU it can't use, or if the downloaded server doesn't
see the GPU. In other cases without working Vulkan, lmcpp warns and uses the CPU.
A custom server then chooses its own device, also with a warning. Select CPU
explicitly to avoid the error and the warnings.

```sh
cargo run --bin lmcpp-toolchain-cli -- install --backend vulkan
cargo run --bin lmcpp-server-cli -- --backend vulkan -m /path/to/local/model.gguf
```

```rust
use lmcpp::*;

let toolchain = LmcppToolChain::builder()
    .compute_backend(ComputeBackendConfig::Vulkan)
    .build()?;
let server = LmcppServerLauncher::builder()
    .toolchain(toolchain)
    .server_args(ServerArgs::builder().model("/path/to/local/model.gguf")?.build())
    .load()?;
```

Vulkan requires a prebuilt server, either the official download or a custom
binary. Custom binaries ignore the build mode. For the official download,
omit `--mode build` and `--cuda-version`. Compiling lmcpp needs no
Vulkan SDK or driver. At runtime, the loader and GPU driver must support
Vulkan 1.2 or newer. The GPU needs a compute queue and 16-bit storage buffer
access. A software CPU device alone is insufficient. If a GPU is missing,
check the driver and `GGML_VK_VISIBLE_DEVICES`. Each index in that list must
identify a compatible GPU and appear only once.

`validate` and `remove` do not run the server. Automatic cache selection uses
the hardware preference, which can differ from the backend used after fallback.
To target one cache, specify its backend, tag, mode and CUDA version if applicable.
For source builds, select the backend through `--backend` or `compute_backend`.
The corresponding CMake switches are reserved.

`install` and startup require `llama-server --list-devices` to report a device
for the selected CUDA or Vulkan backend. [`LmcppToolChain::prepare`] returns
the validated binary and device list for reuse. For a custom binary, the
launcher enforces explicit CPU and pins the selected CUDA or Vulkan devices if
the binary also lists others. If automatic selection reaches CPU, the custom
server handles device selection and receives your device arguments unchanged.
Explicit GPU requests require a memory report confirming that the GPU holds
model weights.
`device("none")` requests CPU only. `gpu_layers(0)` disables weight offload
but can still use GPU compute buffers. Both skip the weight check.

### Benchmarks

Both benchmarks accept `--backend` and, with CUDA enabled, `--cuda-version`.
They report the resolved backend and the devices holding model weights.
Throughput marks Vulkan in the device column and skips `--mistralrs` for
Vulkan runs. Other GPU rows use CUDA or, on a Mac, Metal.

```sh
cargo bench --bench throughput -- --backend vulkan --device one-gpu /path/to/model.gguf
cargo bench --bench throughput -- --backend cuda --cuda-version 13 /path/to/model.gguf
cargo bench --bench transport -- --backend cpu /path/to/model.gguf
```

By default, throughput measures one GPU, all GPUs when several are visible,
and a shorter CPU workload. An explicit backend or CUDA version limits the
run to that backend. Use `--output` to append to a separate Markdown file
instead of `lmcpp/benches/RESULTS.md`. The optional `--mistralrs` comparison
supports CPU, CUDA and Metal.

---

<!-- cargo-rdme end -->

## What happened to llm_client?

And `llm_devices`, `llm_testing`, `llm_prompt`, `llm_models`, and the other crates that used to be in this repo?

* I moved cross country and took a long time off.
* Supporting local *and* cloud models exploded complexity.
* I realized the goals of llm_client and the goals of most people did not overlap; most people just want an Open AI compatible endpoint. They didn't want a new DSL for building AI agents or low level workflow builders.

So, I decided to narrow my scope, and *start fresh*. The new goal of this project is to be the best Llama.cpp integration possible.

And so, this repo will stick to the barebones and low level LLM implementation details.

Any further tooling built on top of that, will be a different project, which I will link to here once published.

## Contact

Shelby Jenkins - Here or Linkedin 


<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/ShelbyJenkins/llm_client.svg?style=for-the-badge
[contributors-url]: https://github.com/ShelbyJenkins/llm_client/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/ShelbyJenkins/llm_client.svg?style=for-the-badge
[forks-url]: https://github.com/ShelbyJenkins/llm_client/network/members
[stars-shield]: https://img.shields.io/github/stars/ShelbyJenkins/llm_client.svg?style=for-the-badge
[stars-url]: https://github.com/ShelbyJenkins/llm_client/stargazers
[issues-shield]: https://img.shields.io/github/issues/ShelbyJenkins/llm_client.svg?style=for-the-badge
[issues-url]: https://github.com/ShelbyJenkins/llm_client/issues
[license-shield]: https://img.shields.io/github/license/ShelbyJenkins/llm_client.svg?style=for-the-badge
[license-url]: LICENSE
<!-- [linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com -->

