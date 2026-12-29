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

# lmcpp

Run [llama.cpp's `llama-server`](https://github.com/ggml-org/llama.cpp/tree/b13805/tools/server) from Rust.
You supply a local GGUF model. On first use, lmcpp selects a backend, downloads
the server and caches it. Later launches reuse the installation.
The default is the [b13805 nightly](https://github.com/ggml-org/llama.cpp/releases/tag/b13805).
To use a different build, set `LmcppToolchain::builder().repo_tag("b13368")`
or pass `--repo-tag b13368` to the CLI.

[Website](https://shelbyjenkins.github.io/llm_client/) |
[API reference](https://docs.rs/lmcpp/0.2.0/lmcpp/) |
[crates.io](https://crates.io/crates/lmcpp) |
[GitHub](https://github.com/ShelbyJenkins/llm_client)

## Quick start

Building lmcpp requires Rust 1.92 or newer and a C compiler. The default build
supports CPU, CUDA and Vulkan on x64 Windows and Linux, and Metal on Apple silicon.
If your application stores data with `rkyv` 0.8, read [Compatibility](#compatibility)
before adding lmcpp.

```sh
cargo add lmcpp@0.2
```

Replace the model path with a GGUF file on your computer.

```rust
use lmcpp::*;

fn main() -> LmcppResult<()> {
    run().and(lmcpp::shutdown())
}

fn run() -> LmcppResult<()> {
    let args = ServerArgs::builder()
        .model("/path/to/model.gguf")?
        .build();
    let server = LmcppServerLauncher::builder()
        .server_args(args)
        .load()?;

    let reply = server.completion(
        CompletionRequest::builder()
            .prompt("Three facts about Rust:\n1.")
            .n_predict(64),
    );
    let stopped = server.stop();

    if let Some(text) = reply?.content {
        println!("{text}");
    }
    stopped
}
```

Call `stop()` on each server and `lmcpp::shutdown()` once at application exit.
The example stops the server even when completion fails. Passing `shutdown()`
to `Result::and` ensures it runs even if `run()` returns an error and preserves
the first error.

Dropping a server terminates its child and leaves registration cleanup to a later launch.
A fixed socket can be recovered after a crash if lmcpp recorded its identity on connection.
If the child exits before that point, lmcpp leaves the socket in place and reports the path.
Verify that no listener owns it before removing it.

## Command-line tools

Install both tools and start a server with your own model. Press Ctrl-C to stop it.

```sh
cargo install lmcpp --version 0.2.0 --locked
lmcpp-server-cli -m /path/to/model.gguf
```

`lmcpp-toolchain-cli` installs, validates and removes cached servers.
`lmcpp-server-cli pids` lists running server processes.

## Recording requests locally

Open a `RequestLog` and pass a clone to the launcher to record inference calls
from this Rust handle. Recording is off by default. Direct HTTP requests,
low-level client calls and server health checks bypass the recorder.

```rust,no_run
use lmcpp::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let log = RequestLog::open("requests.holobase")?;
    let result = run(&log);
    let shutdown = lmcpp::shutdown();
    let close = log.close();
    result?;
    shutdown?;
    close?;
    Ok(())
}

fn run(log: &RequestLog) -> Result<(), Box<dyn std::error::Error>> {
    let server = LmcppServerLauncher::builder()
        .server_args(ServerArgs::builder().model("model.gguf")?.build())
        .request_log(log.clone().with_model_label("small-demo").with_hardware_label("desktop"))
        .load()?;
    let reply = server.completion(CompletionRequest::builder().prompt("Once upon a time"));
    let stopped = server.stop();
    eprintln!("{}", log.report()?);
    log.export_jsonl(std::io::stdout().lock())?;
    reply?;
    stopped?;
    Ok(())
}
```

Each `lmcpp.request.v1` line is a `RequestMetrics` value. Use `log.for_each`
to read the same snapshot as Rust values. Prompts, replies and error messages
are excluded. **Keep the Holobase file private.** It maps each canonical model
path, file size and modification time to a random `model_id` within that log.
Moving or touching a file can change its ID. No model contents are hashed.

The JSON export omits the lookup and paths. Optional model and hardware
labels are exported verbatim. Without a hardware label, `log_id` identifies
the log, even if you move it to another machine. Older rows and models with
unavailable file metadata can lack a `model_id`.

Client times include delays between stream reads. Server counters are optional.
Finish or drop streams before exporting. Early drops are marked `abandoned`.
If you filter native `response_fields`, keep `stop`, `index` and `timings`.
Without a final stop marker, a drained stream is marked `incomplete`.

A background writer buffers up to 1,024 samples. A full queue drops samples
without failing inference. Check `log.dropped()` and `log.flush()`. Drop servers
and streams before closing the last handle. If other clones might still be
active, `log.try_close()` returns the handle in `TryCloseErr::InUse(log)` so
you can retry. The file grows until you rotate it.
Each export includes all committed records. Nothing is sent over the network.

### Per-model reports

Use `log.report()?` for a snapshot that includes pending writes. To read a
saved log without starting a server, use `RequestReport::read` or the CLI.

```rust,no_run
use lmcpp::RequestReport;

fn main() -> std::io::Result<()> {
    let report = RequestReport::read("requests.holobase")?;
    println!("{} recorded calls", report.request_count());
    for model in report.models() {
        if let Some(rate) = model.mean_tps {
            println!("{} averaged {rate:.1} tok/s over {} measured requests",
                     model.name, model.measured_count);
        }
    }
    Ok(())
}
```

```sh
lmcpp-server-cli report requests.holobase
lmcpp-server-cli report requests.holobase --json
```

Each group separates model ID and size, hardware label or log ID, backend,
context size and software versions. Without a model ID, the report uses the
model label or, if absent, the session. Every call counts toward outcomes.
Only completed requests with separate timings and at least two generated
tokens per answer contribute to performance statistics.

Mean TPS weights each request equally. Pooled TPS divides total decode steps
by total server decode time. The first token of each answer comes from
prompt processing and is excluded from both rates. The JSON report uses
`lmcpp.report.v1` and returns `null` for unavailable measurements.

## Compatibility

lmcpp uses Holobase to track installations and running servers. Holobase enables
`unaligned`, `little_endian` and `pointer_width_32` on `rkyv` 0.8, even with
lmcpp's default features disabled. Cargo combines these features with those of
other users of the same `rkyv` version. Conflicting options such as `aligned`
can prevent compilation. Changing the [archive format](https://docs.rs/rkyv/0.8.18/rkyv/#format-control)
can make previously saved data unreadable or cause it to be misread.
Check your format and migrate existing data with the old reader before upgrading.

### Upgrading from 0.1

- Supply a local GGUF with `.model(path)?` in place of `.hf_repo(...)` or a URL.
  `ServerArgs.model` is now a required `LocalModelPath`. Saved configurations must
  include a `model` field pointing to an existing file.
- The server CLI takes `-m PATH`. The old `-l`, `-u`, default model and `--webui`
  options are gone. For the web UI, pass an `HttpAccess` with a port and
  `web_ui` enabled to `ServerArgs::builder().http(...)` and use a downloaded server.
- Rename `LmcppToolChain` to `LmcppToolchain`, `LmcppBuildInstallMode` to
  `InstallMode` and `LmcppBuildInstallStatus` to `InstallStatus`. Use
  `InstallMode::Build` for source builds and `InstallMode::Download` (the default)
  for prebuilt servers. Replace `BuildOrInstall` with an explicit choice.
  Read toolchain settings through methods such as `repo_tag()` and `mode()`.
- Previous `state.toml` records stay untouched. If an old installation occupies
  the same tag and backend, set `LLAMA_CPP_INSTALL_DIR` to a fresh directory
  or pass the existing executable to `custom_bin_path`. On Unix the managed
  cache needs a filesystem that reports creation times.
- Include a fallback arm when matching backends or errors. Available backends
  depend on platform and features. `ComputeBackend::Metal` and
  `LmcppToolchain::METAL_ON` are macOS-only.
  Use `ComputeBackendConfig::Default` on macOS. Exchange settings as JSON or
  TOML because numeric enum indices can differ between builds.
- For `LmcppServer::server_status`, pass `server.client()`, the total
  budget, the minimum time per answer and the retry delay. Custom `ServerClient`
  implementations can provide `get_lines_within` for the optional memory report.
- Use builders for server options and requests. Read the server through
  `host()`, `model_name()`, `memory()`, `exit_status()` and `last_output()`.
  Call `server.stop()` to shut down the process and release its socket.
- Import process helpers from `lmcpp::server::process`, path types from
  `lmcpp::server::types` and CLI options from `lmcpp::server::toolchain`.
  Request provider traits live in their endpoint modules under `lmcpp::client`.
- Pass checked tokens with `.prompt(TokenIds::new(ids)?)` or `.tokens(ids)?`
  for detokenization. `LoraAdapter::id` is now `i32`.
- Pass a `u32` up to `i32::MAX` to `.n_predict(...)`. `PredictionLimit::Unlimited`
  sends `-1`, which inherits the server limit on b13805. Choose one output
  constraint with `.grammar(...)` or `.json_schema(...)`.
- Use `ServerArgs::validate()` and `CompletionRequest::validate()` to check
  settings early. The launcher checks model files and options before installing
  a server. Completion and embedding count mismatches now return
  `LmcppError::Client(ClientError::ResponseCount { .. })`.

## Talking to the server

lmcpp sends requests over a Unix-domain socket on every supported platform,
including Windows. Each server gets its own socket by default, so you don't
need to choose a TCP port. Optional `HttpAccess` lets browsers and other
programs reach the same server over HTTP.

### Endpoints
| HTTP Route          | Helper on `LmcppServer` | Request type            | Response type          |
|---------------------|-------------------------|-------------------------|------------------------|
| `POST /completion`  | `completion()`          | `CompletionRequest`   | `CompletionResponse` |
| `POST /completion`  | `completions()`         | `CompletionRequest`   | `Vec<CompletionResponse>` |
| `POST /infill`      | `infill()`              | `InfillRequest`       | `CompletionResponse` |
| `POST /embedding`   | `embedding()`           | `EmbeddingsRequest`   | `EmbeddingResponse`  |
| `POST /embeddings`  | `embeddings()`          | `EmbeddingsRequest`   | `EmbeddingsResponse` |
| `POST /rerank`      | `rerank()`              | `RerankRequest`       | `RerankResponse`     |
| `POST /tokenize`    | `tokenize()`            | `TokenizeRequest`     | `TokenizeResponse`   |
| `POST /detokenize`  | `detokenize()`          | `DetokenizeRequest`   | `DetokenizeResponse` |
| `POST /apply-template` | `apply_template()`  | `serde_json::Value`   | `String`               |
| `GET  /props`       | `props()`               | –                       | `PropsResponse`      |
| `GET /lora-adapters` | `lora_adapters()` | – | `Vec<LoadedLoraAdapter>` |
| `POST /lora-adapters` | `set_lora_adapters()` | `&[LoraAdapter]` | – |
| `GET  /metrics`     | `metrics()`             | –                       | `MetricsResponse`    |
| `GET /slots` | `slots()` | – | `Vec<Slot>` |
| `POST /slots/{id}`  | `save_slot()`, `restore_slot()`, `erase_slot()` | – | `SaveSlotResponse`, `RestoreSlotResponse`, `EraseSlotResponse` |
| *custom*            | `status()` ¹            | –                       | `ServerStatus`       |
| *Open AI*           | `open_ai_v1_*()`        | mostly `serde_json::Value` | mostly `serde_json::Value` |
| `POST /v1/audio/transcriptions` | `open_ai_v1_audio_transcriptions()` | `TranscriptionRequest` | `serde_json::Value` |
| *Anthropic*         | `anthropic_v1_*()`      | `serde_json::Value`   | mostly `serde_json::Value`  |
| `POST /v1/systemone` | `v1_systemone()`       | `serde_json::Value`   | `serde_json::Value`  |

¹ Internal helper for server health.

`completion_stream()`, `completions_stream()`, `infill_stream()`, `open_ai_v1_*_stream()`
and `anthropic_v1_messages_stream()` return the reply piece by piece, as a `ResponseStream`.

### Grouped embeddings and prompt caching

With `embeddings_only(true)` and mean, CLS or last pooling, use
`EmbeddingsRequest::pool_groups` to embed selected ranges of one text input.
Each group returns one vector. Ranges use token positions by default or UTF-8
byte offsets with `PoolUnit::Byte`. The end position is exclusive.
Use b13805 or a custom build with grouped pooling support. Older builds
such as b13368 ignore the ranges and pool the entire input.

Set `ServerArgs::cache_disk` to a `DiskCache` to keep prompts evicted from RAM
across restarts. This experimental feature requires the RAM cache. Choose a
private directory because the files contain readable prompt tokens. Set
`max_size_mib` to limit disk usage. The default is unlimited.

## Supported platforms

| Platform | CPU | CUDA | Vulkan | Metal |
|----------|-----|------|--------|-------|
| Linux x64 | Download or build | Download or build | Download | - |
| Windows x64 | Download or build | Download or build | Download | - |
| macOS ARM64 | - | - | - | Download or build |

### Cargo features

macOS always uses Metal. On Windows and Linux, CPU support is unconditional
and the default features enable `cuda` (NVML) and `vulkan` (ash).
From a checkout of the repository you can build each combination.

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
lmcpp-toolchain-cli install --backend vulkan
lmcpp-server-cli --backend vulkan -m /path/to/local/model.gguf
```

```rust
use lmcpp::*;

let toolchain = LmcppToolchain::builder()
    .compute_backend(ComputeBackendConfig::Vulkan)
    .build()?;
let prepared = toolchain.prepare()?;
println!("{:?}", prepared.devices());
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
for the selected CUDA or Vulkan backend. `LmcppToolchain::prepare` returns
the validated binary and device list for reuse. For a custom binary, the
launcher enforces explicit CPU and pins the selected CUDA or Vulkan devices if
the binary also lists others. If automatic selection reaches CPU, the custom
server handles device selection and receives your device arguments unchanged.
Explicit GPU requests require a memory report confirming that the GPU holds
model weights.
`device("none")` requests CPU only. `gpu_layers(0)` disables weight offload
but can still use GPU compute buffers. Both skip the weight check.

## Testing and benchmarks

From a checkout, set `LMCPP_TEST_MODEL` to a local GGUF file to run the real-server
tests with temporary toolchains and registries. These tests download and build llama.cpp.

```sh
cargo test --features integration-tests --test process --test multiple --test workflow
```

On Windows, the throughput benchmark requires Rust 1.100 or newer to manage
the optional mistral.rs process.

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

Use `--jsonl results.jsonl` in place of `--output` for machine-readable
throughput runs. Each `lmcpp.throughput.v1` line is a
`lmcpp::benchmark::ThroughputRecord` with hardware, model filename, workload
and either raw client timings or a failure. Compare matching workloads and
keep these controlled runs separate from ordinary request logs.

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

