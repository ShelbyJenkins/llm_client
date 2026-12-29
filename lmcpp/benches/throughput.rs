//! Tokens per second on the CPU, on one GPU and on all GPUs together, for lmcpp and
//! optionally for mistral.rs with the same GGUF files.
//!
//! ```sh
//! cargo bench --bench throughput -- /full/path/to/model.gguf
//! cargo bench --bench throughput -- --backend vulkan --device one-gpu model.gguf
//! cargo bench --bench throughput -- --backend cuda --cuda-version 13 model.gguf
//! cargo bench --bench throughput -- --jsonl results.jsonl model.gguf
//! cargo bench --bench throughput -- --mistralrs /full/path/to/mistralrs /full/path/to/*.gguf
//! ```
//!
//! By default, measure each available GPU configuration and a CPU baseline. An explicit
//! backend or CUDA version limits the run to that backend. Each combination adds a row to
//! `lmcpp/benches/RESULTS.md` unless `--output` specifies another file or `--jsonl`
//! selects JSON Lines instead.

use std::{
    cell::OnceCell,
    fmt,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    num::NonZeroU64,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};

use anyhow::{Context, anyhow, bail, ensure};
use clap::{Parser, ValueEnum};
use common::*;
use lmcpp::{
    benchmark::{CountSource, Measurement, Outcome, ThroughputRecord},
    server::process::output::OutputTail,
    *,
};
#[cfg(unix)]
use nix::{
    sys::signal::{Signal, killpg},
    unistd::Pid as GroupId,
};
use serde_json::{Value, json};
#[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessesToUpdate, System};

mod common;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    selection: BackendArgs,
    /// GGUF files to measure
    #[arg(required = true)]
    models: Vec<PathBuf>,
    /// Also measure mistral.rs on supported devices. Skipped when lmcpp selects Vulkan.
    #[arg(long)]
    mistralrs: Option<PathBuf>,
    /// Only measure this device configuration
    #[arg(long)]
    device: Option<Device>,
    /// Append to this Markdown table (default lmcpp/benches/RESULTS.md)
    #[arg(long, default_value = Output::TABLE, hide_default_value = true)]
    output: PathBuf,
    /// Append one controlled throughput record per case instead of Markdown
    #[arg(long, value_name = "PATH", conflicts_with = "output")]
    jsonl: Option<PathBuf>,
    /// Added by `cargo bench`
    #[arg(long, hide = true)]
    bench: bool,
}

enum Output {
    Markdown(File),
    JsonLines { file: File, run_id: String },
}

impl Output {
    const TABLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/RESULTS.md");
    const HISTORY: &str = "\
The rows labeled `lmcpp 0.1.1, llama.cpp b13368` came from development builds
before the 0.2.0 version bump. The manifest still said 0.1.1. The exact build
commits were not recorded. The [table history](https://github.com/ShelbyJenkins/llm_client/commits/main/lmcpp/benches/RESULTS.md)
shows when the measurements were added.

";
    const TITLE: &str = "# Tokens per second\n\n";
    const TABLE_START: &str = "\
Added by `cargo bench --bench throughput`. Each row is one request after a short warm-up. Prompt
tokens are timed until the first piece of the reply, the other tokens from there to the last piece.
Longer texts are slower, so only compare rows with the same lengths. Differences below 10% mean
little.

| machine | model | device | tokens | engine | prompt tokens/s | generation tokens/s |
|---|---|---|---|---|---|---|
";

    fn open(markdown: &Path, jsonl: Option<&Path>) -> anyhow::Result<Self> {
        let path = jsonl.unwrap_or(markdown);
        let mut file = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(path)
            .with_context(|| path.display().to_string())?;
        file.try_lock().context("cannot lock results file")?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file(),
            "expected a results file: {}",
            path.display()
        );
        if jsonl.is_some() {
            let mut reader = BufReader::new(&file);
            let mut line = Vec::new();
            while !reader.fill_buf()?.is_empty() {
                line.clear();
                // Bound the read if the path points at a model by mistake.
                (&mut reader).take(1 << 20).read_until(b'\n', &mut line)?;
                ensure!(
                    line.ends_with(b"\n")
                        && serde_json::from_slice::<ThroughputRecord>(&line).is_ok(),
                    "refusing to append to invalid throughput JSON Lines: {}",
                    path.display()
                );
            }
            return Ok(Self::JsonLines {
                file,
                run_id: uuid::Uuid::new_v4().to_string(),
            });
        }
        if metadata.len() == 0 {
            write!(file, "{}{}", Self::TITLE, Self::TABLE_START)?;
        } else {
            let limit = [Self::TITLE, Self::HISTORY, Self::TABLE_START]
                .iter()
                .map(|part| part.len() + part.lines().count())
                .sum::<usize>();
            let mut header = Vec::new();
            (&file).take(limit as u64).read_to_end(&mut header)?;
            let header = String::from_utf8_lossy(&header).replace("\r\n", "\n");
            ensure!(
                header.strip_prefix(Self::TITLE).is_some_and(|rest| {
                    rest.strip_prefix(Self::HISTORY)
                        .unwrap_or(rest)
                        .starts_with(Self::TABLE_START)
                }),
                "refusing to append to an unrelated file: {}",
                path.display()
            );
            file.seek(SeekFrom::End(-1))?;
            let mut last = [0];
            file.read_exact(&mut last)?;
            ensure!(
                last == *b"\n",
                "incomplete Markdown row in {}",
                path.display()
            );
        }
        Ok(Self::Markdown(file))
    }

    fn append(&mut self, case: &Combination<'_>) -> anyhow::Result<()> {
        match self {
            Self::Markdown(file) => writeln!(file, "{case}")?,
            Self::JsonLines { file, run_id } => {
                let mut line = serde_json::to_vec(&case.record(run_id))?;
                line.push(b'\n');
                file.write_all(&line)?;
            }
        }
        Ok(())
    }
}

struct Combination<'a> {
    machine: &'a Machine,
    hardware: &'a str,
    model: &'a Model,
    device: Device,
    engine: &'a Engine,
    measurement: anyhow::Result<Measurement>,
}

impl Combination<'_> {
    fn record(&self, run_id: &str) -> ThroughputRecord {
        let gpu_count = self.device.gpus(self.machine);
        let workload = self.device.workload();
        let engine = match self.engine {
            Engine::Lmcpp => benchmark::Engine::Lmcpp {
                llama_cpp_tag: self.machine.server.outcome().repo_tag.clone(),
            },
            Engine::MistralRs { version, .. } => benchmark::Engine::MistralRs {
                version: version.clone(),
            },
        };
        let backend = match (gpu_count, self.engine) {
            (0, _) => "CPU".to_owned(),
            (_, Engine::Lmcpp) => self.machine.backend(),
            (_, Engine::MistralRs { .. }) if cfg!(target_os = "macos") => "Metal".to_owned(),
            (_, Engine::MistralRs { .. }) => "CUDA".to_owned(),
        };
        ThroughputRecord {
            schema: benchmark::Schema::V1,
            run_id: run_id.to_owned(),
            lmcpp_version: env!("CARGO_PKG_VERSION").to_owned(),
            engine,
            machine: self.hardware.to_owned(),
            architecture: std::env::consts::ARCH.to_owned(),
            memory_bytes: self.machine.memory_bytes,
            backend,
            gpu_count,
            model: self.model.name.clone(),
            model_bytes: self.model.bytes,
            context_tokens: Workload::CONTEXT,
            prompt_sentences: workload.sentences,
            requested_tokens: workload.generated,
            result: match self.measurement {
                Ok(measured) => Outcome::Measured(measured),
                Err(_) => Outcome::Failed,
            },
        }
    }
}

impl fmt::Display for Combination<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gpus = self.device.gpus(self.machine);
        let mut device = match (gpus, self.engine) {
            (0, _) => "CPU".to_owned(),
            (1, _) => "1 GPU".to_owned(),
            (gpus, Engine::Lmcpp) => format!("{gpus} GPUs, split by layer"),
            (gpus, Engine::MistralRs { .. }) => format!("{gpus} GPUs, tensor parallelism"),
        };
        if gpus > 0 && self.machine.is_vulkan() {
            device.push_str(", Vulkan");
        }
        let Workload {
            sentences,
            generated,
        } = self.device.workload();
        let (tokens, speeds) = match &self.measurement {
            Ok(measured) => (
                measured.prompt_tokens,
                format!(
                    "{:.1} | {:.1}",
                    measured.prompt_per_second(),
                    measured.generation_per_second()
                ),
            ),
            // Only the fixed error context is public. Full server logs stay on stderr.
            Err(e) => (sentences * 12 + 4, format!("failed: {e} |")),
        };
        write!(
            f,
            "| {} | {}, {:.2} GB | {device} | about {tokens} in, {generated} out | {} | {speeds} |",
            self.hardware,
            self.model.name,
            self.model.bytes.get() as f64 / 1e9,
            self.engine.description(self.machine),
        )
    }
}

impl Combination<'_> {
    fn run(
        engine: &Engine,
        model: &Model,
        device: Device,
        machine: &Machine,
    ) -> anyhow::Result<Measurement> {
        let gpus = device.gpus(machine);
        ensure!(
            gpus > 0 || model.bytes.get() <= machine.memory_bytes,
            "the file is larger than the main memory"
        );
        let server = engine
            .start(model, machine, gpus)
            .context("could not load the model on the requested devices")?;
        let result = Self::measure(&server, model, device.workload());
        match server {
            Server::Lmcpp(server) => Machine::finish(
                result.context("completion failed"),
                server.stop().context("server shutdown failed"),
            ),
            Server::MistralRs(server) => result
                .map_err(|e| server.with_log(e))
                .context("completion failed"),
        }
    }

    fn measure(server: &Server, model: &Model, workload: Workload) -> anyhow::Result<Measurement> {
        let Workload {
            sentences,
            generated,
        } = workload;
        // Compare tokenization during warm-up. Some mistral.rs streams omit usage.
        let count_tokens = |sentences| {
            let usage = &server.complete(&Workload::request(sentences, 16))?["usage"];
            usage["prompt_tokens"].as_u64().context("no prompt tokens")
        };
        let (one, more) = (count_tokens(1)?, count_tokens(41)?);
        ensure!(
            *model.token_counts.get_or_init(|| (one, more)) == (one, more),
            "it doesn't read the prompt as the same number of tokens"
        );

        let request = Workload::request(sentences, generated);
        let start = Instant::now();
        let mut pieces = server.stream(&request)?;
        let mut piece = pieces.next().context("an empty reply")??;
        let first_piece = start.elapsed();
        let (mut last_piece, mut received) = (first_piece, 1);
        for next in pieces {
            piece = next?;
            last_piece = start.elapsed();
            received += 1;
        }
        ensure!(
            piece["choices"][0]["finish_reason"] == "length",
            "the reply ended after {received} pieces"
        );
        let usage = &piece["usage"];
        let (prompt_tokens, count_source) =
            if usage.is_null() && matches!(server, Server::MistralRs(_)) {
                // Several tokens can arrive together. Only estimate when counts are unavailable.
                ensure!(received * 10 >= generated * 9, "only {received} pieces");
                ensure!(
                    one < more && more <= Workload::CONTEXT,
                    "invalid warm-up token counts"
                );
                (
                    one + (more - one) * (sentences - 1) / 40,
                    CountSource::Estimated,
                )
            } else {
                ensure!(
                    usage["completion_tokens"] == generated,
                    "expected {generated} generated tokens, got {usage}"
                );
                (
                    usage["prompt_tokens"]
                        .as_u64()
                        .context("no prompt tokens")?,
                    CountSource::Reported,
                )
            };
        Ok(Measurement {
            count_source,
            warmup_prompt_tokens: [one, more],
            prompt_tokens,
            generated_tokens: generated.try_into()?,
            received_pieces: received,
            first_piece_ns: NonZeroU64::new(first_piece.as_nanos().try_into()?)
                .context("no measurable time to first piece")?,
            generation_ns: NonZeroU64::new((last_piece - first_piece).as_nanos().try_into()?)
                .context("no measurable generation interval")?,
        })
    }
}

/// The same for all engines and computers. After a change here, new rows can't be compared with
/// earlier ones.
struct Workload {
    /// Of the prompt, 12 tokens each with Qwen3 and 4 more at the start. mistral.rs is slower on
    /// ARM CPUs if the sum isn't a multiple of 4.
    sentences: u64,
    generated: u64,
}

impl Workload {
    /// Many CPUs would need several minutes for the long one.
    const CPU: Self = Self {
        sentences: 42,
        generated: 250,
    };
    const GPU: Self = Self {
        sentences: 333,
        generated: 1000,
    };
    const CONTEXT: u64 = 8192;
    /// For a start as well as for a request.
    const TIME_LIMIT: Duration = Duration::from_secs(600);

    /// The number keeps the beginning from being reused for another prompt.
    fn request(sentences: u64, tokens: u64) -> Value {
        let text = vec!["The cat sat by the door and looked at the rain."; sentences as usize];
        json!({
            "model": "default",
            "prompt": format!("{}. {}", 100 + sentences, text.join(" ")),
            "max_tokens": tokens,
            "temperature": 0.0,
            "ignore_eos": true,
        })
    }
}

struct Model {
    name: String,
    bytes: NonZeroU64,
    path: PathBuf,
    /// Of the warm-up prompts, the same for all engines.
    token_counts: OnceCell<(u64, u64)>,
}

impl Model {
    fn new(path: &PathBuf) -> anyhow::Result<Self> {
        let metadata = path
            .metadata()
            .with_context(|| path.display().to_string())?;
        let bytes = NonZeroU64::new(metadata.len())
            .filter(|_| metadata.is_file())
            .with_context(|| format!("expected a nonempty model file: {}", path.display()))?;
        let name = path.file_name().context("no file name")?;
        Ok(Self {
            name: name.to_string_lossy().replace([',', '|', '\r', '\n'], " "),
            bytes,
            path: std::path::absolute(path)?,
            token_counts: OnceCell::new(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Device {
    Cpu,
    OneGpu,
    AllGpus,
}

impl Device {
    fn gpus(self, machine: &Machine) -> usize {
        match self {
            Self::Cpu => 0,
            Self::OneGpu => 1,
            Self::AllGpus => machine.gpu_count(),
        }
    }

    fn workload(self) -> Workload {
        match self {
            Self::Cpu => Workload::CPU,
            Self::OneGpu | Self::AllGpus => Workload::GPU,
        }
    }
}

enum Engine {
    Lmcpp,
    MistralRs { program: PathBuf, version: String },
}

impl Engine {
    fn start(&self, model: &Model, machine: &Machine, gpus: usize) -> anyhow::Result<Server> {
        match self {
            Self::Lmcpp => Server::lmcpp(model, machine, gpus),
            Self::MistralRs { program, .. } => {
                Ok(Server::MistralRs(MistralRs::start(program, model, gpus)?))
            }
        }
    }

    fn description(&self, machine: &Machine) -> String {
        match self {
            Self::Lmcpp => {
                let tag = &machine.server.outcome().repo_tag;
                format!("lmcpp {}, llama.cpp {tag}", env!("CARGO_PKG_VERSION"))
            }
            Self::MistralRs { version, .. } => format!("mistralrs {version}"),
        }
    }
}

/// A running engine that has loaded the model.
enum Server {
    Lmcpp(LmcppServer),
    MistralRs(MistralRs),
}

impl Server {
    fn lmcpp(model: &Model, machine: &Machine, gpus: usize) -> anyhow::Result<Self> {
        let selected: Vec<_> = machine
            .server
            .devices()
            .iter()
            .take(gpus)
            .map(|gpu| gpu.id.as_str())
            .collect();
        let args = ServerArgs::builder()
            .model(model.path.clone())?
            .ctx_size(Workload::CONTEXT)
            .cache_ram(0)
            .no_cache_prompt(true)
            .verbosity(1);
        let args = match gpus {
            0 => args.device("none").build(),
            // A model that is too large fails instead of moving to the CPU.
            _ => {
                // Metal selects its single device itself.
                #[cfg(any(windows, target_os = "linux"))]
                let args = args.device(selected.join(","));
                args.gpu_layers(999).fit(OnOff::Off).build()
            }
        };
        let server = machine.server.load(
            args,
            Workload::TIME_LIMIT.into(),
            RetryDelay::default(),
            Workload::TIME_LIMIT.into(),
        )?;
        let placement = Machine::used_gpus(&server).and_then(|used| {
            ensure!(
                used.len() == gpus && selected.iter().all(|id| used.contains(id)),
                "model weights on {used:?}, expected {gpus} GPUs"
            );
            Ok(())
        });
        if let Err(error) = placement {
            return Machine::finish(Err(error), server.stop().context("server shutdown failed"));
        }
        Ok(Self::Lmcpp(server))
    }

    fn complete(&self, body: &Value) -> anyhow::Result<Value> {
        Ok(match self {
            Self::Lmcpp(server) => server.open_ai_v1_completions(body)?,
            Self::MistralRs(server) => server.post(body)?.read_json()?,
        })
    }

    fn stream(&self, body: &Value) -> anyhow::Result<ResponseStream<Value>> {
        Ok(match self {
            Self::Lmcpp(server) => server.open_ai_v1_completions_stream(body)?,
            Self::MistralRs(server) => {
                let mut body = body.clone();
                body["stream"] = true.into();
                let lines = BufReader::new(server.post(&body)?.into_reader()).lines();
                ResponseStream::new(Box::new(lines.map(|line| line.map_err(Into::into))))
            }
        })
    }
}

// The benchmark runs one server at a time. Ctrl-C must also stop its separate group.
#[cfg(unix)]
static MISTRAL_GROUP: std::sync::Mutex<Option<GroupId>> = std::sync::Mutex::new(None);

struct MistralRs {
    child: Child,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
    address: String,
    agent: ureq::Agent,
    log: OutputTail,
}

impl MistralRs {
    fn version(program: &Path) -> anyhow::Result<String> {
        let output = Command::new(program).arg("--version").output();
        let output = output.with_context(|| program.display().to_string())?;
        ensure!(
            output.status.success(),
            "mistralrs --version failed: {output:?}"
        );
        let text = String::from_utf8(output.stdout)?;
        let version = text
            .split_whitespace()
            .find(|part| {
                part.starts_with(|c: char| c.is_ascii_digit())
                    && part.chars().all(|c| c.is_ascii_digit() || c == '.')
            })
            .context("missing mistralrs version")?;
        Ok(version.to_owned())
    }

    fn start(program: &Path, model: &Model, gpus: usize) -> anyhow::Result<Self> {
        let address = Machine::free_address()?;
        let port = address.port().to_string();
        let context = Workload::CONTEXT.to_string();
        let (log, output) = std::io::pipe()?;
        let mut command = Command::new(program);
        #[cfg(any(windows, target_os = "linux"))]
        {
            // A CUDA build ignores `--cpu` if it sees several GPUs.
            let visible_gpus: Vec<_> = (0..gpus).map(|index| index.to_string()).collect();
            command.env("CUDA_VISIBLE_DEVICES", visible_gpus.join(","));
        }
        command
            .args(["serve", "--host", "127.0.0.1", "--port", &port, "--no-ui"])
            .args([
                "--disable-access-log",
                "--max-seqs",
                "1",
                "--prefix-cache-n",
                "0",
            ])
            .args(["--max-model-len", &context, "-f"])
            .arg(&model.path)
            .env("HF_HUB_OFFLINE", "1")
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output);
        match gpus {
            0 => command.arg("--cpu"),
            // Otherwise it takes nearly all memory. Without a GPU this stops the start.
            _ => command.args(["--kv-cache", &format!("{context}tokens")]),
        };
        let config = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(Workload::TIME_LIMIT));
        #[cfg(unix)]
        let child = {
            use std::os::unix::process::CommandExt;
            let mut group = MISTRAL_GROUP.lock().unwrap();
            ensure!(group.is_none(), "mistral.rs is already running");
            let child = command.process_group(0).spawn()?;
            *group = Some(GroupId::from_raw(child.id() as i32));
            child
        };
        #[cfg(windows)]
        let (child, job) = Self::spawn_in_job(&mut command)?;
        let mut server = Self {
            child,
            #[cfg(windows)]
            job: Some(job),
            address: format!("http://{address}"),
            agent: config.build().into(),
            log: OutputTail::follow(log),
        };
        drop(command); // It would keep the pipe open.
        let loaded = server.wait_until_loaded();
        // On a Mac, `--kv-cache` is enough.
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        let loaded = loaded.and_then(|()| {
            if gpus == 0 {
                Ok(())
            } else {
                server.check_gpus(gpus)
            }
        });
        match loaded {
            Ok(()) => Ok(server),
            Err(e) => Err(server.with_log(e)),
        }
    }

    #[cfg(windows)]
    #[clippy::msrv = "1.100"] // ChildExt::main_thread_handle is only needed by this benchmark.
    fn spawn_in_job(
        command: &mut Command,
    ) -> anyhow::Result<(Child, std::os::windows::io::OwnedHandle)> {
        use std::os::windows::{
            io::{AsRawHandle, FromRawHandle, OwnedHandle},
            process::{ChildExt, CommandExt},
        };

        use windows::Win32::{
            Foundation::HANDLE,
            System::{
                JobObjects::*,
                Threading::{CREATE_SUSPENDED, ResumeThread},
            },
        };

        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: The unnamed job has a single owner. The buffer matches the information class.
        let job = unsafe {
            let handle = CreateJobObjectW(None, None)?;
            let job = OwnedHandle::from_raw_handle(handle.0);
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as _,
                std::mem::size_of_val(&limits) as _,
            )?;
            job
        };
        // A worker spawned before assignment would escape the job.
        let mut child = command.creation_flags(CREATE_SUSPENDED.0).spawn()?;
        // SAFETY: The job, process and suspended main thread stay alive throughout both calls.
        let start = unsafe {
            AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle()))
                .and_then(|()| {
                    if ResumeThread(HANDLE(child.main_thread_handle().as_raw_handle())) == u32::MAX
                    {
                        return Err(windows::core::Error::from_win32());
                    }
                    Ok(())
                })
        };
        if let Err(error) = start {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error.into());
        }
        Ok((child, job))
    }

    fn wait_until_loaded(&mut self) -> anyhow::Result<()> {
        let start = Instant::now();
        let health = format!("{}/health", self.address);
        while self.agent.get(&health).call().is_err() {
            #[cfg(windows)]
            if let Some(status) = self.child.try_wait()? {
                bail!("mistral.rs ended ({status})");
            }
            #[cfg(unix)]
            {
                use nix::libc::{self, P_PID, WEXITED, WNOHANG, WNOWAIT};
                // Keep the exited leader unreaped so its group ID cannot be reused before stop.
                // SAFETY: waitid receives a writable, zeroed siginfo_t for this child only.
                let exited = unsafe {
                    let mut info = std::mem::zeroed();
                    let flags = WEXITED | WNOHANG | WNOWAIT;
                    if libc::waitid(P_PID, self.child.id(), &mut info, flags) < 0 {
                        return Err(std::io::Error::last_os_error().into());
                    }
                    info.si_pid() != 0
                };
                if exited {
                    self.stop();
                    bail!("mistral.rs ended ({})", self.child.wait()?);
                }
            }
            let in_time = start.elapsed() < Workload::TIME_LIMIT;
            ensure!(in_time, "mistral.rs didn't start in time");
            sleep(Duration::from_millis(100));
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    fn check_gpus(&self, gpus: usize) -> anyhow::Result<()> {
        let mut used = 0;
        // Without a driver there is no GPU to use.
        if let Ok(nvml) = nvml_wrapper::Nvml::init() {
            let processes: Vec<_> = self
                .process_tree(&mut System::new())
                .iter()
                .map(|process| process.pid().as_u32())
                .collect();
            for index in 0..nvml.device_count()? {
                let running = nvml.device_by_index(index)?.running_compute_processes()?;
                used += usize::from(running.iter().any(|one| processes.contains(&one.pid)));
            }
        }
        ensure!(
            used == gpus,
            "mistral.rs uses {used} GPUs instead of {gpus}"
        );
        Ok(())
    }

    fn with_log(mut self, e: anyhow::Error) -> anyhow::Error {
        self.stop();
        anyhow!("{e:#}\nThe end of its log:\n{}", self.log.last_lines())
    }

    fn post(&self, body: &Value) -> anyhow::Result<ureq::Body> {
        let request = self.agent.post(format!("{}/v1/completions", self.address));
        // As an error the status would hide the reason in the reply.
        let request = request.config().http_status_as_error(false).build();
        let mut reply = request.send_json(body)?;
        if !reply.status().is_success() {
            bail!("{}", reply.body_mut().read_to_string()?);
        }
        Ok(reply.into_body())
    }

    /// The server first, then its workers. A reused parent PID can point to a newer process.
    #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
    fn process_tree<'a>(&self, system: &'a mut System) -> Vec<&'a Process> {
        system.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing().without_tasks(),
        );
        let Some(server) = system.process(Pid::from_u32(self.child.id())) else {
            return Vec::new();
        };
        let mut tree = vec![server];
        let mut next = 0;
        while let Some(&parent) = tree.get(next) {
            for worker in system.processes().values() {
                if worker.parent() == Some(parent.pid())
                    && worker.start_time() >= parent.start_time()
                    && worker.pid() != server.pid()
                {
                    tree.push(worker);
                }
            }
            next += 1;
        }
        tree
    }

    #[cfg(unix)]
    fn stop_group() {
        if let Some(group) = MISTRAL_GROUP.lock().unwrap().take() {
            let _ = killpg(group, Signal::SIGKILL);
        }
    }

    fn stop(&mut self) {
        #[cfg(unix)]
        Self::stop_group();
        #[cfg(windows)]
        drop(self.job.take());
        let _ = self.child.wait();
    }
}

impl Drop for MistralRs {
    fn drop(&mut self) {
        self.stop();
    }
}

fn main() -> anyhow::Result<()> {
    Machine::finish(
        Cli::parse().run(),
        lmcpp::shutdown().context("registry shutdown failed"),
    )
}

impl Cli {
    fn run(mut self) -> anyhow::Result<()> {
        ensure!(!cfg!(debug_assertions), "Use `cargo bench`");
        if self.device == Some(Device::Cpu) {
            if self.selection.automatic() {
                self.selection = BackendArgs::cpu();
            }
            ensure!(
                self.selection.backend == BackendArgs::cpu().backend,
                "--device cpu conflicts with a GPU backend or CUDA version"
            );
        }
        let gpu_only = matches!(self.device, Some(Device::OneGpu | Device::AllGpus));
        #[cfg(any(windows, target_os = "linux"))]
        ensure!(
            !gpu_only || self.selection.backend != ComputeBackendConfig::Cpu,
            "--backend cpu requires --device cpu or no --device"
        );
        #[cfg(all(
            any(windows, target_os = "linux"),
            not(any(feature = "cuda", all(feature = "vulkan", target_arch = "x86_64")))
        ))]
        ensure!(!gpu_only, "this build has no GPU backend");
        let models = self.models.iter().map(Model::new);
        let models: Vec<_> = models.collect::<Result<_, _>>()?;
        let machine = Machine::detect(&self.selection)?;
        let count = machine.gpu_count();
        ensure!(
            !gpu_only || count > 0,
            "no GPU available for the selected backend"
        );
        let hardware = machine.table_description()?;
        let mut engines = vec![Engine::Lmcpp];
        if machine.is_vulkan() && self.mistralrs.take().is_some() {
            eprintln!("Skipping mistral.rs for Vulkan.");
        }
        if let Some(program) = self.mistralrs {
            #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
            ensure!(
                count == 0 || std::env::var_os("CUDA_VISIBLE_DEVICES").is_none(),
                "unset CUDA_VISIBLE_DEVICES for GPU comparisons with mistral.rs"
            );
            let version = MistralRs::version(&program)?;
            #[cfg(unix)]
            ctrlc::set_handler(|| {
                MistralRs::stop_group();
                std::process::exit(130);
            })?;
            engines.push(Engine::MistralRs { program, version });
        }
        let mut cases = Vec::new();
        #[cfg(any(windows, target_os = "linux"))]
        let cpu;
        if let Some(device) = self.device {
            cases.push((device, &machine));
        } else if count == 0 {
            cases.push((Device::Cpu, &machine));
        } else {
            if count > 1 {
                cases.push((Device::AllGpus, &machine));
            }
            cases.push((Device::OneGpu, &machine));
            // The CPU goes last, because it heats up a Mac the most.
            if self.selection.automatic() {
                #[cfg(any(windows, target_os = "linux"))]
                {
                    cpu = Machine::detect(&BackendArgs::cpu())?;
                    cases.push((Device::Cpu, &cpu));
                }
                #[cfg(target_os = "macos")]
                cases.push((Device::Cpu, &machine));
            }
        }

        let mut output = Output::open(&self.output, self.jsonl.as_deref())?;
        let mut failed = false;
        for model in &models {
            for &(device, machine) in &cases {
                for engine in &engines {
                    // One without a fan would slow down the later measurements.
                    if cfg!(target_os = "macos") {
                        eprintln!("Waiting for the Mac to cool down");
                        sleep(Duration::from_secs(60));
                    }
                    eprintln!(
                        "{}, {device:?}, {}",
                        model.name,
                        engine.description(machine)
                    );
                    let measurement = Combination::run(engine, model, device, machine)
                        .inspect_err(|e| eprintln!("Failed: {e:#}"));
                    failed |= measurement.is_err();
                    let combination = Combination {
                        machine,
                        hardware: &hardware,
                        model,
                        device,
                        engine,
                        measurement,
                    };
                    println!("{combination}");
                    output.append(&combination)?;
                }
            }
        }
        ensure!(!failed, "one or more benchmark runs failed");
        Ok(())
    }
}
