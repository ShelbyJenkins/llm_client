//! Tokens per second on the CPU, on one GPU and on all GPUs together, for lmcpp and
//! optionally for mistral.rs with the same GGUF files.
//!
//! ```sh
//! cargo bench --bench throughput -- /full/path/to/model.gguf
//! cargo bench --bench throughput -- --mistralrs /full/path/to/mistralrs /full/path/to/*.gguf
//! ```
//!
//! Each combination adds a row to `lmcpp/benches/RESULTS.md`. lmcpp downloads the llama.cpp
//! server if it is missing.

use std::{
    cell::OnceCell,
    fmt,
    fs::File,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};

use anyhow::{Context, anyhow, bail, ensure};
use clap::{Parser, ValueEnum};
use common::*;
use lmcpp::{server::process::output::OutputTail, *};
use serde_json::{Value, json};
use sysinfo::{Process, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

mod common;

#[derive(Parser)]
struct Cli {
    /// GGUF files to measure
    #[arg(required = true)]
    models: Vec<PathBuf>,
    /// The `mistralrs` program, to measure it too
    #[arg(long)]
    mistralrs: Option<PathBuf>,
    /// Only measure this one
    #[arg(long)]
    device: Option<Device>,
    /// Added by `cargo bench`
    #[arg(long, hide = true)]
    bench: bool,
}

/// One row of the table.
struct Combination<'a> {
    machine: &'a Machine,
    model: &'a Model,
    device: Device,
    engine: &'a Engine,
    speeds: anyhow::Result<Speeds>,
}

impl Combination<'_> {
    const TABLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/RESULTS.md");
    const TABLE_START: &str = "\
# Tokens per second

Added by `cargo bench --bench throughput`. Each row is one request after a short warm-up. Prompt
tokens are timed until the first piece of the reply, the other tokens from there to the last piece.
Longer texts are slower, so only compare rows with the same lengths. Differences below 10% mean
little.

| machine | model | device | tokens | engine | prompt tokens/s | generation tokens/s |
|---|---|---|---|---|---|---|
";

    fn save(&self) -> anyhow::Result<()> {
        println!("{self}");
        let mut table = File::options()
            .append(true)
            .create(true)
            .open(Self::TABLE)?;
        if table.metadata()?.len() == 0 {
            table.write_all(Self::TABLE_START.as_bytes())?;
        }
        Ok(table.write_all(format!("{self}\n").as_bytes())?)
    }
}

impl fmt::Display for Combination<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let device = match (self.device.gpus(self.machine), self.engine) {
            (0, _) => "CPU".to_owned(),
            (1, _) => "1 GPU".to_owned(),
            (gpus, Engine::Lmcpp) => format!("{gpus} GPUs, split by layer"),
            (gpus, Engine::MistralRs { .. }) => format!("{gpus} GPUs, tensor parallelism"),
        };
        let Workload {
            sentences,
            generated,
        } = self.device.workload();
        let speeds = match &self.speeds {
            Ok(speeds) => format!("{:.1} | {:.1}", speeds.prompt, speeds.generation),
            Err(e) => format!("failed: {} |", self.model.short_reason(e)),
        };
        write!(
            f,
            "| {} | {}, {:.2} GB | {device} | about {} in, {generated} out | {} | {speeds} |",
            self.machine.description,
            self.model.name,
            self.model.bytes as f64 / 1e9,
            sentences * 12 + 4,
            self.engine
        )
    }
}

/// In tokens per second.
struct Speeds {
    prompt: f64,
    generation: f64,
}

impl Speeds {
    fn of(
        engine: &Engine,
        model: &Model,
        device: Device,
        machine: &Machine,
    ) -> anyhow::Result<Self> {
        let gpus = device.gpus(machine);
        ensure!(
            gpus > 0 || model.bytes <= machine.memory_bytes,
            "the file is larger than the main memory"
        );
        let server = engine.start(model, gpus)?;
        Self::measure(&server, model, device.workload()).map_err(|e| server.with_log(e))
    }

    fn measure(server: &Server, model: &Model, workload: Workload) -> anyhow::Result<Self> {
        let Workload {
            sentences,
            generated,
        } = workload;
        // The warm-up, which also counts the prompt tokens, because mistral.rs doesn't do that for
        // a streamed reply. Each sentence adds the same number.
        let count_tokens = |sentences| {
            let usage = &server.complete(&Workload::request(sentences, 16))?["usage"];
            usage["prompt_tokens"].as_u64().context("no prompt tokens")
        };
        let (one, more) = (count_tokens(1)?, count_tokens(41)?);
        ensure!(
            *model.token_counts.get_or_init(|| (one, more)) == (one, more),
            "it doesn't read the prompt as the same number of tokens"
        );
        let prompt_tokens = one + (more - one) / 40 * (sentences - 1);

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
        // Several tokens can arrive as one piece if they form one character. Only lmcpp also
        // sends the exact numbers.
        let usage = &piece["usage"];
        let is_complete = piece["choices"][0]["finish_reason"] == "length"
            && received * 10 >= generated * 9
            && (usage.is_null()
                || usage["completion_tokens"] == generated
                    && usage["prompt_tokens"] == prompt_tokens);
        ensure!(is_complete, "the reply ended after {received} pieces");
        let generation = (last_piece - first_piece).as_secs_f64();
        Ok(Self {
            prompt: prompt_tokens as f64 / first_piece.as_secs_f64(),
            generation: (generated - 1) as f64 / generation,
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
    bytes: u64,
    path: PathBuf,
    /// Of the warm-up prompts, the same for all engines.
    token_counts: OnceCell<(u64, u64)>,
}

impl Model {
    fn new(path: &PathBuf) -> anyhow::Result<Self> {
        let metadata = path
            .metadata()
            .with_context(|| path.display().to_string())?;
        let name = path.file_name().context("no file name")?;
        Ok(Self {
            name: name.to_string_lossy().into_owned(),
            bytes: metadata.len(),
            path: std::path::absolute(path)?,
            token_counts: OnceCell::new(),
        })
    }

    /// One line without paths, because the table is public.
    fn short_reason(&self, e: &anyhow::Error) -> String {
        let text = format!("{e:#}").replace(&*self.path.to_string_lossy(), &self.name);
        let mut log = text.lines().skip(1).filter(|line| !line.contains(" INFO "));
        let error = log.find(|line| line.to_lowercase().contains("error"));
        // The time and the place in the program come before the colon.
        let reason = error.and_then(|line| line.split_once(": "));
        let reason = reason.map_or(text.lines().next().unwrap_or_default(), |(_, reason)| {
            reason
        });
        // The name of the user can contain spaces.
        let home = std::env::home_dir().unwrap_or_default();
        let reason = match home.as_os_str().is_empty() {
            true => reason.to_owned(),
            false => reason.replace(&*home.to_string_lossy(), ""),
        };
        let separators = ['/', '\\'];
        let words = reason
            .split(' ')
            .map(|word| match word.matches(separators).count() {
                0 | 1 => word,
                _ => word.rsplit(separators).next().unwrap_or_default(),
            });
        words.collect::<Vec<_>>().join(" ").replace('|', "/")
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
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
            Self::AllGpus => machine.gpus,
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
    fn start(&self, model: &Model, gpus: usize) -> anyhow::Result<Server> {
        match self {
            Self::Lmcpp => Server::lmcpp(model, gpus),
            Self::MistralRs { program, .. } => {
                Ok(Server::MistralRs(MistralRs::start(program, model, gpus)?))
            }
        }
    }
}

impl fmt::Display for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lmcpp => {
                let llama_cpp = LmcppToolChain::default().repo_tag;
                let lmcpp = env!("CARGO_PKG_VERSION");
                write!(f, "lmcpp {lmcpp}, llama.cpp {llama_cpp}")
            }
            Self::MistralRs { version, .. } => f.write_str(version),
        }
    }
}

/// A running engine that has loaded the model.
enum Server {
    Lmcpp(LmcppServer),
    MistralRs(MistralRs),
}

impl Server {
    fn lmcpp(model: &Model, gpus: usize) -> anyhow::Result<Self> {
        #[cfg(target_os = "macos")]
        let (backend, gpu) = (ComputeBackendConfig::Default, "MTL");
        #[cfg(not(target_os = "macos"))]
        let (backend, gpu) = match gpus {
            0 => (ComputeBackendConfig::Cpu, ""),
            _ => (ComputeBackendConfig::Cuda, "CUDA"),
        };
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
                let devices: Vec<_> = (0..gpus).map(|index| format!("{gpu}{index}")).collect();
                let args = args.device(devices.join(",")).gpu_layers(999);
                args.fit(OnOff::Off).build()
            }
        };
        let server = LmcppServerLauncher::builder()
            .toolchain(LmcppToolChain::builder().compute_backend(backend).build()?)
            .server_args(args)
            .load_budget(Workload::TIME_LIMIT)
            .request_timeout(Workload::TIME_LIMIT)
            .load()?;
        let memory = server.memory.as_ref().context("no report on the memory")?;
        let is_used = |device: &&DeviceMemory| {
            matches!(device.kind, DeviceKind::Gpu { .. }) && device.model > 0
        };
        let used = memory.devices.iter().filter(is_used).count();
        ensure!(used == gpus, "it uses {used} GPUs instead of {gpus}");
        Ok(Self::Lmcpp(server))
    }

    fn with_log(self, e: anyhow::Error) -> anyhow::Error {
        match self {
            Self::Lmcpp(_) => e,
            Self::MistralRs(server) => server.with_log(e),
        }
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

/// Ctrl-C reaches it without this, because it stays in the process group of the benchmark.
struct MistralRs {
    child: Child,
    address: String,
    port: String,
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
        Ok(String::from_utf8(output.stdout)?.trim().to_owned())
    }

    fn start(program: &Path, model: &Model, gpus: usize) -> anyhow::Result<Self> {
        let address = Machine::free_address()?;
        let port = address.port().to_string();
        let context = Workload::CONTEXT.to_string();
        let visible_gpus: Vec<_> = (0..gpus).map(|index| index.to_string()).collect();
        let (log, output) = std::io::pipe()?;
        let mut command = Command::new(program);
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
            // A build for CUDA ignores `--cpu` if it sees several GPUs.
            .env("CUDA_VISIBLE_DEVICES", visible_gpus.join(","))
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
        let mut server = Self {
            child: command.spawn()?,
            address: format!("http://{address}"),
            port,
            agent: config.build().into(),
            log: OutputTail::follow(log),
        };
        drop(command); // It would keep the pipe open.
        let loaded = server.wait_until_loaded();
        // On a Mac, `--kv-cache` is enough.
        #[cfg(not(target_os = "macos"))]
        let loaded = loaded.and_then(|()| server.check_gpus(gpus));
        match loaded {
            Ok(()) => Ok(server),
            Err(e) => Err(server.with_log(e)),
        }
    }

    fn wait_until_loaded(&mut self) -> anyhow::Result<()> {
        let start = Instant::now();
        let health = format!("{}/health", self.address);
        while self.agent.get(&health).call().is_err() {
            if let Some(status) = self.child.try_wait()? {
                bail!("mistral.rs ended ({status})");
            }
            let in_time = start.elapsed() < Workload::TIME_LIMIT;
            ensure!(in_time, "mistral.rs didn't start in time");
            sleep(Duration::from_millis(100));
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn check_gpus(&self, gpus: usize) -> anyhow::Result<()> {
        let mut used = 0;
        // Without a driver there is no GPU to use.
        if let Ok(nvml) = nvml_wrapper::Nvml::init() {
            let mut processes = Vec::new();
            self.for_each_process(|process| processes.push(process.pid().as_u32()));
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

    /// With several GPUs it starts copies of itself with the same arguments, which go on if
    /// only the first one ends.
    fn for_each_process(&self, action: impl FnMut(&Process)) {
        let arguments = ProcessRefreshKind::nothing()
            .without_tasks()
            .with_cmd(UpdateKind::Always);
        let mut system = System::new();
        system.refresh_processes_specifics(ProcessesToUpdate::All, true, arguments);
        let port = ["--port", &self.port];
        let is_ours =
            |process: &&Process| process.cmd().windows(2).any(|arguments| arguments == port);
        system.processes().values().filter(is_ours).for_each(action);
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.for_each_process(|process| {
            let _ = process.kill_and_wait();
        });
    }
}

impl Drop for MistralRs {
    fn drop(&mut self) {
        self.stop();
    }
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    ensure!(!cfg!(debug_assertions), "Use `cargo bench`");
    ensure!(
        std::env::var_os("CUDA_VISIBLE_DEVICES").is_none(),
        "Unset CUDA_VISIBLE_DEVICES, because this program chooses the GPUs itself"
    );
    let models = cli.models.iter().map(Model::new);
    let models: Vec<_> = models.collect::<Result<_, _>>()?;
    let mut engines = vec![Engine::Lmcpp];
    if let Some(program) = cli.mistralrs {
        let version = MistralRs::version(&program)?;
        engines.push(Engine::MistralRs { program, version });
    }
    let machine = Machine::detect()?;
    let mut devices = Device::value_variants()[..=machine.gpus.min(2)].to_vec();
    if let Some(device) = cli.device {
        ensure!(devices.contains(&device), "This computer has too few GPUs");
        devices = vec![device];
    }
    // The CPU goes last, because it heats up a Mac the most.
    devices.reverse();

    for model in &models {
        for &device in &devices {
            for engine in &engines {
                // One without a fan would slow down the later measurements.
                if cfg!(target_os = "macos") {
                    eprintln!("Waiting for the Mac to cool down");
                    sleep(Duration::from_secs(60));
                }
                eprintln!("{}, {} GPUs, {engine}", model.name, device.gpus(&machine));
                let speeds = Speeds::of(engine, model, device, &machine);
                let speeds = speeds.inspect_err(|e| eprintln!("Failed: {e:#}"));
                let combination = Combination {
                    machine: &machine,
                    model,
                    device,
                    engine,
                    speeds,
                };
                combination.save()?;
            }
        }
    }
    Ok(())
}
