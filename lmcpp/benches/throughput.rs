//! Tokens per second on the CPU, on one GPU and on all GPUs together, for lmcpp and
//! optionally for mistral.rs with the same GGUF files.
//!
//! ```sh
//! cargo bench --bench throughput -- /full/path/to/model.gguf
//! cargo bench --bench throughput -- --backend vulkan --device one-gpu model.gguf
//! cargo bench --bench throughput -- --backend cuda --cuda-version 13 model.gguf
//! cargo bench --bench throughput -- --mistralrs /full/path/to/mistralrs /full/path/to/*.gguf
//! ```
//!
//! By default, measure each available GPU configuration and a CPU baseline. An explicit
//! backend or CUDA version limits the run to that backend. Each combination adds a row to
//! `lmcpp/benches/RESULTS.md` unless `--output` specifies another file.

use std::{
    cell::OnceCell,
    fmt,
    fs::File,
    io::{BufRead, BufReader, Read, Write},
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
use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessesToUpdate, System};

mod common;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    selection: BackendArgs,
    /// GGUF files to measure
    #[arg(required = true)]
    models: Vec<PathBuf>,
    /// Also measure mistral.rs on a supported device
    #[arg(long)]
    mistralrs: Option<PathBuf>,
    /// Only measure this device configuration
    #[arg(long)]
    device: Option<Device>,
    /// Append to this Markdown table (default lmcpp/benches/RESULTS.md)
    #[arg(long, default_value = Combination::TABLE, hide_default_value = true)]
    output: PathBuf,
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

    fn open_table(path: &Path) -> anyhow::Result<File> {
        let mut table = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(path)
            .with_context(|| path.display().to_string())?;
        let metadata = table.metadata()?;
        ensure!(
            metadata.is_file(),
            "expected a results file: {}",
            path.display()
        );
        if metadata.len() == 0 {
            table.write_all(Self::TABLE_START.as_bytes())?;
        } else {
            // Allow one extra CR per line without reading a whole model by mistake.
            let limit = Self::TABLE_START.len() + Self::TABLE_START.lines().count();
            let mut header = Vec::new();
            (&table).take(limit as u64).read_to_end(&mut header)?;
            ensure!(
                String::from_utf8_lossy(&header)
                    .replace("\r\n", "\n")
                    .starts_with(Self::TABLE_START),
                "refusing to append to an unrelated file: {}",
                path.display()
            );
        }
        Ok(table)
    }
}

impl fmt::Display for Combination<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gpus = self.device.gpus(self.machine);
        let device = match (gpus, self.engine) {
            (0, _) => "CPU".to_owned(),
            (1, _) => "1 GPU".to_owned(),
            (gpus, Engine::Lmcpp) => format!("{gpus} GPUs, split by layer"),
            (gpus, Engine::MistralRs { .. }) => format!("{gpus} GPUs, tensor parallelism"),
        };
        let mut machine = self.machine.description.clone();
        for gpu in &self.machine.devices()[..gpus] {
            machine.push_str(", ");
            machine.push_str(&Machine::describe(gpu));
        }
        let cell = |text: &str| text.replace(['\r', '\n'], " ").replace('|', "/");
        let (tokens, speeds) = match &self.speeds {
            Ok(speeds) => (
                speeds.tokens.as_str(),
                format!("{:.1} | {:.1}", speeds.prompt, speeds.generation),
            ),
            Err(e) => (
                "unknown",
                format!("failed: {} |", cell(&self.model.short_reason(e))),
            ),
        };
        write!(
            f,
            "| {} | {}, {:.2} GB | {device} | {tokens} | {} | {speeds} |",
            cell(&machine),
            cell(&self.model.name),
            self.model.bytes as f64 / 1e9,
            cell(&self.engine.description(self.machine)),
        )
    }
}

/// In tokens per second.
struct Speeds {
    tokens: String,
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
        let server = engine.start(model, machine, gpus)?;
        Self::measure(&server, model, device.workload()).map_err(|e| server.with_log(e))
    }

    fn measure(server: &Server, model: &Model, workload: Workload) -> anyhow::Result<Self> {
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
        ensure!(
            last_piece > first_piece,
            "no measurable generation interval"
        );
        let usage = &piece["usage"];
        let (prompt_tokens, prefix) = if usage.is_null() && matches!(server, Server::MistralRs(_)) {
            // Several tokens can arrive together. Only estimate when counts are unavailable.
            ensure!(received * 10 >= generated * 9, "only {received} pieces");
            ensure!(
                one < more && more <= Workload::CONTEXT,
                "invalid warm-up token counts"
            );
            (one + (more - one) * (sentences - 1) / 40, "about ")
        } else {
            ensure!(
                usage["completion_tokens"] == generated,
                "expected {generated} generated tokens, got {usage}"
            );
            (
                usage["prompt_tokens"]
                    .as_u64()
                    .context("no prompt tokens")?,
                "",
            )
        };
        let generation = (last_piece - first_piece).as_secs_f64();
        Ok(Self {
            tokens: format!("{prefix}{prompt_tokens} in, {generated} out"),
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
        ensure!(
            metadata.is_file() && metadata.len() > 0,
            "expected a nonempty model file: {}",
            path.display()
        );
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
        words.collect::<Vec<_>>().join(" ")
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
            Self::AllGpus => machine.devices().len(),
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
                format!(
                    "lmcpp {}, llama.cpp {tag}, {}",
                    env!("CARGO_PKG_VERSION"),
                    machine.backend()
                )
            }
            Self::MistralRs { version, .. } => version.clone(),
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
        let selected = &machine.devices()[..gpus];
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
                let devices: Vec<_> = selected.iter().map(|gpu| gpu.id.as_str()).collect();
                let args = args.device(devices.join(",")).gpu_layers(999);
                args.fit(OnOff::Off).build()
            }
        };
        let server = machine.server.load(
            args,
            Workload::TIME_LIMIT.into(),
            RetryDelay::default(),
            Workload::TIME_LIMIT.into(),
        )?;
        let used = machine.used_gpus(&server)?;
        ensure!(
            used.len() == gpus
                && selected
                    .iter()
                    .all(|gpu| used.iter().any(|d| d.id == gpu.id)),
            "model weights on {used:?}, expected {selected:?}"
        );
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
        let mut server = Self {
            child: command.spawn()?,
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

    fn stop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        // Workers can outlive the server and lose their parent PID when it exits.
        let mut system = System::new();
        let tree = self.process_tree(&mut system);
        let _ = self.child.kill();
        let _ = self.child.wait();
        for worker in tree.into_iter().skip(1) {
            let _ = worker.kill_and_wait();
        }
    }
}

impl Drop for MistralRs {
    fn drop(&mut self) {
        self.stop();
    }
}

fn main() -> anyhow::Result<()> {
    let mut cli = Cli::parse();
    ensure!(!cfg!(debug_assertions), "Use `cargo bench`");
    if cli.device == Some(Device::Cpu) {
        if cli.selection.automatic() {
            cli.selection = BackendArgs::cpu();
        }
        ensure!(
            cli.selection.backend == BackendArgs::cpu().backend,
            "--device cpu conflicts with a GPU backend or CUDA version"
        );
    }
    let gpu_only = matches!(cli.device, Some(Device::OneGpu | Device::AllGpus));
    #[cfg(any(windows, target_os = "linux"))]
    ensure!(
        !gpu_only || cli.selection.backend != ComputeBackendConfig::Cpu,
        "--backend cpu requires --device cpu or no --device"
    );
    #[cfg(all(
        any(windows, target_os = "linux"),
        not(any(feature = "cuda", all(feature = "vulkan", target_arch = "x86_64")))
    ))]
    ensure!(!gpu_only, "this build has no GPU backend");
    #[cfg(all(
        feature = "vulkan",
        target_arch = "x86_64",
        any(windows, target_os = "linux")
    ))]
    ensure!(
        cli.mistralrs.is_none() || cli.selection.backend != ComputeBackendConfig::Vulkan,
        "cannot verify mistral.rs GPU usage for Vulkan. Omit --mistralrs"
    );
    let models = cli.models.iter().map(Model::new);
    let models: Vec<_> = models.collect::<Result<_, _>>()?;
    let machine = Machine::detect(&cli.selection)?;
    let count = machine.devices().len();
    ensure!(
        !gpu_only || count > 0,
        "no GPU available for the selected backend"
    );
    let mut engines = vec![Engine::Lmcpp];
    if let Some(program) = cli.mistralrs {
        #[cfg(all(
            feature = "vulkan",
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        ))]
        ensure!(
            machine.server.outcome().compute_backend != ComputeBackend::Vulkan,
            "automatic selection chose Vulkan. Omit --mistralrs or choose another backend"
        );
        #[cfg(all(feature = "cuda", any(windows, target_os = "linux")))]
        ensure!(
            count == 0 || std::env::var_os("CUDA_VISIBLE_DEVICES").is_none(),
            "unset CUDA_VISIBLE_DEVICES for GPU comparisons with mistral.rs"
        );
        let version = MistralRs::version(&program)?;
        engines.push(Engine::MistralRs { program, version });
    }
    let mut cases = Vec::new();
    #[cfg(any(windows, target_os = "linux"))]
    let cpu;
    if let Some(device) = cli.device {
        cases.push((device, &machine));
    } else if count == 0 {
        cases.push((Device::Cpu, &machine));
    } else {
        if count > 1 {
            cases.push((Device::AllGpus, &machine));
        }
        cases.push((Device::OneGpu, &machine));
        // The CPU goes last, because it heats up a Mac the most.
        if cli.selection.automatic() {
            #[cfg(any(windows, target_os = "linux"))]
            {
                cpu = Machine::detect(&BackendArgs::cpu())?;
                cases.push((Device::Cpu, &cpu));
            }
            #[cfg(target_os = "macos")]
            cases.push((Device::Cpu, &machine));
        }
    }

    let mut table = Combination::open_table(&cli.output)?;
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
                let speeds = Speeds::of(engine, model, device, machine);
                let speeds = speeds.inspect_err(|e| eprintln!("Failed: {e:#}"));
                failed |= speeds.is_err();
                let combination = Combination {
                    machine,
                    model,
                    device,
                    engine,
                    speeds,
                };
                println!("{combination}");
                writeln!(table, "{combination}")?;
            }
        }
    }
    ensure!(!failed, "one or more benchmark runs failed");
    Ok(())
}
