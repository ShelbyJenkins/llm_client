use std::{cmp::Ordering, collections::BTreeSet};

/// One computer with one device and one model, measured with one or both engines.
#[derive(Clone, PartialEq)]
pub struct Run {
    pub kind: Kind,
    /// Such as "about 4000 in, 1000 out". Only runs with the same lengths can be compared.
    pub tokens: String,
    pub model: String,
    pub name: String,
    pub system: System,
    pub about: String,
    pub speeds: [Measured; 2],
    /// Not in RESULTS.md, because mistral.rs was an unreleased build.
    pub unreleased: bool,
    /// Lowercase, of the measured hardware only, so that "AMD" doesn't find a GeForce card in a
    /// PC with an AMD processor.
    search: String,
    versions: [String; 2],
    key: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gpu,
    Cpu,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum System {
    Linux,
    Mac,
    Windows,
}

/// The place of an engine in [`Run::speeds`].
#[derive(Clone, Copy, PartialEq)]
pub enum Engine {
    Lmcpp,
    MistralRs,
}

/// The place of a job in the speeds of [`Measured::Done`].
#[derive(Clone, Copy, PartialEq)]
pub enum Job {
    Reading,
    Writing,
}

/// Tokens per second.
#[derive(Clone, Copy, PartialEq)]
pub enum Measured {
    Done([f64; 2]),
    Failed,
    Never,
    /// The run is with Vulkan, which mistral.rs doesn't have.
    Impossible,
}

impl Run {
    const RESULTS: &str = include_str!("../../lmcpp/benches/RESULTS.md");
    /// Measured with a changed copy of the benchmark. The page shows a note below it.
    const UNRELEASED: &str = "| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | mistralrs 90fd806 (unreleased) | 11524.6 | 56.8 |";

    /// A later row replaces an earlier one of the same computer and engine.
    pub fn all() -> Vec<Self> {
        let mut runs: Vec<Self> = Vec::new();
        let rows = Self::RESULTS
            .lines()
            .skip_while(|line| !line.starts_with("|---"))
            .skip(1)
            .filter(|line| line.starts_with('|'))
            .chain([Self::UNRELEASED]);
        for row in rows {
            Self::add(&mut runs, row);
        }
        assert!(runs.len() > 1, "RESULTS.md should have a table");
        runs
    }

    pub fn matches(&self, words: &str) -> bool {
        words
            .to_lowercase()
            .split_whitespace()
            .all(|word| self.search.contains(word))
    }

    /// The fastest first, by the better of the two engines.
    pub fn by_speed(&self, other: &Self, job: Job) -> Ordering {
        let best = |run: &Self| {
            run.speeds
                .iter()
                .filter_map(|measured| measured.speed(job))
                .fold(0.0, f64::max)
        };
        best(other).total_cmp(&best(self))
    }

    pub fn leads(&self, engine: Engine, job: Job) -> bool {
        let other = match engine {
            Engine::Lmcpp => Engine::MistralRs,
            Engine::MistralRs => Engine::Lmcpp,
        };
        let speed = |engine| self.speeds[engine as usize].speed(job);
        speed(engine)
            .zip(speed(other))
            .is_some_and(|(mine, theirs)| mine >= theirs * 1.1)
    }

    fn add(runs: &mut Vec<Self>, row: &str) {
        let cells: Vec<&str> = row.trim_matches('|').split('|').map(str::trim).collect();
        let [machine, file, device, tokens, versions, reading, writing] = cells[..] else {
            panic!("a row of RESULTS.md should have 7 cells: {row}");
        };
        let machine_parts: Vec<&str> = machine.split(", ").collect();
        let [os, cpu, memory, ref cards @ ..] = machine_parts[..] else {
            panic!("a machine should have a system, a processor and memory: {machine}");
        };
        let mut device_parts = device.split(", ");
        let count = device_parts
            .next()
            .expect("`split` gives at least one part");
        // How the engines split a model is their choice, so it doesn't make another run.
        let extra: Vec<&str> = device_parts
            .filter(|how| !matches!(*how, "split by layer" | "tensor parallelism"))
            .collect();

        let system = System::of(os);
        let kind = if count == "CPU" { Kind::Cpu } else { Kind::Gpu };
        let cards: Vec<Card> = match kind {
            Kind::Cpu => Vec::new(),
            Kind::Gpu => {
                let used = count
                    .split(' ')
                    .next()
                    .and_then(|count| count.parse().ok())
                    .expect("a device should be the CPU or a number of GPUs");
                cards
                    .iter()
                    .take(used)
                    .map(|card| Card::new(card))
                    .collect()
            }
        };
        let vulkan = extra.contains(&"Vulkan");
        let backends: Vec<&str> = match (kind, system) {
            (Kind::Cpu, _) => Vec::new(),
            (Kind::Gpu, _) if !extra.is_empty() => extra.clone(),
            (Kind::Gpu, System::Mac) => vec!["Metal"],
            (Kind::Gpu, System::Linux | System::Windows) => vec!["CUDA"],
        };

        let key = [machine, file, count, &extra.join(","), tokens].join("|");
        let index = runs
            .iter()
            .position(|run| run.key == key)
            .unwrap_or_else(|| {
                let name = match kind {
                    Kind::Cpu => Self::processor(cpu),
                    Kind::Gpu => Card::all(&cards),
                };
                let file_name = file.split(", ").next().unwrap_or(file);
                let hardware = match kind {
                    Kind::Cpu => cpu.to_owned(),
                    Kind::Gpu => machine_parts[3..][..cards.len()].join(" "),
                };
                let search = [
                    &hardware,
                    device,
                    &backends.join(" "),
                    system.name(),
                    os,
                    file,
                    &name,
                ]
                .join(" ")
                .to_lowercase();
                runs.push(Self {
                    kind,
                    tokens: tokens.to_owned(),
                    model: Self::model(file_name),
                    name,
                    system,
                    about: String::new(),
                    speeds: [
                        Measured::Never,
                        if vulkan {
                            Measured::Impossible
                        } else {
                            Measured::Never
                        },
                    ],
                    unreleased: false,
                    search,
                    versions: [String::new(), String::new()],
                    key,
                });
                runs.len() - 1
            });

        let run = &mut runs[index];
        let (engine, version) = match versions.strip_prefix("lmcpp ") {
            Some(lmcpp) => {
                let (_, llama_cpp) = lmcpp
                    .split_once(", ")
                    .expect("lmcpp's version should come with llama.cpp's");
                (Engine::Lmcpp, llama_cpp.to_owned())
            }
            None => (
                Engine::MistralRs,
                versions.replacen("mistralrs", "mistral.rs", 1),
            ),
        };
        run.speeds[engine as usize] = match (reading.parse(), writing.parse()) {
            (Ok(reading), Ok(writing)) => Measured::Done([reading, writing]),
            _ => Measured::Failed,
        };
        run.versions[engine as usize] = version;
        run.unreleased |= versions.contains("unreleased");

        let mut about: Vec<String> = backends.into_iter().map(str::to_owned).collect();
        about.push(match &cards[..] {
            [
                Card {
                    memory: Some(each), ..
                },
            ] => (*each).to_owned(),
            [first, rest @ ..] if rest.iter().any(|card| card.name != first.name) => {
                format!("{memory} main memory")
            }
            [
                Card {
                    memory: Some(each), ..
                },
                _,
                ..,
            ] => format!("{each} each"),
            _ => memory.to_owned(),
        });
        let linux = os
            .strip_prefix("Linux (")
            .and_then(|os| os.strip_suffix(')'));
        about.push(linux.unwrap_or(os).to_owned());
        about.extend(
            run.versions
                .iter()
                .filter(|version| !version.is_empty())
                .cloned(),
        );
        // Each part stays on one line.
        run.about = about
            .iter()
            .map(|part| part.replace(' ', "\u{a0}"))
            .collect::<Vec<_>>()
            .join(", ");
    }

    /// `13th Gen Intel(R) Core(TM) i5-13600K` becomes `Intel Core i5-13600K`.
    fn processor(cpu: &str) -> String {
        let cpu = cpu.replace("(R)", "").replace("(TM)", "");
        let cpu = match cpu.split_once("th Gen ") {
            Some((generation, rest)) if generation.bytes().all(|b| b.is_ascii_digit()) => rest,
            _ => &cpu,
        };
        let cpu = cpu.strip_prefix("AMD ").unwrap_or(cpu);
        let cpu = cpu.split(" CPU").next().unwrap_or(cpu);
        match cpu
            .strip_suffix("-Core Processor")
            .and_then(|cpu| cpu.rsplit_once(' '))
        {
            Some((cpu, _cores)) => cpu.to_owned(),
            None => cpu.to_owned(),
        }
    }

    /// `Qwen3-4B-Q4_K_M.gguf` becomes `Qwen3-4B Q4_K_M`.
    fn model(file: &str) -> String {
        let file = file.strip_suffix(".gguf").unwrap_or(file);
        let is_precision = |part: &str| {
            let digits = part
                .trim_start_matches(['I', 'B'])
                .strip_prefix(['Q', 'F'])
                .unwrap_or_default();
            digits.starts_with(|c: char| c.is_ascii_digit())
        };
        match file.rsplit_once('-') {
            Some((model, precision)) if is_precision(precision) => format!("{model} {precision}"),
            _ => file.to_owned(),
        }
    }
}

impl Kind {
    pub const ALL: [Self; 2] = [Self::Gpu, Self::Cpu];

    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "On graphics cards",
            Self::Cpu => "On the processor alone",
        }
    }
}

impl System {
    pub fn name(self) -> &'static str {
        match self {
            Self::Linux => "Linux",
            Self::Mac => "Mac",
            Self::Windows => "Windows",
        }
    }

    pub fn of_all(runs: &[Run]) -> BTreeSet<Self> {
        runs.iter().map(|run| run.system).collect()
    }

    fn of(os: &str) -> Self {
        let os = os.to_lowercase();
        if os.starts_with("mac") {
            Self::Mac
        } else if os.starts_with("win") {
            Self::Windows
        } else {
            Self::Linux
        }
    }
}

impl Measured {
    pub fn speed(&self, job: Job) -> Option<f64> {
        match self {
            Self::Done(speeds) => Some(speeds[job as usize]),
            Self::Failed | Self::Never | Self::Impossible => None,
        }
    }

    pub fn words(&self, job: Job) -> String {
        match self {
            Self::Done(speeds) => {
                let speed = speeds[job as usize];
                if speed < 1000.0 {
                    return format!("{speed:.1}");
                }
                let whole = speed.round() as u64;
                format!("{},{:03}", whole / 1000, whole % 1000)
            }
            Self::Failed => "failed".to_owned(),
            Self::Never => "not measured".to_owned(),
            Self::Impossible => "no Vulkan support".to_owned(),
        }
    }
}

struct Card<'a> {
    name: &'a str,
    memory: Option<&'a str>,
}

impl<'a> Card<'a> {
    /// `NVIDIA GeForce RTX 3090 24 GiB` is an `RTX 3090` with `24 GiB`.
    fn new(card: &'a str) -> Self {
        let card = card.strip_prefix("NVIDIA ").unwrap_or(card);
        let card = card.strip_prefix("GeForce ").unwrap_or(card);
        let memory = card
            .strip_suffix(" GiB")
            .and_then(|card| card.rfind(' '))
            .map(|space| card.split_at(space));
        match memory {
            Some((name, memory)) => Self {
                name,
                memory: Some(memory.trim_start()),
            },
            None => Self {
                name: card.strip_suffix(" GPU").unwrap_or(card),
                memory: None,
            },
        }
    }

    fn all(cards: &[Self]) -> String {
        let [first, rest @ ..] = cards else {
            panic!("a run on graphics cards should name them");
        };
        if rest.is_empty() {
            first.name.to_owned()
        } else if rest.iter().all(|card| card.name == first.name) {
            format!("{} × {}", cards.len(), first.name)
        } else {
            let names: Vec<&str> = cards.iter().map(|card| card.name).collect();
            names.join(" + ")
        }
    }
}
