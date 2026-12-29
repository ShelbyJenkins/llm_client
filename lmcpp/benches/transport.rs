//! What a call costs over lmcpp's socket and over HTTP, with the same server and requests.
//!
//! ```sh
//! cargo bench --bench transport -- /full/path/to/model.gguf
//! cargo bench --bench transport -- --backend vulkan /full/path/to/model.gguf
//! ```
//!
//! A tiny model shows the most. The second lmcpp column is a control: a difference that isn't
//! clearly larger than the one there is noise.

use std::{
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    thread::sleep,
    time::{Duration, Instant},
};

use anyhow::{Context, ensure};
use clap::Parser;
use common::*;
use lmcpp::{server::ipc::ServerClient, *};
use serde_json::{Value, json};

mod common;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    selection: BackendArgs,
    /// A GGUF file
    model: PathBuf,
    /// Added by `cargo bench`
    #[arg(long, hide = true)]
    bench: bool,
}

struct Request {
    name: &'static str,
    path: &'static str,
    /// `None` for GET.
    body: Option<Vec<u8>>,
    /// To be generated.
    tokens: Option<u64>,
}

impl Request {
    const STREAMED_TOKENS: u64 = 128;

    fn all() -> [Self; 4] {
        let body = |body: Value| Some(body.to_string().into_bytes());
        let completion = |name, tokens| Self {
            name,
            path: "/completion",
            body: body(json!({
                "prompt": "Once upon a time",
                "n_predict": tokens,
                "temperature": 0.0,
                "ignore_eos": true,
                "stream": tokens == Self::STREAMED_TOKENS,
            })),
            tokens: Some(tokens),
        };
        [
            Self {
                name: "`GET /props`",
                path: "/props",
                body: None,
                tokens: None,
            },
            Self {
                name: "`/tokenize`, one word and 100 KB to ignore",
                path: "/tokenize",
                body: body(json!({ "content": "word", "ignored": "x".repeat(100_000) })),
                tokens: None,
            },
            completion("1 token", 1),
            completion("128 tokens, streamed", Self::STREAMED_TOKENS),
        ]
    }

    fn is_streamed(&self) -> bool {
        self.tokens == Some(Self::STREAMED_TOKENS)
    }
}

/// Gets the reply, a streamed one piece by piece. Pieces can be empty.
type OnPiece<'a> = &'a mut dyn FnMut(String);

trait Transport {
    fn send(&mut self, request: &Request, on_piece: OnPiece) -> anyhow::Result<()>;
}

impl Transport for &dyn ServerClient {
    fn send(&mut self, request: &Request, on_piece: OnPiece) -> anyhow::Result<()> {
        match &request.body {
            None => on_piece(String::from_utf8(self.get_raw(request.path)?)?),
            Some(body) if request.is_streamed() => {
                for line in self.post_lines(request.path, body)? {
                    on_piece(line?);
                }
            }
            Some(body) => on_piece(String::from_utf8(self.post_raw(request.path, body)?)?),
        }
        Ok(())
    }
}

/// HTTP by hand, over one kept connection.
struct RawHttp {
    server: SocketAddr,
    connection: Option<BufReader<TcpStream>>,
}

impl RawHttp {
    fn connect(&mut self) -> std::io::Result<BufReader<TcpStream>> {
        if let Some(kept) = self.connection.take() {
            let stream = kept.get_ref();
            // The server closes it after 5 seconds without a request.
            stream.set_nonblocking(true)?;
            let peeked = stream.peek(&mut [0]);
            stream.set_nonblocking(false)?;
            if matches!(peeked, Err(e) if e.kind() == ErrorKind::WouldBlock) {
                return Ok(kept);
            }
        }
        let stream = TcpStream::connect(self.server)?;
        stream.set_nodelay(true)?;
        Ok(BufReader::new(stream))
    }
}

impl Transport for RawHttp {
    fn send(&mut self, request: &Request, on_piece: OnPiece) -> anyhow::Result<()> {
        let mut connection = self.connect()?;
        let method = if request.body.is_some() {
            "POST"
        } else {
            "GET"
        };
        let body = request.body.as_deref().unwrap_or_default();
        let mut message = format!(
            "{method} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n",
            request.path,
            self.server,
            body.len()
        )
        .into_bytes();
        message.extend_from_slice(body);
        connection.get_mut().write_all(&message)?;

        let mut line = String::new();
        connection.read_line(&mut line)?;
        ensure!(line.starts_with("HTTP/1.1 200"), "the reply is {line:?}");
        let (mut length, mut is_kept) = (None, true);
        loop {
            line.clear();
            connection.read_line(&mut line)?;
            match line.trim_end().to_ascii_lowercase().split_once(": ") {
                Some(("content-length", value)) => length = Some(value.parse()?),
                Some(("connection", "close")) => is_kept = false,
                Some(_) => (),
                None => break,
            }
        }
        let mut read_piece = |connection: &mut BufReader<_>, length| -> anyhow::Result<()> {
            let mut piece = vec![0; length];
            connection.read_exact(&mut piece)?;
            on_piece(String::from_utf8(piece)?);
            Ok(())
        };
        match length {
            Some(length) => read_piece(&mut connection, length)?,
            // The server sends each piece as a chunk, and an empty one at the end.
            None => loop {
                line.clear();
                connection.read_line(&mut line)?;
                let length = usize::from_str_radix(line.trim_end(), 16)?;
                read_piece(&mut connection, length)?;
                connection.read_line(&mut line)?;
                if length == 0 {
                    break;
                }
            },
        }
        self.connection = is_kept.then_some(connection);
        Ok(())
    }
}

/// HTTP as a program would normally use it.
struct Ureq {
    server: SocketAddr,
    agent: ureq::Agent,
}

impl Ureq {
    fn new(server: SocketAddr, kept_connections: usize) -> Self {
        let config = ureq::Agent::config_builder().proxy(None);
        let config = config.max_idle_connections(kept_connections).build();
        Self {
            server,
            agent: config.into(),
        }
    }
}

impl Transport for Ureq {
    fn send(&mut self, request: &Request, on_piece: OnPiece) -> anyhow::Result<()> {
        let url = format!("http://{}{}", self.server, request.path);
        let reply = match &request.body {
            None => self.agent.get(url).call()?,
            Some(body) => {
                let post = self.agent.post(url).content_type("application/json");
                post.send(&body[..])?
            }
        };
        let mut body = reply.into_body();
        if !request.is_streamed() {
            on_piece(body.read_to_string()?);
            return Ok(());
        }
        for line in BufReader::new(body.into_reader()).lines() {
            on_piece(line?);
        }
        Ok(())
    }
}

/// In µs from the start of a call.
#[derive(Clone, Copy)]
struct Timing {
    first_piece: f64,
    last_piece: f64,
}

impl Timing {
    fn measure(transport: &mut dyn Transport, request: &Request) -> anyhow::Result<Self> {
        let start = Instant::now();
        let (mut first_piece, mut last_piece, mut reply) = (None, 0.0, String::new());
        transport.send(request, &mut |piece| {
            if !piece.is_empty() {
                last_piece = start.elapsed().as_secs_f64() * 1e6;
                first_piece.get_or_insert(last_piece);
                reply = piece;
            }
        })?;
        let reply: Value = serde_json::from_str(reply.trim_start_matches("data: "))?;
        let tokens = reply["tokens_predicted"].as_u64();
        ensure!(tokens == request.tokens, "it generated {tokens:?} tokens");
        Ok(Self {
            first_piece: first_piece.context("an empty reply")?,
            last_piece,
        })
    }

    fn per_token(self) -> f64 {
        (self.last_piece - self.first_piece) / (Request::STREAMED_TOKENS - 1) as f64
    }
}

/// All calls of one request with one pause, `None` for a failed one.
struct Comparison(Vec<[Option<Timing>; 5]>);

impl Comparison {
    const COLUMNS: &str = "| | lmcpp | raw HTTP, kept connection | ureq, kept connection \
                           | ureq, new connections | lmcpp again |\n|---|---|---|---|---|---|";

    fn run(transports: &mut [&mut dyn Transport; 5], request: &Request, pause: Duration) -> Self {
        let (warm_up, rounds) = if request.is_streamed() {
            (3, 30)
        } else {
            (20, 200)
        };
        let round = |_| {
            let mut timings = [None; 5];
            let mut calls: Vec<_> = transports.iter_mut().zip(&mut timings).collect();
            calls.sort_by_cached_key(|_| uuid::Uuid::new_v4());
            for (transport, timing) in calls {
                sleep(pause);
                *timing = Timing::measure(*transport, request)
                    .inspect_err(|e| eprintln!("{}: {e:#}", request.name))
                    .ok();
            }
            timings
        };
        Self((0..warm_up + rounds).map(round).skip(warm_up).collect())
    }

    fn print_row(&self, name: &str, time: fn(Timing) -> f64) {
        let cells = [0, 1, 2, 3, 4].map(|column| {
            let times: Vec<_> = self
                .0
                .iter()
                .filter_map(|round| round[column].map(time))
                .collect();
            let failed = self.0.len() - times.len();
            if times.is_empty() {
                return format!("{failed} failed");
            }
            let differences: Vec<_> = self
                .0
                .iter()
                .filter_map(|round| Some(time(round[column]?) - time(round[0]?)))
                .collect();
            let difference = if differences.is_empty() {
                "n/a".to_owned()
            } else {
                format!("{:+.1}", Samples::new(differences).percentile(50.0))
            };
            let times = Samples::new(times);
            let mut cell = format!(
                "{:.1} / {:.1} / {difference}",
                times.percentile(50.0),
                times.percentile(95.0),
            );
            if failed > 0 {
                cell += &format!(", {failed} failed");
            }
            cell
        });
        println!("| {name} | {} |", cells.join(" | "));
    }
}

/// At least one measurement, in ascending order.
struct Samples(Vec<f64>);

impl Samples {
    fn new(values: impl IntoIterator<Item = f64>) -> Self {
        let mut values: Vec<_> = values.into_iter().collect();
        assert!(!values.is_empty(), "nothing was measured");
        values.sort_by(f64::total_cmp);
        Self(values)
    }

    fn percentile(&self, percent: f64) -> f64 {
        let rank = (self.0.len() - 1) as f64 * percent / 100.0;
        let [low, high] = [rank.floor(), rank.ceil()].map(|rank| self.0[rank as usize]);
        low + (high - low) * rank.fract()
    }
}

fn main() -> anyhow::Result<()> {
    Machine::finish(
        Cli::parse().run(),
        lmcpp::shutdown().context("registry shutdown failed"),
    )
}

impl Cli {
    fn run(self) -> anyhow::Result<()> {
        ensure!(!cfg!(debug_assertions), "Use `cargo bench`");
        let args = ServerArgs::builder()
            .model(self.model.clone())?
            .ctx_size(4096)
            .cache_ram(0)
            .no_cache_prompt(true);
        let machine = Machine::detect(&self.selection)?;
        let address = Machine::free_address()?;
        let args = args
            .http(
                HttpAccess::builder()
                    .port(address.port().try_into()?)
                    .build(),
            )
            .verbosity(1)
            .build();
        let server = machine.server.load(
            args,
            LoadBudget::default(),
            RetryDelay::default(),
            RequestTimeout::default(),
        )?;
        Machine::finish(
            self.measure(&machine, &server, address),
            server.stop().context("server shutdown failed"),
        )
    }

    fn measure(
        &self,
        machine: &Machine,
        server: &LmcppServer,
        address: SocketAddr,
    ) -> anyhow::Result<()> {
        let used = Machine::used_gpus(server)?;
        ensure!(
            machine.gpu_count() == 0 || !used.is_empty(),
            "no model weights on {}",
            machine.backend()
        );
        let mut raw_http = RawHttp {
            server: address,
            connection: None,
        };
        let transports: &mut [&mut dyn Transport; 5] = &mut [
            &mut server.client.as_ref(),
            &mut raw_http,
            &mut Ureq::new(address, 1),
            &mut Ureq::new(address, 0),
            &mut server.client.as_ref(),
        ];

        println!("\n{}, {}", machine.description, machine.backend());
        for gpu in used {
            println!("{}", machine.describe(gpu)?);
        }
        println!(
            "{}, {} bytes, lmcpp {}, llama.cpp {}\n",
            server.model_name,
            self.model.metadata()?.len(),
            env!("CARGO_PKG_VERSION"),
            server.props()?.build_info.unwrap_or_default(),
        );
        println!(
            "µs as median / 95th percentile / median difference to lmcpp in the same round:\n"
        );
        println!("{}", Comparison::COLUMNS);
        let mut failed = false;
        for request in &Request::all() {
            let name = request.name;
            for (pause, pause_name) in [(0, "no pause"), (10, "10 ms pause")] {
                let comparison = Comparison::run(transports, request, Duration::from_millis(pause));
                failed |= comparison.0.iter().flatten().any(Option::is_none);
                if request.is_streamed() {
                    comparison
                        .print_row(&format!("{name}, until the first piece"), |t| t.first_piece);
                    comparison.print_row(&format!("{name}, per token"), Timing::per_token);
                    break;
                }
                comparison.print_row(&format!("{name}, {pause_name}"), |t| t.last_piece);
            }
        }
        ensure!(!failed, "one or more measured transport calls failed");
        Ok(())
    }
}
