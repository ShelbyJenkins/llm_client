//! Lmcpp Server CLI — Binary crate entry‑point
//! ===========================================
//!
//! Thin, ergonomic command‑line wrapper around the `lmcpp` orchestration layer.
//! Its job is to **locate or install** a `llama.cpp` server binary, **spawn**
//! the process, and then **block until the model is healthy** – all
//! from one command.  In addition it exposes a few convenience sub‑commands for
//! everyday operations such as listing or terminating running servers.
//!
//! ## Typical usage
//! ```text
//! # Start a local model
//! $ lmcpp-server-cli --backend vulkan -m ./google_gemma-3-1b-it-qat-Q4_K_M.gguf
//!
//! # Maintenance helpers
//! $ lmcpp-server-cli pids      # list running servers
//! $ lmcpp-server-cli kill-all  # send SIGTERM to all servers
//! $ lmcpp-server-cli report requests.holobase --json
//! ```
//!
//! After loading the model, the CLI waits for Ctrl-C or server exit.

// cargo run --bin lmcpp-server-cli -- -m <path>

use std::{
    io::{self, Write},
    path::PathBuf,
    time::Duration,
};

use clap::{Args, Parser, Subcommand};
use lmcpp::{
    server::{
        process::{get_all_server_pids, kill_all_servers},
        toolchain::{LMCPP_SERVER_EXECUTABLE, RecipeSpec},
    },
    *,
};

#[derive(Debug, Parser)]
#[command(name = "lmcpp-server-cli", version, subcommand_negates_reqs = true)]
struct Cli {
    /// Re‑use all “recipe” flags from the tool‑chain CLI
    #[command(flatten)]
    recipe: RecipeSpec,

    /// Local GGUF file
    #[arg(long, short = 'm', value_name = "PATH", required = true)]
    local_model_path: Option<PathBuf>,

    // Optional tuning knobs
    #[command(flatten)]
    timing: Budgets,

    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Show PIDs of all running llama.cpp servers
    Pids,

    /// Send a terminate signal to every running server process
    KillAll,

    /// Summarize an existing request log without starting a server
    Report {
        /// Path to the request log database
        log: PathBuf,

        /// Print the report as pretty JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct Budgets {
    #[arg(long, default_value_t = 120)]
    load_budget_secs: u32,
}

fn main() -> LmcppResult<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Some(Cmd::Pids) => {
            let pids = get_all_server_pids(LMCPP_SERVER_EXECUTABLE);
            if pids.is_empty() {
                println!("No running `{}` processes.", LMCPP_SERVER_EXECUTABLE);
            } else {
                println!("Running `{}` instances: {pids:?}", LMCPP_SERVER_EXECUTABLE);
            }
            return Ok(());
        }

        Some(Cmd::KillAll) => {
            kill_all_servers(LMCPP_SERVER_EXECUTABLE)?;
            println!(
                "Sent termination signal to all `{}` processes.",
                LMCPP_SERVER_EXECUTABLE
            );
            return Ok(());
        }

        Some(Cmd::Report { log, json }) => {
            let report = RequestReport::read(&log)
                .map_err(|e| LmcppError::file_system("read request log", log, e))?;
            let mut stdout = io::stdout().lock();
            let result = if json {
                serde_json::to_writer_pretty(&mut stdout, &report)
                    .map_err(io::Error::from)
                    .and_then(|()| writeln!(stdout))
            } else {
                writeln!(stdout, "{report}")
            };
            return result
                .and_then(|()| stdout.flush())
                .map_err(|e| LmcppError::file_system("write request report", "stdout", e));
        }

        None => { /* fall through to normal launch path */ }
    }

    Cli::finish(cli.run(), lmcpp::shutdown())
}

impl Cli {
    fn finish(result: LmcppResult<()>, cleanup: LmcppResult<()>) -> LmcppResult<()> {
        match (result, cleanup) {
            (Err(primary), Err(secondary)) => {
                eprintln!("Cleanup also failed: {secondary}");
                Err(primary)
            }
            (Err(error), _) | (_, Err(error)) => Err(error),
            _ => Ok(()),
        }
    }

    fn run(self) -> LmcppResult<()> {
        let toolchain = self.recipe.into_toolchain(None)?;

        let model_path = self
            .local_model_path
            .expect("clap requires the path unless a subcommand is given");

        let server = LmcppServerLauncher::builder()
            .toolchain(toolchain)
            .server_args(ServerArgs::builder().model(model_path)?.build())
            .load_budget(LoadBudget(Duration::from_secs(
                self.timing.load_budget_secs.into(),
            )))
            .load()?;

        println!("✅ server running: {server}");
        println!("Press Ctrl-C to stop.");

        Self::finish(Self::wait_for_shutdown(&server), server.stop())?;
        println!("🔻 server stopped");
        Ok(())
    }

    fn wait_for_shutdown(server: &LmcppServer) -> LmcppResult<()> {
        use std::sync::mpsc::{self, RecvTimeoutError};

        let (tx, rx) = mpsc::channel();
        ctrlc::set_handler(move || {
            let _ = tx.send(());
        })
        .map_err(|e| LmcppError::Internal(format!("Failed to set Ctrl-C handler: {e}")))?;

        // A crash or an external stop must also reach explicit cleanup.
        while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(Duration::from_millis(250)) {
            if let Some(status) = server.exit_status()? {
                if !status.success() {
                    return Err(ProcessError::CommandFailed {
                        action: "run server",
                        source: format!("server exited with {status}").into(),
                    }
                    .into());
                }
                break;
            }
        }
        Ok(())
    }
}
