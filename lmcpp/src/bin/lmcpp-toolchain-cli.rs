//! lmcpp toolchain CLI
//! ===================
//!
//! Manage cached llama.cpp servers without loading a model. `install` downloads
//! a server by default or builds from source with `--mode build`. It can replace
//! a cached installation with different build settings. `validate` checks an
//! existing installation without running it. `remove` deletes the managed entry.
//!
//! Use the same cache root, tag, backend and mode for each command. Pass `--root`
//! before the subcommand. These examples require Vulkan support on x64 Windows
//! or Linux.
//!
//! ```text
//! lmcpp-toolchain-cli --root ./cache install --backend vulkan
//! lmcpp-toolchain-cli --root ./cache validate --backend vulkan
//! lmcpp-toolchain-cli --root ./cache remove --backend vulkan
//! ```
//!
//! Use `--repo-tag` to override the pinned release and `--cuda-version` to pin
//! a CUDA download when enabled. Repeat `--build-args` for extra CMake flags.
//! Select the backend with `--backend`. Vulkan requires a prebuilt server.
//!
//! Run `lmcpp-toolchain-cli install --help` for the options in this build.
//! Exit codes are 0 on success, 1 on a runtime error and 2 on invalid arguments.

use lmcpp::{server::toolchain::RecipeSpec, *};

#[derive(Debug, clap::Parser)]
#[command(name = "lmcpp-toolchain-cli", version)]
struct Cli {
    /// Use this cache root instead of LLAMA_CPP_INSTALL_DIR or the user data directory
    #[arg(long, value_name = "PATH")]
    root: Option<std::path::PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, clap::Subcommand)]
enum Cmd {
    /// Download or build the server, reusing a matching installation
    Install {
        #[command(flatten)]
        spec: RecipeSpec,
    },

    /// Check the cached server against the requested settings
    Validate {
        #[command(flatten)]
        spec: RecipeSpec,
    },

    /// Delete the cached version completely.
    Remove {
        #[command(flatten)]
        spec: RecipeSpec,
    },
}

fn main() -> LmcppResult<()> {
    let cli = <Cli as clap::Parser>::parse();

    match cli.cmd {
        // ─────────────────────────── Install / Update ──────────────────────────
        Cmd::Install { spec } => {
            let outcome = spec.into_toolchain(cli.root)?.run()?;
            println!("{outcome}");
        }

        // ──────────────────────────── Validate only ────────────────────────────
        Cmd::Validate { spec } => {
            let report = spec.into_toolchain(cli.root)?.validate()?;
            println!("{report}");
        }

        // ───────────────────────────── Remove / Purge ──────────────────────────
        Cmd::Remove { spec } => {
            spec.into_toolchain(cli.root)?.remove()?;
            println!("removed");
        }
    }

    Ok(())
}
