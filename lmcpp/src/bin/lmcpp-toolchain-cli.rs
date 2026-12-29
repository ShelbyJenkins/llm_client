//! Lmcpp Toolchain CLI — manage local builds of **llama.cpp**
//! ==================================================
//!
//! A thin command-line wrapper around the `lmcpp` library that
//! **downloads, builds, validates, and removes** cached copies of *llama.cpp*
//! for CPU, CUDA or Vulkan on Windows and Linux, or Metal on macOS.
//!
//! ---
//! ## Building the binary
//! ```bash
//! cargo build --bin lmcpp-toolchain-cli
//! ```
//!
//! ## Quick start
//! Install the library's default tag into the default cache root:
//! ```bash
//! cargo run --bin lmcpp-toolchain-cli -- install
//! ```
//!
//! ---
//! ## Subcommands
//! | Command           | What it does                                                                                 |
//! |-------------------|----------------------------------------------------------------------------------------------|
//! | **install**       | Build *or* fetch a pre-built artefact, then cache it. Re-runs only if the spec changed.      |
//! | **validate**      | Check that a cached build exists **and** matches the requested spec; prints a status report. |
//! | **remove**        | Delete the cached files for the requested spec.                                              |
//!
//! (Add `--help` after any subcommand to see its flags.)
//!
//! ---
//! ## Shared *recipe* flags
//! | Flag &nbsp;(*repeatable?*)           | Default                | Purpose                                                     |
//! |-------------------------------------|-------------------------|-------------------------------------------------------------|
//! | `--repo-tag <TAG>`                  | library default         | Git tag to check out.                                       |
//! | `--backend <BACKEND>`               | `default`               | `cpu`, `cuda` or `vulkan`, depending on build and platform. |
//! | `--cuda-version <VERSION>`          | automatic               | Select `12` or `13` for CUDA downloads.                     |
//! | `--mode <MODE>`                     | `download`              | `download` or `build`. Vulkan requires `download`.           |
//! | `--build-args <FLAG>` *(repeatable)*| _(none)_                | Extra CMake flags for source builds. Backend switches are reserved. |
//!
//! ## Global flags
//! | Flag                 | Default path / value     | Purpose                                                   |
//! |----------------------|---------------------------|-----------------------------------------------------------|
//! | `--root <PATH>`      | platform data directory   | Override the cache / build root.                          |
//!
//! ---
//! ## Examples
//! Install, validate and remove the same Vulkan cache entry.
//! ```bash
//! lmcpp-toolchain-cli --root /tmp/campion install  --repo-tag b13805 --backend vulkan
//! lmcpp-toolchain-cli --root /tmp/campion validate --repo-tag b13805 --backend vulkan
//! lmcpp-toolchain-cli --root /tmp/campion remove   --repo-tag b13805 --backend vulkan
//! ```
//!
//! ---
//! ## Exit codes
//! * `0` — success / up-to-date  
//! * `1` — validation or build error  
//! * `2` — argument parsing error (from **clap**)  
//!

use lmcpp::{server::toolchain::RecipeSpec, *};

#[derive(Debug, clap::Parser)]
#[command(name = "lmcpp-toolchain-cli", version)]
struct Cli {
    /// Override the cache / build root that would otherwise live
    /// in the per‑user data directory.
    #[arg(long, value_name = "PATH")]
    root: Option<std::path::PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, clap::Subcommand)]
enum Cmd {
    /// Build *or* install (update) the requested version.
    Install {
        #[command(flatten)]
        spec: RecipeSpec,
    },

    /// Validate that the cached version is present and up‑to‑date.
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
