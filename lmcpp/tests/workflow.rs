//! Full‑stack workflow matrix – Windows / Linux / macOS
//! ====================================================
//!
//! One **integration‑test** binary, one **global lock**, and an **N × M**
//! cartesian product of runtime variants:
//!
//! * **Compute back‑end**  
//!   * Windows and Linux use CPU, plus available CUDA and Vulkan GPUs.
//!   * macOS   → Metal  
//! * **Build‑install mode** – `Download` or `Build` (Vulkan is download only)
//!
//! For every `(backend, mode)` pair we launch a server and validate it by invoking
//! the completion, tokenize and detokenize endpoints through `common::endpoints`.

use lmcpp::*;
use serial_test::serial;

mod common;

#[test]
#[serial]
fn workflow_variants_windows() -> LmcppResult<()> {
    common::isolated(|root| {
        let variants = common::runtime_variants();
        for (case_idx, (backend, mode)) in variants.into_iter().enumerate() {
            println!("🛠️  case {case_idx}  -  {backend:?} / {mode:?}");

            /* ── Build or install tool-chain ─────────────────────────── */
            let tmp_root = root.join(case_idx.to_string());

            let toolchain = LmcppToolChain::builder()
                .compute_backend(backend)
                .build_install_mode(mode)
                .override_root(tmp_root)
                .unwrap()
                .build()
                .unwrap();

            let outcome = toolchain.run().expect("tool-chain workflow failed");
            let expected_status = match mode {
                LmcppBuildInstallMode::Download => LmcppBuildInstallStatus::Installed,
                LmcppBuildInstallMode::Build => LmcppBuildInstallStatus::Built,
            };
            assert_eq!(
                outcome.status, expected_status,
                "unexpected tool-chain status"
            );
            let cached = toolchain.validate()?;
            assert_eq!(cached.status, expected_status);
            assert_eq!(cached.bin_path(), outcome.bin_path());

            /* ── Launch & exercise endpoints ─────────────────────────── */
            let server = LmcppServerLauncher::builder()
                .toolchain(toolchain)
                .server_args(common::server_args()?)
                .load()?;

            #[cfg(all(
                feature = "vulkan",
                target_arch = "x86_64",
                any(windows, target_os = "linux")
            ))]
            if backend == ComputeBackendConfig::Vulkan {
                assert!(
                    server.memory.is_some(),
                    "missing Vulkan model memory report"
                );
            }
            common::endpoints::exercise_all(&server)?;
            let pid = server.pid();
            assert!(pid_alive(pid)?);
            server.stop()?;
            assert!(!pid_alive(pid)?);
        }
        Ok(())
    })
}
