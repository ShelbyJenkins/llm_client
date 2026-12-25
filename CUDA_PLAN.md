# CUDA on Windows and Linux

Handoff notes for running `lmcpp` on NVIDIA cards. It is built, and it was tested on Windows with an RTX 4080. Nobody has run it on Linux yet. The agent on the Linux server starts at "Test on Linux". Delete this file when Linux is tested and merged.

## Goal

An x64 machine with Windows or Linux and an NVIDIA card runs the server on that card, or the caller gets an error that says what to do. If anything points to an NVIDIA card, lmcpp never uses the CPU on its own. A model on the CPU is too slow to be useful, and nobody would notice that the card has a problem.

A current NVIDIA driver is all the machine needs. If CUDA is installed too, lmcpp uses it. If not, lmcpp downloads the three CUDA files that the server needs.

Vulkan, AMD and Intel cards, and ready-made servers for ARM Linux are not part of this. The owner decided against them for now.

## Choose the CUDA version

The setting `cuda_version` (`--cuda-version` on the command line) takes CUDA 12 or 13. If the caller sets nothing, lmcpp takes 12. The one exception is an RTX 50 on Windows, which gets 13, because the CUDA 12 server for Windows has no code made for it.

| Setting | Server for Linux | Server for Windows |
|---|---|---|
| 12 | `ubuntu-cuda-12.8-x64.tar.gz` | `win-cuda-12.4-x64.zip` |
| 13 | `ubuntu-cuda-13.5-x64.tar.gz` | `win-cuda-13.5-x64.zip` |

The setting only chooses the ready-made server. A build uses the CUDA that the installed `nvcc` belongs to.

## Check the card and the driver

This runs before anything is downloaded. The driver brings NVIDIA's management library, which lmcpp asks through `nvml-wrapper`:

- Is there a driver: `Nvml::init`
- Is there a card: `device_count`
- Which card is it: `device_by_index`, then `name` and `cuda_compute_capability`
- Is the driver new enough: `sys_cuda_driver_version`, the newest CUDA version it supports (12040 is CUDA 12.4)

The driver must support at least this CUDA version:

| Card | Compute capability | Setting 12 | Setting 13 |
|---|---|---|---|
| GTX 900, GTX 10, V100 | 5.0 to 7.0 | 12.8 on Linux, 12.4 on Windows | card doesn't fit |
| GTX 16, RTX 20, A100, H100 | 7.5, 8.0, 9.0 | 12.8 on Linux, 12.4 on Windows | 13.5 |
| RTX 30, RTX 40 | 8.6, 8.9 | 12.0 | 13.0 |
| RTX 50 | 12.0 | 12.0 on Linux, card doesn't fit on Windows | 13.0 |

The servers hold finished code for the RTX 30, 40 and 50, so a driver for the same major version is enough. For every other card the driver has to compile the server's portable code itself, and it can only do that if it is at least as new as the server's CUDA version.

An error names the driver to install: 525.60.13 (Linux) or 528.33 (Windows) for CUDA 12.0, 551.61 for 12.4, 570.26 for 12.8, 580 for 13.0 and 620 for 13.5.

- No driver, or a driver that shows no card: lmcpp asks the operating system for an NVIDIA card. If there is one, or if that question fails, it is an error. Only without a card do `Default` and `CudaIfAvailable` use the CPU server, and `Cuda` is an error then too.
- A driver that doesn't answer or is too old, a card below 5.0, or a card that doesn't fit the version: always an error that says what to do, such as a newer driver or the other version.
- Several cards: the newest one decides.

## Use the installed CUDA or download its files

The server also needs three files of CUDA itself, where N is 12 or 13 like the server:

- Linux: `libcudart.so.N`, `libcublas.so.N` and `libcublasLt.so.N`
- Windows: `cudart64_N.dll`, `cublas64_N.dll` and `cublasLt64_N.dll`

An installed CUDA of the same major version has them. The driver alone doesn't, and without them llama.cpp runs on the CPU without an error.

- After the server is downloaded, lmcpp runs `llama-server --list-devices`. If that lists a CUDA device, the installed CUDA fits and nothing else is downloaded.
- If not, lmcpp downloads the matching library archive from the same llama.cpp release, puts the three files next to the server and asks again. If there is still no CUDA device, it returns an error with what the server printed.
- If the server prints `failed to initialize CUDA`, it found the files, but CUDA itself doesn't work. That is an error right away, without a download.

The output is `Available devices:`, followed by lines like `  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 22994 MiB free)` or by `  (none)`.

| Setting | Files for Linux | Files for Windows |
|---|---|---|
| 12 | `cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz` (594 MB) | `cudart-llama-bin-win-cuda-12.4-x64.zip` (391 MB) |
| 13 | `cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz` (444 MB) | `cudart-llama-bin-win-cuda-13.5-x64.zip` (426 MB) |

lmcpp downloads only from llama.cpp's release, never an NVIDIA installer. The owner has agreed to these downloads.

If only CUDA 13 is installed and the caller sets nothing, lmcpp still takes 12 and downloads its files. With the setting on 13 it uses the installed CUDA.

## Check before every launch

lmcpp asks the same question before every launch, because CUDA can be uninstalled or stop working later. A server that lmcpp downloaded gets its missing files then. A server that was built from source or supplied by the caller only gets the error.

Only installing something takes the install lock, so several servers can start at the same time.

A model that doesn't fit on the card is not an error. After the start, `LmcppServer::memory` says how much of it is on the card, and the caller decides.

## In the code

Everything is in `lmcpp/src/server/toolchain`.

- `backend.rs`: `ServerBackend::resolve` checks the card and the driver and chooses the server. `nvidia_hardware` asks the operating system for a card, `needs_cuda_runtime` looks for the three files, and `check_cuda` runs the server.
- `recipe.rs`: `LmcppRecipe::run` installs the server and checks it. `missing_cuda_runtime` decides whether the three files have to be downloaded, and `install_cuda_runtime` downloads them.
- `builder.rs`: the settings.
- Each version has its own install folder, for example `llama_cpp_b13368_CUDA_12`.

## Rules for testing

- Only CUDA. `AGENTS.md` has the rules of the repo, such as no Python and no new dependencies.
- If something doesn't work, write down the command and the whole error, and go on with the next step. Don't change the code yet. List everything for the owner first, who decides what gets fixed.
- Don't install, update or remove a driver or CUDA. If something is missing, ask the owner.
- Don't run `lmcpp-server-cli kill-all` or the tests `killall_is_idempotent` and `kill_all_servers_multiple_instances`. They end every llama.cpp server on the machine.
- Windows and Linux share almost all of this code, so only one agent works on it at a time.
- Branch off `lmcpp-b13368` and leave merging to the owner.

## Test on Linux

The machine needs:

- x64 and an NVIDIA card that `nvidia-smi` shows
- Ubuntu 24.04, or a system that is at least as new (`ldd --version` says 2.39 or higher). llama.cpp builds its CUDA servers on Ubuntu 24.04, so they most likely don't start on Ubuntu 22.04 or Debian 12. The owner doesn't need older systems to work, but the caller should see the server's error.
- Rust 1.88 or newer, `cmake` 3.18 or newer and a C++ compiler
- about 20 GB of free disk space (estimated)
- a small GGUF file, for example `google_gemma-3-1b-it-qat-Q4_K_M.gguf`. lmcpp doesn't download models.

### 1. Prepare

```bash
git fetch origin
git switch -c lmcpp-b13368-linux origin/lmcpp-b13368
cargo build -p lmcpp --bins

cat /etc/os-release; ldd --version | head -n 1
nvidia-smi
ldconfig -p | grep -E 'libcudart|libcublas'; echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
nvcc --version
```

Keep the output. It shows the driver, the card and whether CUDA 12 or 13 is installed. All steps use these, from the root of the repo:

```bash
export LLAMA_CPP_INSTALL_DIR=$HOME/lmcpp-cuda-test   # a new folder
T=target/debug/lmcpp-toolchain-cli
B=$LLAMA_CPP_INSTALL_DIR/llama_cpp_b13368_CUDA_12/bin
M=/full/path/to/model.gguf
offline() { HTTPS_PROXY=http://127.0.0.1:9 "$@"; }
```

`offline` sends downloads to a proxy that doesn't exist. A command that works with it has downloaded nothing.

### 2. Install

```bash
time $T install --backend cuda
offline $T install --backend cuda
ls -l $B | grep -E 'libcudart|libcublas'
time $B/llama-server --list-devices
```

- The first install downloads the server (243 MB). If the server finds no installed CUDA 12, lmcpp also downloads the three files (594 MB), and `ls` shows them.
- The second install works offline.
- `--list-devices` shows the card. lmcpp runs it before every launch and gives up after 15 seconds, so write down how long it takes, also after the card was idle for a few minutes.
- If the card isn't listed, `ldd $B/libggml-cuda.so | grep 'not found'` shows what the server can't find.

Do the same with `--cuda-version 13` (228 and 444 MB, the folder ends in `_CUDA_13`). If the driver is too old for it, the error has to name the driver to install. That is a good result too.

### 3. Load a model

Save this as `lmcpp/examples/cuda_check.rs`, but don't commit it:

```rust
use lmcpp::*;

fn main() -> LmcppResult<()> {
    let mut args = std::env::args().skip(1);
    let model = std::path::PathBuf::from(args.next().expect("path of a GGUF file"));
    let version = (args.next().as_deref() == Some("13")).then_some(CudaVersion::V13);
    let server = LmcppServerLauncher::builder()
        .toolchain(LmcppToolChain::builder().maybe_cuda_version(version).build()?)
        .server_args(ServerArgs::builder().model(model)?.build())
        .load()?;
    println!("{:#?}", server.memory);
    let _ = std::process::Command::new("nvidia-smi").status();
    let request = CompletionRequest::builder().prompt("Count to twenty: one, two,").n_predict(64);
    println!("{:?}", server.completion(request)?);
    Ok(())
}
```

```bash
cargo run -p lmcpp --example cuda_check -- "$M"
cargo run -p lmcpp --example cuda_check -- "$M" 13
for i in 1 2 3; do target/debug/examples/cuda_check "$M" > ~/lmcpp-run$i.txt 2>&1 & done; wait
pgrep -a llama-server
```

- `CUDA0` holds most of the model. A part always stays on `Host`.
- `nvidia-smi` lists `llama-server` with the memory it uses.
- The three at once all load and answer.
- At the end, none of these servers is still running.

### 4. With and without an installed CUDA

Use a version whose three files step 2 downloaded. These commands are for 12:

```bash
mkdir ~/cuda-files && mv $B/libcu*.so.12 ~/cuda-files/
$B/llama-server --list-devices; echo "exit code $?"
LD_LIBRARY_PATH=~/cuda-files offline $T install --backend cuda
offline $T install --backend cuda
$T install --backend cuda
```

- Without the files, the server says `(none)` and ends with 0.
- With `LD_LIBRARY_PATH` the install works offline, as it would with an installed CUDA.
- Without it, the next one is an error, because it has to download the files.
- The last one downloads them again and works.

If a CUDA version is installed, step 2 must not have downloaded the three files for it. If it did, write down how that CUDA was installed and whether `ldconfig -p` lists it.

### 5. An error instead of the CPU

```bash
CUDA_VISIBLE_DEVICES=-1 offline $T install
mkdir ~/no-driver && touch ~/no-driver/libnvidia-ml.so.1
LD_LIBRARY_PATH=~/no-driver offline $T install
for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor)" = 0x10de ] && echo "$d $(cat $d/class)"; done
```

- The first one is an error with `failed to initialize CUDA`.
- The empty file stands in for a broken driver. The error has to name the card, for example `/dev/nvidia0`.
- If the driver isn't loaded, lmcpp can only find the card in the PCI list. One line there needs a class that starts with `0x03`.

Neither install may choose the CPU server. Old drivers and other cards can be tried by changing the compared number in `backend.rs` by hand.

### 6. Interrupted installs, and several at once

```bash
export LLAMA_CPP_INSTALL_DIR=$HOME/lmcpp-cuda-test-2
timeout -s KILL 5 $T install --backend cuda
$T install --backend cuda

export LLAMA_CPP_INSTALL_DIR=$HOME/lmcpp-cuda-test-3
for i in 1 2 3; do $T install --backend cuda & done; wait
```

- The install after the interrupted one works. Repeat this in new folders with other times, so that it is interrupted while downloading and while unpacking.
- The three at once all work, and together they take about as long as one.

### 7. Build from source

```bash
$T install --backend cuda --mode build
```

This needs `nvcc`, and its folder ends in `_CUDA`. Without `nvcc`, the error has to say so.

### 8. Run the usual tests

```bash
LMCPP_TEST_MODEL=$M cargo test -p lmcpp -- --skip killall_is_idempotent --skip kill_all_servers_multiple_instances
```

- `workflow_variants_windows` runs on Linux too and builds with CUDA. Skip it if there is no `nvcc`.
- `pids_when_none` fails while any other llama.cpp server runs on the machine.
- Some unit tests leave a `sleep 60` behind, so a piped run can take a minute longer to end. It doesn't hang.

If a launch fails, try `--backend cpu` to see whether CUDA is the cause.

### 9. Write down the results

Replace these steps with the results: the system, driver, card and installed CUDA, the times of `--list-devices`, and what didn't work. Delete `cuda_check.rs` and the test folders, commit on your branch and report to the owner.

## Test on Windows

The code changed after the test there. Repeat steps 2 and 3 and the first command of step 5 from the Linux test. In PowerShell, `$env:NAME = "value"` sets a variable.

The work on Windows left no notes about these questions:

- How long does `--list-devices` take?
- With CUDA 13 installed and no files next to the server, is the card listed? CUDA 13 keeps the files in `bin\x64`, which may not be in PATH. If the card isn't listed, lmcpp downloads them.
- Does the CUDA 12 server work on an RTX 50 after all? NVIDIA says that older programs still run there, but there are reports that CUDA 12.4 doesn't. If it works well, the exception for the RTX 50 isn't needed.
- Does the NVIDIA app bring llama.cpp or the three files, and in which folder? Its G-Assist add-on is said to run on llama.cpp. The proposal is not to use those copies, because they can change or disappear with every update of the app. The owner decides once it is clear what is there.

```powershell
nvidia-smi
where.exe cudart64_12.dll cublas64_12.dll cublasLt64_12.dll cudart64_13.dll
Get-ChildItem "C:\Program Files\NVIDIA*", "C:\ProgramData\NVIDIA*" -Recurse -ErrorAction SilentlyContinue -Include cudart64_*.dll, cublas*.dll, ggml*.dll, llama* | Select-Object FullName, Length
```

## Sources

- Servers and library archives: https://github.com/ggml-org/llama.cpp/releases/tag/b13368
- Driver for CUDA 12.4: https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html
- Driver for CUDA 12.8: https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html
- Driver for CUDA 13.5: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- Oldest drivers for CUDA 12 and 13, and portable code on older drivers: https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html
- Cards dropped by CUDA 13: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html
- Programs bring `cudart` themselves: https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html
- RTX 50 and older CUDA versions: https://forums.developer.nvidia.com/t/software-migration-guide-for-nvidia-blackwell-rtx-gpus-a-guide-to-cuda-12-8-pytorch-tensorrt-and-llama-cpp/321330
- Reports about CUDA 12.4 on RTX 50: https://github.com/leehack/llamadart/issues/111 and https://github.com/ggml-org/llama.cpp/discussions/17812
- G-Assist and llama.cpp: https://www.hardware-corner.net/g-assist-is-using-llama-3-1/
