# CUDA on Windows and Linux

Handoff notes for running `lmcpp` on NVIDIA cards. It is built, and it was tested on Windows with an RTX 4080. Nobody has run it on Linux yet. Delete this file when Linux is tested and merged.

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

## Find out on Linux

- Does a CUDA server without the three files print `(none)` and exit with 0?
- With the files next to it, is the card listed, and does its memory use in `nvidia-smi` go up when a model is loaded?
- With CUDA installed and no files next to the server, is the card listed? Linux has to know CUDA's library folder.
- How long does `--list-devices` take? That time is added to every launch.
- llama.cpp builds the CUDA servers on Ubuntu 24.04, so they most likely don't start on Ubuntu 22.04 or Debian 12. The owner doesn't need older systems to work, but the caller should see the server's error.

```bash
nvidia-smi
ldconfig -p | grep -E 'libcudart|libcublas'
```

## Open questions on Windows

The work on Windows left no notes about these:

- How long does `--list-devices` take?
- With CUDA 13 installed and no files next to the server, is the card listed? CUDA 13 keeps the files in `bin\x64`, which may not be in PATH. If the card isn't listed, lmcpp downloads them.
- Does the CUDA 12 server work on an RTX 50 after all? NVIDIA says that older programs still run there, but there are reports that CUDA 12.4 doesn't. If it works well, the exception for the RTX 50 isn't needed.
- Does the NVIDIA app bring llama.cpp or the three files, and in which folder? Its G-Assist add-on is said to run on llama.cpp. The proposal is not to use those copies, because they can change or disappear with every update of the app. The owner decides once it is clear what is there.

```powershell
nvidia-smi
where.exe cudart64_12.dll cublas64_12.dll cublasLt64_12.dll cudart64_13.dll
Get-ChildItem "C:\Program Files\NVIDIA*", "C:\ProgramData\NVIDIA*" -Recurse -ErrorAction SilentlyContinue -Include cudart64_*.dll, cublas*.dll, ggml*.dll, llama* | Select-Object FullName, Length
```

## Testing

The commands are the same on both systems:

```bash
cargo check -p lmcpp --all-targets
cargo run -p lmcpp --bin lmcpp-toolchain-cli -- install --backend cuda
cargo run -p lmcpp --bin lmcpp-server-cli -- --backend cuda -m path/to/model.gguf
```

Some code changed after the test on Windows, so check these on both systems:

- Install into an empty folder (`LLAMA_CPP_INSTALL_DIR` sets it), then install again. The second time nothing is downloaded.
- Start a model. `LmcppServer::memory` shows most of it on `CUDA0`.
- Set `CUDA_VISIBLE_DEVICES=-1` and start again. That is an error. If CUDA is installed and the three files are not next to the server, it must come without a download.

Also:

- If a launch fails, try `--backend cpu` to see whether CUDA is the cause.
- Old drivers and other cards can be tried by changing the compared number by hand.
- Don't run the tests `killall_is_idempotent` and `kill_all_servers_multiple_instances`. They end every llama.cpp server on the machine.
- Windows and Linux share almost all of this code, so only one agent works on it at a time.
- Branch off `lmcpp-b13368` and leave merging to the owner.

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
