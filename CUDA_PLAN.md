# CUDA on Windows and Linux

Handoff notes for running `lmcpp` on NVIDIA cards. Nothing of this is built yet. Delete this file when the work is merged.

## Goal

An x64 machine with Windows or Linux and an NVIDIA card runs the server on that card, or the caller gets an error that says what to do. Today lmcpp can report CUDA while the server silently runs on the CPU.

A current NVIDIA driver is all the machine needs. If CUDA is installed too, lmcpp uses it. If not, lmcpp downloads the three CUDA files that the server needs.

Vulkan, AMD and Intel cards, and ready-made servers for ARM Linux are not part of this. The owner decided against them for now.

## Choose the CUDA version

A new setting takes CUDA 12 or 13. If the caller sets nothing, lmcpp takes 12. The one exception is an RTX 50 on Windows, which gets 13, because the CUDA 12 server for Windows has no code made for it.

| Setting | Server for Linux | Server for Windows |
|---|---|---|
| 12 | `ubuntu-cuda-12.8-x64.tar.gz` | `win-cuda-12.4-x64.zip` |
| 13 | `ubuntu-cuda-13.5-x64.tar.gz` | `win-cuda-13.5-x64.zip` |

The setting only chooses the ready-made server. A build uses the CUDA that the installed `nvcc` belongs to.

## Check the card and the driver

This runs before anything is downloaded. The driver brings NVIDIA's management library, which lmcpp already asks through `nvml-wrapper`:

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

- No driver, no card, or only cards below 5.0: `Cuda` is an error, `Default` and `CudaIfAvailable` use the CPU server.
- Driver too old, or a card that doesn't fit the version: `Cuda` and `Default` are an error that names the card, its driver (`sys_driver_version`) and the way out, a newer driver or the other version. `CudaIfAvailable` uses the CPU server.
- Several cards: the newest one decides.

## Use the installed CUDA or download its files

The server also needs three files of CUDA itself, where N is 12 or 13 like the server:

- Linux: `libcudart.so.N`, `libcublas.so.N` and `libcublasLt.so.N`
- Windows: `cudart64_N.dll`, `cublas64_N.dll` and `cublasLt64_N.dll`

An installed CUDA of the same major version has them. The driver alone doesn't, and without them llama.cpp runs on the CPU without an error.

- After the server is downloaded, run `llama-server --list-devices`. If it lists a CUDA device, the installed CUDA fits and nothing else is downloaded. The server's CUDA part needs all three files, so there is no need to search for them or compare versions.
- If not, download the matching library archive from the same llama.cpp release, put the three files next to the server and ask again. If there is still no CUDA device, return an error with what the server printed.

The output is `Available devices:`, followed by lines like `  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 22994 MiB free)` or by `  (none)`.

| Setting | Files for Linux | Files for Windows |
|---|---|---|
| 12 | `cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz` (594 MB) | `cudart-llama-bin-win-cuda-12.4-x64.zip` (391 MB) |
| 13 | `cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz` (444 MB) | `cudart-llama-bin-win-cuda-13.5-x64.zip` (426 MB) |

lmcpp downloads only from llama.cpp's release, never an NVIDIA installer. The owner has agreed to these downloads.

If only CUDA 13 is installed and the caller sets nothing, lmcpp still takes 12 and downloads its files. With the setting on 13 it uses the installed CUDA.

## Check before every launch

Ask the same question before every launch, because CUDA can be uninstalled later. A server that lmcpp downloaded gets its missing files then. A server that was built from source or supplied by the caller only gets the error.

## In the code

Written for commit `d721376`. Everything is in `lmcpp/src/server/toolchain`.

- `ComputeBackendConfig::validate_cuda` (`builder.rs`) is today's check for a driver and a card. It runs before every download, build and launch. `default_backend` and `cuda_if_available` turn each of its errors into the CPU server.
- The setting belongs on `LmcppToolChain`, next to `compute_backend`. Nothing set has to stay different from 12, because of the RTX 50 on Windows. The two command line programs need the setting too, for testing.
- `LmcppRecipe::install_prebuilt` (`recipe.rs`) always takes the CUDA 12 server.
- `LmcppRecipe::new` names the install folder after the tag and the backend. The two servers need different folders.
- `LmcppRecipe::run` returns early for an installed server, before it takes the lock. Downloading missing files at that point needs the lock.
- `download_and_extract_zip` (`zip.rs`) can unpack the Windows library archive straight into the folder of `llama-server.exe`. The Linux archive has a folder inside, which `download_and_extract_tar` keeps, so its files have to be moved next to `llama-server`.
- Builds keep their check for `nvcc`. No new dependency.

## Find out on the machine

On both systems:

- Does a CUDA server without the three files print `(none)` and exit with 0?
- With the files next to it, is the card listed, and does its memory use in `nvidia-smi` go up when a model is loaded?
- With CUDA installed and no files next to the server, is the card listed? Linux has to know CUDA's library folder. On Windows, CUDA 13 keeps the files in `bin\x64`, which may not be in PATH.
- How long does `--list-devices` take? That time is added to every launch.

On Linux:

- llama.cpp builds the CUDA servers on Ubuntu 24.04, so they most likely don't start on Ubuntu 22.04 or Debian 12. The owner doesn't need older systems to work, but the caller should see the server's error.

```bash
nvidia-smi
ldconfig -p | grep -E 'libcudart|libcublas'
```

On Windows:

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

- If a launch fails, try `--backend cpu` to see whether CUDA is the cause.
- Old drivers and other cards can be tried by changing the compared number by hand.
- Don't run the tests `killall_is_idempotent` and `kill_all_servers_multiple_instances`. They end every llama.cpp server on the machine.
- Windows and Linux share almost all of this code, so only one agent works on it at a time. The second one starts from the first one's branch and tests its own system.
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
