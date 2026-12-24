# CUDA on Windows

Handoff notes for running `lmcpp` on NVIDIA cards on Windows PCs. Nothing of this is built yet. Delete this file when the work is merged.

## Goal

A Windows PC with an NVIDIA card runs the server on that card, or the caller gets an error that says what to do. Today lmcpp can report CUDA while the server silently runs on the CPU.

A current NVIDIA driver is all the PC needs. Whether CUDA is installed makes no difference to the caller, so there is one setting, `Cuda`, and no second one for "driver only".

## Check the card and the driver

This runs before anything is downloaded. The driver brings NVIDIA's management library, which lmcpp already asks through `nvml-wrapper`:

- Is there a driver: `Nvml::init`
- Is there a card: `device_count`
- Which card is it: `device_by_index`, then `name` and `cuda_compute_capability`
- Is the driver new enough: `sys_cuda_driver_version`, the newest CUDA version it supports (12040 is CUDA 12.4)

The card decides which of llama.cpp's two CUDA servers fits:

| Card | Compute capability | Server | Driver must support |
|---|---|---|---|
| GTX 900 to RTX 40 | 5.0 to 9.x | CUDA 12.4 | CUDA 12.4 (551.61 or newer) |
| RTX 50 and newer | 10.0 and up | CUDA 13.5 | CUDA 13.0 (580 or newer) |

CUDA 13 dropped every card before the GTX 16 and RTX 20, and the 12.4 server has no code made for the RTX 50, so one server can't cover all cards. 551.61 is above NVIDIA's general minimum for CUDA 12 (528.33), because on cards other than RTX 30 and RTX 40 the driver has to compile the 12.4 server's portable code itself.

- No driver, no card, or only cards below 5.0: `Cuda` is an error, `Default` and `CudaIfAvailable` use the CPU server.
- Driver too old: `Cuda` and `Default` are an error that names the card, its driver (`sys_driver_version`) and the version to install. `CudaIfAvailable` uses the CPU server.
- Several cards: the newest one decides.

## NVIDIA's three files

The server also needs `cudart64_N.dll`, `cublas64_N.dll` and `cublasLt64_N.dll`, where N is 12 or 13 like the server. They don't come with the driver, and without them llama.cpp runs on the CPU without an error. The owner has agreed that lmcpp downloads them if they aren't installed yet.

- After the server is downloaded, run `llama-server --list-devices`. If it lists a CUDA device, the files are already installed and fit. The server's CUDA part links to all three, so there is no need to search for files or compare versions.
- If not, download the matching library archive from the same llama.cpp release, unpack it next to `llama-server.exe` and ask again. If there is still no CUDA device, return an error with what the server printed.

The output is `Available devices:`, followed by lines like `  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 22994 MiB free)` or by `  (none)`.

The archives are `cudart-llama-bin-win-cuda-12.4-x64.zip` (391 MB) and `cudart-llama-bin-win-cuda-13.5-x64.zip` (426 MB). lmcpp downloads only from llama.cpp's release, never an NVIDIA installer.

## Check before every launch

Ask the same question before every launch, because CUDA can be uninstalled later. A server that lmcpp downloaded gets its missing files then. A server that was built from source or supplied by the caller only gets the error.

## In the code

Written for commit `6f0b432`. Everything is in `lmcpp/src/server/toolchain`.

- `ComputeBackendConfig::validate_cuda` (`builder.rs`) is today's check for a driver and a card. It runs before every download, build and launch, also on Linux, which keeps its behavior for now.
- `LmcppRecipe::install_prebuilt` (`recipe.rs`) always takes the 12.4 server. The other one is `win-cuda-13.5-x64.zip`. `download_and_extract_zip` can unpack the library archive straight into the folder of `llama-server.exe`.
- `LmcppRecipe::new` names the install folder after the tag and the backend. The two servers need different folders, or a PC keeps the wrong one after its card is replaced.
- `LmcppRecipe::run` returns early for an installed server, before it takes the lock. Downloading missing files at that point needs the lock.
- Builds keep their check for `nvcc`. No new dependency.

## Find out on the machine

- Does the 12.4 server without the three files print `(none)` and exit with 0?
- With the files next to it, is the card listed, and does its memory use in `nvidia-smi` go up when a model is loaded?
- With CUDA installed and no files next to the server, is the card listed? CUDA 13 keeps the files in `bin\x64`, which may not be in PATH.
- How long does `--list-devices` take? That time is added to every launch.
- On an RTX 50, does the 12.4 server work? NVIDIA says that older programs still run there, but there are reports that CUDA 12.4 doesn't. If it works well, ask the owner whether the 13.5 server is worth having.
- Does the NVIDIA app bring llama.cpp or the three files, and in which folder? Its G-Assist add-on is said to run on llama.cpp. The proposal is not to use those copies, because they can change or disappear with every update of the app. The owner decides once it is clear what is there.

```powershell
nvidia-smi
where.exe cudart64_12.dll cublas64_12.dll cublasLt64_12.dll cudart64_13.dll
Get-ChildItem "C:\Program Files\NVIDIA*", "C:\ProgramData\NVIDIA*" -Recurse -ErrorAction SilentlyContinue -Include cudart64_*.dll, cublas*.dll, ggml*.dll, llama* | Select-Object FullName, Length
```

## Testing

```powershell
cargo check -p lmcpp --all-targets
cargo run -p lmcpp --bin lmcpp-toolchain-cli -- install --backend cuda
cargo run -p lmcpp --bin lmcpp-server-cli -- --backend cuda -m C:\path\to\model.gguf
```

- If a launch fails, try `--backend cpu` to see whether CUDA is the cause.
- Old drivers and other cards can be tried by changing the compared number by hand.
- Don't run the tests `killall_is_idempotent` and `kill_all_servers_multiple_instances`. They end every llama.cpp server on the machine.
- Branch off `lmcpp-b13368` and leave merging to the owner.

## Sources

- Servers and library archives: https://github.com/ggml-org/llama.cpp/releases/tag/b13368
- Driver for CUDA 12.4: https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html
- Driver for CUDA 13, and portable code on older drivers: https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html
- Cards dropped by CUDA 13: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html
- Programs bring `cudart` themselves: https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html
- RTX 50 and older CUDA versions: https://forums.developer.nvidia.com/t/software-migration-guide-for-nvidia-blackwell-rtx-gpus-a-guide-to-cuda-12-8-pytorch-tensorrt-and-llama-cpp/321330
- Reports about CUDA 12.4 on RTX 50: https://github.com/leehack/llamadart/issues/111 and https://github.com/ggml-org/llama.cpp/discussions/17812
- G-Assist and llama.cpp: https://www.hardware-corner.net/g-assist-is-using-llama-3-1/
