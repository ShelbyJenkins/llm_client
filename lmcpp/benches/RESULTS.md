# Tokens per second

The rows labeled `lmcpp 0.1.1, llama.cpp b13368` came from development builds
before the 0.2.0 version bump. The manifest still said 0.1.1. The exact build
commits were not recorded. The [table history](https://github.com/ShelbyJenkins/llm_client/commits/main/lmcpp/benches/RESULTS.md)
shows when the measurements were added.

Added by `cargo bench --bench throughput`. Each row is one request after a short warm-up. Prompt
tokens are timed until the first piece of the reply, the other tokens from there to the last piece.
Longer texts are slower, so only compare rows with the same lengths. Differences below 10% mean
little.

| machine | model | device | tokens | engine | prompt tokens/s | generation tokens/s |
|---|---|---|---|---|---|---|
| macOS 27.0.1, Apple M3, 16 GiB, Apple M3 GPU | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 299.2 | 25.9 |
| macOS 27.0.1, Apple M3, 16 GiB, Apple M3 GPU | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | mistralrs 0.9.5 | 272.9 | 24.6 |
| macOS 27.0.1, Apple M3, 16 GiB, Apple M3 GPU | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | lmcpp 0.1.1, llama.cpp b13368 | 95.4 | 21.5 |
| macOS 27.0.1, Apple M3, 16 GiB, Apple M3 GPU | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | mistralrs 0.9.5 | 72.3 | 22.3 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 2 GPUs, split by layer | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 12506.6 | 180.0 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 2 GPUs, tensor parallelism | about 4000 in, 1000 out | mistralrs 0.9.5 | 6384.1 | 206.1 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 7513.3 | 169.2 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | mistralrs 0.9.5 | 8353.7 | 185.8 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | lmcpp 0.1.1, llama.cpp b13368 | 134.7 | 13.4 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | mistralrs 0.9.5 | 97.8 | 10.0 |
| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 12261.2 | 163.9 |
| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | lmcpp 0.1.1, llama.cpp b13368 | 204.8 | 14.3 |
| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU, Vulkan | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 10044.9 | 156.1 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 2 GPUs, split by layer, Vulkan | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 8069.0 | 156.0 |
| Linux (Ubuntu 24.04), AMD Ryzen 9 3900X 12-Core Processor, 31 GiB, NVIDIA GeForce RTX 3090 24 GiB, NVIDIA GeForce RTX 3090 24 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | 1 GPU, Vulkan | about 4000 in, 1000 out | lmcpp 0.1.1, llama.cpp b13368 | 5550.7 | 145.4 |
| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | lmcpp 0.1.1, llama.cpp b13368 | 205.0 | 13.2 |
| Windows 11 Pro, 13th Gen Intel(R) Core(TM) i5-13600K, 64 GiB, NVIDIA GeForce RTX 4080 16 GiB | Qwen3-4B-Q4_K_M.gguf, 2.50 GB | CPU | about 508 in, 250 out | mistralrs 0.9.5 | 151.2 | 10.3 |
