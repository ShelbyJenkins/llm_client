# Tokens per second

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
