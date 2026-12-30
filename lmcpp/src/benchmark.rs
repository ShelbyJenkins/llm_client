//! lmcpp throughput benchmark
//! ==========================
//!
//! One JSON line per controlled case. Version 1 uses the fixed prompt in
//! `benches/throughput.rs`, temperature zero, ignored EOS and no prompt cache.
//! Two warm-ups (1 and 41 sentences, 16 output tokens each) precede one
//! streamed request. Changing that protocol requires a new schema.
//!
//! Read each line from `--jsonl` as a [`ThroughputRecord`]. Ordinary requests
//! use [`crate::RequestMetrics`] and report server timings separately.

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

/// One `lmcpp.throughput.v1` result, including the workload and machine inventory.
#[derive(Debug, Serialize, Deserialize)]
pub struct ThroughputRecord {
    pub schema: Schema,
    /// Shared by all cases in one invocation.
    pub run_id: String,
    pub lmcpp_version: String,
    pub engine: Engine,
    /// OS, CPU, RAM and visible GPU inventory, as in the Markdown table.
    pub machine: String,
    pub architecture: String,
    pub memory_bytes: u64,
    pub backend: String,
    /// First N GPUs in the inventory, zero for CPU. Multiple GPUs use a layer
    /// split in llama.cpp and tensor parallelism in mistral.rs.
    pub gpu_count: usize,
    pub model: String,
    pub model_bytes: NonZeroU64,
    pub context_tokens: u64,
    pub prompt_sentences: u64,
    pub requested_tokens: u64,
    pub result: Outcome,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Schema {
    #[serde(rename = "lmcpp.throughput.v1")]
    V1,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
pub enum Engine {
    Lmcpp { llama_cpp_tag: String },
    MistralRs { version: String },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    Measured(Measurement),
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Measurement {
    pub count_source: CountSource,
    pub warmup_prompt_tokens: [u64; 2],
    pub prompt_tokens: u64,
    pub generated_tokens: NonZeroU64,
    pub received_pieces: u64,
    /// Client elapsed time to the first stream piece.
    pub first_piece_ns: NonZeroU64,
    /// Client elapsed time from the first to the last piece.
    pub generation_ns: NonZeroU64,
}

impl Measurement {
    /// Prompt tokens per second of client time to the first piece.
    pub fn prompt_per_second(&self) -> f64 {
        self.prompt_tokens as f64 * 1e9 / self.first_piece_ns.get() as f64
    }

    /// Tokens after the first divided by client time from first to last piece.
    pub fn generation_per_second(&self) -> f64 {
        (self.generated_tokens.get() - 1) as f64 * 1e9 / self.generation_ns.get() as f64
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountSource {
    Reported,
    /// No usage in the final mistral.rs piece. The prompt count comes from
    /// warm-up tokenization and the output count assumes the requested limit.
    Estimated,
}
