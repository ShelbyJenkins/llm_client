//! lmcpp server metrics
//! ====================
//!
//! [`LmcppServer::metrics`] reads server-wide counters. Use
//! [`RequestLog`](crate::RequestLog) for individual calls from a Rust handle.

use serde::{Deserialize, Serialize, de::Error};
use serde_json::{Map, Value};

use crate::{LmcppServer, error::LmcppResult, server::ipc::ClientError};

impl LmcppServer {
    /// Read `/metrics`. Requires [`metrics_endpoint`](crate::ServerArgs::metrics_endpoint).
    ///
    /// Each call starts a new time window for the two speeds.
    pub fn metrics(&self) -> LmcppResult<MetricsResponse> {
        let text = self.client().get_raw("/metrics")?;
        MetricsResponse::parse(&text).map_err(|e| ClientError::from(e).into())
    }
}

/// Counted since the server started, except where noted.
///
/// The server rounds fractional values to six significant digits. Optional
/// counters are absent when the server does not report them.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MetricsResponse {
    /// Prompt tokens processed, without those from the cache.
    pub prompt_tokens_total: f64,
    pub prompt_tokens_cached_total: f64,
    pub prompt_seconds_total: f64,
    pub tokens_predicted_total: f64,
    pub tokens_predicted_seconds_total: f64,
    /// Calls of `llama_decode()`, without speculative and multimodal decoding.
    pub n_decode_total: f64,
    /// Most tokens in one sequence, prompt and generated together.
    pub n_tokens_max: f64,
    /// Requests paused when the unified KV cache filled up.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_preemptions_total: Option<u64>,
    /// Tokens freed by preemption that need to be computed again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_preempted_tokens_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_saves_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_save_bytes_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_save_seconds_total: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_loads_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_load_bytes_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_load_seconds_total: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_evictions_total: Option<u64>,
    /// Saves skipped by reason, such as `lora`, `min_tokens` or `quota`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub prompt_cache_disk_skips_total: std::collections::BTreeMap<String, u64>,
    /// Current file count across all models using this directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_files: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk_bytes: Option<u64>,
    pub spec_decode_num_draft_tokens_total: f64,
    pub spec_decode_num_accepted_tokens_total: f64,
    /// How many drafts the model checked.
    pub spec_decode_num_drafts_total: f64,
    /// Prompt tokens per second since the last call, 0 if there were none.
    pub prompt_tokens_seconds: f64,
    /// Generated tokens per second since the last call, 0 if there were none.
    pub predicted_tokens_seconds: f64,
    /// Requests running now.
    pub requests_processing: u32,
    /// Requests waiting now.
    pub requests_deferred: u32,
    /// Average number of busy slots per `llama_decode()` call.
    pub n_busy_slots_per_decode: f64,
    /// Accepted tokens for each position in a draft, empty without speculative decoding.
    #[serde(default)]
    pub spec_decode_num_accepted_tokens_per_pos_total: Vec<u64>,
}

impl MetricsResponse {
    /// Reads lines such as `llamacpp:requests_processing 1`.
    fn parse(text: &[u8]) -> serde_json::Result<Self> {
        const PER_POSITION: &str = "spec_decode_num_accepted_tokens_per_pos_total";
        const SKIPS: &str = "prompt_cache_disk_skips_total";

        let text = std::str::from_utf8(text).map_err(Error::custom)?;
        let mut values = Map::new();
        let mut per_position = Vec::new();
        let mut skips = Map::new();
        for line in text.lines().filter(|line| !line.starts_with('#')) {
            let (name, value) = line
                .strip_prefix("llamacpp:")
                .and_then(|line| line.split_once(' '))
                .ok_or_else(|| Error::custom(format!("unexpected line in metrics: {line:?}")))?;
            let value: Value = serde_json::from_str(value)
                .map_err(|e| Error::custom(format!("metric {name} is {value:?}: {e}")))?;
            // The server writes the positions in order, as `…{position="0"}`.
            if name.starts_with(PER_POSITION) {
                per_position.push(value);
            } else if let Some(reason) = name
                .strip_prefix(SKIPS)
                .and_then(|labels| labels.strip_prefix("{reason=\""))
                .and_then(|reason| reason.strip_suffix("\"}"))
            {
                skips.insert(reason.to_owned(), value);
            } else {
                values.insert(name.to_owned(), value);
            }
        }
        values.insert(PER_POSITION.to_owned(), per_position.into());
        values.insert(SKIPS.to_owned(), skips.into());
        serde_json::from_value(values.into())
    }
}
