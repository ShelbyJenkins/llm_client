//! lmcpp completion types
//! ======================
//!
//! Use [`CompletionRequest::builder`] for native completions and infill options.
//! A [`CompletionResponse`] represents a whole answer or one piece of a stream.

use std::ops::Not;

use bon::Builder;
use serde::{Deserialize, Serialize};

use super::generation_settings::*;
use crate::error::{LmcppError, LmcppResult};

/// Settings for a native completion. Supply a prompt for `/completion`.
/// [`InfillRequest`](crate::InfillRequest) also accepts these settings without a prompt.
/// Use [`Self::validate`] to check the supported numeric ranges before making a call.
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
#[builder(on(String, into))]
#[builder(derive(Debug, Clone), state_mod(vis = "pub"))]
#[non_exhaustive]
pub struct CompletionRequest {
    /// Pass text, `TokenIds::new(ids)?` or [`Prompt::Media`] to the builder's `prompt` method.
    ///
    /// If `cache_prompt` is enabled and this prompt has a common prefix with the previous request, the shared prefix can be reused from the cache (avoiding re-processing it).
    /// A beginning-of-stream token will be inserted automatically at the start of the prompt if required by the model (when the prompt is text and the model's tokenizer metadata indicates BOS is needed).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    pub prompt: Option<Prompt>,

    /// Choose one output constraint with `grammar` or `json_schema` on the builder.
    #[serde(flatten, deserialize_with = "CompletionConstraint::read")]
    pub constraint: Option<CompletionConstraint>,

    /// Pass a `u32` up to `i32::MAX` to the builder, for example `.n_predict(128)`.
    ///
    /// **Note:** If set to `0`, the prompt is evaluated into the cache and one token is still generated.
    /// Omit to inherit the server setting. [`PredictionLimit::Unlimited`] sends -1,
    /// which still honors a server-wide limit on b13805.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    pub n_predict: Option<PredictionLimit>,

    /// Specify the minimum indent (number of leading whitespace characters) for each new line in the generated text.
    ///
    /// Generation stops at a new line that is indented less, and that line is cut off. This is useful for code completion tasks.
    /// Default: `0` (off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_indent: Option<u32>,

    /// Specify the number of tokens from the prompt to retain in the context when the context window is exceeded.
    ///
    /// If the prompt plus generated tokens would exceed the context length, the server drops older tokens if it runs with `context_shift`, and stops otherwise. This parameter sets how many initial prompt tokens are never dropped (excluding any BOS token).
    /// By default this is `0`, meaning no prompt tokens are kept (the prompt can be entirely discarded if needed). Use `-1` to keep all prompt tokens regardless of length.
    /// Default: `0`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_keep: Option<i64>,

    /// Tokens to drop after the first `n_keep` when the context is full and the server runs
    /// with `context_shift` (default 0: half of them).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_discard: Option<u64>,

    /// A list of stop strings that will halt generation when encountered.
    ///
    /// If any of these substrings appear in the output, the generation will stop immediately before including them. These stopping strings are not included in the final output, so if you want them in a continued conversation you should manually add them back to the next prompt.
    /// Default: `[]` (no specific stopping sequences, aside from the model's EOS if not disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,

    /// Ignore the end-of-stream (EOS) token and continue generation.
    ///
    /// If true, the model will not stop when it predicts the end-of-stream token. Internally, this is typically implemented by biasing the EOS token to have negative infinite probability (effectively banning it).
    /// Use this if you want the model to continue generating beyond where it would normally stop.
    /// Default: `false` (the model stops at EOS as usual, unless a `stop` string or context limit intervenes).
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub ignore_eos: bool,

    /// Maximum generation time in milliseconds.
    ///
    /// If set to a value > 0, the generation phase (after prompt processing) will be limited to approximately this amount of time. Once the time limit is exceeded, the generation will stop at the next newline, as if a stop condition were met. This is useful for limiting how long the model can continue, for instance in real-time applications or fill-in-the-middle tasks to prevent it from rambling indefinitely.
    /// Default: `0` (no time limit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_max_predict_ms: Option<u64>,

    /// Specify a slot ID for this request (advanced usage for multi-slot servers).
    ///
    /// Some server deployments allow multiple model slots/contexts to run in parallel. This field can bind the request to a specific slot index.
    /// - If set to `-1`, the server will automatically choose any available idle slot.
    /// - If set to a non-negative integer, the request will only run on that specific slot (and will wait if it's busy).
    ///
    /// Default: `-1` (no slot preference, use any idle slot).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id_slot: Option<i32>,

    /// Re-use the KV cache from a previous request if possible to speed up processing of a shared prompt prefix.
    ///
    /// When enabled, the server will attempt to reuse the existing attention key/value cache for the initial part of the prompt if this prompt starts with the same tokens as the last prompt. This means only the new suffix of the prompt (that wasn't seen before) will be processed by the model, which can significantly improve performance for repeated interactions with a fixed prefix (like system or conversation context).
    /// **Warning:** Due to differences in batch processing vs. single processing, enabling cache re-use may result in slightly nondeterministic outputs (logits might not be exactly the same as a full re-evaluation of the prompt).
    /// Default: `true`, unless the server was started with `no_cache_prompt`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,

    /// Shortest part of the last prompt to reuse if it moved to another position (default:
    /// `cache_reuse` of the server).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cache_reuse: Option<u64>,

    /// Include the raw generated token IDs in the response.
    ///
    /// If `true`, the response JSON will contain a field `tokens` with the sequence of token IDs that were generated (in addition to the textual `content`). If `false`, the `tokens` field will be omitted or empty (unless in streaming mode, where tokens are sent as they stream).
    /// Default: `false`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub return_tokens: bool,

    /// Special tokens to keep in the text of the reply, such as `<start_of_turn>`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_tokens: Option<Vec<String>>,

    /// Include timing information in every piece of a stream.
    ///
    /// Default: `false`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub timings_per_token: bool,

    /// Report the progress on the prompt in `prompt_progress` while streaming.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub return_progress: bool,

    /// Return probabilities instead of log probabilities after sampling.
    ///
    /// If enabled (and `n_probs > 0`), the `completion_probabilities` in the response will contain actual probabilities (0.0 to 1.0) for tokens instead of log-probabilities. Additionally, the field `top_logprobs` in the response will be replaced by `top_probs`. Essentially, this converts the reported log probabilities to normalized probabilities after all sampling adjustments have been applied.
    /// Default: `false`.
    #[serde(default, skip_serializing_if = "<&bool>::not")]
    #[builder(default)]
    pub post_sampling_probs: bool,

    /// Restrict the fields in the final response. The client expands a nested path
    /// such as `generation_settings/n_predict` to the whole `generation_settings` object.
    /// Keep `stop`, `index` and `timings` when recording requests. A stream that
    /// ends without its stop markers is recorded as incomplete.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "CompletionRequest::write_response_fields"
    )]
    pub response_fields: Option<Vec<String>>,

    /// LoRA adapters to apply to this request.
    ///
    /// Provide a list of LoRA adapter configurations, each with an `id` (referring to a loaded LoRA by its index or identifier) and a `scale` (the strength with which to apply that adapter). This allows modifying the base model's behavior on-the-fly if LoRAs are available.
    /// If a LoRA is not listed here, it will be assumed to have a scale of 0. Example usage: `[{ "id": 0, "scale": 0.5}, { "id": 1, "scale": 1.1 }]` would apply two LoRA adapters with specified scales.
    /// *Note:* Requests that use different sets of LoRA adapters will not be batchable together by the server (it may reduce throughput if each request has unique LoRA settings).
    /// Default: None, the server's scales. An empty list does the same.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<LoraAdapter>>,

    /// All sampling‑related knobs (temperature, top‑k, penalties, etc.).
    ///
    /// The fields of `SamplingParams` are *flattened* in the JSON.
    #[serde(flatten)]
    #[builder(default = SamplingParams::builder().build())]
    pub sampling: SamplingParams,

    /// Limits how long the model thinks.
    #[serde(flatten, deserialize_with = "ReasoningLimit::read")]
    pub reasoning_limit: Option<ReasoningLimit>,
}

use completion_request_builder::{IsUnset, SetConstraint, State};

impl<S: State> CompletionRequestBuilder<S> {
    /// Constrain the output with a GBNF grammar.
    pub fn grammar(self, grammar: impl Into<String>) -> CompletionRequestBuilder<SetConstraint<S>>
    where
        S::Constraint: IsUnset,
    {
        self.constraint(CompletionConstraint::Grammar(grammar.into()))
    }

    /// Constrain the output with a JSON schema.
    pub fn json_schema(
        self,
        schema: serde_json::Value,
    ) -> CompletionRequestBuilder<SetConstraint<S>>
    where
        S::Constraint: IsUnset,
    {
        self.constraint(CompletionConstraint::JsonSchema(schema))
    }
}

impl CompletionRequest {
    /// Check numeric wire limits and reject a null JSON schema. Native completion
    /// and infill methods call this before sending. The server checks grammar
    /// syntax, vocabulary membership and model-specific limits.
    pub fn validate(&self) -> LmcppResult<()> {
        if let Some(limit) = self.n_predict {
            limit.wire_value()?;
        }
        if matches!(
            self.constraint,
            Some(CompletionConstraint::JsonSchema(serde_json::Value::Null))
        ) {
            return Err(LmcppError::InvalidConfig {
                field: "json_schema",
                reason: "a JSON schema cannot be null".into(),
            });
        }
        let sampling = &self.sampling;
        for token in sampling
            .logit_bias
            .iter()
            .flatten()
            .filter_map(|pair| pair.first())
        {
            if token.is_number() && token.as_u64().is_none_or(|id| id > i32::MAX as u64) {
                return Err(LmcppError::InvalidConfig {
                    field: "logit_bias",
                    reason: format!("each numeric token ID must be in 0..={}", i32::MAX),
                });
            }
        }
        for (field, value) in [
            ("n_indent", self.n_indent.map(u64::from)),
            ("n_discard", self.n_discard),
            ("n_cache_reuse", self.n_cache_reuse),
            (
                "reasoning_budget_tokens",
                self.reasoning_limit
                    .as_ref()
                    .map(|limit| u64::from(limit.tokens)),
            ),
            ("dry_allowed_length", sampling.dry_allowed_length),
            ("n_probs", sampling.n_probs.map(u64::from)),
            ("min_keep", sampling.min_keep.map(u64::from)),
        ] {
            if value.is_some_and(|n| n > i32::MAX as u64) {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: format!("must not exceed {}", i32::MAX),
                });
            }
        }
        for (field, value, min, max) in [
            ("n_keep", self.n_keep, -1, i64::from(i32::MAX)),
            (
                "id_slot",
                self.id_slot.map(i64::from),
                -1,
                i64::from(i32::MAX),
            ),
            (
                "repeat_last_n",
                sampling.repeat_last_n,
                0,
                i64::from(i32::MAX),
            ),
            (
                "dry_penalty_last_n",
                sampling.dry_penalty_last_n,
                0,
                i64::from(i32::MAX),
            ),
            ("seed", sampling.seed, -1, i64::from(u32::MAX)),
        ] {
            if value.is_some_and(|n| !(min..=max).contains(&n)) {
                return Err(LmcppError::InvalidConfig {
                    field,
                    reason: format!("must be in {min}..={max}"),
                });
            }
        }
        if self.t_max_predict_ms.is_some_and(|n| n > i64::MAX as u64) {
            return Err(LmcppError::InvalidConfig {
                field: "t_max_predict_ms",
                reason: format!("must not exceed {}", i64::MAX),
            });
        }
        Ok(())
    }

    /// The server returns `a/b` under that whole name, which has no place in
    /// [`CompletionResponse`], so this asks for all of `a`.
    fn write_response_fields<S: serde::Serializer>(
        fields: &Option<Vec<String>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(fields.iter().flatten().map(|field| {
            field
                .split_once('/')
                .map_or(field.as_str(), |(group, _)| group)
        }))
    }
}

/// Choose one constraint with `.grammar(...)` or `.json_schema(...)` on the builder.
/// The request uses the flat JSON keys `grammar` and `json_schema`. Omit both for
/// unconstrained output. Deserialization rejects nulls and conflicting keys.
#[derive(Serialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
pub enum CompletionConstraint {
    /// Grammar in llama.cpp's GBNF format.
    Grammar(String),
    /// A JSON schema using the subset supported by the server.
    JsonSchema(serde_json::Value),
}

impl CompletionConstraint {
    fn read<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<Self>, D::Error> {
        #[derive(Deserialize)]
        struct Fields {
            #[serde(default, deserialize_with = "CompletionConstraint::present")]
            grammar: Option<String>,
            #[serde(default, deserialize_with = "CompletionConstraint::present")]
            json_schema: Option<serde_json::Value>,
        }
        let fields = Fields::deserialize(deserializer)?;
        match (fields.grammar, fields.json_schema) {
            (Some(_), Some(_)) => Err(serde::de::Error::custom(
                "choose either grammar or json_schema",
            )),
            (Some(grammar), None) => Ok(Some(Self::Grammar(grammar))),
            (None, Some(schema)) => Ok(Some(Self::JsonSchema(schema))),
            (None, None) => Ok(None),
        }
    }

    fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> Result<Option<T>, D::Error> {
        match Option::<T>::deserialize(deserializer)? {
            None => Err(serde::de::Error::custom("omit null grammar or json_schema")),
            value => Ok(value),
        }
    }
}

/// Explicit generation limit for one completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionLimit {
    /// Send -1. b13805 inherits the server's `n_predict` in this case.
    /// Generation is unlimited only if the server has no limit.
    Unlimited,
    /// Includes zero and must fit the server's signed 32-bit count.
    Tokens(u32),
}

impl PredictionLimit {
    fn wire_value(self) -> LmcppResult<i32> {
        match self {
            Self::Unlimited => Ok(-1),
            Self::Tokens(n) => i32::try_from(n).map_err(|_| LmcppError::InvalidConfig {
                field: "n_predict",
                reason: format!("must not exceed {}", i32::MAX),
            }),
        }
    }
}

impl From<u32> for PredictionLimit {
    fn from(tokens: u32) -> Self {
        Self::Tokens(tokens)
    }
}

impl Serialize for PredictionLimit {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_i32(self.wire_value().map_err(serde::ser::Error::custom)?)
    }
}

impl<'de> Deserialize<'de> for PredictionLimit {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match i32::deserialize(deserializer)? {
            -1 => Ok(Self::Unlimited),
            n if n >= 0 => Ok(Self::Tokens(n as u32)),
            _ => Err(serde::de::Error::custom(
                "n_predict must be -1 or nonnegative",
            )),
        }
    }
}

/// All fields are required, because the server ignores an incomplete limit. It only counts after
/// a start tag that the model writes itself, so it has no effect if the prompt already ends with
/// one, as with the chat template of Qwen3.5.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ReasoningLimit {
    #[serde(rename = "reasoning_budget_tokens")]
    pub tokens: u32,

    /// Text that starts the thinking, such as `<think>`.
    #[serde(rename = "reasoning_budget_start_tag")]
    pub start_tag: String,

    /// Texts that end the thinking, such as `</think>`. The first one is inserted when the
    /// limit is reached.
    #[serde(rename = "reasoning_budget_end_tags")]
    pub end_tags: Vec<String>,

    /// Text to insert before the end tag, may be empty.
    #[serde(rename = "reasoning_budget_message")]
    pub message: String,
}

impl ReasoningLimit {
    /// `flatten` alone would read a wrong or incomplete limit as `None`.
    fn read<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<Self>, D::Error> {
        let fields = serde_json::Map::deserialize(deserializer)?;
        fields
            .keys()
            .any(|name| name.starts_with("reasoning_budget_"))
            .then(|| serde_json::from_value(fields.into()))
            .transpose()
            .map_err(serde::de::Error::custom)
    }
}

/// Native response fields can be absent on stream pieces or when excluded
/// by [`CompletionRequest::response_fields`].
#[derive(Debug, Deserialize, Clone, Serialize)]
#[non_exhaustive]
pub struct CompletionResponse {
    /// Completion result as a single string (excluding any stopping word).
    /// In streaming mode, this may contain only the **next** token instead of the full completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,

    /// Raw generated token IDs corresponding to the completion.
    /// Populated only while streaming or if `return_tokens` was true in the request (otherwise empty).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<u64>>,

    /// Sequence index of this completion in a batch (if multiple completions were requested).
    /// This is `0` for single-completion requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,

    /// ID of the server slot used for this completion (if using a multi-slot llama.cpp server).
    /// Helps identify which context/kv-cache slot was utilized. None if not applicable.
    #[serde(
        default,
        deserialize_with = "CompletionResponse::read_id_slot",
        skip_serializing_if = "Option::is_none"
    )]
    pub id_slot: Option<usize>,

    /// When present, `true` marks a complete answer or the final piece of that answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<bool>,

    /// Per-token log-probability data for the generated tokens.
    /// Contains one entry per token, except for tokens that end inside a UTF-8 character and, without streaming, those of a stopping word.
    /// If `post_sampling_probs` was requested, probabilities are given instead of log probabilities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_probabilities: Option<Vec<TokenProbability>>,

    /// Name or identifier of the model that produced this completion.
    /// Typically the model alias (for the actual model path, see server properties if needed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// The prompt used for this request, after any preprocessing.
    /// This may include inserted special tokens or formatting (e.g., the BOS token) as applied by the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<Prompt>,

    /// Generation parameters and settings that were used.
    /// This includes options like `n_predict` and the sampling settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_settings: Option<GenerationSettings>,

    /// Timing information for this request and completion (in milliseconds and tokens/second rates).
    /// Provides performance metrics such as prompt processing time and prediction throughput.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,

    /// Indicates how/why the generation stopped. Possible values include:
    /// - `"none"`: Generation has not stopped (still in progress).
    /// - `"eos"`: Stopped upon encountering the end-of-sequence token.
    /// - `"limit"`: Stopped by `n_predict`, the context size, `n_indent` or `t_max_predict_ms`.
    /// - `"word"`: Stopped upon encountering a user-provided stopping **word/sequence**.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_type: Option<String>,

    /// The specific stopping word (or sequence) that triggered the stop condition.
    /// This will be an empty string if generation stopped due to EOS or token limit rather than a stop word.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopping_word: Option<String>,

    /// Whether any generated token held a newline (line break).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_new_line: Option<bool>,

    /// Number of prompt and generated tokens in the slot's cache after this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_cached: Option<usize>,

    /// Number of tokens in the prompt.
    /// This includes those reused from the cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_evaluated: Option<usize>,

    /// Number of tokens that were generated/predicted in this completion (excluding the prompt).
    /// This is the length of the generated content in tokens. It may equal the length of `tokens` vector if that is returned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_predicted: Option<usize>,

    /// `true` if the context ran out of space.
    /// Old tokens were then dropped (with `context_shift`), or generation stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,

    /// Set in the pieces sent while the server works on the prompt, if the request has
    /// `return_progress`. Their `content` is empty and `tokens` holds a placeholder.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_progress: Option<PromptProgress>,
}

impl CompletionResponse {
    /// Every piece of a stream but the last one says `-1`.
    fn read_id_slot<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<usize>, D::Error> {
        let id_slot = Option::<i64>::deserialize(deserializer)?;
        Ok(id_slot.and_then(|id| id.try_into().ok()))
    }
}

/// Numbers of prompt tokens. `processed` includes those from the `cache`.
#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
    pub time_ms: u64,
}

#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
pub struct TokenProbability {
    /// Token ID of the predicted token.
    pub id: usize,

    /// Natural log probability of this token (if `post_sampling_probs` is **false**).
    /// This may be absent (None) if only post-sampling probabilities were requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprob: Option<f32>,

    /// Linear probability (0.0–1.0) of this token (if `post_sampling_probs` is **true**).
    /// This field is present only when probabilities were requested instead of log probabilities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prob: Option<f32>,

    /// Text of the token (decoded string form).
    pub token: String,

    /// Byte representation of the token.
    pub bytes: Vec<u8>,

    /// Top-N alternate tokens *before* sampling, with their log probabilities.
    /// Only populated if `n_probs` > 0 and `post_sampling_probs` is false.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<TopTokenProbability>>,

    /// Top-N alternate tokens *after* the sampling chain, with linear probabilities.
    /// This is populated if `n_probs` > 0 and `post_sampling_probs` is true.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_probs: Option<Vec<TopTokenProbability>>,
}

#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
pub struct TopTokenProbability {
    /// Token ID of the alternate prediction.
    pub id: usize,

    /// Log probability of this token (absent if using linear probabilities).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprob: Option<f32>,

    /// Linear probability (0.0–1.0) for this token (present when using post-sampling probabilities).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prob: Option<f32>,

    /// Text of the token alternative.
    pub token: String,

    /// Byte sequence for the token alternative.
    pub bytes: Vec<u8>,
}

/// Server timings for one answer. On b13805 the first generated token comes
/// from prompt processing. Decode rates count the remaining tokens.
#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Timings {
    /// Prompt tokens reused from the cache, before processing this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_n: Option<u64>,

    /// Total time spent generating predicted tokens (milliseconds).
    pub predicted_ms: f32,

    /// Average time per prompt token (milliseconds/token) for prompt processing.
    pub prompt_per_token_ms: f32,

    /// Average milliseconds per decode step.
    pub predicted_per_token_ms: f32,

    /// Total time spent processing the prompt (milliseconds).
    pub prompt_ms: f32,

    /// Throughput of prompt processing (tokens per second).
    pub prompt_per_second: f32,

    /// Number of tokens generated (predicted) in this completion.
    pub predicted_n: f32,

    /// Prompt tokens processed, excluding tokens reused from cache.
    pub prompt_n: f32,

    /// Throughput of generation (predicted tokens per second).
    pub predicted_per_second: f32,
}
