use std::ops::Not;

use bon::Builder;
use serde::{Deserialize, Serialize};

use super::generation_settings::*;

#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
#[builder(on(String, into))]
#[builder(derive(Debug, Clone), state_mod(vis = "pub"))]
pub struct CompletionRequest {
    /// The input prompt for text generation. This can be a string of text, a sequence of token IDs or text with media.
    ///
    /// If `cache_prompt` is enabled and this prompt has a common prefix with the previous request, the shared prefix can be reused from the cache (avoiding re-processing it).
    /// A beginning-of-stream token will be inserted automatically at the start of the prompt if required by the model (when the prompt is text and the model's tokenizer metadata indicates BOS is needed).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    pub prompt: Option<Prompt>,

    /// A BNF-style grammar to constrain the generated text. Provide the grammar rules as a single string.
    ///
    /// When set, the model will only produce outputs that conform to this grammar (using grammar-based sampling). See the [GBNF format library](https://github.com/richardanaya/gbnf) for the grammar syntax and examples.
    /// Default: no grammar (unconstrained generation, except by other sampling parameters).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,

    /// A JSON Schema to constrain the generated text, using grammar-based sampling.
    ///
    /// Provide a JSON object that defines a schema (following the JSON Schema standard, e.g. Draft 2020-12). The output will be constrained to be a JSON structure that validates against this schema. For example:
    /// ```json
    /// { "items": { "type": "string" }, "minItems": 10, "maxItems": 100 }
    /// ```
    /// would constrain the output to a JSON array of strings with length between 10 and 100. An empty schema `{}` will allow any JSON object.
    /// *Note:* External `$ref`s are not supported.
    /// Default: None (no JSON schema constraint).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<serde_json::Value>,

    /// The maximum number of tokens to generate in this completion.
    ///
    /// **Note:** If set to `0`, the prompt is evaluated into the cache and one token is still generated.
    /// Default: the server's `n_predict`, which is `-1` (no limit) unless set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_predict: Option<u64>,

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

    /// A list of specific fields to include in the response JSON.
    ///
    /// By default, the server returns a standard set of fields (e.g. `content`, `tokens`, `stop_type`, etc.). Using `response_fields`, you can request only certain fields. For example:
    /// ```json
    /// "response_fields": ["content", "generation_settings/n_predict"]
    /// ```
    /// would include the generated content and the generation settings, with `n_predict` in its normal place in the [`CompletionResponse`]. If a requested field is not available in the response, it will simply be omitted without error.
    /// Default: None (the server will return its default set of fields).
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

impl CompletionRequest {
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

#[derive(Debug, Deserialize, Clone, Serialize)]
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

    /// **Streaming flag** – `true` once generation has stopped, only relevant in streaming mode.
    /// In non-streaming usage this is always `true`. (Not to be confused with the request's stopping criteria.)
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

#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
pub struct Timings {
    /// Prompt tokens reused from the cache, before processing this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_n: Option<u64>,

    /// Total time spent generating predicted tokens (milliseconds).
    pub predicted_ms: f32,

    /// Average time per prompt token (milliseconds/token) for prompt processing.
    pub prompt_per_token_ms: f32,

    /// Average time per generated token (milliseconds/token) during generation.
    pub predicted_per_token_ms: f32,

    /// Total time spent processing the prompt (milliseconds).
    pub prompt_ms: f32,

    /// Throughput of prompt processing (tokens per second).
    pub prompt_per_second: f32,

    /// Number of tokens generated (predicted) in this completion.
    pub predicted_n: f32,

    /// Number of tokens in the prompt that were processed.
    pub prompt_n: f32,

    /// Throughput of generation (predicted tokens per second).
    pub predicted_per_second: f32,
}
