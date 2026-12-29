use bon::Builder;
use cmdstruct::Arg;
use serde::{Deserialize, Serialize};

use crate::error::{LmcppError, LmcppResult};

/// Represents the prompt for a completion request, which can be provided as text, as tokens
/// or as text with images, audio or video.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Tokens(TokenIds),
    Text(String),
    Media(MediaPrompt),
}

impl From<String> for Prompt {
    fn from(text: String) -> Self {
        Prompt::Text(text)
    }
}

impl From<&String> for Prompt {
    fn from(text: &String) -> Self {
        Prompt::Text(text.to_owned())
    }
}

impl From<&str> for Prompt {
    fn from(text: &str) -> Self {
        Prompt::Text(text.into())
    }
}

impl From<TokenIds> for Prompt {
    fn from(tokens: TokenIds) -> Self {
        Prompt::Tokens(tokens)
    }
}

/// Text with images, audio or video, for models that support them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaPrompt {
    /// Contains `media_marker` of [`PropsResponse`](crate::PropsResponse) once for every file.
    pub prompt_string: String,
    /// The files as base64, in the order of their markers.
    pub multimodal_data: Vec<String>,
}

/// Nonnegative IDs that fit llama.cpp's signed 32-bit token type.
/// The model determines which IDs are in its vocabulary.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct TokenIds(Vec<i32>);

impl TokenIds {
    pub fn new(tokens: impl IntoIterator<Item = impl TryInto<i32>>) -> LmcppResult<Self> {
        tokens
            .into_iter()
            .map(|id| {
                id.try_into()
                    .ok()
                    .filter(|id| *id >= 0)
                    .ok_or_else(|| LmcppError::InvalidConfig {
                        field: "tokens",
                        reason: format!("each token ID must be in 0..={}", i32::MAX),
                    })
            })
            .collect::<LmcppResult<Vec<_>>>()
            .map(Self)
    }

    pub fn as_slice(&self) -> &[i32] {
        &self.0
    }
}

impl IntoIterator for TokenIds {
    type Item = i32;
    type IntoIter = std::vec::IntoIter<i32>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'de> Deserialize<'de> for TokenIds {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(Vec::<i32>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Specifies a LoRA (Low-Rank Adaptation) adapter to apply.
#[derive(Clone, Serialize, Debug, Deserialize)]
pub struct LoraAdapter {
    pub id: i32,
    pub scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_predict: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_ctx: Option<usize>,

    // ── Other fields of the server payload ──
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar_lazy: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar_triggers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore_eos: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<LoraAdapter>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_discard: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_sampling_probs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_tokens: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_in_content: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings_per_token: Option<bool>,
    #[serde(flatten)]
    pub sampling: SamplingParams,
}

// ──────────────────────────────────────────────────────────────────────────────
//  Sampling parameters (all knobs that influence *how* tokens are chosen)
// ──────────────────────────────────────────────────────────────────────────────
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
#[builder(on(String, into))]
#[builder(derive(Debug, Clone))]
pub struct SamplingParams {
    // ───────────────────────── basic samplers ────────────────────────────────
    /// Temperature to control randomness in sampling.
    ///
    /// Higher values (e.g. `1.0` and above) produce more random output, while
    /// lower values (e.g. `0.2`) make the output more deterministic and focused.
    /// When using temperature, recommended values are typically between
    /// `0.1` and `2.0`.  
    /// *Default:* `0.8`.  
    /// *Note:* If a negative temperature is given, the model will instead use
    /// greedy sampling, i.e. always pick the highest‑probability token (you can
    /// still request probabilities via `n_probs` in that case).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Limit the next token selection to the K most probable tokens.
    ///
    /// The top-K sampler will only consider this many most-likely tokens at each generation step. A smaller `top_k` means the model has fewer options (making it more deterministic), while a larger `top_k` (or 0) means essentially no restriction.
    /// Default: `40`. (Set `0` to disable top-K filtering entirely.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,

    /// Limit the next token selection to a cumulative probability.
    ///
    /// The top-p (nucleus) sampler considers only the smallest set of tokens whose combined probability mass exceeds this threshold `p`. This dynamically limits the vocabulary considered at each step to a subset that sums to `p`. For example, `0.95` means ~95% of probable tokens are considered.
    /// Default: `0.95`. (Set `1.0` to disable top-p filtering.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Adjust the "typical probability" sampler threshold (locally typical sampling).
    ///
    /// This controls locally typical sampling with parameter `p`. When set below 1.0, at each step the model will prefer tokens whose probability is closer to the expected distribution (entropy) of the remaining options. A value of `1.0` disables this mechanism (no effect, since 100% typical).
    /// Default: `1.0` (disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,

    /// Ensure a minimum probability for tokens to be considered (min-p sampler).
    ///
    /// This sets a floor on token probabilities relative to the most likely token. At each step, any token with probability less than `min_p * (probability of best token)` will be excluded.
    /// Default: `0.05`. (If set to `0.0`, the min-p filter is disabled.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// Only consider tokens whose logit is within this many standard deviations of the
    /// best one (default: no limit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n_sigma: Option<f32>,

    // ──────────────────────── dynamic temperature ────────────────────────────
    /// Dynamic temperature range for sampling.
    ///
    /// If set, the effective temperature of each token is chosen within ± this range of the base `temperature`, based on the entropy of its candidates. For example, if `temperature = 0.8` and `dynatemp_range = 0.1`, then the actual temperature for each token will be in [0.7, 0.9].
    /// Default: `0.0` (disabled, no dynamic variation in temperature).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynatemp_range: Option<f32>,

    /// Dynamic temperature exponent.
    ///
    /// This exponent is applied to the normalized entropy when `dynatemp_range` picks the temperature.
    /// Default: `1.0` (linear).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynatemp_exponent: Option<f32>,

    // ───────────────────── repetition / presence penalties ───────────────────
    /// Repetition penalty factor.
    ///
    /// When greater than `1.0`, the model will penalize tokens that have already appeared, reducing their likelihood (discouraging repetition). A value of `1.0` means no repetition penalty (disabled), and values below `1.0` would *increase* the likelihood of repeats (not commonly used).
    /// Default: `1.0` (disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,

    /// Last-N repetition penalty context length.
    ///
    /// Only the last `repeat_last_n` tokens are considered when applying the repetition penalty. For example, if set to 64, the model will look at the 64 most recent tokens to penalize repeats. If set to `0`, repetition penalty is disabled entirely.
    /// Default: `64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i64>,

    /// Presence penalty (OpenAI-style).
    ///
    /// A positive presence penalty reduces the probability of any token that appears in the last `repeat_last_n` tokens, regardless of frequency. It encourages the model to talk about new topics.
    /// Default: `0.0` (no presence penalty).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Frequency penalty (OpenAI-style).
    ///
    /// A positive frequency penalty reduces the probability of tokens in proportion to how often they appear in the last `repeat_last_n` tokens. This helps prevent the model from repeating the same token frequently.
    /// Default: `0.0` (no frequency penalty).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    // ──────────────────────── DRY (“don’t repeat yourself”) ──────────────────
    /// DRY (Don't Repeat Yourself) penalty multiplier.
    ///
    /// This enables an alternative repetition penalty mechanism. A multiplier > 0 activates DRY sampling: when the model starts to generate a sequence that repeats a recent sequence, it will incur an additional penalty. The penalty applied is determined by this multiplier and grows with the length of the repeating sequence (see `dry_base` and `dry_allowed_length`).
    /// Default: `0.0` (DRY penalty disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,

    /// DRY penalty base value for exponential growth.
    ///
    /// When a repeating sequence is detected and exceeds the allowed length, the penalty is calculated exponentially as `multiplier * (dry_base)^(repetition_length - dry_allowed_length)`.
    /// Default: `1.75`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,

    /// Allowed repetition length for DRY penalty.
    ///
    /// Sequences of tokens can repeat up to this length without penalty. Once a repetition exceeds this length, the DRY penalty will start increasing exponentially.
    /// Default: `2` (the penalty starts applying once a sequence of 3 or more tokens repeats).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<u64>,

    /// DRY penalty window (last-N tokens to consider for repetition).
    ///
    /// Determines how far back the model looks for repeated sequences when applying the DRY penalty. `0` disables DRY repetition checking entirely.
    /// Default: `64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_penalty_last_n: Option<i64>,

    /// Sequence breakers for DRY sampling.
    ///
    /// A list of strings that, when encountered, will break the sequence for the purpose of DRY repetition detection. In other words, sequences separated by any of these "breakers" are not considered continuous for repetition penalty. By default the breakers are newline (`"\n"`), colon (`":"`), double quote (`"\""`), and asterisk (`"*"`), which helps reset repetition at sentence or list boundaries, etc.
    /// Providing a custom list will replace the defaults.
    /// Default: `["\n", ":", "\"", "*"]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_sequence_breakers: Option<Vec<String>>,

    // ──────────────────────────── XTC sampling ───────────────────────────────
    /// XTC (Exclude Top Choices) removal probability.
    ///
    /// XTC sampling randomly removes the most probable tokens to potentially improve generation quality. This setting is the probability of applying the removal at each step. For example, `0.1` means a 10% chance that they are removed from consideration at each token generation step.
    /// Default: `0.0` (XTC disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f32>,

    /// XTC removal probability threshold.
    ///
    /// If XTC is active (see `xtc_probability`), tokens with at least this probability are removed when XTC triggers, except the least probable of them.
    /// **Note:** If `xtc_threshold` is above `0.5`, XTC will effectively be disabled (since the threshold would be too high to remove any token in practice).
    /// Default: `0.1`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xtc_threshold: Option<f32>,

    // ────────────────────────── adaptive-p sampling ──────────────────────────
    /// Prefer tokens whose probability is close to this value, from 0 to 1 (default: off).
    /// Needs [`Sampler::AdaptiveP`] in `samplers`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adaptive_target: Option<f32>,

    /// How slowly `adaptive_target` adapts to the tokens picked so far, from 0 to 0.99
    /// (default 0.9).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adaptive_decay: Option<f32>,

    // ─────────────────────────── Mirostat sampling ───────────────────────────
    /// Enable Mirostat sampling for dynamic perplexity control.
    ///
    /// Mirostat is an adaptive sampling algorithm that adjusts token selection to maintain a target perplexity (information content) in the generated text.
    /// - Set to `1` to enable Mirostat (version 1.0), or `2` to enable Mirostat 2.0.
    /// - If Mirostat is enabled, other sampling methods like top-K, top-p, and typical-p are ignored (Mirostat takes control of the token selection process).
    ///
    /// Default: `0` (disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<u8>,

    /// Mirostat target entropy (tau).
    ///
    /// This is the target entropy value for Mirostat sampling (often denoted as τ). It roughly corresponds to the desired perplexity of the model's responses. A higher value means allowing more uncertainty (higher entropy).
    /// Default: `5.0`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirostat_tau: Option<f32>,

    /// Mirostat learning rate (eta).
    ///
    /// This controls how quickly Mirostat adjusts its sampling to reach the target entropy. A smaller value makes the adjustments more gradual, while a larger value makes it adapt more aggressively.
    /// Default: `0.1`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirostat_eta: Option<f32>,

    // ───────────────────────── fine‑grained controls ─────────────────────────
    /// Modify the likelihood of specific tokens appearing in the completion.
    ///
    /// This parameter allows fine-grained control over token selection by adjusting logits. It expects an array of pairs `[[token, bias], ...]` where `token` can be specified by its integer ID or as a string, and `bias` is a float value (or `false`). The bias is added to the model's logit for that token before sampling.
    /// - A positive bias increases the token's probability (e.g. `1.0` adds a moderate boost, while `100` would make a token nearly guaranteed to be selected if possible).
    /// - A negative bias decreases the token's probability (e.g. `-1.0` makes it less likely, and a very large negative like `-100` can effectively ban the token).
    /// - You can also use a boolean `false` as the bias to explicitly forbid a token (equivalent to a very large negative bias).
    ///
    /// **Examples:** `[[15043, 1.0]]` might increase the likelihood of the token with ID 15043 (which could be the word "Hello"), whereas `[[15043, false]]` would prevent that token from ever being generated. You can target sequences by providing text: e.g. `[["Hello, World!", -0.5]]` will reduce the likelihood of each token of "Hello, World!", wherever it appears.
    /// Default: `[]` (no bias adjustments; all tokens are considered with their default probabilities).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "SamplingParams::read_logit_bias"
    )]
    pub logit_bias: Option<Vec<Vec<serde_json::Value>>>,

    /// Return top-N token probabilities with each generated token.
    ///
    /// If set to a value > 0, the response will include an array of the top N tokens (and their probabilities or log-probs) for each step of generation, in addition to the generated text. For example, if `n_probs = 5`, for each token generated the model will output the top 5 candidate tokens it considered and their probabilities at that step.
    /// *Note:* Without `post_sampling_probs`, these are computed from the raw model logits via a softmax, ignoring what the samplers filter out.
    /// Default: `0` (no probability info returned).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_probs: Option<u32>,

    /// Ensure samplers keep a minimum number of tokens.
    ///
    /// If > 0, the `top_p`, `min_p`, `typical_p` and XTC samplers each leave at least this many token options.
    /// Default: `0` (no minimum enforced beyond each sampler's own threshold).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_keep: Option<u32>,

    // ───────────────────── sampler chain & reproducibility ───────────────────
    /// Sampler identifiers, encoded the same way the CLI/server expects.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samplers: Option<Vec<Sampler>>,

    /// Sample on the device that runs the model (experimental, default `false`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_sampling: Option<bool>,

    /// Random seed for generation.
    ///
    /// If you want reproducible results, set this to a specific integer. Use `-1` to randomize on each request.
    /// Default: `-1` (random seed, different each run).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

impl SamplingParams {
    /// The server replies with `{"token": …, "bias": …}` instead of `[token, bias]`,
    /// and with `null` as the bias of a forbidden token.
    fn read_logit_bias<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<Vec<serde_json::Value>>>, D::Error> {
        use serde_json::Value;

        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Entry {
            Request(Vec<Value>),
            Reply { token: Value, bias: Option<Value> },
        }

        let entries = Option::<Vec<Entry>>::deserialize(deserializer)?;
        Ok(entries.map(|entries| {
            entries
                .into_iter()
                .map(|entry| match entry {
                    Entry::Request(pair) => pair,
                    Entry::Reply { token, bias } => vec![token, bias.unwrap_or(false.into())],
                })
                .collect()
        }))
    }
}

/// Custom sampler ordering for generation.
///
/// By default the model applies samplers in a specific chain (penalties, then DRY, top-n-sigma, top-K, typical-P, top-P, min-P, XTC, temperature). [`SamplingParams::samplers`] allows you to override that order or choose a subset of samplers. Provide an array of sampler names in the order you want them applied (`adaptive_p` always comes last).
/// Available sampler names include: `"dry"`, `"top_k"`, `"typ_p"`, `"top_p"`, `"min_p"`, `"xtc"`, `"temperature"`, `"top_n_sigma"`, `"adaptive_p"`, `"infill"`, and `"penalties"` (which covers repeat and presence/frequency penalties). If a sampler name is omitted from the list, that sampling method will not be used. If a name appears multiple times, that sampler will be applied multiple times in sequence.
/// Default order is: `["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampler {
    Dry,
    TopK,
    TypP,
    TopP,
    MinP,
    Xtc,
    Temperature,
    Penalties,
    TopNSigma,
    AdaptiveP,
    /// Needs a sampler such as `TopK` before it, or it takes minutes for each token.
    Infill,
    /// Any sampler we don’t recognise yet (future-proofing).
    #[serde(other)]
    Unknown,
}

impl std::fmt::Display for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Sampler::Dry => "dry",
            Sampler::TopK => "top_k",
            Sampler::TypP => "typ_p",
            Sampler::TopP => "top_p",
            Sampler::MinP => "min_p",
            Sampler::Xtc => "xtc",
            Sampler::Temperature => "temperature",
            Sampler::Penalties => "penalties",
            Sampler::TopNSigma => "top_n_sigma",
            Sampler::AdaptiveP => "adaptive_p",
            Sampler::Infill => "infill",
            Sampler::Unknown => "unknown",
        })
    }
}

/// Pooling strategy for embedding vectors. Applicable if `embeddings_only` mode
/// is used. Options: `"none"` (no pooling, possibly return per-token embeddings),
/// `"mean"` (average all token embeddings), `"cls"` (use the first token's embedding,
/// e.g., \[CLS\] token), `"last"` (use the last token's embedding), `"rank"` (use a
/// specialized pooling for reranker models).  
///
/// *The lowercase Serde mapping means `"None"` serializes as `"none"`*,
/// which is exactly what the llama.cpp server expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    None,
    Mean,
    Cls,
    Last,
    Rank, // used by reranker models
    /// Any value we don’t model yet (future-proofing).
    #[serde(other)]
    Unknown,
}

impl Arg for Pooling {
    fn append_arg(&self, command: &mut std::process::Command) {
        command.arg(format!("{}", self));
    }
}

impl std::fmt::Display for Pooling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Write the exact lowercase string the server flag expects.
        f.write_str(match self {
            Pooling::None => "none",
            Pooling::Mean => "mean",
            Pooling::Cls => "cls",
            Pooling::Last => "last",
            Pooling::Rank => "rank",
            Pooling::Unknown => "unknown",
        })
    }
}
