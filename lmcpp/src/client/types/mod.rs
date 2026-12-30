//! lmcpp client types
//! ==================
//!
//! [`CompletionRequest`] and [`CompletionResponse`] are shared by completion
//! and infill. [`SamplingParams`] configures token selection and
//! [`GenerationSettings`] describes the settings reported by the server.

pub mod completion;
pub mod generation_settings;

pub use completion::{
    CompletionConstraint, CompletionRequest, CompletionRequestBuilder, CompletionResponse,
    PredictionLimit, PromptProgress, ReasoningLimit, Timings, TokenProbability,
    TopTokenProbability, completion_request_builder,
};
pub use generation_settings::{
    GenerationSettings, LoraAdapter, MediaPrompt, Pooling, Prompt, Sampler, SamplingParams,
    SamplingParamsBuilder, TokenIds,
};
