//! lmcpp client
//! ============
//!
//! Call the endpoint methods on [`LmcppServer`](crate::LmcppServer). Native
//! completion, infill, embedding, reranking and token methods accept a request
//! or a complete builder, owned or borrowed. For example, the bound for
//! [`completion`](crate::LmcppServer::completion) is
//! [`completion::CompletionRequestProvider`]. The other provider traits live
//! in their respective endpoint modules.
//!
//! A streaming call returns a [`ResponseStream`](crate::ResponseStream).
//! Check each item for errors, including after the first text arrives.
//!
//! ## Endpoints
//!
//! These methods on [`LmcppServer`](crate::LmcppServer) return
//! [`LmcppResult`](crate::LmcppResult) with the success type shown below.
//! `Value` is [`serde_json::Value`]. Use [`status()`](crate::LmcppServer::status)
//! to probe `/health` and `/props`.
//!
//! | Route | Method | Arguments | Returns |
//! |-------|--------|-----------|---------|
//! | `POST /completion` | [`completion()`](crate::LmcppServer::completion) | [`CompletionRequest`](crate::CompletionRequest) | [`CompletionResponse`](crate::CompletionResponse) |
//! | `POST /completion` | [`completions()`](crate::LmcppServer::completions) | [`CompletionRequest`](crate::CompletionRequest), [`NonZeroU32`](std::num::NonZeroU32) | `Vec<CompletionResponse>` |
//! | `POST /infill` | [`infill()`](crate::LmcppServer::infill) | [`InfillRequest`](crate::InfillRequest) | [`CompletionResponse`](crate::CompletionResponse) |
//! | `POST /embedding` | [`embedding()`](crate::LmcppServer::embedding) | [`EmbeddingsRequest`](crate::EmbeddingsRequest) | [`EmbeddingResponse`](crate::EmbeddingResponse) |
//! | `POST /embeddings` | [`embeddings()`](crate::LmcppServer::embeddings) | [`EmbeddingsRequest`](crate::EmbeddingsRequest) | [`EmbeddingsResponse`](crate::EmbeddingsResponse) |
//! | `POST /rerank` | [`rerank()`](crate::LmcppServer::rerank) | [`RerankRequest`](crate::RerankRequest) | [`RerankResponse`](crate::RerankResponse) |
//! | `POST /tokenize` | [`tokenize()`](crate::LmcppServer::tokenize) | [`TokenizeRequest`](crate::TokenizeRequest) | [`TokenizeResponse`](crate::TokenizeResponse) |
//! | `POST /detokenize` | [`detokenize()`](crate::LmcppServer::detokenize) | [`DetokenizeRequest`](crate::DetokenizeRequest) | [`DetokenizeResponse`](crate::DetokenizeResponse) |
//! | `POST /apply-template` | [`apply_template()`](crate::LmcppServer::apply_template) | `&Value` | `String` |
//! | `GET /props` | [`props()`](crate::LmcppServer::props) | - | [`PropsResponse`](crate::PropsResponse) |
//! | `GET /lora-adapters` | [`lora_adapters()`](crate::LmcppServer::lora_adapters) | - | `Vec<LoadedLoraAdapter>` |
//! | `POST /lora-adapters` | [`set_lora_adapters()`](crate::LmcppServer::set_lora_adapters) | [`&[LoraAdapter]`](crate::LoraAdapter) | `()` |
//! | `GET /metrics` | [`metrics()`](crate::LmcppServer::metrics) | - | [`MetricsResponse`](crate::MetricsResponse) |
//! | `GET /slots` | [`slots()`](crate::LmcppServer::slots) | - | `Vec<Slot>` |
//! | `POST /slots/{id}?action=save` | [`save_slot()`](crate::LmcppServer::save_slot) | `usize`, `&str` | [`SaveSlotResponse`](crate::SaveSlotResponse) |
//! | `POST /slots/{id}?action=restore` | [`restore_slot()`](crate::LmcppServer::restore_slot) | `usize`, `&str` | [`RestoreSlotResponse`](crate::RestoreSlotResponse) |
//! | `POST /slots/{id}?action=erase` | [`erase_slot()`](crate::LmcppServer::erase_slot) | `usize` | [`EraseSlotResponse`](crate::EraseSlotResponse) |
//! | `POST /v1/audio/transcriptions` | [`open_ai_v1_audio_transcriptions()`](crate::LmcppServer::open_ai_v1_audio_transcriptions) | [`&TranscriptionRequest`](crate::TranscriptionRequest) | `Value` |
//! | `POST /v1/audio/speech` | [`open_ai_v1_audio_speech()`](crate::LmcppServer::open_ai_v1_audio_speech) | `&Value` | `Vec<u8>` |
//! | `POST /v1/systemone` | [`v1_systemone()`](crate::LmcppServer::v1_systemone) | `&Value` | `Value` |
//! | `GET /v1/models` | [`open_ai_v1_models()`](crate::LmcppServer::open_ai_v1_models) | - | `Value` |
//! | `POST /v1/completions` | [`open_ai_v1_completions()`](crate::LmcppServer::open_ai_v1_completions) | `&Value` | `Value` |
//! | `POST /v1/chat/completions` | [`open_ai_v1_chat_completions()`](crate::LmcppServer::open_ai_v1_chat_completions) | `&Value` | `Value` |
//! | `POST /v1/chat/completions/input_tokens` | [`open_ai_v1_chat_completions_input_tokens()`](crate::LmcppServer::open_ai_v1_chat_completions_input_tokens) | `&Value` | `usize` |
//! | `POST /v1/chat/completions/control` | [`open_ai_v1_chat_completions_end_reasoning()`](crate::LmcppServer::open_ai_v1_chat_completions_end_reasoning) | `&str` | [`ReasoningEnd`](crate::ReasoningEnd) |
//! | `POST /v1/responses` | [`open_ai_v1_responses()`](crate::LmcppServer::open_ai_v1_responses) | `&Value` | `Value` |
//! | `POST /v1/responses/input_tokens` | [`open_ai_v1_responses_input_tokens()`](crate::LmcppServer::open_ai_v1_responses_input_tokens) | `&Value` | `usize` |
//! | `POST /v1/embeddings` | [`open_ai_v1_embeddings()`](crate::LmcppServer::open_ai_v1_embeddings) | `&Value` | `Value` |
//! | `POST /v1/messages` | [`anthropic_v1_messages()`](crate::LmcppServer::anthropic_v1_messages) | `&Value` | `Value` |
//! | `POST /v1/messages/count_tokens` | [`anthropic_v1_messages_count_tokens()`](crate::LmcppServer::anthropic_v1_messages_count_tokens) | `&Value` | `usize` |
//!
//! ## Streaming
//!
//! [`completion_stream`](crate::LmcppServer::completion_stream),
//! [`completions_stream`](crate::LmcppServer::completions_stream) and
//! [`infill_stream`](crate::LmcppServer::infill_stream) yield native
//! [`CompletionResponse`](crate::CompletionResponse) pieces. The OpenAI-compatible
//! [completion](crate::LmcppServer::open_ai_v1_completions_stream),
//! [chat](crate::LmcppServer::open_ai_v1_chat_completions_stream),
//! [Responses](crate::LmcppServer::open_ai_v1_responses_stream) and
//! [transcription](crate::LmcppServer::open_ai_v1_audio_transcriptions_stream)
//! streams and the [Anthropic messages stream](crate::LmcppServer::anthropic_v1_messages_stream)
//! yield JSON values.

pub mod anthropic;
pub mod apply_template;
pub mod chat_control;
pub mod completion;
pub mod detokenize;
pub mod embeddings;
pub mod infill;
pub mod lora_adapters;
pub mod metrics;
pub mod open_ai;
pub mod props;
pub mod rerank;
pub mod slots;
pub mod systemone;
pub mod tokenize;
pub mod transcription;
pub mod types;
