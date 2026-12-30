//! lmcpp audio transcription
//! =========================
//!
//! Send a borrowed [`TranscriptionRequest`] to the local server for a complete
//! transcript or a stream of events.

use std::num::NonZeroU32;

use bon::Builder;
use serde_json::Value;

use crate::{
    LmcppServer,
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::{Form, ResponseStream, ServerClientExt},
};

impl LmcppServer {
    /// POST `/v1/audio/transcriptions` – writes down what is said in a sound file. Requires a
    /// model with audio input.
    pub fn open_ai_v1_audio_transcriptions(
        &self,
        request: &TranscriptionRequest,
    ) -> LmcppResult<Value> {
        Request::call(
            self,
            Endpoint::Transcription,
            || {
                Ok(self
                    .client()
                    .post_form("/v1/audio/transcriptions", &request.form(false)?)?)
            },
            Request::json,
        )
    }

    /// POST `/v1/audio/transcriptions` – event by event, the last one with the whole text
    pub fn open_ai_v1_audio_transcriptions_stream(
        &self,
        request: &TranscriptionRequest,
    ) -> LmcppResult<ResponseStream<Value>> {
        Request::stream(
            self,
            Endpoint::Transcription,
            1,
            || {
                let lines = self
                    .client()
                    .post_form_lines("/v1/audio/transcriptions", &request.form(true)?)?;
                Ok(ResponseStream::new(lines))
            },
            Request::json,
        )
    }
}

/// Request payload for the `/v1/audio/transcriptions` endpoint.
#[derive(Debug, Clone, Builder)]
#[builder(derive(Debug, Clone))]
pub struct TranscriptionRequest {
    /// The bytes of a WAV, MP3 or FLAC file. The whole request can have up to 100 MiB.
    #[builder(into)]
    pub file: Vec<u8>,

    /// The spoken language, such as `en`. What the model accepts, and whether it uses this at
    /// all, depends on the model.
    #[builder(into)]
    pub language: Option<String>,

    /// An instruction or context, depending on the model. Some ignore it.
    #[builder(into)]
    pub prompt: Option<String>,

    /// Limit the reply to a positive token count up to `i32::MAX`.
    pub max_tokens: Option<NonZeroU32>,

    /// The builder accepts zero or a positive normal `f32` with `.temperature(value)?`.
    #[builder(with = |temperature: f32| -> LmcppResult<_> {
        TranscriptionTemperature::new(temperature)
    })]
    pub temperature: Option<TranscriptionTemperature>,
}

impl TranscriptionRequest {
    fn form(&self, stream: bool) -> LmcppResult<Form> {
        if self.max_tokens.is_some_and(|n| n.get() > i32::MAX as u32) {
            return Err(LmcppError::InvalidConfig {
                field: "max_tokens",
                reason: format!("must not exceed {}", i32::MAX),
            });
        }
        let max_tokens = self.max_tokens.map(|n| n.to_string());
        let temperature = self.temperature.map(|t| t.0.to_string());
        let fields: Vec<_> = [
            ("language", self.language.as_deref()),
            ("prompt", self.prompt.as_deref()),
            ("max_tokens", max_tokens.as_deref()),
            ("temperature", temperature.as_deref()),
            ("stream", stream.then_some("true")),
        ]
        .into_iter()
        .filter_map(|(name, value)| Some((name, value?)))
        .collect();
        Ok(Form::new(&fields, ("file", &self.file)))
    }
}

/// Zero or a positive normal number. The server cannot read subnormal values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranscriptionTemperature(f32);

impl TranscriptionTemperature {
    pub fn new(temperature: f32) -> LmcppResult<Self> {
        // The server can't read subnormal numbers.
        if temperature == 0.0 || (temperature.is_normal() && temperature > 0.0) {
            return Ok(Self(temperature));
        }
        Err(LmcppError::InvalidConfig {
            field: "temperature",
            reason: format!("must be zero or a positive number, not {temperature}"),
        })
    }
}
