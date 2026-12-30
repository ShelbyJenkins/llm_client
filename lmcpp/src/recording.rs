//! lmcpp request recording
//! ========================
//!
//! Pass a [`RequestLog`] clone to [`LmcppServerLauncher::builder`](crate::LmcppServerLauncher::builder)
//! with `.request_log(...)`. Use [`RequestLog::report`] for a live snapshot or
//! [`RequestReport::read`] for committed calls in an existing log.
//!
//! [`RequestMetrics`] is the JSON Lines export format. The local database
//! also holds private model paths. Keep it local and review labels before
//! sharing an export. Controlled runs use [`crate::benchmark`].

mod log;
mod report;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub use log::{RequestLog, TryCloseErr};
pub use report::{ModelStats, RequestReport};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::{
    CompletionResponse, InstallStatus, LmcppError, LmcppResult, LmcppServer, LmcppToolchainOutcome,
    ResponseStream, ServerArgs,
    server::ipc::{ClientError, ServerClientExt},
};

/// One recorded call in the `lmcpp.request.v1` format, including all its answers.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RequestMetrics {
    pub schema: RequestSchema,
    /// Unique across calls. Repeated exports of this call use the same ID.
    pub request_id: String,
    /// Shared by calls through the same server launch.
    pub session_id: String,
    pub lmcpp_version: String,
    /// Absent for custom executables.
    pub llama_cpp_tag: Option<String>,
    /// Selected backend. Some or all weights can still be on CPU.
    pub backend: String,
    /// Optional display name, exported verbatim.
    pub model_label: Option<String>,
    /// Random ID scoped to the local log. Unavailable for older samples or missing file metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Caller-supplied hardware label, exported verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_label: Option<String>,
    /// Random ID of the log when no hardware label was set. Not a machine identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_id: Option<String>,
    /// Size of the primary model file at launch, excluding any other shards.
    pub model_bytes: Option<u64>,
    /// Context size reported at launch, if available.
    pub context_tokens: Option<u64>,
    pub endpoint: Endpoint,
    pub streaming: bool,
    pub started_unix_ms: Option<u64>,
    /// Includes time between stream polls.
    pub elapsed_us: u64,
    /// Time to first nonempty text. Absent for blocking or textless calls.
    pub first_text_us: Option<u64>,
    pub outcome: RequestOutcome,
    /// One entry per native answer or usage from a compatible endpoint.
    pub answers: Vec<AnswerMetrics>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestSchema {
    #[serde(rename = "lmcpp.request.v1")]
    V1,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Endpoint {
    Completion,
    Infill,
    Embedding,
    Embeddings,
    Rerank,
    OpenAiCompletion,
    Chat,
    Responses,
    OpenAiEmbeddings,
    Messages,
    Speech,
    Transcription,
    SystemOne,
    Tokenize,
    Detokenize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RequestOutcome {
    Completed,
    Failed,
    TimedOut,
    /// The caller dropped the stream before all expected answers finished.
    Abandoned,
    /// The stream ended without the expected terminal events.
    Incomplete,
}

/// Server measurements, absent when unavailable.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AnswerMetrics {
    /// Choice number, or finish order for streams without choice numbers.
    /// Absent when the server combines usage across multiple choices.
    pub index: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub processed_tokens: Option<u64>,
    pub generated_tokens: Option<u64>,
    pub prompt_us: Option<u64>,
    pub generation_us: Option<u64>,
    pub truncated: Option<bool>,
}

#[derive(Debug)]
pub(crate) struct Recording {
    log: RequestLog,
    session_id: String,
    tag: Option<String>,
    backend: String,
    model_bytes: Option<u64>,
}

impl Recording {
    pub fn new(mut log: RequestLog, toolchain: &LmcppToolchainOutcome, args: &ServerArgs) -> Self {
        let model_bytes = log.attach_model(args.model.as_ref());
        Self {
            log,
            session_id: uuid::Uuid::new_v4().to_string(),
            tag: (toolchain.status != InstallStatus::CustomBinPath)
                .then(|| toolchain.repo_tag.clone()),
            backend: toolchain.compute_backend.to_string(),
            model_bytes,
        }
    }
}

pub(crate) struct Request {
    log: RequestLog,
    start: Instant,
    sample: log::Sample,
    expected: u32,
    finished: Vec<u64>,
}

impl Request {
    fn start(
        server: &LmcppServer,
        endpoint: Endpoint,
        streaming: bool,
        expected: u32,
    ) -> Option<Self> {
        let recorder = server.recording.as_deref()?;
        let sample = log::Sample {
            schema: log::RequestSchema::V1,
            request_id: uuid::Uuid::new_v4().to_string(),
            session_id: recorder.session_id.clone(),
            lmcpp_version: env!("CARGO_PKG_VERSION").to_owned(),
            llama_cpp_tag: recorder.tag.clone(),
            backend: recorder.backend.clone(),
            model_label: recorder.log.model_label.clone(),
            model_bytes: recorder.model_bytes,
            context_tokens: server.memory().map(|m| m.n_ctx as u64),
            endpoint: endpoint.into(),
            streaming,
            started_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|d| d.as_millis().try_into().ok()),
            elapsed_us: 0,
            first_text_us: None,
            outcome: log::RequestOutcome::Incomplete,
            answers: Vec::new(),
        };
        Some(Self {
            sample,
            expected,
            finished: Vec::new(),
            log: recorder.log.clone(),
            start: Instant::now(),
        })
    }

    pub fn call<T>(
        server: &LmcppServer,
        endpoint: Endpoint,
        send: impl FnOnce() -> LmcppResult<T>,
        observe: impl FnOnce(&mut Self, &T),
    ) -> LmcppResult<T> {
        let Some(mut request) = Self::start(server, endpoint, false, 1) else {
            return send();
        };
        let reply = send();
        request.sample.elapsed_us = request.elapsed();
        match &reply {
            Ok(response) => {
                request.sample.outcome = log::RequestOutcome::Completed;
                observe(&mut request, response);
                request.log.record(request.sample);
            }
            Err(error) => request.failed(error),
        }
        reply
    }

    pub fn timed<T>(
        server: &LmcppServer,
        endpoint: Endpoint,
        send: impl FnOnce() -> LmcppResult<T>,
    ) -> LmcppResult<T> {
        Self::call(server, endpoint, send, |_, _| {})
    }

    pub fn stream<T: DeserializeOwned>(
        server: &LmcppServer,
        endpoint: Endpoint,
        expected: u32,
        send: impl FnOnce() -> LmcppResult<ResponseStream<T>>,
        observe: fn(&mut Self, &T),
    ) -> LmcppResult<ResponseStream<T>> {
        let Some(request) = Self::start(server, endpoint, true, expected) else {
            return send();
        };
        let mut stream = send();
        match &mut stream {
            Ok(s) => s.observe(request, observe),
            Err(error) => request.failed(error),
        }
        stream
    }

    pub fn json_stream(
        server: &LmcppServer,
        endpoint: Endpoint,
        path: &str,
        body: &Value,
    ) -> LmcppResult<ResponseStream<Value>> {
        let send = || Ok(server.client().post_stream(path, body)?);
        if server.recording.is_none() {
            return send();
        }
        // Responses merges extra_params into the body. Messages accepts n only there.
        let parameter = |name: &str| match endpoint {
            Endpoint::Messages => body["extra_params"].get(name),
            Endpoint::Responses => body["extra_params"].get(name).or_else(|| body.get(name)),
            _ => body.get(name),
        };
        let mut n = parameter("n_cmpl")
            .filter(|v| !v.is_null())
            .or_else(|| parameter("n"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
        // llama.cpp treats a prompt array containing token IDs as one prompt.
        if endpoint == Endpoint::OpenAiCompletion
            && let Some(prompts) = body.get("prompt").and_then(Value::as_array)
            && prompts.len() > 1
            && !prompts.iter().any(|p| p.is_i64() || p.is_u64())
            && let Ok(count) = u32::try_from(prompts.len())
        {
            n = n.saturating_mul(count);
        }
        Self::stream(server, endpoint, n, send, Self::json)
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }

    pub fn failed(self, error: &LmcppError) {
        self.finish(match error {
            LmcppError::Client(ClientError::Timeout(_)) => RequestOutcome::TimedOut,
            _ => RequestOutcome::Failed,
        });
    }

    pub fn complete(&self) -> bool {
        self.finished.len() >= self.expected as usize
    }

    pub fn finish(mut self, outcome: RequestOutcome) {
        self.sample.elapsed_us = self.elapsed();
        self.sample.outcome = outcome.into();
        self.log.record(self.sample);
    }

    fn first_text(&mut self, text: Option<&str>) {
        if self.sample.streaming
            && self.sample.first_text_us.is_none()
            && text.is_some_and(|s| !s.is_empty())
        {
            self.sample.first_text_us = Some(self.elapsed());
        }
    }

    fn terminal(&mut self, index: u64) {
        if index < u64::from(self.expected) && !self.finished.contains(&index) {
            self.finished.push(index);
        }
    }

    pub fn native(&mut self, response: &CompletionResponse) {
        self.first_text(response.content.as_deref());
        if self.sample.streaming && response.stop != Some(true) {
            return;
        }
        let index = response.index.unwrap_or(self.sample.answers.len()) as u64;
        if self.sample.streaming {
            self.terminal(index);
        }
        let timing = response.timings.as_ref();
        let processed_tokens = timing.map(|t| t.prompt_n as u64);
        let cached_tokens = timing.and_then(|t| t.cache_n);
        // A response_fields filter can leave only the counters inside timings.
        self.sample.answers.push(log::AnswerMetrics {
            index: Some(index),
            prompt_tokens: response
                .tokens_evaluated
                .map(|v| v as u64)
                .or_else(|| processed_tokens?.checked_add(cached_tokens?)),
            cached_tokens,
            processed_tokens,
            generated_tokens: response
                .tokens_predicted
                .map(|v| v as u64)
                .or_else(|| timing.map(|t| t.predicted_n as u64)),
            prompt_us: timing.map(|t| (t.prompt_ms * 1000.).round() as u64),
            generation_us: timing.map(|t| (t.predicted_ms * 1000.).round() as u64),
            truncated: response.truncated,
        });
    }

    pub fn batch(&mut self, replies: &[CompletionResponse]) {
        for reply in replies {
            self.native(reply);
        }
    }

    pub fn json(&mut self, piece: &Value) {
        if !self.sample.streaming
            && let Some(replies) = piece.as_array()
        {
            for (index, reply) in replies.iter().enumerate() {
                self.json_answer(reply, index as u64);
            }
        } else {
            // A final usage-only chunk can follow the last choice.
            self.json_answer(piece, self.finished.last().copied().unwrap_or_default());
        }
    }

    fn json_answer(&mut self, piece: &Value, mut index: u64) {
        let event = piece["type"].as_str().unwrap_or_default();
        let mut terminal = false;
        if self.sample.streaming {
            if let Some(choices) = piece["choices"].as_array() {
                for choice in choices {
                    self.first_text(
                        choice["text"]
                            .as_str()
                            .or_else(|| choice["delta"]["content"].as_str()),
                    );
                    if choice["finish_reason"].is_string() {
                        index = choice["index"].as_u64().unwrap_or_default();
                        self.terminal(index);
                        terminal = true;
                    }
                }
                if !terminal && !choices.is_empty() {
                    return;
                }
            }
            match event {
                "response.output_text.delta" | "transcript.text.delta" => {
                    self.first_text(piece["delta"].as_str());
                    return;
                }
                "content_block_delta" => self.first_text(piece["delta"]["text"].as_str()),
                // Unnumbered starts may interleave. Only associate the final
                // usage and timings with each answer in a multi-message stream.
                "message_start" if self.expected > 1 => return,
                "message_delta" => index = self.finished.len() as u64,
                "response.completed"
                | "response.incomplete"
                | "message_stop"
                | "transcript.text.done" => {
                    index = self.finished.len() as u64;
                    self.terminal(index);
                    terminal = true;
                }
                // Responses deltas lack a choice index and may interleave.
                _ if self.sample.endpoint == log::Endpoint::Responses => return,
                _ => {}
            }
        }

        let usage = match event {
            "message_start" => &piece["message"]["usage"],
            "response.completed" | "response.incomplete" => &piece["response"]["usage"],
            _ => &piece["usage"],
        };
        // The server combines token usage for a blocking multi-choice request
        // but leaves only the first choice's timings. They cannot be paired.
        let aggregate = !self.sample.streaming
            && piece["choices"]
                .as_array()
                .is_some_and(|items| items.len() > 1);
        let index = (!aggregate).then_some(index);
        let timings = if aggregate {
            &Value::Null
        } else {
            &piece["timings"]
        };
        // Keep an unmeasured answer if the caller skips a trailing usage chunk.
        if !terminal && !usage.is_object() && !timings.is_object() {
            return;
        }
        let answers = &mut self.sample.answers;
        let a = match answers.iter_mut().find(|a| a.index == index) {
            Some(a) => a,
            None => {
                answers.push(log::AnswerMetrics {
                    index,
                    ..Default::default()
                });
                answers.last_mut().unwrap()
            }
        };

        // Anthropic counts cache reads separately. OpenAI includes them in the prompt.
        let input = usage["input_tokens"].as_u64();
        let read = usage["cache_read_input_tokens"].as_u64();
        a.cached_tokens = timings["cache_n"]
            .as_u64()
            .or_else(|| usage["prompt_tokens_details"]["cached_tokens"].as_u64())
            .or_else(|| usage["input_tokens_details"]["cached_tokens"].as_u64())
            .or(read)
            .or(a.cached_tokens);
        a.processed_tokens = timings["prompt_n"].as_u64().or(a.processed_tokens);
        a.prompt_tokens = usage["prompt_tokens"]
            .as_u64()
            .or_else(|| input?.checked_add(read.unwrap_or_default()))
            .or_else(|| a.processed_tokens?.checked_add(a.cached_tokens?))
            .or(a.prompt_tokens);
        a.generated_tokens = usage["completion_tokens"]
            .as_u64()
            .or_else(|| usage["output_tokens"].as_u64())
            .or_else(|| timings["predicted_n"].as_u64())
            .or(a.generated_tokens);
        let micros = |v: &Value| {
            v.as_f64()
                .filter(|ms| *ms >= 0.0)
                .map(|ms| (ms * 1000.).round() as u64)
        };
        a.prompt_us = micros(&timings["prompt_ms"]).or(a.prompt_us);
        a.generation_us = micros(&timings["predicted_ms"]).or(a.generation_us);
    }
}
