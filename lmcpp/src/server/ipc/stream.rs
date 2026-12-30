//! lmcpp streaming replies
//! =======================
//!
//! [`ResponseStream`] decodes llama-server's line-oriented server-sent events.

use std::marker::PhantomData;

use serde::de::DeserializeOwned;
use serde_json::Value;

use super::*;
use crate::{
    error::LmcppResult,
    recording::{Request, RequestOutcome},
};

/// Blocking iterator over the JSON events in a reply. A transport, server
/// or decoding error is yielded once and ends the stream.
///
/// Keep the server handle alive until the stream finishes. Dropping an
/// unfinished reply closes its connection with the built-in client, allowing
/// the server to stop generation.
#[must_use = "the server stops generating when this is dropped"]
pub struct ResponseStream<T> {
    /// `None` once the reply has ended or failed.
    lines: Option<Lines>,
    /// The next data belongs to an event named `error`.
    is_error: bool,
    recording: Option<Box<Observation<T>>>,
    piece: PhantomData<T>,
}

struct Observation<T> {
    request: Request,
    observe: fn(&mut Request, &T),
}

impl<T: DeserializeOwned> ResponseStream<T> {
    /// Decode one JSON value per `data: ` line. Heartbeats, blank lines and
    /// the `[DONE]` and `null` markers produce no items.
    pub fn new(lines: Lines) -> Self {
        Self {
            lines: Some(lines),
            is_error: false,
            recording: None,
            piece: PhantomData,
        }
    }

    pub(crate) fn observe(&mut self, request: Request, observe: fn(&mut Request, &T)) {
        self.recording = Some(Box::new(Observation { request, observe }));
    }

    /// `None` is for lines without a piece.
    fn parse(line: String, is_error: &mut bool) -> Result<Option<T>> {
        let data = match line.strip_prefix("data: ") {
            // The end of an OpenAI reply, and the start of another prompt.
            Some("[DONE]" | "null") => return Ok(None),
            Some(data) => data,
            None => {
                if let Some(event) = line.strip_prefix("event: ") {
                    // The other names are repeated in the data, as its `type`.
                    *is_error = event == "error";
                    return Ok(None);
                }
                // Pings, and the blank line after every event.
                debug_assert!(
                    matches!(line.as_str(), "" | ":"),
                    "unknown line in a streamed reply: {line}"
                );
                return Ok(None);
            }
        };
        let mut piece: Value = serde_json::from_str(data)?;
        if *is_error {
            piece = serde_json::json!({ "error": piece });
        }
        if let Some(error) = piece.get("error") {
            let code = error["code"].as_u64().and_then(|code| code.try_into().ok());
            return Err(ClientError::remote(
                code.unwrap_or(500),
                piece.to_string().as_bytes(),
            ));
        }
        Ok(Some(serde_json::from_value(piece)?))
    }
}

impl<T: DeserializeOwned> Iterator for ResponseStream<T> {
    type Item = LmcppResult<T>;

    fn next(&mut self) -> Option<Self::Item> {
        let is_error = &mut self.is_error;
        let piece = self.lines.as_mut()?.find_map(|line| {
            line.and_then(|line| Self::parse(line, is_error))
                .transpose()
        });
        let piece = piece.map(|piece| piece.map_err(Into::into));
        if let Some(Ok(value)) = &piece {
            if let Some(watch) = &mut self.recording {
                (watch.observe)(&mut watch.request, value);
            }
        } else {
            self.lines = None;
            if let Some(watch) = self.recording.take() {
                match &piece {
                    Some(Err(error)) => watch.request.failed(error),
                    _ if watch.request.complete() => {
                        watch.request.finish(RequestOutcome::Completed)
                    }
                    _ => watch.request.finish(RequestOutcome::Incomplete),
                }
            }
        }
        piece
    }
}

impl<T> Drop for ResponseStream<T> {
    fn drop(&mut self) {
        if let Some(watch) = self.recording.take() {
            let outcome = if watch.request.complete() {
                RequestOutcome::Completed
            } else {
                RequestOutcome::Abandoned
            };
            watch.request.finish(outcome);
        }
    }
}
