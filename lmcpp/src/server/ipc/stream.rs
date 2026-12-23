use std::marker::PhantomData;

use serde::de::DeserializeOwned;
use serde_json::Value;

use super::*;
use crate::error::LmcppResult;

/// The pieces of a reply, each as soon as the server has generated it.
///
/// Dropping this closes the connection, and the server stops generating.
#[must_use = "the server stops generating when this is dropped"]
pub struct ResponseStream<T> {
    /// `None` once the reply has ended or failed.
    lines: Option<Lines>,
    piece: PhantomData<T>,
}

impl<T: DeserializeOwned> ResponseStream<T> {
    pub fn new(lines: Lines) -> Self {
        Self {
            lines: Some(lines),
            piece: PhantomData,
        }
    }

    /// `None` is for lines without a piece.
    fn parse(line: String) -> Result<Option<T>> {
        let data = match line.strip_prefix("data: ") {
            // The end of an OpenAI reply, and the start of another prompt.
            Some("[DONE]" | "null") => return Ok(None),
            Some(data) => data,
            None => {
                // Pings, and the blank line after every event.
                debug_assert!(
                    matches!(line.as_str(), "" | ":"),
                    "unknown line in a streamed reply: {line}"
                );
                return Ok(None);
            }
        };
        let piece: Value = serde_json::from_str(data)?;
        if let Some(error) = piece.get("error") {
            let code = error["code"].as_u64().and_then(|code| code.try_into().ok());
            return Err(ClientError::remote(code.unwrap_or(500), data.as_bytes()));
        }
        Ok(Some(serde_json::from_value(piece)?))
    }
}

impl<T: DeserializeOwned> Iterator for ResponseStream<T> {
    type Item = LmcppResult<T>;

    fn next(&mut self) -> Option<Self::Item> {
        let piece = self
            .lines
            .as_mut()?
            .find_map(|line| line.and_then(Self::parse).transpose());
        if !matches!(piece, Some(Ok(_))) {
            self.lines = None;
        }
        piece.map(|piece| piece.map_err(Into::into))
    }
}
