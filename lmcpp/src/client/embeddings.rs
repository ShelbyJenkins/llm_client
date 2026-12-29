use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer,
    client::types::generation_settings::MediaPrompt,
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    /// Single-input embedding call
    pub fn embedding<A: EmbeddingsRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<EmbeddingResponse> {
        Request::timed(self, Endpoint::Embedding, || {
            request.with_request(|req| {
                let embds = self.post_embeddings("/embedding", req)?;
                let [item]: [EmbeddingResponse; 1] =
                    embds
                        .try_into()
                        .map_err(|v: Vec<_>| LmcppError::InvalidConfig {
                            field: "input",
                            reason: format!("must be a single input, got {}", v.len()),
                        })?;
                Ok(item)
            })
        })
    }

    /// Batch embedding call
    pub fn embeddings<A: EmbeddingsRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<EmbeddingsResponse> {
        Request::timed(self, Endpoint::Embeddings, || {
            request.with_request(|req| self.post_embeddings("/embeddings", req))
        })
    }

    fn post_embeddings(
        &self,
        path: &str,
        request: &EmbeddingsRequest,
    ) -> LmcppResult<EmbeddingsResponse> {
        let Some(groups) = &request.pool_groups else {
            let items: EmbeddingsResponse = self.client.post(path, request)?;
            if items.is_empty() {
                return Err(LmcppError::Internal(
                    "Expected at least one embedding in response, got zero".into(),
                ));
            }
            return Ok(items);
        };

        // Older servers silently pool the entire input. Repeating a lone group
        // distinguishes that reply without adding any token spans or a second call.
        let paired;
        let body = if let [group] = groups.as_slice() {
            paired = EmbeddingsRequest {
                pool_groups: Some(vec![group.clone(), group.clone()]),
                input: request.input.clone(),
                embd_normalize: request.embd_normalize,
                pool_unit: request.pool_unit,
            };
            &paired
        } else {
            request
        };
        let mut items: EmbeddingsResponse = self.client.post(path, body)?;
        if let [item] = items.as_mut_slice()
            && match (groups.len(), item.embedding.as_slice()) {
                (1, [first, second]) => first == second,
                (n, vectors) => n > 1 && n == vectors.len(),
            }
        {
            item.embedding.truncate(groups.len());
            return Ok(items);
        }
        Err(LmcppError::InvalidConfig {
            field: "pool_groups",
            reason: "expected one vector per group. Use llama.cpp b13805 or a compatible server with mean, cls or last pooling".into(),
        })
    }
}

/// Request body for **`POST /embedding`** (single) *and*
/// **`POST /embeddings`** (batch).
#[derive(Builder, Debug, Clone, Serialize)]
#[builder(derive(Debug, Clone), finish_fn(vis = "", name = build_internal))]
pub struct EmbeddingsRequest {
    /// A single string, an array of strings *or* a text with images, audio or video to embed.
    #[builder(into)]
    pub input: EmbeddingInput,

    /// Overrides `embd_normalize` of the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embd_normalize: Option<i32>,

    /// One vector per group of half-open ranges in a single text input.
    /// Requires `embeddings_only` with `pooling` set to mean, cls or last.
    /// The server checks token bounds and the limit of 64 spans after splitting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_groups: Option<Vec<Vec<[usize; 2]>>>,

    /// Positions in `pool_groups` default to tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_unit: Option<PoolUnit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PoolUnit {
    /// Positions from `/tokenize` with `add_special` enabled.
    Token,
    /// UTF-8 byte offsets. Includes every token that overlaps the range.
    Byte,
}

impl<'de> Deserialize<'de> for EmbeddingsRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Fields {
            input: EmbeddingInput,
            embd_normalize: Option<i32>,
            pool_groups: Option<Vec<Vec<[usize; 2]>>>,
            pool_unit: Option<PoolUnit>,
        }
        let fields = Fields::deserialize(deserializer)?;
        Self::builder()
            .input(fields.input)
            .maybe_embd_normalize(fields.embd_normalize)
            .maybe_pool_groups(fields.pool_groups)
            .maybe_pool_unit(fields.pool_unit)
            .build()
            .map_err(serde::de::Error::custom)
    }
}

impl<S: embeddings_request_builder::IsComplete> EmbeddingsRequestBuilder<S> {
    pub fn build(self) -> LmcppResult<EmbeddingsRequest> {
        // Delegate to `build_internal()` to get the request.
        let req = self.build_internal();

        match req.input {
            EmbeddingInput::Single(ref s) if s.is_empty() => {
                return Err(LmcppError::InvalidConfig {
                    field: "input: EmbeddingInput::Single",
                    reason: "`input` must contain a non-empty string or a non-empty array of non-empty strings".into(),
                });
            }
            EmbeddingInput::Batch(ref v) if v.is_empty() || v.iter().any(String::is_empty) => {
                return Err(LmcppError::InvalidConfig {
                    field: "input: EmbeddingInput::Batch",
                    reason: "`input` must contain a non-empty string or a non-empty array of non-empty strings".into(),
                });
            }
            _ => {}
        }

        if let Some(groups) = &req.pool_groups {
            let limit = match (&req.input, req.pool_unit) {
                (EmbeddingInput::Single(text), Some(PoolUnit::Byte)) => text.len(),
                (EmbeddingInput::Single(_), _) => usize::MAX,
                (EmbeddingInput::Batch(inputs), None | Some(PoolUnit::Token))
                    if inputs.len() == 1 =>
                {
                    usize::MAX
                }
                _ => {
                    return Err(LmcppError::InvalidConfig {
                        field: "input",
                        reason: "pool_groups requires one text input, a string for byte offsets"
                            .into(),
                    });
                }
            };
            if groups.is_empty()
                || groups.iter().any(|group| {
                    group.is_empty()
                        || group
                            .iter()
                            .any(|[start, end]| start >= end || *end > limit)
                })
            {
                return Err(LmcppError::InvalidConfig {
                    field: "pool_groups",
                    reason: "expected non-empty groups of non-empty [start, end) ranges within the input".into(),
                });
            }
        } else if req.pool_unit.is_some() {
            return Err(LmcppError::InvalidConfig {
                field: "pool_unit",
                reason: "requires pool_groups".into(),
            });
        }
        Ok(req)
    }
}

/// A single string, a list of strings *or* a text with images, audio or video.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
    Media(MediaPrompt),
}

// --- single conversions ---
impl From<String> for EmbeddingInput {
    fn from(s: String) -> Self {
        Self::Single(s)
    }
}
impl From<&str> for EmbeddingInput {
    fn from(s: &str) -> Self {
        Self::Single(s.into())
    }
}
impl From<&String> for EmbeddingInput {
    fn from(s: &String) -> Self {
        Self::Single(s.clone())
    }
}

// --- batch conversions ---
impl From<Vec<String>> for EmbeddingInput {
    fn from(v: Vec<String>) -> Self {
        Self::Batch(v)
    }
}
impl From<Vec<&str>> for EmbeddingInput {
    fn from(v: Vec<&str>) -> Self {
        Self::Batch(v.into_iter().map(str::to_owned).collect())
    }
}
impl From<&[&str]> for EmbeddingInput {
    fn from(v: &[&str]) -> Self {
        Self::Batch(v.iter().map(|s| (*s).to_owned()).collect())
    }
}
impl From<&[String]> for EmbeddingInput {
    fn from(v: &[String]) -> Self {
        Self::Batch(v.to_vec())
    }
}

/// Anything that can present a `&EmbeddingsRequest` for one synchronous call.
pub trait EmbeddingsRequestProvider {
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>;
}

/* ─────────── plain EmbeddingsRequest references ─────────── */

impl EmbeddingsRequestProvider for &EmbeddingsRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        f(self) // already a `Result`
    }
}

impl EmbeddingsRequestProvider for &mut EmbeddingsRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        f(self)
    }
}

/* ─────────── owned EmbeddingsRequest ─────────── */

impl EmbeddingsRequestProvider for EmbeddingsRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        f(&self)
    }
}

/* ─────────── EmbeddingsRequestBuilder variants ─────────── */

impl<S> EmbeddingsRequestProvider for EmbeddingsRequestBuilder<S>
where
    S: embeddings_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        let req = self.build()?; // ← may return an `LmcppError`
        f(&req)
    }
}

impl<S> EmbeddingsRequestProvider for &EmbeddingsRequestBuilder<S>
where
    S: embeddings_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        let req = self.clone().build()?;
        f(&req)
    }
}

impl<S> EmbeddingsRequestProvider for &mut EmbeddingsRequestBuilder<S>
where
    S: embeddings_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> LmcppResult<R>
    where
        F: FnOnce(&EmbeddingsRequest) -> LmcppResult<R>,
    {
        let req = self.clone().build()?;
        f(&req)
    }
}

/// Response body for **`POST /embeddings`**.
pub type EmbeddingsResponse = Vec<EmbeddingResponse>;

/// Single embedding item.
#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// Position in the batch (always `0` for `/embedding`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,

    /// Embedding vectors.
    ///
    /// With `pool_groups`, one vector per group in request order.
    /// Otherwise, a **single** vector of length `dim` for pooled embeddings.
    /// *If pooling = `none`*: one vector **per input token**  
    /// (shape `[n_tokens][dim]`), matching llama.cpp output.
    pub embedding: Vec<Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        LmcppServer,
        server::{builder::LmcppServerLauncher, types::start_args::ServerArgs},
    };

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_embedding() -> LmcppResult<()> {
        let client = LmcppServerLauncher::builder()
            .server_args(
                ServerArgs::builder()
                    .embeddings_only(true)
                    .default_model()?
                    .build(),
            )
            .load()?;

        let request = EmbeddingsRequest::builder()
            .input("LLMs are awesome.")
            .build()?;
        let embedding = client.embedding(&request)?;
        println!("Embedding index: {:?}", embedding.index);
        Ok(())
    }

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_embeddings() -> LmcppResult<()> {
        let client = LmcppServerLauncher::builder()
            .server_args(
                ServerArgs::builder()
                    .embeddings_only(true)
                    .default_model()?
                    .build(),
            )
            .load()?;

        let request = EmbeddingsRequest::builder()
            .input(vec!["foo", "bar", "baz"])
            .build()?;
        let embeddings = client.embeddings(&request)?;
        println!("Embeddings count: {:?}", embeddings.len());
        Ok(())
    }

    #[test]
    #[ignore]
    #[allow(unused_mut)]
    fn test_lmcpp_server_embeddings_variants() -> LmcppResult<()> {
        let client = LmcppServer::dummy();

        // ─────────────────────────  EmbeddingsRequest ──────────────────

        // ─────────────────────────  Owned - Immutable ──────────────────
        let req_owned = EmbeddingsRequest::builder()
            .input(vec!["foo", "bar", "baz"])
            .build()?;
        let _ = client.embeddings(req_owned);

        // ─────────────────────────  Owned - Mutable ───────────────────
        let mut req_owned = EmbeddingsRequest::builder()
            .input(vec!["foo", "bar", "baz"])
            .build()?;
        let _ = client.embeddings(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = EmbeddingsRequest::builder()
            .input(vec!["foo", "bar", "baz"])
            .build()?;
        let _ = client.embeddings(&req_owned);

        // ─────────────────────────  Ref - Mutable ─────────────────────
        let mut req_owned = EmbeddingsRequest::builder()
            .input(vec!["foo", "bar", "baz"])
            .build()?;
        let _ = client.embeddings(&mut req_owned);

        // ───────────────────  EmbeddingsRequestBuilder ────────────────

        // ─────────────────────────  Owned - Immutable ─────────────────
        let req_owned = EmbeddingsRequest::builder().input(vec!["foo", "bar", "baz"]);
        let _ = client.embeddings(req_owned);

        // ─────────────────────────  Owned - Mutable ───────────────────
        let mut req_owned = EmbeddingsRequest::builder().input(vec!["foo", "bar", "baz"]);
        let _ = client.embeddings(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = EmbeddingsRequest::builder().input(vec!["foo", "bar", "baz"]);
        let _ = client.embeddings(&req_owned);

        // ─────────────────────────  Ref - Mutable ─────────────────────
        let mut req_owned = EmbeddingsRequest::builder().input(vec!["foo", "bar", "baz"]);
        let _ = client.embeddings(&mut req_owned);

        Ok(())
    }
}
