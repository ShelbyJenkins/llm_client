//! lmcpp native embeddings
//! =======================
//!
//! [`LmcppServer::embedding`] embeds one input. [`LmcppServer::embeddings`]
//! also accepts batches. Both support pooling selected ranges of one text.

use bon::bon;
use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer,
    client::types::generation_settings::MediaPrompt,
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::{ClientError, ServerClientExt},
};

impl LmcppServer {
    /// Embed one input. A batch with more than one input fails before transmission.
    /// For grouped pooling the single response contains one vector per group.
    pub fn embedding<A: EmbeddingsRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<EmbeddingResponse> {
        Request::timed(self, Endpoint::Embedding, || {
            request.with_request(|req| {
                if matches!(&req.input, EmbeddingInput::Batch(inputs) if inputs.len() > 1) {
                    return Err(LmcppError::InvalidConfig {
                        field: "input",
                        reason: "use embeddings() for multiple inputs".into(),
                    });
                }
                let embds = self.post_embeddings("/embedding", req)?;
                let [item]: [EmbeddingResponse; 1] =
                    embds
                        .try_into()
                        .map_err(|v: Vec<_>| ClientError::ResponseCount {
                            expected: 1,
                            received: v.len(),
                        })?;
                Ok(item)
            })
        })
    }

    /// Return one response per input. A different response count returns
    /// [`ClientError::ResponseCount`].
    pub fn embeddings<A: EmbeddingsRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<EmbeddingsResponse> {
        Request::timed(self, Endpoint::Embeddings, || {
            request.with_request(|req| {
                let items = self.post_embeddings("/embeddings", req)?;
                let expected = match req.input() {
                    EmbeddingInput::Batch(texts) => texts.len(),
                    EmbeddingInput::Single(_) | EmbeddingInput::Media(_) => 1,
                };
                if items.len() != expected {
                    return Err(ClientError::ResponseCount {
                        expected,
                        received: items.len(),
                    }
                    .into());
                }
                Ok(items)
            })
        })
    }

    fn post_embeddings(
        &self,
        path: &str,
        request: &EmbeddingsRequest,
    ) -> LmcppResult<EmbeddingsResponse> {
        let Some(pooling) = &request.pooling else {
            return Ok(self.client().post(path, request)?);
        };

        // Older servers silently pool the entire input. Repeating a lone group
        // distinguishes that reply without adding any token spans or a second call.
        let groups = &pooling.pool_groups;
        let paired;
        let body = if let [group] = groups.as_slice() {
            paired = EmbeddingsRequest {
                input: request.input.clone(),
                embd_normalize: request.embd_normalize,
                pooling: Some(PoolGroups {
                    pool_groups: vec![group.clone(), group.clone()],
                    pool_unit: pooling.pool_unit,
                }),
            };
            &paired
        } else {
            request
        };
        let mut items: EmbeddingsResponse = self.client().post(path, body)?;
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

/// Build a native embedding request with `EmbeddingsRequest::builder().input(text).build()?`.
/// A batch must contain at least one string, and each string must be nonempty.
///
/// To embed selected ranges, set `pool_groups` on the builder. For example,
/// `.pool_groups(vec![vec![[0, 3]], vec![[3, 6]]]).pool_unit(PoolUnit::Byte)`
/// requests two vectors from a single string of at least six bytes. Each group
/// needs at least one nonempty range with an exclusive end. Byte offsets require
/// a string. Token positions also accept a one-element batch.
///
/// The builder and JSON deserializer enforce the same grouping rules. Omit
/// optional pooling fields instead of sending null. The server checks token
/// bounds and pooling support. A server that ignores groups can return an
/// incompatible vector count, which the client rejects.
#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingsRequest {
    input: EmbeddingInput,

    /// Overrides `embd_normalize` of the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embd_normalize: Option<i32>,

    #[serde(flatten)]
    pooling: Option<PoolGroups>,
}

#[bon]
impl EmbeddingsRequest {
    #[builder(derive(Debug, Clone))]
    pub fn new(
        #[builder(into)] input: EmbeddingInput,
        embd_normalize: Option<i32>,
        /// One vector per group of half-open ranges in a single text input.
        /// Requires `embeddings_only` with `pooling` set to mean, cls or last.
        /// The server checks token bounds and the limit of 64 spans after splitting.
        pool_groups: Option<Vec<Vec<[usize; 2]>>>,
        /// Positions in `pool_groups` default to tokens.
        pool_unit: Option<PoolUnit>,
    ) -> LmcppResult<Self> {
        let empty = match &input {
            EmbeddingInput::Single(text) => text.is_empty(),
            EmbeddingInput::Batch(texts) => texts.is_empty() || texts.iter().any(String::is_empty),
            EmbeddingInput::Media(_) => false,
        };
        if empty {
            return Err(LmcppError::InvalidConfig {
                field: "input",
                reason: "expected non-empty text or a non-empty batch of non-empty texts".into(),
            });
        }
        let pooling = match (pool_groups, pool_unit) {
            (Some(groups), unit) => Some(PoolGroups::new(&input, groups, unit)?),
            (None, None) => None,
            (None, Some(_)) => {
                return Err(LmcppError::InvalidConfig {
                    field: "pool_unit",
                    reason: "requires pool_groups".into(),
                });
            }
        };
        Ok(Self {
            input,
            embd_normalize,
            pooling,
        })
    }

    pub fn input(&self) -> &EmbeddingInput {
        &self.input
    }

    /// Half-open ranges in request order. The default unit is tokens.
    pub fn pool_groups(&self) -> Option<&[Vec<[usize; 2]>]> {
        self.pooling
            .as_ref()
            .map(|groups| groups.pool_groups.as_slice())
    }

    /// The explicitly selected unit. When omitted, groups use token positions.
    pub fn pool_unit(&self) -> Option<PoolUnit> {
        self.pooling.as_ref().and_then(|groups| groups.pool_unit)
    }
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
            #[serde(default, deserialize_with = "PoolGroups::present")]
            pool_groups: Option<Vec<Vec<[usize; 2]>>>,
            #[serde(default, deserialize_with = "PoolGroups::present")]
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

#[derive(Debug, Clone, Serialize)]
struct PoolGroups {
    pool_groups: Vec<Vec<[usize; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pool_unit: Option<PoolUnit>,
}

impl PoolGroups {
    fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> Result<Option<T>, D::Error> {
        T::deserialize(deserializer).map(Some)
    }

    fn new(
        input: &EmbeddingInput,
        groups: Vec<Vec<[usize; 2]>>,
        pool_unit: Option<PoolUnit>,
    ) -> LmcppResult<Self> {
        let limit = match (input, pool_unit) {
            (EmbeddingInput::Single(text), Some(PoolUnit::Byte)) => text.len(),
            (EmbeddingInput::Single(_), _) => usize::MAX,
            (EmbeddingInput::Batch(inputs), None | Some(PoolUnit::Token)) if inputs.len() == 1 => {
                usize::MAX
            }
            _ => {
                return Err(LmcppError::InvalidConfig {
                    field: "input",
                    reason: "pool_groups requires one text input, a string for byte offsets".into(),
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
                reason:
                    "expected non-empty groups of non-empty [start, end) ranges within the input"
                        .into(),
            });
        }
        Ok(Self {
            pool_groups: groups,
            pool_unit,
        })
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

/// Supplies an owned or borrowed request or complete builder. When passed a
/// builder, the endpoint propagates any validation error before sending.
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

    /// One vector per group in request order with `pool_groups`. Otherwise
    /// pooled inputs return a single vector and `none` returns one vector per
    /// input token. Each vector has the model's embedding dimension.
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
