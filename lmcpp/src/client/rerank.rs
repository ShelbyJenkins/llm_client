//! lmcpp reranking
//! ===============
//!
//! [`RerankRequest`] pairs a query with at least one document. The builder's
//! `.documents(inputs)?` setter rejects an empty collection.

use std::num::NonZeroU32;

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer,
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    /// Scores documents by how well they match a query. Requires a reranking model
    /// and `reranking` in [`ServerArgs`](crate::ServerArgs).
    pub fn rerank<A: RerankRequestProvider>(&self, request: A) -> LmcppResult<RerankResponse> {
        Request::timed(self, Endpoint::Rerank, || {
            request.with_request(|req| {
                if req.top_n.is_some_and(|n| n.get() > i32::MAX as u32) {
                    return Err(LmcppError::InvalidConfig {
                        field: "top_n",
                        reason: format!("must not exceed {}", i32::MAX),
                    });
                }
                Ok(self.client().post("/rerank", req)?)
            })
        })
    }
}

/// Request payload for the `/rerank` endpoint.
#[derive(Serialize, Debug, Clone, Builder)]
#[builder(derive(Debug, Clone))]
pub struct RerankRequest {
    #[builder(into)]
    pub query: RerankInput,

    /// Fails if there are no documents.
    #[builder(with = |documents: impl IntoIterator<Item = impl Into<RerankInput>>| -> LmcppResult<_> {
        RerankDocuments::new(documents)
    })]
    pub documents: RerankDocuments,

    /// Return up to this many results. The maximum is `i32::MAX`. Omit for all results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n: Option<NonZeroU32>,
}

/// At least one document.
#[derive(Serialize, Debug, Clone)]
#[serde(transparent)]
pub struct RerankDocuments(Vec<RerankInput>);

impl RerankDocuments {
    pub fn new<T: Into<RerankInput>>(documents: impl IntoIterator<Item = T>) -> LmcppResult<Self> {
        let documents: Vec<RerankInput> = documents.into_iter().map(Into::into).collect();
        if documents.is_empty() {
            return Err(LmcppError::InvalidConfig {
                field: "documents",
                reason: "must contain at least one document".into(),
            });
        }
        Ok(Self(documents))
    }
}

/// A query or a document.
#[derive(Serialize, Debug, Clone)]
#[serde(untagged)]
pub enum RerankInput {
    Text(String),
    /// Text with images, for models that support them.
    Media {
        text: String,
        /// Each a URL, a data URI or base64.
        image: Vec<String>,
    },
}

impl From<String> for RerankInput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&String> for RerankInput {
    fn from(text: &String) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<&str> for RerankInput {
    fn from(text: &str) -> Self {
        Self::Text(text.into())
    }
}

/// Anything that can present a `&RerankRequest` for one synchronous call.
pub trait RerankRequestProvider {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R;
}

/* ─────────── plain RerankRequest references ─────────── */

impl RerankRequestProvider for &RerankRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(self)
    }
}

impl RerankRequestProvider for &mut RerankRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(self)
    }
}

/* ─────────── owned RerankRequest ─────────── */

impl RerankRequestProvider for RerankRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(&self)
    }
}

/* ─────────── RerankRequestBuilder variants ─────────── */

// owned builder (no clone, zero-copy)
impl<S: rerank_request_builder::IsComplete> RerankRequestProvider for RerankRequestBuilder<S> {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(&self.build())
    }
}

// immutable ref (clone once, then build)
impl<S: rerank_request_builder::IsComplete> RerankRequestProvider for &RerankRequestBuilder<S> {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(&self.clone().build())
    }
}

// mutable ref (same as above)
impl<S: rerank_request_builder::IsComplete> RerankRequestProvider for &mut RerankRequestBuilder<S> {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&RerankRequest) -> R,
    {
        f(&self.clone().build())
    }
}

/// Response payload for the `/rerank` endpoint.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RerankResponse {
    pub model: String,
    pub usage: RerankUsage,
    /// Best match first.
    pub results: Vec<RerankResult>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RerankUsage {
    pub prompt_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RerankResult {
    /// Position of the document in the request.
    pub index: usize,
    /// Higher is better. The range depends on the model.
    pub relevance_score: f32,
}
