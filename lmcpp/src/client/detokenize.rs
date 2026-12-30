//! lmcpp detokenization
//! ====================
//!
//! Decode a sequence of token IDs with the loaded model's vocabulary.

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer,
    client::types::generation_settings::TokenIds,
    error::LmcppResult,
    recording::{Endpoint, Request},
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    /// Send checked token IDs to `/detokenize` and return their text.
    pub fn detokenize<A: DetokenizeRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<DetokenizeResponse> {
        Request::timed(self, Endpoint::Detokenize, || {
            request.with_request(|req| Ok(self.client().post("/detokenize", req)?))
        })
    }
}

/// Request payload for the `/detokenize` endpoint.
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
#[builder(derive(Debug, Clone))]
pub struct DetokenizeRequest {
    /// Use `DetokenizeRequest::builder().tokens(ids)?` with IDs from the same model.
    /// The setter checks the range of each ID with [`TokenIds::new`].
    #[builder(with = |tokens: impl IntoIterator<Item = impl TryInto<i32>>| -> LmcppResult<_> {
        TokenIds::new(tokens)
    })]
    pub tokens: TokenIds,
}

/// Anything that can present a `&DetokenizeRequest` for one synchronous call.
pub trait DetokenizeRequestProvider {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R;
}

/* ─────────── plain DetokenizeRequest references ─────────── */

impl DetokenizeRequestProvider for &DetokenizeRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        f(self)
    }
}

impl DetokenizeRequestProvider for &mut DetokenizeRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        f(self)
    }
}

/* ─────────── owned DetokenizeRequest ─────────── */

impl DetokenizeRequestProvider for DetokenizeRequest {
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        f(&self)
    }
}

/* ─────────── DetokenizeRequestBuilder variants ─────────── */

// owned builder (no clone, zero-copy)
impl<S> DetokenizeRequestProvider for DetokenizeRequestBuilder<S>
where
    S: detokenize_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        let req = self.build(); // safe: S guarantees completeness
        f(&req)
    }
}

// immutable ref (clone once, then build)
impl<S> DetokenizeRequestProvider for &DetokenizeRequestBuilder<S>
where
    S: detokenize_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        let req = self.clone().build();
        f(&req)
    }
}

// mutable ref (same as above)
impl<S> DetokenizeRequestProvider for &mut DetokenizeRequestBuilder<S>
where
    S: detokenize_request_builder::IsComplete,
{
    #[inline]
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&DetokenizeRequest) -> R,
    {
        let req = self.clone().build();
        f(&req)
    }
}

/// Response payload for the `/detokenize` endpoint.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DetokenizeResponse {
    /// The resulting text after detokenizing the provided tokens.
    ///
    /// This string is the decoded text corresponding to the sequence of input token IDs. If the token list was empty, this may be an empty string.
    pub content: String,
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        LmcppServer,
        error::LmcppResult,
        server::{builder::LmcppServerLauncher, types::start_args::ServerArgs},
    };

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_detokenize() -> LmcppResult<()> {
        let client = LmcppServerLauncher::builder()
            .server_args(ServerArgs::builder().default_model()?.build())
            .load()?;

        let detok = client.detokenize(DetokenizeRequest::builder().tokens(vec![0u64, 1, 2, 3])?)?;
        println!("Detokenize response: {:?}", detok);
        Ok(())
    }

    #[test]
    #[ignore]
    #[allow(unused_mut)]
    fn test_lmcpp_server_detokenize_variants() -> LmcppResult<()> {
        let client = LmcppServer::dummy();

        // ─────────────────────────  DetokenizeRequest ──────────────────

        // ─────────────────────────  Owned - Immutable ──────────────────
        let req_owned = DetokenizeRequest::builder()
            .tokens(vec![0u64, 1, 2])?
            .build();
        let _ = client.detokenize(req_owned);

        // ─────────────────────────  Owned - Mutable ───────────────────
        let mut req_owned = DetokenizeRequest::builder()
            .tokens(vec![0u64, 1, 2])?
            .build();
        let _ = client.detokenize(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = DetokenizeRequest::builder()
            .tokens(vec![0u64, 1, 2])?
            .build();
        let _ = client.detokenize(&req_owned);

        // ─────────────────────────  Ref - Mutable ─────────────────────
        let mut req_owned = DetokenizeRequest::builder()
            .tokens(vec![0u64, 1, 2])?
            .build();
        let _ = client.detokenize(&mut req_owned);

        // ───────────────────  DetokenizeRequestBuilder ────────────────

        // ─────────────────────────  Owned - Immutable ─────────────────
        let req_owned = DetokenizeRequest::builder().tokens(vec![0u64, 1, 2])?;
        let _ = client.detokenize(req_owned);

        // ─────────────────────────  Owned - Mutable ───────────────────
        let mut req_owned = DetokenizeRequest::builder().tokens(vec![0u64, 1, 2])?;
        let _ = client.detokenize(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = DetokenizeRequest::builder().tokens(vec![0u64, 1, 2])?;
        let _ = client.detokenize(&req_owned);

        // ─────────────────────────  Ref - Mutable ─────────────────────
        let mut req_owned = DetokenizeRequest::builder().tokens(vec![0u64, 1, 2])?;
        let _ = client.detokenize(&mut req_owned);

        Ok(())
    }
}
