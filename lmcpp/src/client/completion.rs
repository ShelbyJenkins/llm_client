use std::num::NonZeroU32;

use serde::Serialize;

use crate::{
    LmcppServer,
    client::types::completion::{
        CompletionRequest, CompletionRequestBuilder, CompletionResponse, completion_request_builder,
    },
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::{ClientError, ResponseStream, ServerClientExt},
};

impl LmcppServer {
    pub fn completion<A: CompletionRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<CompletionResponse> {
        Request::call(
            self,
            Endpoint::Completion,
            || {
                request.with_request(|req| {
                    req.validate()?;
                    Ok(self.client().post("/completion", req)?)
                })
            },
            Request::native,
        )
    }

    /// Like [`Self::completion`], but returns the text piece by piece. The last piece has
    /// `stop: Some(true)`, the settings and the timings.
    pub fn completion_stream<A: CompletionRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<ResponseStream<CompletionResponse>> {
        Request::stream(
            self,
            Endpoint::Completion,
            1,
            || {
                request.with_request(|req| {
                    req.validate()?;
                    Ok(self.client().post_stream("/completion", req)?)
                })
            },
            Request::native,
        )
    }

    /// `n` answers to the same prompt. Each counts as one of the parallel requests, so `n` can
    /// be at most `parallel` in `ServerArgs`, and the call waits until there is room for all
    /// at once.
    pub fn completions<A: CompletionRequestProvider>(
        &self,
        request: A,
        n: NonZeroU32,
    ) -> LmcppResult<Vec<CompletionResponse>> {
        // The server doesn't put a single answer into a list.
        if n == NonZeroU32::MIN {
            return Ok(vec![self.completion(request)?]);
        }
        Request::call(
            self,
            Endpoint::Completion,
            || {
                request.with_request(|request| {
                    let body = CompletionsRequest::new(request, n)?;
                    let answers: Vec<_> = self.client().post("/completion", &body)?;
                    if answers.len() != n.get() as usize {
                        return Err(ClientError::ResponseCount {
                            expected: n.get() as usize,
                            received: answers.len(),
                        }
                        .into());
                    }
                    Ok(answers)
                })
            },
            |record, answers| record.batch(answers),
        )
    }

    /// Like [`Self::completions`], but returns the texts piece by piece, see
    /// [`Self::completion_stream`]. The pieces of all answers are mixed, `index` tells them apart.
    pub fn completions_stream<A: CompletionRequestProvider>(
        &self,
        request: A,
        n: NonZeroU32,
    ) -> LmcppResult<ResponseStream<CompletionResponse>> {
        Request::stream(
            self,
            Endpoint::Completion,
            n.get(),
            || {
                request.with_request(|request| {
                    let body = CompletionsRequest::new(request, n)?;
                    Ok(self.client().post_stream("/completion", &body)?)
                })
            },
            Request::native,
        )
    }
}

/// Anything that can present a `&CompletionRequest` for the duration
/// of one synchronous operation.
pub trait CompletionRequestProvider {
    /// Run `f` with a reference to the (possibly freshly-built) request.
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R;
}

// 1. Owned CompletionRequest
impl CompletionRequestProvider for CompletionRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        // We have the owned request, so just call the closure with a reference to it.
        f(&self)
        // `self` (the CompletionRequest) will be dropped after f returns, which is fine
        // because f cannot persist the reference beyond its scope.
    }
}

// 2. Immutable reference to CompletionRequest
impl CompletionRequestProvider for &CompletionRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        // We already have a reference, just pass it along.
        f(self)
    }
}

// 3. Mutable reference to CompletionRequest
impl CompletionRequestProvider for &mut CompletionRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        // Reborrow the mutable reference as an immutable reference for the call.
        f(&*self)
        // This does not clone the request; it simply allows an immutable borrow
        // while we hold a mutable reference.
    }
}

// 4. Owned CompletionRequestBuilder (with complete state)
impl<S> CompletionRequestProvider for CompletionRequestBuilder<S>
where
    S: completion_request_builder::IsComplete, // Only implement for complete builder state
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        // We can consume the builder and build the request without cloning.
        let req: CompletionRequest = self.build();
        f(&req)
        // `req` is a new CompletionRequest built from the builder.
    }
}

// 5. Immutable reference to CompletionRequestBuilder (requires Clone)
impl<S> CompletionRequestProvider for &CompletionRequestBuilder<S>
where
    // ONLY the “is complete” bound is needed
    S: completion_request_builder::IsComplete,
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        // the builder itself is Clone; S doesn’t have to be
        let req = self.clone().build();
        f(&req)
    }
}

// 6. Mutable reference to CompletionRequestBuilder (requires Clone)
impl<S> CompletionRequestProvider for &mut CompletionRequestBuilder<S>
where
    S: completion_request_builder::IsComplete,
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&CompletionRequest) -> R,
    {
        let req = self.clone().build();
        f(&req)
    }
}

#[derive(Serialize)]
struct CompletionsRequest<'a> {
    #[serde(flatten)]
    request: &'a CompletionRequest,
    n_cmpl: i32,
}

impl<'a> CompletionsRequest<'a> {
    fn new(request: &'a CompletionRequest, count: NonZeroU32) -> LmcppResult<Self> {
        request.validate()?;
        let n_cmpl = i32::try_from(count.get()).map_err(|_| LmcppError::InvalidConfig {
            field: "n_cmpl",
            reason: format!("must not exceed {}", i32::MAX),
        })?;
        Ok(Self { request, n_cmpl })
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        LmcppServer,
        client::types::generation_settings::SamplingParams,
        server::{builder::LmcppServerLauncher, types::start_args::ServerArgs},
    };

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_completion() -> LmcppResult<()> {
        let client = LmcppServerLauncher::builder()
            .server_args(ServerArgs::builder().default_model()?.build())
            .load()?;

        let response = client.completion(
            CompletionRequest::builder()
                .prompt("Hello, world!")
                .n_predict(100),
        )?;
        println!("Completion response: {:#?}", response);
        Ok(())
    }

    #[test]
    #[ignore]
    #[allow(unused_mut)]
    fn test_lmcpp_server_completion_variants() -> LmcppResult<()> {
        let client = LmcppServer::dummy();

        // ─────────────────────────  CompletionRequest ───────────────────

        // ─────────────────────────  Owned - Immutable ───────────────────
        let req_owned = CompletionRequest::builder()
            .prompt("Test request")
            .sampling(SamplingParams::builder().temperature(0.7).build())
            .build();
        let _ = client.completion(req_owned);

        // ─────────────────────────  Owned - Mutable ────────────────────

        let mut req_owned = CompletionRequest::builder().prompt("Test request").build();
        let _ = client.completion(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = CompletionRequest::builder().prompt("Test request").build();
        let _ = client.completion(&req_owned);

        // ─────────────────────────  Ref - Mutable ────────────────────
        let mut req_owned = CompletionRequest::builder().prompt("Test request").build();
        let _ = client.completion(&mut req_owned);

        // ─────────────────────────  CompletionRequestBuilder ───────────────────

        // ─────────────────────────  Owned - Immutable ───────────────────
        let req_owned = CompletionRequest::builder().prompt("Test request");
        let _ = client.completion(req_owned);

        // ─────────────────────────  Owned - Mutable ────────────────────
        let mut req_owned = CompletionRequest::builder().prompt("Test request");
        let _ = client.completion(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = CompletionRequest::builder().prompt("Test request");
        let _ = client.completion(&req_owned);

        // ─────────────────────────  Ref - Mutable ────────────────────
        let mut req_owned = CompletionRequest::builder().prompt("Test request");
        let _ = client.completion(&mut req_owned);

        Ok(())
    }
}
