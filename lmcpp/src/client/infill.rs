//! lmcpp infill
//! ============
//!
//! [`InfillRequest`] supplies the text on both sides of a gap and optional
//! [`CompletionRequest`] settings. Use a model that supports fill-in-the-middle.

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer,
    client::types::{
        completion::{CompletionRequest, CompletionResponse},
        generation_settings::Prompt,
    },
    error::{LmcppError, LmcppResult},
    recording::{Endpoint, Request},
    server::ipc::{ResponseStream, ServerClientExt},
};

impl LmcppServer {
    /// Return the insertion between `input_prefix` and `input_suffix`.
    /// Token and media prompts fail before the request is sent.
    pub fn infill<A: InfillRequestProvider>(&self, request: A) -> LmcppResult<CompletionResponse> {
        Request::call(
            self,
            Endpoint::Infill,
            || {
                request.with_request(|req| {
                    req.validate()?;
                    Ok(self.client().post("/infill", req)?)
                })
            },
            Request::native,
        )
    }

    /// Like [`Self::infill`], but returns the text piece by piece, see
    /// [`Self::completion_stream`].
    pub fn infill_stream<A: InfillRequestProvider>(
        &self,
        request: A,
    ) -> LmcppResult<ResponseStream<CompletionResponse>> {
        Request::stream(
            self,
            Endpoint::Infill,
            1,
            || {
                request.with_request(|req| {
                    req.validate()?;
                    Ok(self.client().post_stream("/infill", req)?)
                })
            },
            Request::native,
        )
    }
}
/// JSON payload for `POST /infill`, llama.cpp’s **fill-in-the-middle (FIM)**
/// endpoint.
///
/// # How the server uses these fields
/// * The server wraps your values with the model’s special tokens:
///   ```text
///   <FIM_PRE>{input_prefix}{prompt}<FIM_SUF>{input_suffix}<FIM_MID>
///   ```
///   and puts the `input_extra` files in front, marked with `<FIM_REP>` / `<FIM_FILE_SEP>`
///   tokens when the model has them.
/// * The optional `completion` settings use the same flat JSON fields and
///   [`validation`](CompletionRequest::validate) as native completions.
///
/// # Output
/// [`LmcppServer::infill`] returns the whole insertion text in `content`,
/// [`LmcppServer::infill_stream`] one piece of it at a time.
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
#[builder(on(String, into))]
#[builder(derive(Debug, Clone))]
pub struct InfillRequest {
    /// Everything that appears *before* the cursor.
    /// Usually raw source-code text.
    /// Required.
    pub input_prefix: String,

    /// Everything that appears *after* the cursor (the code that must
    /// remain untouched after the generated infill).
    /// Required.
    pub input_suffix: String,

    /// Extra context supplied **before** the prefix, typically other
    /// files in the same project.
    /// Every element provides a `filename` and its full `text` so the
    /// server can wrap them in `<FIM_REPO>/<FIM_FILE_SEP>` tokens when
    /// the model supports repo-level FIM.
    /// Optional – omit or set to `None` when no extra files are needed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_extra: Option<Vec<InputExtra>>,

    /// The server appends optional prompt text to `input_prefix`. To constrain
    /// the insertion, choose `grammar` or `json_schema` on the completion builder.
    #[serde(flatten)]
    #[builder(default = CompletionRequest::builder().build())]
    pub completion: CompletionRequest,
}

impl InfillRequest {
    /// The server means to refuse other prompts, but answers as if there was none.
    fn validate(&self) -> LmcppResult<()> {
        self.completion.validate()?;
        match self.completion.prompt {
            None | Some(Prompt::Text(_)) => Ok(()),
            Some(Prompt::Tokens(_) | Prompt::Media(_)) => Err(LmcppError::InvalidConfig {
                field: "prompt",
                reason: "must be a string".into(),
            }),
        }
    }
}

/// Helper object for `input_extra`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct InputExtra {
    /// Path or logical name of the extra file.
    pub filename: String,
    /// Full text contents of that file.
    pub text: String,
}

/// Anything that can present a `&InfillRequest` for the duration
/// of one synchronous operation.
pub trait InfillRequestProvider {
    /// Run `f` with a reference to the (possibly freshly-built) request.
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R;
}

// 1. Owned InfillRequest
impl InfillRequestProvider for InfillRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        // We have the owned request, so just call the closure with a reference to it.
        f(&self)
        // `self` (the InfillRequest) will be dropped after f returns, which is fine
        // because f cannot persist the reference beyond its scope.
    }
}

// 2. Immutable reference to InfillRequest
impl InfillRequestProvider for &InfillRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        // We already have a reference, just pass it along.
        f(self)
    }
}

// 3. Mutable reference to InfillRequest
impl InfillRequestProvider for &mut InfillRequest {
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        // Reborrow the mutable reference as an immutable reference for the call.
        f(&*self)
        // This does not clone the request; it simply allows an immutable borrow
        // while we hold a mutable reference.
    }
}

// 4. Owned InfillRequestBuilder (with complete state)
impl<S> InfillRequestProvider for InfillRequestBuilder<S>
where
    S: infill_request_builder::IsComplete, // Only implement for complete builder state
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        // We can consume the builder and build the request without cloning.
        let req: InfillRequest = self.build();
        f(&req)
        // `req` is a new InfillRequest built from the builder.
    }
}

// 5. Immutable reference to InfillRequestBuilder (requires Clone)
impl<S> InfillRequestProvider for &InfillRequestBuilder<S>
where
    // ONLY the “is complete” bound is needed
    S: infill_request_builder::IsComplete,
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        // the builder itself is Clone; S doesn’t have to be
        let req = self.clone().build();
        f(&req)
    }
}

// 6. Mutable reference to InfillRequestBuilder (requires Clone)
impl<S> InfillRequestProvider for &mut InfillRequestBuilder<S>
where
    S: infill_request_builder::IsComplete,
{
    fn with_request<F, R>(self, f: F) -> R
    where
        F: FnOnce(&InfillRequest) -> R,
    {
        let req = self.clone().build();
        f(&req)
    }
}

#[cfg(test)]
mod tests {

    use serial_test::serial;

    use super::*;
    use crate::{
        LmcppServer,
        error::LmcppResult,
        server::{
            builder::LmcppServerLauncher, toolchain::builder::LmcppToolchain,
            types::start_args::ServerArgs,
        },
    };

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_infill() -> LmcppResult<()> {
        // We need an infill model to run this test.
        let client = LmcppServerLauncher::builder()
            .toolchain(LmcppToolchain::builder().download().build()?)
            .server_args(ServerArgs::builder().default_model()?.build())
            .load()?;

        let response = client.infill(
            InfillRequest::builder()
                .input_prefix("Hello, ")
                .input_suffix(" world!")
                .completion(
                    CompletionRequest::builder()
                        .prompt("Hello, world!")
                        .n_predict(100)
                        .build(),
                )
                .build(),
        )?;
        println!("Infill response: {:#?}", response);
        Ok(())
    }

    #[test]
    #[ignore]
    #[allow(unused_mut)]
    fn test_lmcpp_server_infill_variants() -> LmcppResult<()> {
        let client = LmcppServer::dummy();

        // ─────────────────────────  InfillRequest ───────────────────

        // ─────────────────────────  Owned - Immutable ───────────────────
        let req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build())
            .build();
        let _ = client.infill(req_owned);

        // ─────────────────────────  Owned - Mutable ────────────────────

        let mut req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build())
            .build();
        let _ = client.infill(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build())
            .build();
        let _ = client.infill(&req_owned);

        // ─────────────────────────  Ref - Mutable ────────────────────
        let mut req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build())
            .build();
        let _ = client.infill(&mut req_owned);

        // ─────────────────────────  InfillRequestBuilder ───────────────────

        // ─────────────────────────  Owned - Immutable ───────────────────
        let req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build());
        let _ = client.infill(req_owned);

        // ─────────────────────────  Owned - Mutable ────────────────────
        let mut req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build());
        let _ = client.infill(req_owned);

        // ─────────────────────────  Ref - Immutable ───────────────────
        let req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build());
        let _ = client.infill(&req_owned);

        // ─────────────────────────  Ref - Mutable ────────────────────
        let mut req_owned = InfillRequest::builder()
            .input_prefix("hi")
            .input_suffix("ho")
            .completion(CompletionRequest::builder().prompt("Test request").build());
        let _ = client.infill(&mut req_owned);

        Ok(())
    }
}
