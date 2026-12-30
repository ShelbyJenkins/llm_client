//! lmcpp - Anthropic messages
//! ==========================
//!
//! [`LmcppServer::anthropic_v1_messages`] sends a Messages request to the
//! local server. Use [`LmcppServer::anthropic_v1_messages_stream`] for
//! incremental replies and [`LmcppServer::anthropic_v1_messages_count_tokens`]
//! to count input tokens without generating a reply.

use serde_json::Value;

use crate::{
    LmcppServer,
    error::LmcppResult,
    recording::{Endpoint, Request},
    server::ipc::{ResponseStream, ServerClientExt},
};

impl LmcppServer {
    /// POST `/v1/messages`
    pub fn anthropic_v1_messages(&self, body: &Value) -> LmcppResult<Value> {
        Request::call(
            self,
            Endpoint::Messages,
            || Ok(self.client().post("/v1/messages", body)?),
            Request::json,
        )
    }

    /// POST `/v1/messages` – event by event
    pub fn anthropic_v1_messages_stream(&self, body: &Value) -> LmcppResult<ResponseStream<Value>> {
        Request::json_stream(self, Endpoint::Messages, "/v1/messages", body)
    }

    /// POST `/v1/messages/count_tokens` – counts the tokens of a request, without
    /// generating a reply
    pub fn anthropic_v1_messages_count_tokens(&self, body: &Value) -> LmcppResult<usize> {
        #[derive(serde::Deserialize)]
        struct Reply {
            input_tokens: usize,
        }
        let reply: Reply = self.client().post("/v1/messages/count_tokens", body)?;
        Ok(reply.input_tokens)
    }
}
