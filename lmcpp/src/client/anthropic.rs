//! Chats in the format of Anthropic's Messages API, answered by the local server.

use serde_json::Value;

use crate::{
    LmcppServer,
    error::LmcppResult,
    server::ipc::{ResponseStream, ServerClientExt},
};

impl LmcppServer {
    /// POST `/v1/messages`
    pub fn anthropic_v1_messages(&self, body: &Value) -> LmcppResult<Value> {
        self.client.post("/v1/messages", body).map_err(Into::into)
    }

    /// POST `/v1/messages` – event by event
    pub fn anthropic_v1_messages_stream(&self, body: &Value) -> LmcppResult<ResponseStream<Value>> {
        self.client
            .post_stream("/v1/messages", body)
            .map_err(Into::into)
    }

    /// POST `/v1/messages/count_tokens` – counts the tokens of a request, without
    /// generating a reply
    pub fn anthropic_v1_messages_count_tokens(&self, body: &Value) -> LmcppResult<usize> {
        #[derive(serde::Deserialize)]
        struct Reply {
            input_tokens: usize,
        }
        let reply: Reply = self.client.post("/v1/messages/count_tokens", body)?;
        Ok(reply.input_tokens)
    }
}
