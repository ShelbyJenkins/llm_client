//! lmcpp - Chat reasoning control
//! ==============================
//!
//! To ask a running chat to finish reasoning, pass its stream ID to
//! [`LmcppServer::open_ai_v1_chat_completions_end_reasoning`].

use serde::Deserialize;
use serde_json::json;

use crate::{LmcppServer, error::LmcppResult, server::ipc::ServerClientExt};

impl LmcppServer {
    /// POST `/v1/chat/completions/control` – ends the thinking of a running chat, so that
    /// the model goes on with its answer
    ///
    /// `id` is the one in the chunks of
    /// [`open_ai_v1_chat_completions_stream`](Self::open_ai_v1_chat_completions_stream).
    /// The chat must have been started with `"reasoning_control": true`.
    pub fn open_ai_v1_chat_completions_end_reasoning(&self, id: &str) -> LmcppResult<ReasoningEnd> {
        #[derive(Deserialize)]
        struct Reply {
            success: bool,
            #[serde(default)]
            message: String,
        }
        let reply: Reply = self.client().post(
            "/v1/chat/completions/control",
            &json!({ "id": id, "action": "reasoning_end" }),
        )?;
        Ok(if reply.success {
            ReasoningEnd::Accepted
        } else {
            ReasoningEnd::NothingToEnd {
                reason: reply.message,
            }
        })
    }
}

#[must_use]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningEnd {
    /// The server also says this, and does nothing, when the running chat isn't thinking
    /// (any more).
    Accepted,
    /// No chat with this id is running, or it was started without `reasoning_control`.
    NothingToEnd { reason: String },
}
