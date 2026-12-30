//! lmcpp - Applying a chat template
//! ================================
//!
//! Use [`LmcppServer::apply_template`] to preview the prompt for a chat
//! request. Rendering a template does not run inference.

use serde_json::Value;

use crate::{LmcppServer, error::LmcppResult, server::ipc::ServerClientExt};

impl LmcppServer {
    /// POST `/apply-template` – turns a chat request, as for
    /// [`open_ai_v1_chat_completions`](Self::open_ai_v1_chat_completions), into the text of
    /// its prompt, without generating a reply
    ///
    /// Each file of the chat becomes a marker `<__media_…__>` that is new for every call, not
    /// the `media_marker` of [`props`](Self::props) that a [`MediaPrompt`](crate::MediaPrompt)
    /// needs.
    pub fn apply_template(&self, body: &Value) -> LmcppResult<String> {
        #[derive(serde::Deserialize)]
        struct Reply {
            prompt: String,
        }
        let reply: Reply = self.client().post("/apply-template", body)?;
        Ok(reply.prompt)
    }
}
