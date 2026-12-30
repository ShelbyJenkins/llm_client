//! lmcpp server properties
//! =======================
//!
//! Use [`LmcppServer::props`] to inspect the loaded model and the server's
//! default generation settings.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{
    LmcppServer, client::types::generation_settings::GenerationSettings, error::LmcppResult,
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    pub fn props(&self) -> LmcppResult<PropsResponse> {
        self.client().get("/props").map_err(Into::into)
    }
}

/// Properties returned by the llama.cpp `/props` endpoint.
///
/// Fields can be absent on different server versions. A present field
/// with an incompatible type can still cause a deserialization error.
#[derive(Debug, Serialize, Deserialize, Default)]
pub struct PropsResponse {
    // ── Model / prompt metadata ──────────────────────────────────────────────
    /// Beginning-of-stream (BOS) token extracted from GGUF metadata.
    /// Useful when constructing raw prompts manually.  
    /// Empty if the model has no BOS token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bos_token: Option<String>,

    /// Raw chat-prompt template string (Jinja-2 style) shipped with the model,
    /// or provided via `--chat-template`.  
    /// ChatML if there is neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,

    // ── Server / build information ───────────────────────────────────────────
    /// Build identifier of the running llama.cpp binary
    /// (`b<build-nr>-<git-sha>`, or `b0-unknown` if built from sources without git).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_info: Option<String>,

    /// How many requests the server can work on at the same time, see `parallel` in
    /// `ServerArgs`. `None` on very old builds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_slots: Option<u32>,

    // ── Model location & modality info ───────────────────────────────────────
    /// Absolute filesystem path to the loaded GGUF model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<PathBuf>,

    /// Flags indicating which input modalities (beyond plain text) the model supports.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Modalities>,

    /// Stands for a file in a [`MediaPrompt`](crate::MediaPrompt). Differs after every start
    /// of the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_marker: Option<String>,

    /// Names of the voices the model can speak with, `None` if it has no predefined ones.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voices: Option<Vec<String>>,

    // ── Default generation parameters ───────────────────────────────────────
    /// Struct holding the server’s **default** generation settings.
    /// Apart from `n_ctx`, only the sampling ones follow the server’s arguments, and
    /// `stop`, `grammar`, `logit_bias` and a few others are missing.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "PropsResponse::read_default_generation_settings"
    )]
    pub default_generation_settings: Option<GenerationSettings>,
}

impl PropsResponse {
    /// The server puts everything but `n_ctx` into a nested `params`.
    fn read_default_generation_settings<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<GenerationSettings>, D::Error> {
        #[derive(Deserialize)]
        struct Nested {
            params: Option<GenerationSettings>,
            #[serde(flatten)]
            outer: GenerationSettings,
        }

        let settings = Option::<Nested>::deserialize(deserializer)?;
        Ok(settings.map(|Nested { params, outer }| match params {
            Some(params) => GenerationSettings {
                n_ctx: outer.n_ctx,
                ..params
            },
            None => outer,
        }))
    }
}

/// Sub-object of `/props` enumerating non-text capabilities.
///
/// All flags are optional so that new modalities can be added
/// without breaking older clients.
#[derive(Debug, Serialize, Deserialize)]
pub struct Modalities {
    /// `true` if the loaded model accepts image embeddings (e.g. LLaVA variants).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,

    /// `true` if the model accepts video. The server also needs the `ffmpeg` program for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<bool>,

    /// `true` if the model supports audio tokens (as of multimodal audio models).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<bool>,
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::server::{builder::LmcppServerLauncher, types::start_args::ServerArgs};

    #[test]
    #[ignore]
    #[serial]
    fn test_lmcpp_server_props() -> LmcppResult<()> {
        let client = LmcppServerLauncher::builder()
            .server_args(ServerArgs::builder().default_model()?.build())
            .load()?;

        let props = client.props()?;
        println!("Props response: {:#?}", props);
        Ok(())
    }
}
