//! lmcpp LoRA adapters
//! ===================
//!
//! Read adapter IDs with [`LmcppServer::lora_adapters`]. Use the same IDs in
//! [`LoraAdapter`] to set scales globally or for one completion.

use std::path::PathBuf;

use serde::{Deserialize, Serialize, de::IgnoredAny};

use crate::{
    LmcppServer, client::types::generation_settings::LoraAdapter, error::LmcppResult,
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    /// GET `/lora-adapters` – the adapters loaded with `lora` and `lora_scaled`
    pub fn lora_adapters(&self) -> LmcppResult<Vec<LoadedLoraAdapter>> {
        self.client().get("/lora-adapters").map_err(Into::into)
    }

    /// POST `/lora-adapters` – sets the scales for all later requests without their own `lora`
    ///
    /// Adapters missing from the list get scale 0, so an empty list turns all of them off.
    /// The server ignores unknown ids without an error.
    pub fn set_lora_adapters(&self, adapters: &[LoraAdapter]) -> LmcppResult<()> {
        let _: IgnoredAny = self.client().post("/lora-adapters", &adapters)?;
        Ok(())
    }
}

/// An adapter as listed by `/lora-adapters`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedLoraAdapter {
    pub id: i32,
    pub path: PathBuf,
    pub scale: f32,
    /// Empty if the file doesn't name one.
    pub task_name: String,
    /// Empty if the file doesn't name one.
    pub prompt_prefix: String,
    /// Only for activated LoRAs (aLoRA), which start to work at this text in the prompt.
    #[serde(flatten)]
    pub alora_invocation: Option<AloraInvocation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AloraInvocation {
    #[serde(rename = "alora_invocation_string")]
    pub string: String,
    #[serde(rename = "alora_invocation_tokens")]
    pub tokens: Vec<u32>,
}
