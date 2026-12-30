//! lmcpp - Server slots
//! ====================
//!
//! [`LmcppServer::slots`] lists the server slots. Set `slot_save_path` on
//! [`ServerArgs`](crate::ServerArgs) for save, restore and erase operations.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    LmcppServer, client::types::generation_settings::GenerationSettings, error::LmcppResult,
    server::ipc::ServerClientExt,
};

/// The server takes an `id_slot` past its last slot modulo the number of slots, and repeats
/// the given one in its reply.
///
/// All calls but [`Self::slots`] need `slot_save_path` in [`ServerArgs`](crate::ServerArgs)
/// and wait until the slot is idle.
impl LmcppServer {
    pub fn slots(&self) -> LmcppResult<Vec<Slot>> {
        self.client().get("/slots").map_err(Into::into)
    }

    /// Saves the processed prompt of a slot, with the text generated after it, to a file in
    /// `slot_save_path`. Replaces an existing file.
    pub fn save_slot(&self, id_slot: usize, filename: &str) -> LmcppResult<SaveSlotResponse> {
        self.client()
            .post(
                &format!("/slots/{id_slot}?action=save"),
                &json!({ "filename": filename }),
            )
            .map_err(Into::into)
    }

    /// Loads a file of [`Self::save_slot`], into any slot. The server must have the same model and
    /// number of slots as the one that saved it. The slot is empty if that fails.
    pub fn restore_slot(&self, id_slot: usize, filename: &str) -> LmcppResult<RestoreSlotResponse> {
        self.client()
            .post(
                &format!("/slots/{id_slot}?action=restore"),
                &json!({ "filename": filename }),
            )
            .map_err(Into::into)
    }

    /// Makes a slot forget its processed prompt. Saved files stay.
    pub fn erase_slot(&self, id_slot: usize) -> LmcppResult<EraseSlotResponse> {
        self.client()
            .post(&format!("/slots/{id_slot}?action=erase"), &json!({}))
            .map_err(Into::into)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Slot {
    pub id: usize,
    pub n_ctx: usize,
    /// Whether the slot can use speculative decoding.
    pub speculative: bool,
    pub is_processing: bool,
    /// The current request, or the last one if the slot is idle, then with its counts set back.
    /// `None` before the first one, even if a prompt was restored.
    #[serde(flatten, deserialize_with = "SlotTask::read")]
    pub task: Option<SlotTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotTask {
    pub id_task: u64,
    /// Tokens the slot holds now, including generated ones.
    pub n_prompt_tokens: usize,
    pub n_prompt_tokens_processed: usize,
    /// Prompt tokens that did not have to be processed again.
    pub n_prompt_tokens_cache: usize,
    /// Lacks `stop`, `grammar`, `logit_bias` and a few others.
    pub params: GenerationSettings,
    pub next_token: [SlotNextToken; 1],
}

impl SlotTask {
    /// `flatten` alone would read a wrong or incomplete task as `None`.
    fn read<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<Self>, D::Error> {
        let fields = serde_json::Map::deserialize(deserializer)?;
        fields
            .contains_key("id_task")
            .then(|| serde_json::from_value(fields.into()))
            .transpose()
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotNextToken {
    pub has_next_token: bool,
    pub has_new_line: bool,
    /// Tokens left to generate, `-1` without a limit.
    pub n_remain: i64,
    /// Tokens generated so far.
    pub n_decoded: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSlotResponse {
    pub id_slot: usize,
    pub filename: String,
    /// Tokens saved.
    pub n_saved: usize,
    /// Bytes written.
    pub n_written: u64,
    pub timings: SaveSlotTimings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSlotTimings {
    pub save_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreSlotResponse {
    pub id_slot: usize,
    pub filename: String,
    /// Tokens restored.
    pub n_restored: usize,
    /// Bytes read.
    pub n_read: u64,
    pub timings: RestoreSlotTimings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreSlotTimings {
    pub restore_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EraseSlotResponse {
    pub id_slot: usize,
    /// Tokens forgotten.
    pub n_erased: usize,
}
