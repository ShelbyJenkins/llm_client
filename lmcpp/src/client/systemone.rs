//! lmcpp - System One decisions
//! ============================
//!
//! Use [`LmcppServer::v1_systemone`] with a decision model to ask questions
//! about a state without generating text.

use serde_json::Value;

use crate::{
    LmcppServer,
    error::LmcppResult,
    recording::{Endpoint, Request},
    server::ipc::ServerClientExt,
};

impl LmcppServer {
    /// POST `/v1/systemone` – answers `questions` about a `state` without generating text,
    /// for decision models only
    pub fn v1_systemone(&self, body: &Value) -> LmcppResult<Value> {
        Request::call(
            self,
            Endpoint::SystemOne,
            || Ok(self.client().post("/v1/systemone", body)?),
            Request::json,
        )
    }
}
