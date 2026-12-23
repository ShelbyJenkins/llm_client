use serde_json::Value;

use crate::{LmcppServer, error::LmcppResult, server::ipc::ServerClientExt};

impl LmcppServer {
    /// POST `/v1/systemone` – answers `questions` about a `state` without generating text,
    /// for decision models only
    pub fn v1_systemone(&self, body: &Value) -> LmcppResult<Value> {
        self.client.post("/v1/systemone", body).map_err(Into::into)
    }
}
