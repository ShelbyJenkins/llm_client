//! lmcpp server
//! ============
//!
//! Start a local model with [`crate::LmcppServerLauncher`]. Keep the returned
//! [`crate::LmcppServer`] alive while making requests. Call [`crate::LmcppServer::stop`]
//! on each handle before closing the shared registry with [`shutdown`].

pub mod builder;
pub mod handle;
pub mod ipc;
mod persistence;
pub mod process;
pub mod toolchain;
pub mod types;

#[cfg(feature = "integration-tests")]
#[doc(hidden)]
pub use persistence::open_test_registry;
pub use persistence::shutdown;
