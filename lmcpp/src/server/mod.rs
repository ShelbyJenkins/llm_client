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
