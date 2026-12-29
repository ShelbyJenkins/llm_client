//! lmcpp server persistence
//! ========================
//!
//! Installations follow their root. Servers share one per-user registry,
//! including servers launched from custom, potentially read-only directories.

pub mod installations;
mod registrations;

use holobase::holobase;
#[cfg(feature = "integration-tests")]
pub use registrations::open_test_registry;
pub use registrations::{Registration, shutdown};

/// Identity of a filesystem entry, independent of the name used to reach it.
#[holobase]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileId {
    volume: u64,
    file: u128,
    created: Option<u128>,
}

impl FileId {
    #[cfg(unix)]
    pub fn has_creation_time(&self) -> bool {
        self.created.is_some()
    }

    #[cfg(unix)]
    pub fn from_metadata(metadata: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            volume: metadata.dev(),
            file: metadata.ino().into(),
            created: metadata
                .created()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|age| age.as_nanos()),
        }
    }

    #[cfg(windows)]
    pub fn from_file(file: &std::fs::File) -> std::io::Result<Self> {
        use std::os::windows::io::AsRawHandle;

        use windows::Win32::{
            Foundation::HANDLE,
            Storage::FileSystem::{FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx},
        };
        let mut id = FILE_ID_INFO::default();
        // SAFETY: The borrowed handle is live and the buffer matches FileIdInfo.
        unsafe {
            GetFileInformationByHandleEx(
                HANDLE(file.as_raw_handle()),
                FileIdInfo,
                (&raw mut id).cast(),
                std::mem::size_of_val(&id) as u32,
            )?;
        }
        Ok(Self {
            volume: id.VolumeSerialNumber,
            file: u128::from_le_bytes(id.FileId.Identifier),
            created: None,
        })
    }
}
