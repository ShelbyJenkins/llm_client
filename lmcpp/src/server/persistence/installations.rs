//! lmcpp - Toolchain installations
//! ================================
//!
//! Each root owns its database. A source build and a download that can
//! replace it in the same directory share a key.

use std::path::Path;

use holobase::{
    database, holobase,
    logical::{DatabaseErr, SharedOpenErr, TableErr},
    record_table,
};

use super::FileId;
use crate::error::{LmcppError, LmcppResult};

#[holobase]
pub struct InstallationKey {
    pub repo_tag: String,
    pub backend: Backend,
}

// All builds must agree on the schema, even when a GPU backend is disabled.
#[holobase]
#[derive(Clone, Copy)]
pub enum Backend {
    Cpu,
    Metal,
    Vulkan,
    LocalCuda,
    Cuda12,
    Cuda13,
}

#[holobase]
#[derive(Clone, Debug, PartialEq)]
pub enum Installation {
    Incomplete(Option<FileId>),
    Installed(FileId),
    Built(FileId, Vec<String>),
}

#[holobase]
#[derive(Clone, Debug, PartialEq)]
pub struct InstallationRecord {
    pub working: FileId,
    pub bin: FileId,
    pub state: Installation,
}

impl InstallationRecord {
    pub fn binary(&self) -> Option<FileId> {
        match self.state {
            Installation::Incomplete(binary) => binary,
            Installation::Installed(binary) | Installation::Built(binary, _) => Some(binary),
        }
    }
}

record_table!(InstallationKey, InstallationRecord, Installations, 2);
database! {
    Toolchains<1> {
        installations: Installations<2>,
    }
}

impl InstallationKey {
    pub const FILE: &str = "installations.holobase";

    pub fn read_existing(&self, root: &Path) -> LmcppResult<Option<InstallationRecord>> {
        let path = root.join(Self::FILE);
        let snapshot = match Toolchains::read_existing(&path) {
            Ok(snapshot) => snapshot,
            Err(SharedOpenErr::Database(DatabaseErr::FileMissing)) => return Ok(None),
            Err(e) => {
                return Err(LmcppError::file_system(
                    "read installation database",
                    &path,
                    std::io::Error::other(e),
                ));
            }
        };
        self.read(snapshot, &path)
    }

    pub fn load(&self, root: &Path) -> LmcppResult<Option<InstallationRecord>> {
        let path = root.join(Self::FILE);
        let database = Self::open(&path)?;
        let result = database
            .read()
            .map_err(|e| {
                LmcppError::file_system(
                    "read installation database",
                    &path,
                    std::io::Error::other(e),
                )
            })
            .and_then(|snapshot| self.read(snapshot, &path));
        database.finish(&path, result)
    }

    fn open(path: &Path) -> LmcppResult<Toolchains> {
        Toolchains::builder()
            .open_shared_or_create(path)
            .map_err(|e| {
                LmcppError::file_system(
                    "open installation database",
                    path,
                    std::io::Error::other(e),
                )
            })
    }

    fn read(
        &self,
        snapshot: ToolchainsRead,
        path: &Path,
    ) -> LmcppResult<Option<InstallationRecord>> {
        let Some(row) = snapshot.installations.get(self).map_err(|e| {
            LmcppError::file_system("read installation", path, std::io::Error::other(e))
        })?
        else {
            return Ok(None);
        };
        let installation = row.to_owned();
        let valid = match &installation.state {
            Installation::Incomplete(_) => true,
            Installation::Installed(_) => !matches!(self.backend, Backend::LocalCuda),
            Installation::Built(_, args) => {
                matches!(
                    self.backend,
                    Backend::Cpu | Backend::Metal | Backend::LocalCuda
                ) && !args.is_empty()
                    && args.iter().all(|arg| !arg.trim().is_empty())
                    && args.windows(2).all(|pair| pair[0] < pair[1])
            }
        };
        if !valid {
            return Err(LmcppError::Fingerprint {
                reason: format!("invalid installation record in {}", path.display()),
            });
        }
        Ok(Some(installation))
    }

    pub fn store(&self, root: &Path, record: Option<&InstallationRecord>) -> LmcppResult<()> {
        let path = root.join(Self::FILE);
        let database = Self::open(&path)?;
        let result = database
            .write(|tx| {
                if let Some(record) = record {
                    if !tx.installations.replace(self, record)? {
                        tx.installations.insert(self, record)?;
                    }
                } else {
                    tx.installations.remove(self)?;
                }
                Ok::<_, TableErr>(())
            })
            .map_err(|e| {
                LmcppError::file_system("save installation", &path, std::io::Error::other(e))
            });
        database.finish(&path, result)
    }
}

impl Toolchains {
    fn finish<T>(self, path: &Path, result: LmcppResult<T>) -> LmcppResult<T> {
        if let Err(error) = self.close() {
            let close = LmcppError::file_system(
                "close installation database",
                path,
                std::io::Error::other(error),
            );
            if result.is_ok() {
                return Err(close);
            }
            crate::error!("{close}");
        }
        result
    }
}
