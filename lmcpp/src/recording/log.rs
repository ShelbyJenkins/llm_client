//! Local request metrics
//! =====================

use std::{
    io::{self, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender},
    },
    thread::{self, JoinHandle},
};

use holobase::{
    database, holobase,
    logical::{DatabaseErr, RecordReader, SharedOpenErr, TableErr},
    record_table,
};

use super::RequestMetrics;

/// A failed [`RequestLog::try_close`]. [`Self::InUse`] returns the handle so
/// the caller can retry when other clones are gone. [`Self::Write`] is final.
#[derive(Debug, thiserror::Error)]
pub enum TryCloseErr {
    #[error("request log still in use")]
    InUse(RequestLog),
    #[error(transparent)]
    Write(#[from] io::Error),
}

/// A bounded queue and one background writer shared by all clones.
///
/// The last handle waits for pending writes on drop. Keep a handle until the
/// servers and streams have been dropped, then call [`Self::close`] to see errors.
#[derive(Clone)]
pub struct RequestLog {
    writer: Arc<Writer>,
    pub(super) model_label: Option<String>,
    identity: Arc<LocalIdentity>,
}

impl RequestLog {
    /// Open or create a log in an existing directory on a local filesystem.
    /// Other processes can open the same file. Writes commit in sequence.
    /// Keep this file private. It contains canonical paths for the local model lookup.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let store = MetricsStore::builder()
            .cache_size(4 * 1024 * 1024)
            .open_shared_or_create(path)
            .map_err(io::Error::other)?;
        let (queue, events) = mpsc::sync_channel(1024);
        let dropped = Arc::new(AtomicU64::new(0));
        let losses = Arc::clone(&dropped);
        let task = thread::Builder::new()
            .name("lmcpp-metrics".into())
            .spawn(move || store.run(events, &losses))?;
        Ok(Self {
            writer: Arc::new(Writer {
                queue,
                dropped,
                task: Some(task),
            }),
            model_label: None,
            identity: Arc::default(),
        })
    }

    /// Label this handle and its future clones. The label is exported verbatim.
    /// The label does not affect model IDs.
    #[must_use]
    pub fn with_model_label(mut self, label: impl Into<String>) -> Self {
        self.model_label = Some(label.into());
        self
    }

    /// Export this label verbatim instead of the random log ID.
    /// A blank label restores the log ID.
    #[must_use]
    pub fn with_hardware_label(mut self, label: impl Into<String>) -> Self {
        let label = label.into();
        Arc::make_mut(&mut self.identity).hardware_label =
            (!label.trim().is_empty()).then_some(label);
        self
    }

    pub(super) fn attach_model(&mut self, path: &Path) -> Option<u64> {
        let metadata = path.metadata().ok()?;
        let bytes = metadata.len();
        Arc::make_mut(&mut self.identity).model = IdentityKey::model(path, metadata);
        Some(bytes)
    }

    pub(super) fn record(&self, sample: Sample) {
        if self
            .writer
            .queue
            .try_send(Event::Sample(Box::new(sample), Arc::clone(&self.identity)))
            .is_err()
        {
            self.writer.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Samples rejected by this queue or lost to write errors since opening.
    pub fn dropped(&self) -> u64 {
        self.writer.dropped.load(Ordering::Relaxed)
    }

    /// Wait for earlier samples from this handle and its clones to commit.
    /// Any loss since opening keeps subsequent flushes in error.
    pub fn flush(&self) -> io::Result<()> {
        self.snapshot()?;
        self.writer.check_losses()
    }

    /// Visit a consistent snapshot in commit order, including earlier queued writes.
    /// Returns the number of samples visited. Check [`Self::dropped`] for lost samples.
    pub fn for_each(&self, visit: impl FnMut(RequestMetrics) -> io::Result<()>) -> io::Result<u64> {
        let snapshot = self.snapshot()?;
        Requests::visit(&snapshot.requests, Some(&snapshot.sessions), visit)
    }

    pub(super) fn visit_existing(
        path: &Path,
        visit: impl FnMut(RequestMetrics) -> io::Result<()>,
    ) -> io::Result<u64> {
        match MetricsStore::read_existing(path) {
            Ok(snapshot) => Requests::visit(&snapshot.requests, Some(&snapshot.sessions), visit),
            Err(SharedOpenErr::TableMissing {
                table: "Identities:1",
            }) => {
                // Logs from before session metadata have only the Requests table.
                database! { MetricsStore<1> { requests: Requests<1>, } }
                let old = MetricsStore::read_existing(path).map_err(io::Error::other)?;
                Requests::visit(&old.requests, None, visit)
            }
            Err(error @ SharedOpenErr::Database(DatabaseErr::FileMissing)) => {
                Err(io::Error::new(io::ErrorKind::NotFound, error))
            }
            Err(error) => Err(io::Error::other(error)),
        }
    }

    /// Write the whole snapshot as JSON Lines and return the number of rows.
    /// Each export includes earlier records. Deduplicate by `request_id` if appending.
    pub fn export_jsonl(&self, mut writer: impl Write) -> io::Result<u64> {
        let count = self.for_each(|sample| {
            serde_json::to_writer(&mut writer, &sample)?;
            writer.write_all(b"\n")
        })?;
        writer.flush()?;
        Ok(count)
    }

    /// Close the last handle, or recover it in [`TryCloseErr::InUse`] while clones remain.
    pub fn try_close(mut self) -> Result<(), TryCloseErr> {
        let Some(writer) = Arc::get_mut(&mut self.writer) else {
            return Err(TryCloseErr::InUse(self));
        };
        writer.finish()?;
        Ok(())
    }

    /// Consume this handle. Returns [`io::ErrorKind::WouldBlock`] if clones remain.
    /// Use [`Self::try_close`] to keep the handle for a retry.
    /// The final owner drains the queue and reports storage errors and sample loss.
    pub fn close(self) -> io::Result<()> {
        Arc::into_inner(self.writer)
            .ok_or_else(|| io::Error::new(io::ErrorKind::WouldBlock, "request log still in use"))?
            .finish()
    }

    fn snapshot(&self) -> io::Result<MetricsStoreRead> {
        let (reply, result) = mpsc::channel();
        let stopped = || io::Error::new(io::ErrorKind::BrokenPipe, "request log writer stopped");
        self.writer
            .queue
            .send(Event::Snapshot(reply))
            .map_err(|_| stopped())?;
        result.recv().map_err(|_| stopped())?
    }
}

impl std::fmt::Debug for RequestLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestLog")
            .field("dropped", &self.dropped())
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct Writer {
    queue: SyncSender<Event>,
    dropped: Arc<AtomicU64>,
    task: Option<JoinHandle<io::Result<()>>>,
}

impl Writer {
    fn check_losses(&self) -> io::Result<()> {
        let count = self.dropped.load(Ordering::Relaxed);
        if count != 0 {
            return Err(io::Error::other(format!(
                "request log lost {count} samples"
            )));
        }
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        if let Some(task) = self.task.take() {
            let _ = self.queue.send(Event::Stop);
            task.join()
                .map_err(|_| io::Error::other("request log writer panicked"))??;
        }
        self.check_losses()
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

enum Event {
    Sample(Box<Sample>, Arc<LocalIdentity>),
    Snapshot(Sender<io::Result<MetricsStoreRead>>),
    Stop,
}

// The storage order belongs to Requests<1>. Match by name at the API boundary
// so a public enum edit cannot silently reinterpret existing rows.
macro_rules! stored_enum {
    ($name:ident { $($variant:ident),+ $(,)? }) => {
        #[holobase]
        #[derive(PartialEq, Eq)]
        pub enum $name { $($variant),+ }

        impl From<super::$name> for $name {
            fn from(value: super::$name) -> Self {
                match value { $(super::$name::$variant => Self::$variant),+ }
            }
        }

        impl From<$name> for super::$name {
            fn from(value: $name) -> Self {
                match value { $($name::$variant => Self::$variant),+ }
            }
        }
    };
}

stored_enum!(RequestSchema { V1 });
stored_enum!(Endpoint {
    Completion,
    Infill,
    Embedding,
    Embeddings,
    Rerank,
    OpenAiCompletion,
    Chat,
    Responses,
    OpenAiEmbeddings,
    Messages,
    Speech,
    Transcription,
    SystemOne,
    Tokenize,
    Detokenize,
});
stored_enum!(RequestOutcome {
    Completed,
    Failed,
    TimedOut,
    Abandoned,
    Incomplete
});

#[holobase]
#[derive(Default)]
pub struct AnswerMetrics {
    pub index: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub processed_tokens: Option<u64>,
    pub generated_tokens: Option<u64>,
    pub prompt_us: Option<u64>,
    pub generation_us: Option<u64>,
    pub truncated: Option<bool>,
}

impl From<AnswerMetrics> for super::AnswerMetrics {
    fn from(answer: AnswerMetrics) -> Self {
        Self {
            index: answer.index,
            prompt_tokens: answer.prompt_tokens,
            cached_tokens: answer.cached_tokens,
            processed_tokens: answer.processed_tokens,
            generated_tokens: answer.generated_tokens,
            prompt_us: answer.prompt_us,
            generation_us: answer.generation_us,
            truncated: answer.truncated,
        }
    }
}

// Keep the original Requests<1> layout readable. Join session metadata on export.
#[holobase]
pub struct Sample {
    pub schema: RequestSchema,
    pub request_id: String,
    pub session_id: String,
    pub lmcpp_version: String,
    pub llama_cpp_tag: Option<String>,
    pub backend: String,
    pub model_label: Option<String>,
    pub model_bytes: Option<u64>,
    pub context_tokens: Option<u64>,
    pub endpoint: Endpoint,
    pub streaming: bool,
    pub started_unix_ms: Option<u64>,
    pub elapsed_us: u64,
    pub first_text_us: Option<u64>,
    pub outcome: RequestOutcome,
    pub answers: Vec<AnswerMetrics>,
}

impl Sample {
    fn metrics(self, session: Option<Session>) -> RequestMetrics {
        let (model_id, hardware_label, log_id) = match session {
            Some(session) => match session.hardware {
                Hardware::Label(label) => (session.model_id, Some(label), None),
                Hardware::Log(id) => (session.model_id, None, Some(id)),
            },
            None => (None, None, None),
        };
        RequestMetrics {
            schema: self.schema.into(),
            request_id: self.request_id,
            session_id: self.session_id,
            lmcpp_version: self.lmcpp_version,
            llama_cpp_tag: self.llama_cpp_tag,
            backend: self.backend,
            model_label: self.model_label,
            model_bytes: self.model_bytes,
            context_tokens: self.context_tokens,
            endpoint: self.endpoint.into(),
            streaming: self.streaming,
            started_unix_ms: self.started_unix_ms,
            elapsed_us: self.elapsed_us,
            first_text_us: self.first_text_us,
            outcome: self.outcome.into(),
            answers: self.answers.into_iter().map(Into::into).collect(),
            model_id,
            hardware_label,
            log_id,
        }
    }
}

#[derive(Clone, Default)]
struct LocalIdentity {
    model: Option<IdentityKey>,
    hardware_label: Option<String>,
}

#[holobase]
#[derive(Clone)]
enum IdentityKey {
    Log,
    Model(ModelFile),
}

#[holobase]
#[derive(Clone)]
struct ModelFile {
    path: Vec<u8>,
    bytes: u64,
    modified_ns: u128,
}

impl IdentityKey {
    fn model(path: &Path, metadata: std::fs::Metadata) -> Option<Self> {
        Some(Self::Model(ModelFile {
            path: path
                .canonicalize()
                .ok()?
                .as_os_str()
                .as_encoded_bytes()
                .to_vec(),
            bytes: metadata.len(),
            modified_ns: metadata
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_nanos(),
        }))
    }
}

#[holobase]
struct Identity {
    id: String,
}

#[holobase]
enum Hardware {
    Label(String),
    Log(String),
}

#[holobase]
struct Session {
    model_id: Option<String>,
    hardware: Hardware,
}

record_table!(u64, Sample, Requests, 1);
record_table!(IdentityKey, Identity, Identities, 1);
record_table!(String, Session, Sessions, 1);
database! {
    MetricsStore<1> {
        requests: Requests<1>,
        identities: Identities<1>,
        sessions: Sessions<1>,
    }
}

impl Requests<1> {
    fn visit(
        requests: &RecordReader<Self>,
        sessions: Option<&RecordReader<Sessions<1>>>,
        mut visit: impl FnMut(RequestMetrics) -> io::Result<()>,
    ) -> io::Result<u64> {
        let mut count = 0;
        for row in requests.range(..).map_err(io::Error::other)? {
            let (_, sample) = row.map_err(io::Error::other)?;
            let sample = sample.to_owned();
            let session = match sessions {
                Some(table) => table
                    .get(&sample.session_id)
                    .map_err(io::Error::other)?
                    .map(|row| row.to_owned()),
                None => None,
            };
            visit(sample.metrics(session))?;
            count += 1;
        }
        Ok(count)
    }
}

impl MetricsStoreWrite<'_> {
    fn resolve(&mut self, key: &IdentityKey) -> Result<String, TableErr> {
        if let Some(row) = self.identities.get(key)? {
            return Ok(row.to_owned().id);
        }
        let identity = Identity {
            id: uuid::Uuid::new_v4().to_string(),
        };
        self.identities.insert(key, &identity)?;
        Ok(identity.id)
    }

    fn append(&mut self, sample: &Sample, identity: &LocalIdentity) -> Result<(), TableErr> {
        // The first sample and its IDs commit together under the cross-process write lock.
        if self.sessions.get(&sample.session_id)?.is_none() {
            let session = Session {
                model_id: identity
                    .model
                    .as_ref()
                    .map(|key| self.resolve(key))
                    .transpose()?,
                hardware: match &identity.hardware_label {
                    Some(label) => Hardware::Label(label.clone()),
                    None => Hardware::Log(self.resolve(&IdentityKey::Log)?),
                },
            };
            self.sessions.insert(&sample.session_id, &session)?;
        }
        let key = self.requests.len()?;
        self.requests.insert(&key, sample)
    }
}

impl MetricsStore {
    fn run(self, events: Receiver<Event>, dropped: &AtomicU64) -> io::Result<()> {
        let mut failure = None;
        for event in events {
            match event {
                Event::Sample(sample, identity) => {
                    if let Err(error) = self.write(|tx| tx.append(&sample, &identity)) {
                        dropped.fetch_add(1, Ordering::Relaxed);
                        failure.get_or_insert(error);
                    }
                }
                Event::Snapshot(reply) => {
                    let result = match &failure {
                        Some(error) => Err(io::Error::other(error.to_string())),
                        None => self.read().map_err(io::Error::other),
                    };
                    let _ = reply.send(result);
                }
                Event::Stop => break,
            }
        }
        self.close().map_err(io::Error::other)?;
        failure.map_or(Ok(()), |error| Err(io::Error::other(error)))
    }
}
