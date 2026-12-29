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

use holobase::{database, record_table};

use super::RequestMetrics;

/// A bounded queue and one background writer shared by all clones.
///
/// The last handle waits for pending writes on drop. Keep a handle until the
/// servers and streams have been dropped, then call [`Self::close`] to see errors.
#[derive(Debug, Clone)]
pub struct RequestLog {
    writer: Arc<Writer>,
    pub(super) model_label: Option<String>,
}

impl RequestLog {
    /// Open or create a log in an existing directory on a local filesystem.
    /// Other processes can open the same file. Writes commit in sequence.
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
        })
    }

    /// Label this handle and its future clones. The label is exported verbatim.
    /// Model filenames are never captured automatically.
    #[must_use]
    pub fn with_model_label(mut self, label: impl Into<String>) -> Self {
        self.model_label = Some(label.into());
        self
    }

    pub(super) fn record(&self, sample: RequestMetrics) {
        if self
            .writer
            .queue
            .try_send(Event::Sample(Box::new(sample)))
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
    pub fn for_each(
        &self,
        mut visit: impl FnMut(RequestMetrics) -> io::Result<()>,
    ) -> io::Result<u64> {
        let snapshot = self.snapshot()?;
        let mut count = 0;
        for row in snapshot.requests.range(..).map_err(io::Error::other)? {
            let (_, sample) = row.map_err(io::Error::other)?;
            visit(sample.to_owned())?;
            count += 1;
        }
        Ok(count)
    }

    /// Write the whole snapshot as JSON Lines. Each export includes earlier records.
    pub fn export_jsonl(&self, mut writer: impl Write) -> io::Result<u64> {
        let count = self.for_each(|sample| {
            serde_json::to_writer(&mut writer, &sample)?;
            writer.write_all(b"\n")
        })?;
        writer.flush()?;
        Ok(count)
    }

    /// Consume this handle. Returns [`io::ErrorKind::WouldBlock`] if clones remain.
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
    Sample(Box<RequestMetrics>),
    Snapshot(Sender<io::Result<MetricsStoreRead>>),
    Stop,
}

record_table!(u64, RequestMetrics, Requests, 1);
database! {
    MetricsStore<1> {
        requests: Requests<1>,
    }
}

impl MetricsStore {
    fn run(self, events: Receiver<Event>, dropped: &AtomicU64) -> io::Result<()> {
        let mut failure = None;
        for event in events {
            match event {
                Event::Sample(sample) => {
                    // This table is append-only. Allocate the key under the cross-process write lock.
                    if let Err(error) = self.write(|tx| {
                        let key = tx.requests.len()?;
                        tx.requests.insert(&key, &sample)
                    }) {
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
