//! lmcpp process output
//! ====================
//!
//! [`OutputTail`] drains a child pipe on a background thread so the child
//! can continue writing while the caller waits.

#[cfg(unix)]
use std::os::fd::AsFd;
#[cfg(windows)]
use std::os::windows::io::AsHandle;
use std::{
    fs::File,
    io::{ErrorKind, Read, Write},
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Retains the last 8 KiB of output for diagnostics.
#[derive(Debug)]
pub struct OutputTail {
    tail: Arc<Mutex<Vec<u8>>>,
    reader: JoinHandle<()>,
}

impl OutputTail {
    const MAX_BYTES: usize = 8 * 1024;

    /// Forward output to stderr when available and retain the tail.
    /// Panics if the reader thread cannot start.
    pub fn follow(output: impl Read + Send + 'static) -> Self {
        Self::try_follow(output).expect("start output reader")
    }

    pub(in crate::server::process) fn try_follow(
        output: impl Read + Send + 'static,
    ) -> std::io::Result<Self> {
        // Not `Stderr`, because the caller may hold its lock while waiting for the program.
        #[cfg(unix)]
        let stderr = std::io::stderr().as_fd().try_clone_to_owned();
        #[cfg(windows)]
        let stderr = std::io::stderr().as_handle().try_clone_to_owned();
        Self::read(output, stderr.ok().map(File::from))
    }

    /// Retain the tail without forwarding output to stderr.
    /// Panics if the reader thread cannot start.
    pub fn capture(output: impl Read + Send + 'static) -> Self {
        Self::read(output, None).expect("start output reader")
    }

    fn read(
        mut output: impl Read + Send + 'static,
        mut stderr: Option<File>,
    ) -> std::io::Result<Self> {
        let tail = Arc::new(Mutex::new(Vec::new()));
        let kept = tail.clone();
        let reader = std::thread::Builder::new().spawn(move || {
            let mut buffer = [0; 4096];
            loop {
                let chunk = match output.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(n) => &buffer[..n],
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                };
                // Go on reading if this fails, or the program would block.
                if let Some(stderr) = &mut stderr {
                    let _ = stderr.write_all(chunk);
                }
                let mut tail = kept.lock().unwrap();
                tail.extend_from_slice(chunk);
                let excess = tail.len().saturating_sub(Self::MAX_BYTES);
                tail.drain(..excess);
            }
        })?;
        Ok(Self { tail, reader })
    }

    /// Return the tail without color codes. Call after exit. If another
    /// process holds the pipe open, the reader gets up to a second to finish.
    pub fn last_lines(&self) -> String {
        // Another program can hold the pipe open, so don't wait for long.
        let deadline = Instant::now() + Duration::from_secs(1);
        while !self.reader.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let tail = self.tail.lock().unwrap();
        let text = String::from_utf8_lossy(&tail);
        // If the beginning is gone, the first line is cut.
        let lines = match text.split_once('\n') {
            Some((_, whole_lines)) if tail.len() == Self::MAX_BYTES => whole_lines,
            _ => &*text,
        };
        let mut parts = lines.split("\x1b[");
        let mut plain = parts.next().unwrap_or_default().to_owned();
        for part in parts {
            // e.g. `1;31m`
            let code_end = part.trim_start_matches(|c: char| c.is_ascii_digit() || c == ';');
            plain.extend(code_end.chars().skip(1));
        }
        plain.trim_end().to_owned()
    }
}
