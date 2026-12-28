//! Keep request threads independent of the speed of the optional JSONL reader.

use super::{Result, ServerError};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Duration;
use tokspur_json::Json;

const RECORDS: usize = 128;
const BYTES: usize = 16 << 20;

#[derive(Default)]
struct Counters {
    bytes: AtomicUsize,
    dropped: AtomicU64,
}

pub(super) struct Telemetry {
    send: SyncSender<Vec<u8>>,
    counters: Arc<Counters>,
}

impl Telemetry {
    pub(super) fn record(&self, value: &Json) {
        if let Ok(mut line) = value.dump_limited(4 << 20) {
            line.push(b'\n');
            let size = line.len();
            let bytes = &self.counters.bytes;
            if bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    (used + size <= BYTES).then_some(used + size)
                })
                .is_ok()
            {
                if self.send.try_send(line).is_ok() {
                    return;
                }
                bytes.fetch_sub(size, Ordering::Relaxed);
            }
        }
        self.counters.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) struct Output {
    pub(super) records: Telemetry,
    end: SyncSender<Vec<u8>>,
    finished: Receiver<std::io::Result<()>>,
}

impl Output {
    pub(super) fn start(mut output: impl Write + Send + 'static) -> std::io::Result<Self> {
        let (send, lines) = sync_channel::<Vec<u8>>(RECORDS);
        let (end, terminal) = sync_channel::<Vec<u8>>(1);
        let (done, finished) = sync_channel(1);
        let counters = Arc::new(Counters::default());
        let records = Telemetry {
            send,
            counters: counters.clone(),
        };
        std::thread::Builder::new()
            .name("telemetry".into())
            .spawn(move || {
                let report_drops = |out: &mut dyn Write| {
                    let count = counters.dropped.swap(0, Ordering::Relaxed);
                    if count > 0 {
                        writeln!(out, r#"{{"event":"telemetry_dropped","records":{count}}}"#)?;
                    }
                    std::io::Result::Ok(())
                };
                let write = || {
                    for line in lines {
                        output.write_all(&line)?;
                        counters.bytes.fetch_sub(line.len(), Ordering::Relaxed);
                        report_drops(&mut output)?;
                    }
                    report_drops(&mut output)?;
                    if let Ok(last) = terminal.recv() {
                        output.write_all(&last)?;
                    }
                    output.flush()
                };
                drop(done.send(write()));
            })?;
        Ok(Self {
            records,
            end,
            finished,
        })
    }

    // Keep the end record behind every accepted line, even if the queue was full when shutdown began.
    pub(super) fn finish(self, end: &Json) -> Result<()> {
        let mut last = end.dump()?;
        last.push(b'\n');
        drop(self.end.send(last));
        drop(self.records);
        self.finished
            .recv_timeout(Duration::from_secs(2))
            .map_err(|_| ServerError::Refused("telemetry writer did not drain"))?
            .map_err(|source| ServerError::StateIo {
                reason: "telemetry write failed",
                source: Some(source),
            })
    }
}
