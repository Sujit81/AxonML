//! Asynchronous logger: one thread writes `training.jsonl` and the console.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::{Value, json};

pub struct Logger {
    sender: Sender<(String, Option<String>)>,
    worker: JoinHandle<std::io::Result<()>>,
    start: Instant,
}

impl Logger {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let mut file = File::options().write(true).create_new(true).open(path)?;
        let (sender, receiver) = channel::<(String, Option<String>)>();
        let worker = std::thread::spawn(move || {
            for (line, console) in receiver {
                // One write per event, so a killed run keeps whole lines.
                file.write_all(line.as_bytes())?;
                if let Some(message) = console {
                    println!("{message}");
                }
            }
            file.sync_all()
        });
        Ok(Self {
            sender,
            worker,
            start: Instant::now(),
        })
    }

    /// `data` must be a JSON object; `event` and `t_seconds` are added.
    pub fn event(&self, event: &str, mut data: Value, console: Option<String>) {
        data["event"] = json!(event);
        data["t_seconds"] = json!(self.start.elapsed().as_secs_f64());
        // A send fails only after a write error, which `finish` reports.
        let _ = self.sender.send((format!("{data}\n"), console));
    }

    pub fn finish(self) -> Result<(), String> {
        drop(self.sender);
        self.worker
            .join()
            .map_err(|_| "logger thread panicked".to_string())?
            .map_err(|e| format!("writing the run log: {e}"))
    }
}
