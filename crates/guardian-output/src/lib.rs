//! guardian-output — Output sink management.
//!
//! Provides OutputSink implementations for writing processed frames
//! to files, directories, and other destinations.

use anyhow::Result;
use async_trait::async_trait;
use guardian_core::contracts::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tracing::{debug, info};

/// Writes processed frames to individual files in a directory.
pub struct FileOutputSink {
    output_dir: PathBuf,
    prefix: String,
    counter: AtomicU64,
}

impl FileOutputSink {
    /// Create a file output sink writing to the given directory.
    pub fn new(output_dir: impl AsRef<Path>, prefix: &str) -> Result<Self> {
        let dir = output_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            output_dir: dir,
            prefix: prefix.to_string(),
            counter: AtomicU64::new(0),
        })
    }
}

#[async_trait]
impl OutputSink for FileOutputSink {
    async fn write(&self, frame: &ProcessedFrame) -> Result<()> {
        let idx = self.counter.fetch_add(1, Ordering::SeqCst);
        let filename = format!("{}_{:06}.jpg", self.prefix, idx);
        let path = self.output_dir.join(&filename);

        tokio::fs::write(&path, &frame.masked_payload).await?;

        // Write signature sidecar if present
        if let Some(ref sig) = frame.signature {
            let sig_path = self.output_dir.join(format!("{}_{:06}.sig.json", self.prefix, idx));
            let sig_json = serde_json::to_string_pretty(sig)?;
            tokio::fs::write(&sig_path, sig_json).await?;
        }

        debug!(
            path = %path.display(),
            detections = frame.detections.len(),
            "frame written"
        );
        Ok(())
    }

    fn name(&self) -> &str {
        "file-output"
    }

    async fn stop(&self) -> Result<()> {
        info!(
            frames = self.counter.load(Ordering::SeqCst),
            "file output stopped"
        );
        Ok(())
    }
}

/// Writes a single processed frame to a specific output path.
pub struct SingleFileOutputSink {
    path: PathBuf,
    written: std::sync::atomic::AtomicBool,
}

impl SingleFileOutputSink {
    /// Create a single-file output sink.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            written: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl OutputSink for SingleFileOutputSink {
    async fn write(&self, frame: &ProcessedFrame) -> Result<()> {
        if self.written.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Ok(()); // Already written
        }

        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        tokio::fs::write(&self.path, &frame.masked_payload).await?;
        info!(path = %self.path.display(), "output written");
        Ok(())
    }

    fn name(&self) -> &str {
        "single-file-output"
    }

    async fn stop(&self) -> Result<()> {
        Ok(())
    }
}

/// Logs frame metadata without writing image data.
/// Useful for debugging and dry-run modes.
pub struct LogOutputSink;

#[async_trait]
impl OutputSink for LogOutputSink {
    async fn write(&self, frame: &ProcessedFrame) -> Result<()> {
        info!(
            sequence = frame.sequence,
            timestamp = frame.timestamp_ms,
            detections = frame.detections.len(),
            level = ?frame.anonymization_level,
            signed = frame.signature.is_some(),
            payload_bytes = frame.masked_payload.len(),
            "frame processed"
        );
        Ok(())
    }

    fn name(&self) -> &str {
        "log-output"
    }

    async fn stop(&self) -> Result<()> {
        Ok(())
    }
}

/// Factory function to create output sinks from config.
pub fn create_output_sinks(config: &OutputConfig) -> Result<Vec<std::sync::Arc<dyn OutputSink>>> {
    let mut sinks: Vec<std::sync::Arc<dyn OutputSink>> = Vec::new();

    for sink_config in &config.sinks {
        match sink_config.sink_type.as_str() {
            "file" => {
                if let Some(ref path) = sink_config.path {
                    let p = Path::new(path);
                    if path.ends_with('/') || p.is_dir() {
                        sinks.push(std::sync::Arc::new(FileOutputSink::new(p, "frame")?));
                    } else {
                        sinks.push(std::sync::Arc::new(SingleFileOutputSink::new(p)));
                    }
                }
            }
            "log" => {
                sinks.push(std::sync::Arc::new(LogOutputSink));
            }
            other => {
                tracing::warn!(sink_type = other, "unsupported output sink type, skipping");
            }
        }
    }

    Ok(sinks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn test_processed_frame() -> ProcessedFrame {
        ProcessedFrame {
            masked_payload: vec![0xFF, 0xD8, 0xFF, 0xE0], // JPEG header stub
            detections: vec![Detection {
                label: "face".to_string(),
                confidence: 0.9,
                bbox: BoundingBox {
                    x: 0.1,
                    y: 0.1,
                    width: 0.3,
                    height: 0.3,
                },
                track_id: Some(1),
            }],
            anonymization_level: AnonymizationLevel::Level1GaussianBlur,
            signature: None,
            sequence: 0,
            timestamp_ms: 1234567890,
        }
    }

    #[tokio::test]
    async fn test_file_output_writes() {
        let dir = TempDir::new().unwrap();
        let sink = FileOutputSink::new(dir.path(), "test").unwrap();

        let frame = test_processed_frame();
        sink.write(&frame).await.unwrap();

        let files: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(files.len(), 1);
    }

    #[tokio::test]
    async fn test_single_file_output() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("output.jpg");
        let sink = SingleFileOutputSink::new(&path);

        let frame = test_processed_frame();
        sink.write(&frame).await.unwrap();

        assert!(path.exists());
        let data = std::fs::read(&path).unwrap();
        assert_eq!(data, frame.masked_payload);
    }

    #[tokio::test]
    async fn test_log_output_no_crash() {
        let sink = LogOutputSink;
        let frame = test_processed_frame();
        sink.write(&frame).await.unwrap();
    }
}
