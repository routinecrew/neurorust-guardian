//! guardian-audit — GDPR-compliant audit logging system.
//!
//! Logs anonymization events with data minimization:
//! coordinates only, never raw images.

use anyhow::Result;
use chrono::Utc;
use guardian_core::contracts::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Audit log entry — data minimization by design.
/// Contains coordinates and metadata only, never raw image data.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditEntry {
    pub timestamp: String,
    pub device_id: String,
    pub action: AuditAction,
    pub sequence: u64,
    pub detection_count: usize,
    /// Bounding boxes only — no pixel data
    pub detection_coords: Vec<AuditDetection>,
    pub anonymization_level: u8,
    pub signed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chain_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_subject_request_id: Option<String>,
}

/// Minimal detection info for audit (no pixel data).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditDetection {
    pub label: String,
    pub confidence: f32,
    /// Normalized coordinates only
    pub bbox: [f32; 4],
}

/// Audit action types.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum AuditAction {
    FrameAnonymized,
    DetectionFailed,
    FailSafeActivated,
    ChainReset,
    PolicyChanged,
    DataSubjectAccess,
    DataSubjectDeletion,
    SystemStart,
    SystemStop,
}

/// JSONL-based audit logger with automatic rotation.
pub struct AuditLogger {
    log_dir: PathBuf,
    device_id: String,
    retention_days: u32,
    writer: Mutex<AuditWriter>,
}

struct AuditWriter {
    current_file: Option<std::fs::File>,
    current_date: String,
    log_dir: PathBuf,
}

impl AuditWriter {
    fn ensure_file(&mut self) -> Result<&mut std::fs::File> {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        if self.current_date != today || self.current_file.is_none() {
            let path = self.log_dir.join(format!("audit_{}.jsonl", today));
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?;
            self.current_file = Some(file);
            self.current_date = today;
        }
        Ok(self.current_file.as_mut().unwrap())
    }
}

impl AuditLogger {
    /// Create a new audit logger.
    pub fn new(log_dir: impl AsRef<Path>, device_id: &str, retention_days: u32) -> Result<Self> {
        let dir = log_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;

        Ok(Self {
            log_dir: dir.clone(),
            device_id: device_id.to_string(),
            retention_days,
            writer: Mutex::new(AuditWriter {
                current_file: None,
                current_date: String::new(),
                log_dir: dir,
            }),
        })
    }

    /// Log a frame anonymization event.
    pub fn log_frame(
        &self,
        frame: &ProcessedFrame,
    ) -> Result<()> {
        let detection_coords: Vec<AuditDetection> = frame
            .detections
            .iter()
            .map(|d| AuditDetection {
                label: d.label.clone(),
                confidence: d.confidence,
                bbox: [d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height],
            })
            .collect();

        let chain_status = frame.signature.as_ref().map(|sig| match &sig.chain_status {
            ChainStatus::Normal => "normal".to_string(),
            ChainStatus::ChainReset { reason, .. } => format!("reset:{:?}", reason),
        });

        let entry = AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            device_id: self.device_id.clone(),
            action: AuditAction::FrameAnonymized,
            sequence: frame.sequence,
            detection_count: frame.detections.len(),
            detection_coords,
            anonymization_level: frame.anonymization_level as u8,
            signed: frame.signature.is_some(),
            chain_status,
            data_subject_request_id: None,
        };

        self.write_entry(&entry)
    }

    /// Log a custom audit action.
    pub fn log_action(&self, action: AuditAction, details: &str) -> Result<()> {
        let entry = AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            device_id: self.device_id.clone(),
            action,
            sequence: 0,
            detection_count: 0,
            detection_coords: vec![],
            anonymization_level: 0,
            signed: false,
            chain_status: None,
            data_subject_request_id: if details.is_empty() {
                None
            } else {
                Some(details.to_string())
            },
        };

        self.write_entry(&entry)
    }

    /// Log a data subject access request (GDPR Article 15).
    pub fn log_data_subject_access(&self, request_id: &str) -> Result<()> {
        let entry = AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            device_id: self.device_id.clone(),
            action: AuditAction::DataSubjectAccess,
            sequence: 0,
            detection_count: 0,
            detection_coords: vec![],
            anonymization_level: 0,
            signed: false,
            chain_status: None,
            data_subject_request_id: Some(request_id.to_string()),
        };

        self.write_entry(&entry)
    }

    fn write_entry(&self, entry: &AuditEntry) -> Result<()> {
        let json = serde_json::to_string(entry)?;
        let mut writer = self.writer.lock().unwrap();
        let file = writer.ensure_file()?;
        use std::io::Write;
        writeln!(file, "{}", json)?;
        file.sync_data()?;
        Ok(())
    }

    /// Clean up audit logs older than retention_days.
    pub fn cleanup_old_logs(&self) -> Result<usize> {
        let cutoff = Utc::now() - chrono::Duration::days(self.retention_days as i64);
        let cutoff_str = cutoff.format("%Y-%m-%d").to_string();
        let mut removed = 0;

        for entry in std::fs::read_dir(&self.log_dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("audit_") && name.ends_with(".jsonl") {
                let date_part = name
                    .strip_prefix("audit_")
                    .and_then(|s| s.strip_suffix(".jsonl"))
                    .unwrap_or("");
                if date_part < cutoff_str.as_str() {
                    std::fs::remove_file(entry.path())?;
                    removed += 1;
                    debug!(file = %name, "removed old audit log");
                }
            }
        }

        if removed > 0 {
            info!(removed, "cleaned up old audit logs");
        }
        Ok(removed)
    }
}

/// Background audit log subscriber that listens to the event bus.
pub async fn audit_event_listener(
    mut event_rx: broadcast::Receiver<GuardianEvent>,
    logger: std::sync::Arc<AuditLogger>,
) {
    loop {
        match event_rx.recv().await {
            Ok(event) => {
                let action = match &event {
                    GuardianEvent::ChainReset { .. } => Some(AuditAction::ChainReset),
                    GuardianEvent::PolicyChanged { .. } => Some(AuditAction::PolicyChanged),
                    GuardianEvent::AccuracyWarning { .. } => {
                        Some(AuditAction::DetectionFailed)
                    }
                    _ => None,
                };
                if let Some(action) = action {
                    if let Err(e) = logger.log_action(action, &format!("{:?}", event)) {
                        warn!(error = %e, "failed to write audit log");
                    }
                }
            }
            Err(broadcast::error::RecvError::Lagged(n)) => {
                warn!(missed = n, "audit listener lagged");
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn test_frame() -> ProcessedFrame {
        ProcessedFrame {
            masked_payload: vec![0u8; 100],
            detections: vec![Detection {
                label: "face".to_string(),
                confidence: 0.95,
                bbox: BoundingBox {
                    x: 0.1,
                    y: 0.2,
                    width: 0.3,
                    height: 0.4,
                },
                track_id: Some(1),
            }],
            anonymization_level: AnonymizationLevel::Level2StrongMosaic,
            signature: None,
            sequence: 42,
            timestamp_ms: 1234567890,
        }
    }

    #[test]
    fn test_audit_log_writes() {
        let dir = TempDir::new().unwrap();
        let logger = AuditLogger::new(dir.path(), "test-device", 30).unwrap();

        logger.log_frame(&test_frame()).unwrap();
        logger
            .log_action(AuditAction::SystemStart, "")
            .unwrap();

        // Read the log file
        let files: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(files.len(), 1);

        let content = std::fs::read_to_string(files[0].path()).unwrap();
        let lines: Vec<&str> = content.trim().split('\n').collect();
        assert_eq!(lines.len(), 2);

        // Verify first entry is valid JSON
        let entry: AuditEntry = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(entry.device_id, "test-device");
        assert_eq!(entry.detection_count, 1);
        assert_eq!(entry.sequence, 42);
    }

    #[test]
    fn test_audit_data_minimization() {
        let dir = TempDir::new().unwrap();
        let logger = AuditLogger::new(dir.path(), "test", 30).unwrap();

        logger.log_frame(&test_frame()).unwrap();

        let files: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        let content = std::fs::read_to_string(files[0].path()).unwrap();

        // Verify no raw pixel data in log
        assert!(!content.contains("masked_payload"));
        // Verify only coordinates are logged
        assert!(content.contains("bbox"));
    }
}
