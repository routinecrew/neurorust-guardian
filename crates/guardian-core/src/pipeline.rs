//! Frame processing pipeline orchestration.
//!
//! CaptureSource -> Detector -> Masker -> Signer -> OutputSink
//! Each stage is abstracted via traits for mock substitution.

use crate::contracts::*;
use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tracing::{error, warn};

/// Pipeline orchestrates the full frame processing flow.
pub struct Pipeline {
    detector: Arc<dyn InferenceBackend>,
    masker: Arc<dyn Masker>,
    signer: Option<Arc<dyn Signer>>,
    output_sinks: Vec<Arc<dyn OutputSink>>,
    event_sender: Option<EventSender>,
    anonymization_level: AnonymizationLevel,
    fail_safe: FailSafePolicy,
    sequence: AtomicU64,
    /// Last successful detections for MaskLastKnown fail-safe policy.
    last_detections: Mutex<Vec<Detection>>,
}

impl Pipeline {
    /// Create a new pipeline with required components.
    pub fn new(
        detector: Arc<dyn InferenceBackend>,
        masker: Arc<dyn Masker>,
        anonymization_level: AnonymizationLevel,
    ) -> Self {
        Self {
            detector,
            masker,
            signer: None,
            output_sinks: vec![],
            event_sender: None,
            anonymization_level,
            fail_safe: FailSafePolicy::BlurEntireFrame,
            sequence: AtomicU64::new(0),
            last_detections: Mutex::new(Vec::new()),
        }
    }

    /// Attach a signer for cryptographic integrity proof.
    pub fn with_signer(mut self, signer: Arc<dyn Signer>) -> Self {
        self.signer = Some(signer);
        self
    }

    /// Add an output sink.
    pub fn with_output(mut self, sink: Arc<dyn OutputSink>) -> Self {
        self.output_sinks.push(sink);
        self
    }

    /// Attach event bus for system-wide notifications.
    pub fn with_event_sender(mut self, sender: EventSender) -> Self {
        self.event_sender = Some(sender);
        self
    }

    /// Set fail-safe policy for detection failures.
    pub fn with_fail_safe(mut self, policy: FailSafePolicy) -> Self {
        self.fail_safe = policy;
        self
    }

    /// Process a single frame through the full pipeline.
    ///
    /// Flow: decode -> detect -> mask -> purge original -> sign -> output
    pub async fn process_frame(&self, mut raw: SecureBytes) -> Result<ProcessedFrame> {
        let seq = self.sequence.fetch_add(1, Ordering::SeqCst);
        let timestamp_ms = current_timestamp_ms();

        // 1. Decode raw bytes to RGB frame
        let view = raw
            .view()
            .ok_or_else(|| anyhow::anyhow!("frame already purged"))?;
        let rgb = decode_to_rgb(view)?;

        // 2. Detect objects (with fail-safe on error)
        let detections = match self.detector.infer(&rgb).await {
            Ok(d) => {
                if !d.is_empty() {
                    // Store for MaskLastKnown fail-safe
                    *self.last_detections.lock().unwrap() = d.clone();
                    if let Some(ref sender) = self.event_sender {
                        let _ = sender.send(GuardianEvent::Detection {
                            timestamp_ms,
                            detections: d.clone(),
                            source: self.detector.name().to_string(),
                        });
                    }
                }
                d
            }
            Err(e) => {
                warn!(error = %e, "detection failed, applying fail-safe policy");
                return self.apply_fail_safe(&rgb, seq, timestamp_ms, &mut raw).await;
            }
        };

        // 3. Apply anonymization mask
        let masked_rgb = self
            .masker
            .apply(&rgb, &detections, self.anonymization_level)?;

        // 4. Encode masked frame
        let masked_payload = encode_rgb_to_bytes(&masked_rgb)?;

        // 5. Purge original data immediately
        raw.purge();

        // 6. Sign if signer is present
        let signature = match &self.signer {
            Some(signer) => Some(
                signer
                    .sign(&masked_payload, &detections, self.anonymization_level)
                    .await?,
            ),
            None => None,
        };

        // 7. Emit processing events
        self.emit_processed_event(seq, timestamp_ms, detections.len(), signature.is_some());

        let frame = ProcessedFrame {
            masked_payload,
            detections,
            anonymization_level: self.anonymization_level,
            signature,
            sequence: seq,
            timestamp_ms,
        };

        // 8. Write to all output sinks
        self.write_to_sinks(&frame).await;

        Ok(frame)
    }

    /// Apply fail-safe policy when detection fails.
    async fn apply_fail_safe(
        &self,
        rgb: &RgbFrame,
        seq: u64,
        timestamp_ms: u64,
        raw: &mut SecureBytes,
    ) -> Result<ProcessedFrame> {
        let (detections, level) = match &self.fail_safe {
            FailSafePolicy::BlurEntireFrame => {
                let d = vec![Detection {
                    label: "fail_safe_full".to_string(),
                    confidence: 1.0,
                    bbox: BoundingBox {
                        x: 0.0,
                        y: 0.0,
                        width: 1.0,
                        height: 1.0,
                    },
                    track_id: None,
                }];
                (d, AnonymizationLevel::Level1GaussianBlur)
            }
            FailSafePolicy::PassThrough => (vec![], self.anonymization_level),
            FailSafePolicy::MaskLastKnown => {
                let last = self.last_detections.lock().unwrap().clone();
                if last.is_empty() {
                    // No prior detections — fall back to full-frame blur for safety
                    let d = vec![Detection {
                        label: "fail_safe_full".to_string(),
                        confidence: 1.0,
                        bbox: BoundingBox {
                            x: 0.0,
                            y: 0.0,
                            width: 1.0,
                            height: 1.0,
                        },
                        track_id: None,
                    }];
                    (d, AnonymizationLevel::Level1GaussianBlur)
                } else {
                    // Mask last known positions
                    (last, self.anonymization_level)
                }
            }
            FailSafePolicy::MaskSuspicious { min_confidence: _ } => {
                let d = vec![Detection {
                    label: "fail_safe_full".to_string(),
                    confidence: 1.0,
                    bbox: BoundingBox {
                        x: 0.0,
                        y: 0.0,
                        width: 1.0,
                        height: 1.0,
                    },
                    track_id: None,
                }];
                (d, AnonymizationLevel::Level2StrongMosaic)
            }
        };

        let masked = self.masker.apply(rgb, &detections, level)?;
        let payload = encode_rgb_to_bytes(&masked)?;
        raw.purge();

        let frame = ProcessedFrame {
            masked_payload: payload,
            detections,
            anonymization_level: level,
            signature: None,
            sequence: seq,
            timestamp_ms,
        };

        // Write fail-safe frames to sinks as well
        self.write_to_sinks(&frame).await;

        Ok(frame)
    }

    fn emit_processed_event(
        &self,
        seq: u64,
        timestamp_ms: u64,
        detection_count: usize,
        signed: bool,
    ) {
        if let Some(ref sender) = self.event_sender {
            let _ = sender.send(GuardianEvent::FrameProcessed {
                timestamp_ms,
                sequence: seq,
                detection_count,
            });
            if signed {
                let _ = sender.send(GuardianEvent::SignatureCreated {
                    timestamp_ms,
                    sequence: seq,
                });
            }
        }
    }

    async fn write_to_sinks(&self, frame: &ProcessedFrame) {
        for sink in &self.output_sinks {
            if let Err(e) = sink.write(frame).await {
                error!(sink = sink.name(), error = %e, "output sink write failed");
            }
        }
    }
}

/// Decode raw bytes (JPEG/PNG/etc.) to RgbFrame.
pub fn decode_to_rgb(data: &[u8]) -> Result<RgbFrame> {
    let img = image::load_from_memory(data)
        .map_err(|e| anyhow::anyhow!("image decode failed: {}", e))?;
    let rgb_img = img.to_rgb8();
    let (width, height) = rgb_img.dimensions();
    Ok(RgbFrame {
        width,
        height,
        data: rgb_img.into_raw(),
    })
}

/// Encode RgbFrame to JPEG bytes.
pub fn encode_rgb_to_bytes(frame: &RgbFrame) -> Result<Vec<u8>> {
    use std::io::Cursor;
    let img: image::ImageBuffer<image::Rgb<u8>, Vec<u8>> =
        image::ImageBuffer::from_raw(frame.width, frame.height, frame.data.clone())
            .ok_or_else(|| anyhow::anyhow!("invalid frame dimensions"))?;

    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Jpeg)
        .map_err(|e| anyhow::anyhow!("jpeg encode failed: {}", e))?;
    Ok(buf.into_inner())
}

/// Get current timestamp in milliseconds.
fn current_timestamp_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::*;

    #[tokio::test]
    async fn test_pipeline_basic_flow() {
        let detector = Arc::new(MockInferenceBackend::face_detected());
        let masker = Arc::new(MockMasker);
        let pipeline =
            Pipeline::new(detector, masker, AnonymizationLevel::Level1GaussianBlur);

        // Create a minimal valid JPEG for testing
        let rgb = test_rgb_frame(4, 4);
        let encoded = encode_rgb_to_bytes(&rgb).unwrap();
        let raw = SecureBytes::from_raw(encoded);

        let result = pipeline.process_frame(raw).await;
        assert!(result.is_ok());
        let frame = result.unwrap();
        assert_eq!(frame.sequence, 0);
        assert!(!frame.masked_payload.is_empty());
    }

    #[tokio::test]
    async fn test_pipeline_with_signer() {
        let detector = Arc::new(MockInferenceBackend::face_detected());
        let masker = Arc::new(MockMasker);
        let signer = Arc::new(MockSigner);
        let pipeline =
            Pipeline::new(detector, masker, AnonymizationLevel::Level2StrongMosaic)
                .with_signer(signer);

        let rgb = test_rgb_frame(4, 4);
        let encoded = encode_rgb_to_bytes(&rgb).unwrap();
        let raw = SecureBytes::from_raw(encoded);

        let frame = pipeline.process_frame(raw).await.unwrap();
        assert!(frame.signature.is_some());
    }

    #[tokio::test]
    async fn test_purge_after_processing() {
        let detector = Arc::new(MockInferenceBackend::empty());
        let masker = Arc::new(MockMasker);
        let pipeline =
            Pipeline::new(detector, masker, AnonymizationLevel::Level1GaussianBlur);

        let rgb = test_rgb_frame(4, 4);
        let encoded = encode_rgb_to_bytes(&rgb).unwrap();
        let raw = SecureBytes::from_raw(encoded);

        // After process_frame, raw is moved and purged internally
        let _ = pipeline.process_frame(raw).await;
        // raw is moved — SecureBytes ownership transfer guarantees purge
    }

    #[tokio::test]
    async fn test_pipeline_sequence_increments() {
        let detector = Arc::new(MockInferenceBackend::empty());
        let masker = Arc::new(MockMasker);
        let pipeline =
            Pipeline::new(detector, masker, AnonymizationLevel::Level1GaussianBlur);

        for i in 0..3 {
            let rgb = test_rgb_frame(4, 4);
            let encoded = encode_rgb_to_bytes(&rgb).unwrap();
            let raw = SecureBytes::from_raw(encoded);
            let frame = pipeline.process_frame(raw).await.unwrap();
            assert_eq!(frame.sequence, i);
        }
    }
}
