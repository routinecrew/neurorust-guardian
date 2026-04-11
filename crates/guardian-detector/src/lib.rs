//! guardian-detector — Object detection + tracking.
//!
//! Provides InferenceBackend implementations, DetectionTracker for
//! temporal smoothing, and AccuracyMonitor for self-validation.
//!
//! ## Feature flags
//! - `ort` — ONNX Runtime backend (CPU + CUDA)

use anyhow::Result;
use async_trait::async_trait;
use guardian_core::contracts::*;
use std::collections::HashMap;
use tracing::{info, warn};

pub mod yunet;
pub mod backend;

#[cfg(feature = "ort")]
pub mod ort_backend;

pub use backend::create_detector;

// ============================================================
// Stub Detector — compiles without ML runtime
// ============================================================

/// Stub detector that returns empty detections.
/// Used when no ML model/runtime is available.
pub struct StubDetector {
    backend_name: String,
}

impl StubDetector {
    pub fn new(name: &str) -> Self {
        Self {
            backend_name: name.to_string(),
        }
    }
}

#[async_trait]
impl InferenceBackend for StubDetector {
    async fn infer(&self, _frame: &RgbFrame) -> Result<Vec<Detection>> {
        Ok(vec![])
    }

    fn name(&self) -> &str {
        &self.backend_name
    }
}

// ============================================================
// Detection Tracker — IoU-based temporal smoothing
// ============================================================

/// Tracked object state.
#[derive(Clone, Debug)]
struct TrackedObject {
    detection: Detection,
    age: u32,
    confirmed_frames: u32,
    missing_frames: u32,
}

/// IoU-based detection tracker with confirmation and fail-safe.
///
/// Smooths detections across frames to prevent flickering.
/// Objects must be detected for `confirmation_frames` consecutive frames
/// before being reported.
pub struct DetectionTracker {
    tracks: HashMap<u64, TrackedObject>,
    next_id: u64,
    /// Minimum consecutive detections before confirming a track.
    confirmation_frames: u32,
    /// Maximum frames without detection before removing a track.
    max_missing: u32,
    /// IoU threshold for matching detections to tracks.
    iou_threshold: f32,
}

impl DetectionTracker {
    /// Create a new tracker.
    pub fn new(confirmation_frames: u32, max_missing: u32, iou_threshold: f32) -> Self {
        Self {
            tracks: HashMap::new(),
            next_id: 1,
            confirmation_frames,
            max_missing,
            iou_threshold,
        }
    }

    /// Create a tracker with default parameters.
    pub fn default_tracker() -> Self {
        Self::new(2, 5, 0.3)
    }

    /// Update tracker with new frame detections.
    /// Returns confirmed detections with stable track IDs.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<Detection> {
        // 1. Match new detections to existing tracks
        let mut matched_tracks: HashMap<u64, Detection> = HashMap::new();
        let mut unmatched_detections: Vec<Detection> = Vec::new();

        for det in detections {
            let mut best_track_id: Option<u64> = None;
            let mut best_iou: f32 = self.iou_threshold;

            for (id, track) in &self.tracks {
                if matched_tracks.contains_key(id) {
                    continue;
                }
                let iou = compute_iou(&det.bbox, &track.detection.bbox);
                if iou > best_iou {
                    best_iou = iou;
                    best_track_id = Some(*id);
                }
            }

            if let Some(tid) = best_track_id {
                let mut updated = det.clone();
                updated.track_id = Some(tid);
                matched_tracks.insert(tid, updated);
            } else {
                unmatched_detections.push(det.clone());
            }
        }

        // 2. Update matched tracks
        for (id, det) in &matched_tracks {
            if let Some(track) = self.tracks.get_mut(id) {
                track.detection = det.clone();
                track.age += 1;
                track.confirmed_frames += 1;
                track.missing_frames = 0;
            }
        }

        // 3. Increment missing counter for unmatched tracks
        let track_ids: Vec<u64> = self.tracks.keys().copied().collect();
        for id in &track_ids {
            if !matched_tracks.contains_key(id) {
                if let Some(track) = self.tracks.get_mut(id) {
                    track.missing_frames += 1;
                }
            }
        }

        // 4. Remove expired tracks
        self.tracks
            .retain(|_, track| track.missing_frames <= self.max_missing);

        // 5. Create new tracks for unmatched detections
        for mut det in unmatched_detections {
            let id = self.next_id;
            self.next_id += 1;
            det.track_id = Some(id);
            self.tracks.insert(
                id,
                TrackedObject {
                    detection: det,
                    age: 1,
                    confirmed_frames: 1,
                    missing_frames: 0,
                },
            );
        }

        // 6. Return only confirmed tracks
        self.tracks
            .values()
            .filter(|t| t.confirmed_frames >= self.confirmation_frames)
            .map(|t| t.detection.clone())
            .collect()
    }

    /// Get the number of active tracks.
    pub fn active_count(&self) -> usize {
        self.tracks.len()
    }
}

/// Compute Intersection over Union between two bounding boxes.
pub fn compute_iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let x_overlap = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let y_overlap = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);

    if x_overlap <= 0.0 || y_overlap <= 0.0 {
        return 0.0;
    }

    let intersection = x_overlap * y_overlap;
    let area_a = a.width * a.height;
    let area_b = b.width * b.height;
    let union = area_a + area_b - intersection;

    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// Apply Non-Maximum Suppression to remove overlapping detections.
pub fn non_maximum_suppression(
    detections: &mut Vec<Detection>,
    iou_threshold: f32,
) {
    // Sort by confidence descending
    detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap_or(std::cmp::Ordering::Equal));

    let mut keep = vec![true; detections.len()];

    for i in 0..detections.len() {
        if !keep[i] {
            continue;
        }
        for j in (i + 1)..detections.len() {
            if !keep[j] {
                continue;
            }
            if detections[i].label == detections[j].label {
                let iou = compute_iou(&detections[i].bbox, &detections[j].bbox);
                if iou > iou_threshold {
                    keep[j] = false;
                }
            }
        }
    }

    let mut idx = 0;
    detections.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

// ============================================================
// AccuracyMonitor — periodic self-validation
// ============================================================

/// Ground truth sample for accuracy validation.
pub struct GroundTruthSample {
    pub frame: RgbFrame,
    pub expected_detections: Vec<Detection>,
}

/// Result of an accuracy check.
#[derive(Debug)]
pub enum AccuracyResult {
    Passed {
        recall: f32,
        precision: f32,
    },
    BelowThreshold {
        actual_recall: f32,
        required_recall: f32,
    },
}

/// Periodically validates detector accuracy against benchmark images.
pub struct AccuracyMonitor {
    samples: Vec<GroundTruthSample>,
    min_recall: f32,
    iou_match_threshold: f32,
}

impl AccuracyMonitor {
    /// Create a new accuracy monitor.
    pub fn new(samples: Vec<GroundTruthSample>, min_recall: f32) -> Self {
        Self {
            samples,
            min_recall,
            iou_match_threshold: 0.5,
        }
    }

    /// Run accuracy check against a detector.
    pub async fn check(&self, detector: &dyn InferenceBackend) -> Result<AccuracyResult> {
        if self.samples.is_empty() {
            return Ok(AccuracyResult::Passed {
                recall: 1.0,
                precision: 1.0,
            });
        }

        let mut total_expected = 0usize;
        let mut total_detected = 0usize;
        let mut true_positives = 0usize;

        for sample in &self.samples {
            let predictions = detector.infer(&sample.frame).await?;
            total_expected += sample.expected_detections.len();
            total_detected += predictions.len();

            // Match predictions to ground truth
            let mut matched = vec![false; sample.expected_detections.len()];
            for pred in &predictions {
                for (i, gt) in sample.expected_detections.iter().enumerate() {
                    if !matched[i]
                        && pred.label == gt.label
                        && compute_iou(&pred.bbox, &gt.bbox) >= self.iou_match_threshold
                    {
                        matched[i] = true;
                        true_positives += 1;
                        break;
                    }
                }
            }
        }

        let recall = if total_expected > 0 {
            true_positives as f32 / total_expected as f32
        } else {
            1.0
        };
        let precision = if total_detected > 0 {
            true_positives as f32 / total_detected as f32
        } else {
            1.0
        };

        if recall < self.min_recall {
            warn!(
                actual = recall,
                required = self.min_recall,
                "accuracy below threshold"
            );
            Ok(AccuracyResult::BelowThreshold {
                actual_recall: recall,
                required_recall: self.min_recall,
            })
        } else {
            info!(recall, precision, "accuracy check passed");
            Ok(AccuracyResult::Passed { recall, precision })
        }
    }
}

// ============================================================
// Hardware Detection
// ============================================================

/// Detect available hardware for backend selection.
pub fn detect_hardware() -> Hardware {
    // Check for NVIDIA GPU
    if std::path::Path::new("/usr/local/cuda").exists()
        || std::env::var("CUDA_PATH").is_ok()
    {
        // Check if Jetson
        if std::path::Path::new("/etc/nv_tegra_release").exists() {
            if std::fs::read_to_string("/proc/device-tree/model")
                .unwrap_or_default()
                .contains("Orin")
            {
                return Hardware::JetsonOrin;
            }
            return Hardware::JetsonNano;
        }
        return Hardware::X86WithCuda;
    }

    // Check for Raspberry Pi
    let model = std::fs::read_to_string("/proc/device-tree/model").unwrap_or_default();
    if model.contains("Raspberry Pi") {
        // Check for Coral Edge TPU
        if std::path::Path::new("/dev/apex_0").exists() {
            return Hardware::RpiWithTpu;
        }
        if model.contains("Pi 5") {
            return Hardware::Rpi5;
        }
        return Hardware::Rpi4;
    }

    Hardware::X86Cpu
}

/// Select the best inference backend for the detected hardware.
///
/// Uses `create_detector` from the backend factory. Falls back to StubDetector
/// if the requested backend is unavailable or model file is missing.
pub fn select_backend(config: &DetectorConfig) -> Box<dyn InferenceBackend> {
    let hw = detect_hardware();
    info!(hardware = ?hw, backend = %config.backend, "selecting inference backend");

    match create_detector(config) {
        Ok(backend) => backend,
        Err(e) => {
            warn!(error = %e, "failed to create detector, falling back to stub");
            Box::new(StubDetector::new("fallback-stub"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iou_identical_boxes() {
        let a = BoundingBox { x: 0.0, y: 0.0, width: 1.0, height: 1.0 };
        let b = BoundingBox { x: 0.0, y: 0.0, width: 1.0, height: 1.0 };
        assert!((compute_iou(&a, &b) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_iou_no_overlap() {
        let a = BoundingBox { x: 0.0, y: 0.0, width: 0.5, height: 0.5 };
        let b = BoundingBox { x: 0.6, y: 0.6, width: 0.4, height: 0.4 };
        assert_eq!(compute_iou(&a, &b), 0.0);
    }

    #[test]
    fn test_iou_partial_overlap() {
        let a = BoundingBox { x: 0.0, y: 0.0, width: 0.6, height: 0.6 };
        let b = BoundingBox { x: 0.4, y: 0.4, width: 0.6, height: 0.6 };
        let iou = compute_iou(&a, &b);
        assert!(iou > 0.0 && iou < 1.0);
    }

    #[test]
    fn test_nms_removes_overlapping() {
        let mut dets = vec![
            Detection {
                label: "face".to_string(),
                confidence: 0.9,
                bbox: BoundingBox { x: 0.1, y: 0.1, width: 0.3, height: 0.3 },
                track_id: None,
            },
            Detection {
                label: "face".to_string(),
                confidence: 0.7,
                bbox: BoundingBox { x: 0.12, y: 0.12, width: 0.3, height: 0.3 },
                track_id: None,
            },
            Detection {
                label: "face".to_string(),
                confidence: 0.8,
                bbox: BoundingBox { x: 0.6, y: 0.6, width: 0.3, height: 0.3 },
                track_id: None,
            },
        ];
        non_maximum_suppression(&mut dets, 0.3);
        assert_eq!(dets.len(), 2);
        assert!((dets[0].confidence - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn test_nms_preserves_all_after_threshold() {
        // Property: after NMS, all remaining pairs must have IoU < threshold
        let mut dets = vec![
            Detection {
                label: "face".to_string(),
                confidence: 0.9,
                bbox: BoundingBox { x: 0.0, y: 0.0, width: 0.3, height: 0.3 },
                track_id: None,
            },
            Detection {
                label: "face".to_string(),
                confidence: 0.8,
                bbox: BoundingBox { x: 0.5, y: 0.5, width: 0.3, height: 0.3 },
                track_id: None,
            },
        ];
        let threshold = 0.3;
        non_maximum_suppression(&mut dets, threshold);

        for i in 0..dets.len() {
            for j in (i + 1)..dets.len() {
                if dets[i].label == dets[j].label {
                    assert!(compute_iou(&dets[i].bbox, &dets[j].bbox) <= threshold);
                }
            }
        }
    }

    #[test]
    fn test_tracker_confirmation() {
        let mut tracker = DetectionTracker::new(2, 5, 0.3);
        let det = vec![Detection {
            label: "face".to_string(),
            confidence: 0.9,
            bbox: BoundingBox { x: 0.3, y: 0.3, width: 0.2, height: 0.2 },
            track_id: None,
        }];

        // First frame: not yet confirmed
        let confirmed = tracker.update(&det);
        assert!(confirmed.is_empty());

        // Second frame: now confirmed
        let confirmed = tracker.update(&det);
        assert_eq!(confirmed.len(), 1);
        assert!(confirmed[0].track_id.is_some());
    }

    #[test]
    fn test_tracker_removes_missing() {
        let mut tracker = DetectionTracker::new(1, 2, 0.3);
        let det = vec![Detection {
            label: "face".to_string(),
            confidence: 0.9,
            bbox: BoundingBox { x: 0.3, y: 0.3, width: 0.2, height: 0.2 },
            track_id: None,
        }];

        tracker.update(&det);
        assert_eq!(tracker.active_count(), 1);

        // 3 frames without detection
        tracker.update(&[]);
        tracker.update(&[]);
        tracker.update(&[]);

        assert_eq!(tracker.active_count(), 0);
    }

    #[tokio::test]
    async fn test_stub_detector_returns_empty() {
        let detector = StubDetector::new("test");
        let frame = RgbFrame {
            width: 10,
            height: 10,
            data: vec![0u8; 300],
        };
        let result = detector.infer(&frame).await.unwrap();
        assert!(result.is_empty());
    }
}
