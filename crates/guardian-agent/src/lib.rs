//! guardian-agent — Intelligent policy runtime.
//!
//! Sentry mode (adaptive FPS based on detections),
//! and Wasm dynamic policy engine (placeholder for wasmtime).

use anyhow::Result;
use chrono::Timelike;
use guardian_core::contracts::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use tracing::{debug, info};

// ============================================================
// Sentry Mode — Adaptive FPS
// ============================================================

/// Sentry mode: high FPS during detections, low FPS when idle.
/// Saves power on battery-operated edge devices.
pub struct SentryMode {
    idle_fps: u32,
    active_fps: u32,
    /// Confidence threshold to trigger active mode.
    activation_threshold: f32,
    /// Frames since last detection.
    frames_since_detection: AtomicU32,
    /// Frames to wait before switching to idle.
    cooldown_frames: u32,
    active: AtomicBool,
}

impl SentryMode {
    /// Create a new sentry mode controller.
    pub fn new(idle_fps: u32, active_fps: u32, activation_threshold: f32) -> Self {
        Self {
            idle_fps,
            active_fps,
            activation_threshold,
            frames_since_detection: AtomicU32::new(0),
            cooldown_frames: active_fps * 5, // 5 seconds of active before idle
            active: AtomicBool::new(false),
        }
    }

    /// Create from config.
    pub fn from_config(config: &SentryConfig) -> Self {
        Self::new(
            config.idle_fps,
            config.active_fps,
            config.activation_threshold,
        )
    }

    /// Update sentry state based on detections and return recommended FPS.
    pub fn update(&self, detections: &[Detection]) -> u32 {
        let has_detection = detections
            .iter()
            .any(|d| d.confidence >= self.activation_threshold);

        if has_detection {
            self.frames_since_detection.store(0, Ordering::Relaxed);
            self.active.store(true, Ordering::Relaxed);
            debug!(fps = self.active_fps, "sentry: active mode");
            self.active_fps
        } else {
            let count = self.frames_since_detection.fetch_add(1, Ordering::Relaxed);
            if count >= self.cooldown_frames {
                self.active.store(false, Ordering::Relaxed);
                debug!(fps = self.idle_fps, "sentry: idle mode");
                self.idle_fps
            } else {
                self.active_fps
            }
        }
    }

    /// Check if currently in active mode.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Get the current recommended FPS.
    pub fn current_fps(&self) -> u32 {
        if self.is_active() {
            self.active_fps
        } else {
            self.idle_fps
        }
    }
}

// ============================================================
// Policy Runtime — Wasm dynamic policy engine
// ============================================================

/// Privacy policy definition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrivacyPolicy {
    pub name: String,
    pub version: String,
    /// Which labels to anonymize.
    pub target_labels: Vec<String>,
    /// Anonymization level per label.
    pub level_overrides: Vec<LabelLevelOverride>,
    /// Time-based rules (e.g., stricter at night).
    pub time_rules: Vec<TimeRule>,
    /// Hash of the policy for signature inclusion.
    pub hash: [u8; 32],
}

/// Per-label anonymization level override.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LabelLevelOverride {
    pub label: String,
    pub level: u8,
}

/// Time-based anonymization rule.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeRule {
    /// Start hour (0-23).
    pub start_hour: u8,
    /// End hour (0-23).
    pub end_hour: u8,
    /// Override level during this time range.
    pub level: u8,
}

/// Policy runtime that evaluates privacy policies.
/// In a full implementation, this would load and execute Wasm modules
/// via wasmtime for sandboxed, hot-swappable policy evaluation.
pub struct PolicyRuntime {
    active_policy: std::sync::RwLock<Option<PrivacyPolicy>>,
    event_sender: Option<EventSender>,
}

impl PolicyRuntime {
    /// Create a new policy runtime.
    pub fn new() -> Self {
        Self {
            active_policy: std::sync::RwLock::new(None),
            event_sender: None,
        }
    }

    /// Attach event bus for policy change notifications.
    pub fn with_event_sender(mut self, sender: EventSender) -> Self {
        self.event_sender = Some(sender);
        self
    }

    /// Load a policy.
    pub fn load_policy(&self, policy: PrivacyPolicy) -> Result<()> {
        info!(
            name = %policy.name,
            version = %policy.version,
            "loading privacy policy"
        );

        if let Some(ref sender) = self.event_sender {
            let _ = sender.send(GuardianEvent::PolicyChanged {
                policy_name: policy.name.clone(),
                policy_hash: policy.hash,
            });
        }

        let mut active = self.active_policy.write().unwrap();
        *active = Some(policy);
        Ok(())
    }

    /// Evaluate the active policy for a given detection.
    /// Returns the recommended anonymization level.
    pub fn evaluate(
        &self,
        detection: &Detection,
        default_level: AnonymizationLevel,
    ) -> AnonymizationLevel {
        let policy = self.active_policy.read().unwrap();
        let policy = match policy.as_ref() {
            Some(p) => p,
            None => return default_level,
        };

        // Check label-specific overrides
        for override_rule in &policy.level_overrides {
            if override_rule.label == detection.label {
                return level_from_u8(override_rule.level);
            }
        }

        // Check time-based rules
        let hour = chrono::Utc::now().hour() as u8;
        for rule in &policy.time_rules {
            let in_range = if rule.start_hour <= rule.end_hour {
                hour >= rule.start_hour && hour < rule.end_hour
            } else {
                hour >= rule.start_hour || hour < rule.end_hour
            };
            if in_range {
                return level_from_u8(rule.level);
            }
        }

        default_level
    }

    /// Get the active policy hash.
    pub fn policy_hash(&self) -> [u8; 32] {
        self.active_policy
            .read()
            .unwrap()
            .as_ref()
            .map(|p| p.hash)
            .unwrap_or([0u8; 32])
    }
}

impl Default for PolicyRuntime {
    fn default() -> Self {
        Self::new()
    }
}

fn level_from_u8(level: u8) -> AnonymizationLevel {
    match level {
        1 => AnonymizationLevel::Level1GaussianBlur,
        2 => AnonymizationLevel::Level2StrongMosaic,
        3 => AnonymizationLevel::Level3SolidBox,
        4 => AnonymizationLevel::Level4Synthetic,
        5 => AnonymizationLevel::Level5Removal,
        _ => AnonymizationLevel::Level1GaussianBlur,
    }
}

// ============================================================
// Resource Manager
// ============================================================

/// Tracks system resource usage for intelligent throttling.
pub struct ResourceManager {
    _max_memory_mb: f32,
    _max_cpu_percent: f32,
}

impl ResourceManager {
    pub fn new(max_memory_mb: f32, max_cpu_percent: f32) -> Self {
        Self {
            _max_memory_mb: max_memory_mb,
            _max_cpu_percent: max_cpu_percent,
        }
    }

    /// Check if resources are within acceptable limits.
    pub fn is_healthy(&self) -> bool {
        // In production, read from /proc/self/status and /proc/stat
        true
    }

    /// Recommend whether to continue processing or throttle.
    pub fn should_throttle(&self) -> bool {
        !self.is_healthy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sentry_starts_idle() {
        let sentry = SentryMode::new(2, 10, 0.5);
        assert!(!sentry.is_active());
        assert_eq!(sentry.current_fps(), 2);
    }

    #[test]
    fn test_sentry_activates_on_detection() {
        let sentry = SentryMode::new(2, 10, 0.5);
        let detections = vec![Detection {
            label: "face".to_string(),
            confidence: 0.8,
            bbox: BoundingBox { x: 0.0, y: 0.0, width: 0.1, height: 0.1 },
            track_id: None,
        }];

        let fps = sentry.update(&detections);
        assert_eq!(fps, 10);
        assert!(sentry.is_active());
    }

    #[test]
    fn test_sentry_returns_to_idle() {
        let sentry = SentryMode::new(2, 10, 0.5);
        sentry.active.store(true, Ordering::Relaxed);
        sentry.frames_since_detection.store(0, Ordering::Relaxed);

        // Simulate many frames without detection
        for _ in 0..100 {
            sentry.update(&[]);
        }

        assert!(!sentry.is_active());
    }

    #[test]
    fn test_policy_runtime_default_level() {
        let runtime = PolicyRuntime::new();
        let det = Detection {
            label: "face".to_string(),
            confidence: 0.9,
            bbox: BoundingBox { x: 0.0, y: 0.0, width: 0.1, height: 0.1 },
            track_id: None,
        };

        let level = runtime.evaluate(&det, AnonymizationLevel::Level2StrongMosaic);
        assert_eq!(level, AnonymizationLevel::Level2StrongMosaic);
    }

    #[test]
    fn test_policy_runtime_label_override() {
        let runtime = PolicyRuntime::new();
        let policy = PrivacyPolicy {
            name: "strict".to_string(),
            version: "1.0".to_string(),
            target_labels: vec!["face".to_string()],
            level_overrides: vec![LabelLevelOverride {
                label: "face".to_string(),
                level: 3,
            }],
            time_rules: vec![],
            hash: [0u8; 32],
        };
        runtime.load_policy(policy).unwrap();

        let det = Detection {
            label: "face".to_string(),
            confidence: 0.9,
            bbox: BoundingBox { x: 0.0, y: 0.0, width: 0.1, height: 0.1 },
            track_id: None,
        };

        let level = runtime.evaluate(&det, AnonymizationLevel::Level1GaussianBlur);
        assert_eq!(level, AnonymizationLevel::Level3SolidBox);
    }
}
