//! guardian-thermal — Edge device thermal management.
//!
//! Monitors CPU temperature and automatically throttles FPS
//! to prevent thermal shutdown on devices like RPi4.

use guardian_core::contracts::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Thermal monitor for edge devices.
///
/// Reads CPU temperature from sysfs and recommends FPS adjustments.
/// Integrates with SentryMode for coordinated power management.
pub struct ThermalMonitor {
    /// Path to thermal zone (e.g., /sys/class/thermal/thermal_zone0/temp)
    temp_path: PathBuf,
    /// Temperature above which FPS is halved (default: 70.0 C).
    warning_threshold: f32,
    /// Temperature above which system enters standby (default: 80.0 C).
    critical_threshold: f32,
    /// Whether currently throttled.
    throttled: AtomicBool,
    /// Event bus for thermal warnings.
    event_sender: Option<EventSender>,
}

impl ThermalMonitor {
    /// Create a thermal monitor with default Linux sysfs path.
    pub fn new(warning_threshold: f32, critical_threshold: f32) -> Self {
        Self {
            temp_path: PathBuf::from("/sys/class/thermal/thermal_zone0/temp"),
            warning_threshold,
            critical_threshold,
            throttled: AtomicBool::new(false),
            event_sender: None,
        }
    }

    /// Create from config.
    pub fn from_config(config: &ThermalConfig) -> Self {
        Self::new(config.warning_threshold, config.critical_threshold)
    }

    /// Set a custom temperature file path (useful for testing).
    pub fn with_temp_path(mut self, path: PathBuf) -> Self {
        self.temp_path = path;
        self
    }

    /// Attach event bus for thermal warnings.
    pub fn with_event_sender(mut self, sender: EventSender) -> Self {
        self.event_sender = Some(sender);
        self
    }

    /// Read current CPU temperature in Celsius.
    /// Returns 0.0 if the temperature file cannot be read.
    pub fn current_temp(&self) -> f32 {
        std::fs::read_to_string(&self.temp_path)
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|millidegrees| millidegrees / 1000.0)
            .unwrap_or(0.0)
    }

    /// Get the thermal state.
    pub fn state(&self) -> ThermalState {
        let temp = self.current_temp();
        if temp >= self.critical_threshold {
            ThermalState::Critical(temp)
        } else if temp >= self.warning_threshold {
            ThermalState::Warning(temp)
        } else {
            ThermalState::Normal(temp)
        }
    }

    /// Recommend FPS based on thermal state.
    /// Takes the target FPS from sentry mode and adjusts it.
    pub fn recommend_fps(&self, target_fps: u32) -> u32 {
        let temp = self.current_temp();

        if temp >= self.critical_threshold {
            if !self.throttled.swap(true, Ordering::Relaxed) {
                warn!(temp, "CRITICAL: thermal throttle to minimum FPS");
                self.emit_warning(temp, "critical: standby mode");
            }
            return 1; // Minimum FPS
        }

        if temp >= self.warning_threshold {
            if !self.throttled.swap(true, Ordering::Relaxed) {
                warn!(temp, "WARNING: thermal throttle to half FPS");
                self.emit_warning(temp, "warning: fps halved");
            }
            return (target_fps / 2).max(1);
        }

        // Back to normal
        if self.throttled.swap(false, Ordering::Relaxed) {
            info!(temp, "thermal: back to normal operation");
        }
        target_fps
    }

    /// Check if currently in throttled state.
    pub fn is_throttled(&self) -> bool {
        self.throttled.load(Ordering::Relaxed)
    }

    fn emit_warning(&self, temperature: f32, action: &str) {
        if let Some(ref sender) = self.event_sender {
            let _ = sender.send(GuardianEvent::ThermalWarning {
                temperature,
                action: action.to_string(),
            });
        }
    }
}

/// Thermal state levels.
#[derive(Debug, Clone)]
pub enum ThermalState {
    /// Temperature is within safe range.
    Normal(f32),
    /// Temperature exceeds warning threshold — reduce workload.
    Warning(f32),
    /// Temperature exceeds critical threshold — enter standby.
    Critical(f32),
}

/// Background thermal monitoring task.
/// Periodically checks temperature and emits events.
pub async fn thermal_monitor_task(
    monitor: Arc<ThermalMonitor>,
    check_interval_secs: u64,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) {
    let interval = tokio::time::Duration::from_secs(check_interval_secs);
    loop {
        tokio::select! {
            _ = tokio::time::sleep(interval) => {
                let state = monitor.state();
                match state {
                    ThermalState::Critical(t) => {
                        warn!(temp = t, "thermal critical");
                    }
                    ThermalState::Warning(t) => {
                        debug!(temp = t, "thermal warning");
                    }
                    ThermalState::Normal(t) => {
                        debug!(temp = t, "thermal normal");
                    }
                }
            }
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    info!("thermal monitor shutting down");
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_temp_file(millidegrees: &str) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        write!(file, "{}", millidegrees).unwrap();
        file
    }

    #[test]
    fn test_normal_temperature() {
        let file = create_temp_file("55000"); // 55C
        let monitor = ThermalMonitor::new(70.0, 80.0).with_temp_path(file.path().to_path_buf());

        assert!((monitor.current_temp() - 55.0).abs() < 0.1);
        assert_eq!(monitor.recommend_fps(10), 10);
        assert!(!monitor.is_throttled());
    }

    #[test]
    fn test_warning_temperature() {
        let file = create_temp_file("75000"); // 75C
        let monitor = ThermalMonitor::new(70.0, 80.0).with_temp_path(file.path().to_path_buf());

        assert_eq!(monitor.recommend_fps(10), 5);
        assert!(monitor.is_throttled());
    }

    #[test]
    fn test_critical_temperature() {
        let file = create_temp_file("85000"); // 85C
        let monitor = ThermalMonitor::new(70.0, 80.0).with_temp_path(file.path().to_path_buf());

        assert_eq!(monitor.recommend_fps(10), 1);
        assert!(monitor.is_throttled());
    }

    #[test]
    fn test_missing_temp_file() {
        let monitor =
            ThermalMonitor::new(70.0, 80.0).with_temp_path(PathBuf::from("/nonexistent"));

        assert_eq!(monitor.current_temp(), 0.0);
        assert_eq!(monitor.recommend_fps(10), 10); // No throttle when can't read
    }

    #[test]
    fn test_thermal_state() {
        let file = create_temp_file("72000");
        let monitor = ThermalMonitor::new(70.0, 80.0).with_temp_path(file.path().to_path_buf());

        match monitor.state() {
            ThermalState::Warning(t) => assert!((t - 72.0).abs() < 0.1),
            _ => panic!("expected Warning state"),
        }
    }
}
