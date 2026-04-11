//! Detector backend factory — selects the right backend based on config and features.

use anyhow::Result;
use guardian_core::contracts::{DetectorConfig, InferenceBackend};
use tracing::{info, warn};

use crate::StubDetector;

/// Create a detector backend from configuration.
///
/// Selects the appropriate backend based on the `backend` field in config
/// and available compile-time features.
///
/// # Returns
/// - `OrtBackend` if `backend = "ort"` and `ort` feature is enabled
/// - `StubDetector` otherwise (with a warning)
pub fn create_detector(config: &DetectorConfig) -> Result<Box<dyn InferenceBackend>> {
    match config.backend.as_str() {
        "ort" | "onnx" => create_ort_backend(config),
        "ncnn" => {
            warn!("NCNN backend not yet implemented, falling back to stub");
            Ok(Box::new(StubDetector::new("ncnn-stub")))
        }
        "tflite" => {
            warn!("TFLite backend not yet implemented, falling back to stub");
            Ok(Box::new(StubDetector::new("tflite-stub")))
        }
        "tensorrt" | "trt" => {
            warn!("TensorRT backend not yet implemented, falling back to stub");
            Ok(Box::new(StubDetector::new("tensorrt-stub")))
        }
        "stub" | "" => {
            info!("using stub detector (no real inference)");
            Ok(Box::new(StubDetector::new("stub")))
        }
        other => {
            warn!(backend = other, "unknown backend, falling back to stub");
            Ok(Box::new(StubDetector::new("unknown-stub")))
        }
    }
}

#[cfg(feature = "ort")]
fn create_ort_backend(config: &DetectorConfig) -> Result<Box<dyn InferenceBackend>> {
    let model_path = std::path::Path::new(&config.model_path);
    if !model_path.exists() {
        anyhow::bail!(
            "model file not found: {}. Download YuNet: \
             curl -L -o models/face_detection_yunet_2023mar.onnx \
             https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            model_path.display()
        );
    }
    let backend = crate::ort_backend::OrtBackend::new(model_path, config)?;
    Ok(Box::new(backend))
}

#[cfg(not(feature = "ort"))]
fn create_ort_backend(_config: &DetectorConfig) -> Result<Box<dyn InferenceBackend>> {
    warn!(
        "ORT backend requested but 'ort' feature is not enabled. \
         Build with: cargo build --features ort"
    );
    Ok(Box::new(StubDetector::new("ort-disabled")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use guardian_core::contracts::DetectorConfig;

    #[test]
    fn test_create_stub_detector() {
        let config = DetectorConfig {
            model_path: String::new(),
            backend: "stub".to_string(),
            input_width: 320,
            input_height: 320,
            confidence_threshold: 0.5,
            nms_threshold: 0.4,
            target_labels: vec!["face".to_string()],
            quantization: None,
        };
        let det = create_detector(&config);
        assert!(det.is_ok());
        assert_eq!(det.unwrap().name(), "stub");
    }

    #[test]
    fn test_create_unknown_falls_back_to_stub() {
        let config = DetectorConfig {
            model_path: String::new(),
            backend: "nonexistent".to_string(),
            input_width: 320,
            input_height: 320,
            confidence_threshold: 0.5,
            nms_threshold: 0.4,
            target_labels: vec!["face".to_string()],
            quantization: None,
        };
        let det = create_detector(&config);
        assert!(det.is_ok());
    }

    #[cfg(not(feature = "ort"))]
    #[test]
    fn test_ort_without_feature_falls_back() {
        let config = DetectorConfig {
            model_path: "nonexistent.onnx".to_string(),
            backend: "ort".to_string(),
            input_width: 320,
            input_height: 320,
            confidence_threshold: 0.5,
            nms_threshold: 0.4,
            target_labels: vec!["face".to_string()],
            quantization: None,
        };
        let det = create_detector(&config).unwrap();
        let name = det.name();
        assert!(name.contains("disabled") || name.contains("stub"));
    }
}
