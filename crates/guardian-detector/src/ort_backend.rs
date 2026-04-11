//! ONNX Runtime inference backend using the `ort` crate.
//!
//! Supports CPU execution. Currently implements YuNet face detection.

#[cfg(feature = "ort")]
mod inner {
    use crate::non_maximum_suppression;
    use crate::yunet;
    use anyhow::{Context, Result};
    use async_trait::async_trait;
    use guardian_core::contracts::*;
    use ndarray::Array4;
    use ort::session::Session;
    use ort::value::Tensor;
    use std::path::Path;
    use std::sync::Mutex;
    use tracing::{debug, info};

    /// ONNX Runtime backed object detector.
    pub struct OrtBackend {
        session: Mutex<Session>,
        input_width: usize,
        input_height: usize,
        confidence_threshold: f32,
        nms_threshold: f32,
        backend_name: String,
    }

    unsafe impl Sync for OrtBackend {}

    impl OrtBackend {
        /// Create a new ORT backend from an ONNX model file.
        pub fn new(model_path: &Path, config: &DetectorConfig) -> Result<Self> {
            let session = Session::builder()
                .map_err(|e| anyhow::anyhow!("ORT session builder: {e}"))?
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("ORT optimization: {e}"))?
                .commit_from_file(model_path)
                .map_err(|e| anyhow::anyhow!("ORT load {}: {e}", model_path.display()))?;

            let input_width = config.input_width as usize;
            let input_height = config.input_height as usize;

            info!(
                model = %model_path.display(),
                input = format!("{}x{}", input_width, input_height),
                "ORT backend initialized"
            );

            Ok(Self {
                session: Mutex::new(session),
                input_width,
                input_height,
                confidence_threshold: config.confidence_threshold,
                nms_threshold: config.nms_threshold,
                backend_name: format!(
                    "ort-{}",
                    model_path.file_stem().unwrap_or_default().to_string_lossy()
                ),
            })
        }

        /// Extract a named output tensor as a flat f32 slice.
        fn extract_output<'a>(
            outputs: &'a ort::session::SessionOutputs<'a>,
            name: &str,
        ) -> Result<&'a [f32]> {
            let (_shape, data) = outputs[name]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("extract '{name}': {e}"))?;
            Ok(data)
        }
    }

    #[async_trait]
    impl InferenceBackend for OrtBackend {
        async fn infer(&self, frame: &RgbFrame) -> Result<Vec<Detection>> {
            let (chw_data, _sx, _sy) = yunet::preprocess_yunet(
                &frame.data,
                frame.width,
                frame.height,
                self.input_width,
                self.input_height,
            );

            let ndarray_input = Array4::from_shape_vec(
                (1, 3, self.input_height, self.input_width),
                chw_data,
            )
            .context("failed to create input ndarray")?;

            let input_tensor = Tensor::from_array(ndarray_input)
                .map_err(|e| anyhow::anyhow!("ORT tensor: {e}"))?;

            let mut session = self
                .session
                .lock()
                .map_err(|e| anyhow::anyhow!("session lock: {e}"))?;

            let outputs = session
                .run(ort::inputs!["input" => input_tensor])
                .map_err(|e| anyhow::anyhow!("ORT run: {e}"))?;

            // YuNet 2023 multi-scale outputs (strides 8, 16, 32)
            let cls_8 = Self::extract_output(&outputs, "cls_8")?;
            let cls_16 = Self::extract_output(&outputs, "cls_16")?;
            let cls_32 = Self::extract_output(&outputs, "cls_32")?;

            let obj_8 = Self::extract_output(&outputs, "obj_8")?;
            let obj_16 = Self::extract_output(&outputs, "obj_16")?;
            let obj_32 = Self::extract_output(&outputs, "obj_32")?;

            let bbox_8 = Self::extract_output(&outputs, "bbox_8")?;
            let bbox_16 = Self::extract_output(&outputs, "bbox_16")?;
            let bbox_32 = Self::extract_output(&outputs, "bbox_32")?;

            let mut detections = yunet::decode_multiscale(
                &[cls_8, cls_16, cls_32],
                &[obj_8, obj_16, obj_32],
                &[bbox_8, bbox_16, bbox_32],
                self.input_width,
                self.input_height,
                self.confidence_threshold,
            );

            non_maximum_suppression(&mut detections, self.nms_threshold);
            debug!(count = detections.len(), "detections after NMS");
            Ok(detections)
        }

        fn name(&self) -> &str {
            &self.backend_name
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::path::PathBuf;

        fn model_path() -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("models")
                .join("face_detection_yunet_2023mar.onnx")
        }

        #[tokio::test]
        #[ignore = "requires YuNet model — run scripts/download_model.sh first"]
        async fn test_ort_load_model() {
            let path = model_path();
            let config = DetectorConfig {
                model_path: path.to_string_lossy().to_string(),
                backend: "ort".to_string(),
                input_width: 640,
                input_height: 640,
                confidence_threshold: 0.5,
                nms_threshold: 0.4,
                target_labels: vec!["face".to_string()],
                quantization: None,
            };
            let backend = OrtBackend::new(&path, &config);
            assert!(backend.is_ok(), "load failed: {:?}", backend.err());
        }

        #[tokio::test]
        #[ignore = "requires YuNet model — run scripts/download_model.sh first"]
        async fn test_ort_inference_no_crash() {
            let path = model_path();
            let config = DetectorConfig {
                model_path: path.to_string_lossy().to_string(),
                backend: "ort".to_string(),
                input_width: 640,
                input_height: 640,
                confidence_threshold: 0.3,
                nms_threshold: 0.4,
                target_labels: vec!["face".to_string()],
                quantization: None,
            };
            let backend = OrtBackend::new(&path, &config).unwrap();
            let frame = RgbFrame {
                width: 640,
                height: 480,
                data: vec![128u8; 640 * 480 * 3],
            };
            let result = backend.infer(&frame).await;
            assert!(result.is_ok(), "inference failed: {:?}", result.err());
        }
    }
}

#[cfg(feature = "ort")]
pub use inner::*;
