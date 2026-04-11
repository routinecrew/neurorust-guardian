//! End-to-end integration tests for Rust-Guardian pipeline.
//!
//! Tests the full flow: capture → detect → mask → sign → verify → output.

use guardian_core::contracts::*;
use guardian_core::engine::Engine;
use guardian_core::mock::*;
use guardian_core::pipeline::encode_rgb_to_bytes;
use guardian_masker::PrivacyMasker;
use guardian_signer::{Ed25519ChainSigner, SignatureVerifier};
use std::sync::Arc;

/// Generate a minimal valid JPEG for testing.
fn create_test_jpeg() -> Vec<u8> {
    let frame = test_rgb_frame(8, 8);
    encode_rgb_to_bytes(&frame).unwrap()
}

/// Custom capture source that returns pre-built JPEG frames.
struct InMemoryCapture {
    frames: Vec<Vec<u8>>,
    index: usize,
}

impl InMemoryCapture {
    fn new(count: usize) -> Self {
        let jpeg = create_test_jpeg();
        Self {
            frames: vec![jpeg; count],
            index: 0,
        }
    }
}

#[async_trait::async_trait]
impl CaptureSource for InMemoryCapture {
    async fn next_frame(&mut self) -> anyhow::Result<Option<SecureBytes>> {
        if self.index >= self.frames.len() {
            return Ok(None);
        }
        let data = self.frames[self.index].clone();
        self.index += 1;
        Ok(Some(SecureBytes::from_raw(data)))
    }
    fn name(&self) -> &str {
        "in-memory-capture"
    }
    async fn stop(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Capture sink that collects frames in memory for verification.
struct CollectingSink {
    frames: std::sync::Mutex<Vec<ProcessedFrame>>,
}

impl CollectingSink {
    fn new() -> Self {
        Self {
            frames: std::sync::Mutex::new(Vec::new()),
        }
    }
    fn collected(&self) -> Vec<ProcessedFrame> {
        self.frames.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl OutputSink for CollectingSink {
    async fn write(&self, frame: &ProcessedFrame) -> anyhow::Result<()> {
        self.frames.lock().unwrap().push(frame.clone());
        Ok(())
    }
    fn name(&self) -> &str {
        "collecting-sink"
    }
    async fn stop(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn test_full_pipeline_with_signing_and_verification() {
    let frame_count = 5;

    // Build real components
    let capture = Box::new(InMemoryCapture::new(frame_count));
    let detector: Arc<dyn InferenceBackend> = Arc::new(MockInferenceBackend::face_detected());
    let masker: Arc<dyn Masker> = Arc::new(PrivacyMasker::new());
    let signer_impl = Ed25519ChainSigner::new("integration-test");
    let verifying_key = signer_impl.verifying_key();
    let signer: Arc<dyn Signer> = Arc::new(signer_impl);
    let sink = Arc::new(CollectingSink::new());
    let output: Arc<dyn OutputSink> = sink.clone();

    let config = test_config();
    let mut engine = Engine::new(
        config,
        capture,
        detector,
        masker,
        Some(signer),
        vec![output],
    );

    // Run engine to completion
    let result = engine.run().await;
    assert!(result.is_ok(), "engine run failed: {:?}", result.err());

    // Verify correct number of frames processed
    let frames = sink.collected();
    assert_eq!(frames.len(), frame_count);

    // Verify all frames are signed
    let signatures: Vec<PrivacySignature> = frames
        .iter()
        .map(|f| f.signature.clone().expect("frame must be signed"))
        .collect();

    // Verify sequence numbers
    for (i, sig) in signatures.iter().enumerate() {
        assert_eq!(sig.sequence, i as u64, "sequence mismatch at frame {}", i);
        assert_eq!(sig.device_id, "integration-test");
    }

    // Verify chain linkage
    for i in 1..signatures.len() {
        assert_eq!(
            signatures[i].prev_frame_hash, signatures[i - 1].frame_hash,
            "chain broken at frame {}",
            i
        );
    }

    // Verify all signatures using SignatureVerifier
    let verifier = SignatureVerifier::new(verifying_key);
    let chain_result = verifier.verify_chain(&signatures).unwrap();
    assert!(
        chain_result.valid,
        "chain verification failed at frame {:?}",
        chain_result.break_at
    );
    assert_eq!(chain_result.verified_count, frame_count);

    // Verify masked payloads are non-empty JPEG data
    for (i, frame) in frames.iter().enumerate() {
        assert!(
            !frame.masked_payload.is_empty(),
            "frame {} has empty payload",
            i
        );
        assert!(
            frame.masked_payload.len() > 2,
            "frame {} payload too small",
            i
        );
    }
}

#[tokio::test]
async fn test_pipeline_without_signer() {
    let capture = Box::new(InMemoryCapture::new(3));
    let detector: Arc<dyn InferenceBackend> = Arc::new(MockInferenceBackend::empty());
    let masker: Arc<dyn Masker> = Arc::new(PrivacyMasker::new());
    let sink = Arc::new(CollectingSink::new());
    let output: Arc<dyn OutputSink> = sink.clone();

    let config = test_config();
    let mut engine = Engine::new(config, capture, detector, masker, None, vec![output]);

    engine.run().await.unwrap();

    let frames = sink.collected();
    assert_eq!(frames.len(), 3);

    // Without signer, signatures should be None
    for frame in &frames {
        assert!(frame.signature.is_none());
    }
}

#[tokio::test]
async fn test_fail_safe_blur_entire_frame() {
    // Custom detector that always fails
    struct FailingDetector;

    #[async_trait::async_trait]
    impl InferenceBackend for FailingDetector {
        async fn infer(&self, _frame: &RgbFrame) -> anyhow::Result<Vec<Detection>> {
            anyhow::bail!("simulated detection failure")
        }
        fn name(&self) -> &str {
            "failing-detector"
        }
    }

    let capture = Box::new(InMemoryCapture::new(2));
    let detector: Arc<dyn InferenceBackend> = Arc::new(FailingDetector);
    let masker: Arc<dyn Masker> = Arc::new(PrivacyMasker::new());
    let sink = Arc::new(CollectingSink::new());
    let output: Arc<dyn OutputSink> = sink.clone();

    let config = test_config();
    let mut engine = Engine::new(config, capture, detector, masker, None, vec![output]);

    engine.run().await.unwrap();

    let frames = sink.collected();
    assert_eq!(frames.len(), 2);

    // BlurEntireFrame fail-safe should produce full-frame detection
    for frame in &frames {
        assert_eq!(frame.detections.len(), 1);
        assert_eq!(frame.detections[0].label, "fail_safe_full");
        assert!((frame.detections[0].bbox.width - 1.0).abs() < f32::EPSILON);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn test_key_file_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::TempDir::new().unwrap();
    let (_sk, _pk) = guardian_signer::generate_key_pair(dir.path(), "perm-test").unwrap();

    let key_meta = std::fs::metadata(dir.path().join("perm-test.key")).unwrap();
    let mode = key_meta.permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "private key should be owner-only (0600), got {:o}", mode);
}
