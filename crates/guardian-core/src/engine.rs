//! Guardian Engine — assembles all components and runs the processing loop.

use crate::config::load_config;
use crate::contracts::*;
use crate::pipeline::Pipeline;
use anyhow::Result;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::watch;
use tracing::{error, info};

/// Top-level engine that owns all components and drives the capture loop.
pub struct Engine {
    config: GuardianConfig,
    pipeline: Pipeline,
    capture: Box<dyn CaptureSource>,
    event_sender: EventSender,
    shutdown_tx: std::sync::Arc<watch::Sender<bool>>,
    shutdown_rx: watch::Receiver<bool>,
}

impl Engine {
    /// Create a new engine from pre-built components.
    pub fn new(
        config: GuardianConfig,
        capture: Box<dyn CaptureSource>,
        detector: Arc<dyn InferenceBackend>,
        masker: Arc<dyn Masker>,
        signer: Option<Arc<dyn Signer>>,
        output_sinks: Vec<Arc<dyn OutputSink>>,
    ) -> Self {
        let (event_sender, _event_receiver) = new_event_bus();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let level = anonymization_level_from_config(&config);

        let mut pipeline = Pipeline::new(detector, masker, level)
            .with_event_sender(event_sender.clone());

        if let Some(s) = signer {
            pipeline = pipeline.with_signer(s);
        }

        for sink in output_sinks {
            pipeline = pipeline.with_output(sink);
        }

        Self {
            config,
            pipeline,
            capture,
            event_sender,
            shutdown_tx: std::sync::Arc::new(shutdown_tx),
            shutdown_rx,
        }
    }

    /// Build an engine from a YAML config file path using provided trait implementations.
    pub fn from_config(
        config_path: &Path,
        capture: Box<dyn CaptureSource>,
        detector: Arc<dyn InferenceBackend>,
        masker: Arc<dyn Masker>,
        signer: Option<Arc<dyn Signer>>,
        output_sinks: Vec<Arc<dyn OutputSink>>,
    ) -> Result<Self> {
        let config = load_config(config_path)?;
        Ok(Self::new(
            config,
            capture,
            detector,
            masker,
            signer,
            output_sinks,
        ))
    }

    /// Get a clone of the event sender for external subscribers.
    pub fn event_sender(&self) -> EventSender {
        self.event_sender.clone()
    }

    /// Get a new event receiver.
    pub fn subscribe_events(&self) -> EventReceiver {
        self.event_sender.subscribe()
    }

    /// Get a shutdown receiver for external components to listen on.
    pub fn shutdown_receiver(&self) -> watch::Receiver<bool> {
        self.shutdown_rx.clone()
    }

    /// Access the config.
    pub fn config(&self) -> &GuardianConfig {
        &self.config
    }

    /// Run the capture-process loop until shutdown or source exhaustion.
    pub async fn run(&mut self) -> Result<()> {
        info!(
            capture = self.capture.name(),
            "engine started"
        );

        let mut frames_processed: u64 = 0;
        let mut shutdown_rx = self.shutdown_rx.clone();

        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        info!("shutdown signal received");
                        break;
                    }
                }
                frame_result = self.capture.next_frame() => {
                    match frame_result {
                        Ok(Some(raw)) => {
                            match self.pipeline.process_frame(raw).await {
                                Ok(processed) => {
                                    frames_processed += 1;
                                    if frames_processed.is_multiple_of(100) {
                                        info!(
                                            frames = frames_processed,
                                            detections = processed.detections.len(),
                                            "processing milestone"
                                        );
                                    }
                                }
                                Err(e) => {
                                    error!(error = %e, "frame processing failed");
                                }
                            }
                        }
                        Ok(None) => {
                            info!(frames = frames_processed, "capture source exhausted");
                            break;
                        }
                        Err(e) => {
                            error!(error = %e, "capture error");
                            // Continue on capture errors — the source may recover
                        }
                    }
                }
            }
        }

        // Graceful shutdown
        self.capture.stop().await?;
        info!(total_frames = frames_processed, "engine stopped");
        Ok(())
    }

    /// Get a cloneable shutdown handle for signaling from other tasks.
    pub fn shutdown_handle(&self) -> std::sync::Arc<watch::Sender<bool>> {
        self.shutdown_tx.clone()
    }

    /// Signal the engine to shut down.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }
}

/// Map config masker level to AnonymizationLevel enum.
fn anonymization_level_from_config(config: &GuardianConfig) -> AnonymizationLevel {
    match config.masker.level {
        1 => AnonymizationLevel::Level1GaussianBlur,
        2 => AnonymizationLevel::Level2StrongMosaic,
        3 => AnonymizationLevel::Level3SolidBox,
        4 => AnonymizationLevel::Level4Synthetic,
        5 => AnonymizationLevel::Level5Removal,
        _ => AnonymizationLevel::Level1GaussianBlur,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::*;

    #[tokio::test]
    async fn test_engine_runs_to_exhaustion() {
        let config = test_config();
        let capture = Box::new(MockCaptureSource::new(3));
        let detector = Arc::new(MockInferenceBackend::face_detected());
        let masker = Arc::new(MockMasker);
        let output = Arc::new(MockOutputSink) as Arc<dyn OutputSink>;

        let mut engine = Engine::new(
            config,
            capture,
            detector,
            masker,
            None,
            vec![output],
        );

        let result = engine.run().await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_engine_graceful_shutdown() {
        use tokio::sync::Notify;
        use std::sync::Arc as StdArc;

        // Custom capture source that blocks until notified, ensuring engine is alive
        struct BlockingCapture {
            notify: StdArc<Notify>,
            sent: bool,
        }

        #[async_trait::async_trait]
        impl CaptureSource for BlockingCapture {
            async fn next_frame(&mut self) -> anyhow::Result<Option<SecureBytes>> {
                if self.sent {
                    // Block forever until shutdown cancels us
                    self.notify.notified().await;
                    return Ok(None);
                }
                self.sent = true;
                let size = 320 * 240 * 3;
                Ok(Some(SecureBytes::from_raw(vec![128u8; size])))
            }
            fn name(&self) -> &str { "blocking-capture" }
            async fn stop(&mut self) -> anyhow::Result<()> { Ok(()) }
        }

        let notify = StdArc::new(Notify::new());
        let config = test_config();
        let capture = Box::new(BlockingCapture { notify: notify.clone(), sent: false });
        let detector = Arc::new(MockInferenceBackend::empty());
        let masker = Arc::new(MockMasker);

        let mut engine = Engine::new(config, capture, detector, masker, None, vec![]);
        let shutdown = engine.shutdown_handle();

        let handle = tokio::spawn(async move {
            engine.run().await
        });

        // Let engine start and process first frame
        tokio::time::sleep(tokio::time::Duration::from_millis(20)).await;

        // Signal graceful shutdown (the engine is blocked in next_frame)
        let _ = shutdown.send(true);
        // Unblock the capture source
        notify.notify_one();

        let result = handle.await.unwrap();
        assert!(result.is_ok());
    }
}
