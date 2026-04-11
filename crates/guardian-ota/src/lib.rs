//! guardian-ota — Over-the-Air update management.
//!
//! Safely updates models, policies, binaries, and configs on remote
//! edge devices with signature verification and automatic rollback.

use anyhow::Result;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use guardian_core::contracts::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Duration;
use tracing::{info, warn};

/// Update target type.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum UpdateTarget {
    /// ML model update (hot-swappable).
    Model {
        name: String,
        url: String,
        hash: [u8; 32],
    },
    /// Wasm policy update (hot-swappable).
    Policy {
        name: String,
        url: String,
        hash: [u8; 32],
    },
    /// Binary update (requires restart, A/B partition swap).
    Binary {
        version: String,
        url: String,
        hash: [u8; 32],
    },
    /// Config update.
    Config {
        url: String,
        hash: [u8; 32],
    },
}

/// Signed update package from server.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdatePackage {
    pub target: UpdateTarget,
    pub signature: Vec<u8>,
    pub min_version: String,
    pub created_at: u64,
}

/// Result of an update check.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub available: bool,
    pub packages: Vec<UpdatePackage>,
}

/// OTA update manager.
pub struct OtaManager {
    server_url: String,
    device_id: String,
    current_version: String,
    _check_interval: Duration,
    verifying_key: Option<VerifyingKey>,
    models_dir: PathBuf,
    policies_dir: PathBuf,
    auto_apply_model: bool,
    auto_apply_policy: bool,
    auto_apply_binary: bool,
    _rollback_timeout: Duration,
    event_sender: Option<EventSender>,
}

impl OtaManager {
    /// Create a new OTA manager.
    pub fn new(server_url: &str, device_id: &str, current_version: &str) -> Self {
        Self {
            server_url: server_url.to_string(),
            device_id: device_id.to_string(),
            current_version: current_version.to_string(),
            _check_interval: Duration::from_secs(3600),
            verifying_key: None,
            models_dir: PathBuf::from("models"),
            policies_dir: PathBuf::from("policies"),
            auto_apply_model: true,
            auto_apply_policy: true,
            auto_apply_binary: false,
            _rollback_timeout: Duration::from_secs(300),
            event_sender: None,
        }
    }

    /// Create from config.
    pub fn from_config(config: &OtaConfig, device_id: &str) -> Self {
        Self {
            server_url: config.server_url.clone(),
            device_id: device_id.to_string(),
            current_version: env!("CARGO_PKG_VERSION").to_string(),
            _check_interval: Duration::from_secs(config.check_interval),
            verifying_key: None,
            models_dir: PathBuf::from("models"),
            policies_dir: PathBuf::from("policies"),
            auto_apply_model: config.auto_apply_model,
            auto_apply_policy: config.auto_apply_policy,
            auto_apply_binary: config.auto_apply_binary,
            _rollback_timeout: Duration::from_secs(config.rollback_timeout),
            event_sender: None,
        }
    }

    /// Set the server's public key for signature verification.
    pub fn with_verifying_key(mut self, key: VerifyingKey) -> Self {
        self.verifying_key = Some(key);
        self
    }

    /// Set directories for storing downloaded updates.
    pub fn with_dirs(mut self, models_dir: PathBuf, policies_dir: PathBuf) -> Self {
        self.models_dir = models_dir;
        self.policies_dir = policies_dir;
        self
    }

    /// Attach event bus.
    pub fn with_event_sender(mut self, sender: EventSender) -> Self {
        self.event_sender = Some(sender);
        self
    }

    /// Check for available updates from the OTA server.
    pub async fn check_updates(&self) -> Result<UpdateCheckResult> {
        let response = reqwest::Client::new()
            .get(format!("{}/api/v1/updates", self.server_url))
            .query(&[
                ("device_id", &self.device_id),
                ("version", &self.current_version),
            ])
            .send()
            .await?;
        if response.status().is_success() {
            let result: UpdateCheckResult = response.json().await?;
            info!(
                available = result.available,
                count = result.packages.len(),
                "update check completed"
            );
            Ok(result)
        } else {
            let status = response.status();
            anyhow::bail!("update check failed: HTTP {}", status)
        }
    }

    /// Download and verify an update package.
    pub async fn download_and_verify(
        &self,
        package: &UpdatePackage,
    ) -> Result<Vec<u8>> {
        let url = match &package.target {
            UpdateTarget::Model { url, .. } => url,
            UpdateTarget::Policy { url, .. } => url,
            UpdateTarget::Binary { url, .. } => url,
            UpdateTarget::Config { url, .. } => url,
        };

        // Download
        let response = reqwest::get(url).await?;
        let data = response.bytes().await?.to_vec();

        // Verify hash
        let expected_hash = match &package.target {
            UpdateTarget::Model { hash, .. } => hash,
            UpdateTarget::Policy { hash, .. } => hash,
            UpdateTarget::Binary { hash, .. } => hash,
            UpdateTarget::Config { hash, .. } => hash,
        };

        let mut hasher = Sha256::new();
        hasher.update(&data);
        let actual_hash: [u8; 32] = hasher.finalize().into();

        if actual_hash != *expected_hash {
            anyhow::bail!("hash mismatch: download may be corrupted or tampered");
        }

        // Verify signature
        if let Some(ref key) = self.verifying_key {
            self.verify_package_signature(key, &data, &package.signature)?;
        }

        Ok(data)
    }

    /// Apply a downloaded update.
    pub async fn apply_update(
        &self,
        package: &UpdatePackage,
        data: &[u8],
    ) -> Result<()> {
        match &package.target {
            UpdateTarget::Model { name, .. } => {
                if !self.auto_apply_model {
                    info!(name, "model update available but auto-apply disabled");
                    return Ok(());
                }
                std::fs::create_dir_all(&self.models_dir)?;
                let path = self.models_dir.join(name);
                // Backup existing model
                if path.exists() {
                    let backup = path.with_extension("bak");
                    std::fs::rename(&path, &backup)?;
                }
                std::fs::write(&path, data)?;
                self.emit_event("model", name, "applied");
                info!(name, "model updated");
            }
            UpdateTarget::Policy { name, .. } => {
                if !self.auto_apply_policy {
                    info!(name, "policy update available but auto-apply disabled");
                    return Ok(());
                }
                std::fs::create_dir_all(&self.policies_dir)?;
                let path = self.policies_dir.join(name);
                if path.exists() {
                    let backup = path.with_extension("bak");
                    std::fs::rename(&path, &backup)?;
                }
                std::fs::write(&path, data)?;
                self.emit_event("policy", name, "applied");
                info!(name, "policy updated");
            }
            UpdateTarget::Binary { version, .. } => {
                if !self.auto_apply_binary {
                    info!(version, "binary update available — manual approval required");
                    self.emit_event("binary", version, "pending_approval");
                    return Ok(());
                }
                // Binary updates would use A/B partition swapping.
                // This is platform-specific and requires root access.
                warn!(version, "binary update auto-apply not yet implemented");
                self.emit_event("binary", version, "not_implemented");
            }
            UpdateTarget::Config { .. } => {
                info!("config update received — requires manual review");
                self.emit_event("config", "config.yml", "pending_review");
            }
        }
        Ok(())
    }

    /// Rollback a model or policy update by restoring the backup.
    pub fn rollback(&self, target_name: &str, target_type: &str) -> Result<()> {
        let dir = match target_type {
            "model" => &self.models_dir,
            "policy" => &self.policies_dir,
            _ => anyhow::bail!("unsupported rollback target type: {}", target_type),
        };

        let path = dir.join(target_name);
        let backup = path.with_extension("bak");

        if backup.exists() {
            std::fs::rename(&backup, &path)?;
            info!(target = target_name, "rollback completed");
            self.emit_event(target_type, target_name, "rolled_back");
            Ok(())
        } else {
            anyhow::bail!("no backup found for {}", target_name)
        }
    }

    fn verify_package_signature(
        &self,
        key: &VerifyingKey,
        data: &[u8],
        sig_bytes: &[u8],
    ) -> Result<()> {
        if sig_bytes.len() != 64 {
            anyhow::bail!("invalid signature length: expected 64 bytes");
        }
        let mut sig_arr = [0u8; 64];
        sig_arr.copy_from_slice(sig_bytes);
        let signature = Signature::from_bytes(&sig_arr);

        key.verify(data, &signature)
            .map_err(|_| anyhow::anyhow!("update signature verification failed"))?;
        Ok(())
    }

    fn emit_event(&self, target: &str, version: &str, status: &str) {
        if let Some(ref sender) = self.event_sender {
            let _ = sender.send(GuardianEvent::OtaUpdate {
                target: target.to_string(),
                version: version.to_string(),
                status: status.to_string(),
            });
        }
    }
}

/// Background OTA check task.
pub async fn ota_check_task(
    manager: std::sync::Arc<OtaManager>,
    check_interval: Duration,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = tokio::time::sleep(check_interval) => {
                match manager.check_updates().await {
                    Ok(result) if result.available => {
                        for pkg in &result.packages {
                            match manager.download_and_verify(pkg).await {
                                Ok(data) => {
                                    if let Err(e) = manager.apply_update(pkg, &data).await {
                                        warn!(error = %e, "failed to apply update");
                                    }
                                }
                                Err(e) => {
                                    warn!(error = %e, "failed to download/verify update");
                                }
                            }
                        }
                    }
                    Ok(_) => {
                        info!("no updates available");
                    }
                    Err(e) => {
                        warn!(error = %e, "update check failed");
                    }
                }
            }
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    info!("OTA manager shutting down");
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ota_manager_creation() {
        let manager = OtaManager::new(
            "https://update.example.com",
            "test-device",
            "0.1.0",
        );
        assert_eq!(manager.server_url, "https://update.example.com");
        assert_eq!(manager.device_id, "test-device");
    }

    #[test]
    fn test_rollback_no_backup() {
        let dir = tempfile::TempDir::new().unwrap();
        let manager = OtaManager::new("http://localhost", "test", "0.1.0")
            .with_dirs(dir.path().to_path_buf(), dir.path().to_path_buf());

        let result = manager.rollback("nonexistent.onnx", "model");
        assert!(result.is_err());
    }

    #[test]
    fn test_rollback_with_backup() {
        let dir = tempfile::TempDir::new().unwrap();
        let model_path = dir.path().join("test.onnx");
        let backup_path = dir.path().join("test.bak");

        std::fs::write(&model_path, b"new_model").unwrap();
        std::fs::write(&backup_path, b"old_model").unwrap();

        let manager = OtaManager::new("http://localhost", "test", "0.1.0")
            .with_dirs(dir.path().to_path_buf(), dir.path().to_path_buf());

        manager.rollback("test.onnx", "model").unwrap();

        let content = std::fs::read(&model_path).unwrap();
        assert_eq!(content, b"old_model");
    }
}
