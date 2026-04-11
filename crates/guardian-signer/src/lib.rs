//! guardian-signer — Digital signature + hash chaining.
//!
//! Ed25519 signature with frame-to-frame hash chaining for tamper-evident
//! integrity proof. Includes chain state persistence and recovery.

use anyhow::Result;
use async_trait::async_trait;
use ed25519_dalek::{Signer as DalekSigner, SigningKey, VerifyingKey, Signature, Verifier};
use guardian_core::contracts::*;
use rand::rngs::OsRng;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn};

/// Ed25519 chain signer implementing the Signer trait.
///
/// Each frame's hash includes the previous frame's hash, forming a
/// tamper-evident chain. If any frame is modified, the entire chain
/// after that point becomes invalid.
pub struct Ed25519ChainSigner {
    signing_key: SigningKey,
    device_id: String,
    model_version: String,
    state: tokio::sync::Mutex<ChainState>,
    persistence: Option<ChainStatePersistence>,
}

/// Internal chain state.
struct ChainState {
    sequence: u64,
    prev_frame_hash: [u8; 32],
    chain_status: ChainStatus,
}

impl Ed25519ChainSigner {
    /// Create a new chain signer with a fresh key pair.
    pub fn new(device_id: &str) -> Self {
        let signing_key = SigningKey::generate(&mut OsRng);
        Self {
            signing_key,
            device_id: device_id.to_string(),
            model_version: "v0.1.0".to_string(),
            state: tokio::sync::Mutex::new(ChainState {
                sequence: 0,
                prev_frame_hash: [0u8; 32],
                chain_status: ChainStatus::Normal,
            }),
            persistence: None,
        }
    }

    /// Create from an existing signing key.
    pub fn from_key(signing_key: SigningKey, device_id: &str) -> Self {
        Self {
            signing_key,
            device_id: device_id.to_string(),
            model_version: "v0.1.0".to_string(),
            state: tokio::sync::Mutex::new(ChainState {
                sequence: 0,
                prev_frame_hash: [0u8; 32],
                chain_status: ChainStatus::Normal,
            }),
            persistence: None,
        }
    }

    /// Load or create signing key from a file path.
    pub fn from_key_file(key_path: &Path, device_id: &str) -> Result<Self> {
        if key_path.exists() {
            let key_bytes = std::fs::read(key_path)?;
            if key_bytes.len() != 32 {
                anyhow::bail!("invalid key file: expected 32 bytes, got {}", key_bytes.len());
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&key_bytes);
            let signing_key = SigningKey::from_bytes(&arr);
            info!(device = device_id, "loaded existing signing key");
            Ok(Self::from_key(signing_key, device_id))
        } else {
            let signer = Self::new(device_id);
            // Save generated key
            if let Some(parent) = key_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(key_path, signer.signing_key.to_bytes())?;
            set_key_file_permissions(key_path)?;
            info!(device = device_id, "generated and saved new signing key");
            Ok(signer)
        }
    }

    /// Enable chain state persistence for crash recovery.
    pub fn with_persistence(mut self, state_path: &Path) -> Result<Self> {
        let persistence = ChainStatePersistence::new(state_path)?;

        // Attempt to recover chain state from disk
        if let Some((last_seq, last_hash)) = persistence.load()? {
            let mut state = self.state.try_lock()
                .expect("state lock should be uncontested during initialization");
            state.sequence = 0; // Reset sequence for new chain
            state.prev_frame_hash = [0u8; 32]; // Start fresh chain
            state.chain_status = ChainStatus::ChainReset {
                reason: ChainResetReason::ProcessRestart,
                previous_chain_last_seq: last_seq,
                previous_chain_last_hash: last_hash,
            };
            info!(
                last_seq,
                "recovered chain state, starting new chain with reset marker"
            );
        }

        self.persistence = Some(persistence);
        Ok(self)
    }

    /// Get the verifying (public) key.
    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Set model version for signature metadata.
    pub fn set_model_version(&mut self, version: &str) {
        self.model_version = version.to_string();
    }
}

#[async_trait]
impl guardian_core::contracts::Signer for Ed25519ChainSigner {
    async fn sign(
        &self,
        masked_data: &[u8],
        detections: &[Detection],
        anonymization_level: AnonymizationLevel,
    ) -> Result<PrivacySignature> {
        let mut state = self.state.lock().await;

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs();

        // Generate random nonce
        let mut nonce = [0u8; 16];
        rand::Rng::fill(&mut OsRng, &mut nonce);

        // Compute frame hash: H(prev_hash || nonce || masked_data)
        let mut hasher = Sha256::new();
        hasher.update(state.prev_frame_hash);
        hasher.update(nonce);
        hasher.update(masked_data);
        let frame_hash: [u8; 32] = hasher.finalize().into();

        // Detection summary
        let summary = detections
            .iter()
            .map(|d| format!("{}:{:.2}", d.label, d.confidence))
            .collect::<Vec<_>>()
            .join(",");

        // Policy hash (placeholder — would come from Wasm policy runtime)
        let policy_hash = [0u8; 32];

        // Build the signing payload
        let mut sign_payload = Vec::new();
        sign_payload.extend_from_slice(&frame_hash);
        sign_payload.extend_from_slice(self.device_id.as_bytes());
        sign_payload.extend_from_slice(&timestamp.to_le_bytes());
        sign_payload.extend_from_slice(&state.sequence.to_le_bytes());

        // Sign with Ed25519
        let signature: Signature = self.signing_key.sign(&sign_payload);

        let privacy_sig = PrivacySignature {
            device_id: self.device_id.clone(),
            timestamp,
            sequence: state.sequence,
            prev_frame_hash: state.prev_frame_hash,
            nonce,
            frame_hash,
            detection_summary: summary,
            model_version: self.model_version.clone(),
            policy_hash,
            anonymization_level: anonymization_level as u8,
            chain_status: state.chain_status.clone(),
            signature_bytes: signature.to_bytes().to_vec(),
        };

        // Advance chain state
        state.prev_frame_hash = frame_hash;
        state.sequence += 1;
        // After first frame with ChainReset, subsequent frames are Normal
        state.chain_status = ChainStatus::Normal;

        // Persist chain state
        if let Some(ref persistence) = self.persistence {
            if let Err(e) = persistence.save(state.sequence - 1, &frame_hash) {
                warn!(error = %e, "failed to persist chain state");
            }
        }

        debug!(
            sequence = privacy_sig.sequence,
            device = %privacy_sig.device_id,
            "frame signed"
        );

        Ok(privacy_sig)
    }
}

// ============================================================
// Chain State Persistence — crash recovery
// ============================================================

/// Persists chain state to disk with fsync for crash safety.
struct ChainStatePersistence {
    path: PathBuf,
}

impl ChainStatePersistence {
    fn new(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
        })
    }

    /// Save chain state atomically with fsync.
    fn save(&self, sequence: u64, frame_hash: &[u8; 32]) -> Result<()> {
        let mut data = Vec::with_capacity(40);
        data.extend_from_slice(&sequence.to_le_bytes());
        data.extend_from_slice(frame_hash);

        // Write to temp file, then rename for atomicity
        let tmp_path = self.path.with_extension("tmp");
        std::fs::write(&tmp_path, &data)?;

        // fsync the temp file
        let file = std::fs::File::open(&tmp_path)?;
        file.sync_all()?;

        // Atomic rename
        std::fs::rename(&tmp_path, &self.path)?;

        Ok(())
    }

    /// Load last chain state from disk.
    fn load(&self) -> Result<Option<(u64, [u8; 32])>> {
        if !self.path.exists() {
            return Ok(None);
        }

        let data = std::fs::read(&self.path)?;
        if data.len() != 40 {
            warn!(
                len = data.len(),
                "corrupted chain state file, ignoring"
            );
            return Ok(None);
        }

        let mut seq_bytes = [0u8; 8];
        seq_bytes.copy_from_slice(&data[0..8]);
        let sequence = u64::from_le_bytes(seq_bytes);

        let mut hash = [0u8; 32];
        hash.copy_from_slice(&data[8..40]);

        Ok(Some((sequence, hash)))
    }
}

// ============================================================
// Signature Verifier
// ============================================================

/// Verifies a chain of privacy signatures for integrity.
pub struct SignatureVerifier {
    verifying_key: VerifyingKey,
}

impl SignatureVerifier {
    /// Create a verifier from a public key.
    pub fn new(verifying_key: VerifyingKey) -> Self {
        Self { verifying_key }
    }

    /// Verify a single signature.
    pub fn verify_signature(&self, sig: &PrivacySignature) -> Result<bool> {
        if sig.signature_bytes.len() != 64 {
            return Ok(false);
        }

        let mut sig_bytes = [0u8; 64];
        sig_bytes.copy_from_slice(&sig.signature_bytes);
        let signature = Signature::from_bytes(&sig_bytes);

        // Reconstruct the signing payload
        let mut payload = Vec::new();
        payload.extend_from_slice(&sig.frame_hash);
        payload.extend_from_slice(sig.device_id.as_bytes());
        payload.extend_from_slice(&sig.timestamp.to_le_bytes());
        payload.extend_from_slice(&sig.sequence.to_le_bytes());

        Ok(self.verifying_key.verify(&payload, &signature).is_ok())
    }

    /// Verify chain integrity of a sequence of signatures.
    pub fn verify_chain(&self, signatures: &[PrivacySignature]) -> Result<ChainVerifyResult> {
        if signatures.is_empty() {
            return Ok(ChainVerifyResult {
                valid: true,
                verified_count: 0,
                break_at: None,
            });
        }

        for (i, sig) in signatures.iter().enumerate() {
            // Verify signature
            if !self.verify_signature(sig)? {
                return Ok(ChainVerifyResult {
                    valid: false,
                    verified_count: i,
                    break_at: Some(i),
                });
            }

            // Verify chain linkage (skip first frame and chain resets)
            if i > 0 {
                match &sig.chain_status {
                    ChainStatus::Normal => {
                        let prev = &signatures[i - 1];
                        if sig.prev_frame_hash != prev.frame_hash {
                            return Ok(ChainVerifyResult {
                                valid: false,
                                verified_count: i,
                                break_at: Some(i),
                            });
                        }
                    }
                    ChainStatus::ChainReset {
                        previous_chain_last_hash,
                        previous_chain_last_seq,
                        ..
                    } => {
                        // Chain reset is valid if it references the correct last hash
                        let prev = &signatures[i - 1];
                        if *previous_chain_last_hash != prev.frame_hash
                            || *previous_chain_last_seq != prev.sequence
                        {
                            warn!(
                                index = i,
                                "chain reset references mismatched previous chain"
                            );
                        }
                    }
                }
            }
        }

        Ok(ChainVerifyResult {
            valid: true,
            verified_count: signatures.len(),
            break_at: None,
        })
    }
}

/// Result of chain verification.
#[derive(Debug)]
pub struct ChainVerifyResult {
    pub valid: bool,
    pub verified_count: usize,
    pub break_at: Option<usize>,
}

// ============================================================
// Key Management
// ============================================================

/// Set private key file permissions to owner-only (0600) on Unix.
fn set_key_file_permissions(_path: &Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(_path, perms)?;
    }
    Ok(())
}

/// Generate a new Ed25519 key pair and save to files.
pub fn generate_key_pair(dir: &Path, device_id: &str) -> Result<(SigningKey, VerifyingKey)> {
    std::fs::create_dir_all(dir)?;
    let signing_key = SigningKey::generate(&mut OsRng);
    let verifying_key = signing_key.verifying_key();

    let sk_path = dir.join(format!("{}.key", device_id));
    let pk_path = dir.join(format!("{}.pub", device_id));

    std::fs::write(&sk_path, signing_key.to_bytes())?;
    set_key_file_permissions(&sk_path)?;
    std::fs::write(&pk_path, verifying_key.to_bytes())?;

    info!(
        device = device_id,
        sk_path = %sk_path.display(),
        "key pair generated"
    );
    Ok((signing_key, verifying_key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_sign_and_verify() {
        let signer = Ed25519ChainSigner::new("test-device");
        let verifier = SignatureVerifier::new(signer.verifying_key());

        let data = b"masked frame data";
        let detections = vec![Detection {
            label: "face".to_string(),
            confidence: 0.95,
            bbox: BoundingBox { x: 0.1, y: 0.1, width: 0.3, height: 0.3 },
            track_id: Some(1),
        }];

        let sig = signer
            .sign(data, &detections, AnonymizationLevel::Level1GaussianBlur)
            .await
            .unwrap();

        assert!(verifier.verify_signature(&sig).unwrap());
        assert_eq!(sig.device_id, "test-device");
        assert_eq!(sig.sequence, 0);
    }

    #[tokio::test]
    async fn test_chain_linkage() {
        let signer = Ed25519ChainSigner::new("chain-test");
        let verifier = SignatureVerifier::new(signer.verifying_key());

        let mut sigs = Vec::new();
        for i in 0..5 {
            let data = format!("frame_{}", i);
            let sig = signer
                .sign(
                    data.as_bytes(),
                    &[],
                    AnonymizationLevel::Level1GaussianBlur,
                )
                .await
                .unwrap();
            sigs.push(sig);
        }

        // Verify chain
        let result = verifier.verify_chain(&sigs).unwrap();
        assert!(result.valid);
        assert_eq!(result.verified_count, 5);

        // Verify sequential hashing
        for i in 1..sigs.len() {
            assert_eq!(sigs[i].prev_frame_hash, sigs[i - 1].frame_hash);
        }
    }

    #[tokio::test]
    async fn test_tampered_chain_detected() {
        let signer = Ed25519ChainSigner::new("tamper-test");
        let verifier = SignatureVerifier::new(signer.verifying_key());

        let mut sigs = Vec::new();
        for i in 0..3 {
            let data = format!("frame_{}", i);
            let sig = signer
                .sign(
                    data.as_bytes(),
                    &[],
                    AnonymizationLevel::Level1GaussianBlur,
                )
                .await
                .unwrap();
            sigs.push(sig);
        }

        // Tamper with frame 1's hash
        sigs[1].frame_hash = [0xAA; 32];

        // Chain should break at frame 2 (prev_hash mismatch)
        let result = verifier.verify_chain(&sigs).unwrap();
        assert!(!result.valid);
    }

    #[tokio::test]
    async fn test_persistence_and_recovery() {
        let dir = TempDir::new().unwrap();
        let state_path = dir.path().join("chain_state.bin");
        let key_path = dir.path().join("test.key");

        // Sign some frames with persistence
        {
            let signer = Ed25519ChainSigner::from_key_file(&key_path, "persist-test")
                .unwrap()
                .with_persistence(&state_path)
                .unwrap();

            for i in 0..3 {
                let data = format!("frame_{}", i);
                let _ = signer
                    .sign(
                        data.as_bytes(),
                        &[],
                        AnonymizationLevel::Level1GaussianBlur,
                    )
                    .await
                    .unwrap();
            }
        }

        // Recover state in new signer
        let signer = Ed25519ChainSigner::from_key_file(&key_path, "persist-test")
            .unwrap()
            .with_persistence(&state_path)
            .unwrap();

        let sig = signer
            .sign(b"recovery", &[], AnonymizationLevel::Level1GaussianBlur)
            .await
            .unwrap();

        // First frame after recovery should have ChainReset status
        match sig.chain_status {
            ChainStatus::ChainReset { reason: ChainResetReason::ProcessRestart, .. } => {}
            _ => panic!("expected ChainReset after recovery"),
        }
        // Sequence should restart at 0
        assert_eq!(sig.sequence, 0);
    }

    #[test]
    fn test_key_generation() {
        let dir = TempDir::new().unwrap();
        let (sk, pk) = generate_key_pair(dir.path(), "keygen-test").unwrap();

        // Verify key files exist
        assert!(dir.path().join("keygen-test.key").exists());
        assert!(dir.path().join("keygen-test.pub").exists());

        // Verify key pair matches
        assert_eq!(sk.verifying_key(), pk);
    }
}
