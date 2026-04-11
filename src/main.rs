//! Rust-Guardian — Edge Privacy Filter
//!
//! Real-time face & license plate anonymization on edge devices,
//! with digital signature chaining and dynamic policy engine.

use anyhow::Result;
use guardian_core::contracts::*;
use guardian_core::engine::Engine;
use std::path::Path;
use std::sync::Arc;
use tracing::info;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    match args[1].as_str() {
        "blur" => cmd_blur(&args[2..]),
        "stream" => cmd_stream(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "keygen" => cmd_keygen(&args[2..]),
        "--version" | "-V" => {
            println!("rust-guardian {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("unknown command: {}", other);
            print_usage();
            std::process::exit(1);
        }
    }
}

/// Search common locations for a model file.
fn find_model_path(filename: &str) -> String {
    let candidates = [
        format!("models/{}", filename),
        format!("../models/{}", filename),
        format!("/usr/share/rust-guardian/models/{}", filename),
    ];
    for path in &candidates {
        if Path::new(path).exists() {
            return path.clone();
        }
    }
    // Return default (will trigger helpful error in create_detector)
    candidates[0].clone()
}

fn print_usage() {
    eprintln!(
        r#"Rust-Guardian v{}
Edge Privacy Filter with Cryptographic Integrity Proof

USAGE:
    rust-guardian <COMMAND> [OPTIONS]

COMMANDS:
    blur <input> <output>          Anonymize a single image
    blur <input_dir> <output_dir>  Anonymize all images in a directory
    stream <source> [--output <path>]  Real-time stream anonymization
    verify <signature_dir>         Verify signature chain integrity
    keygen <output_dir> <device_id>  Generate Ed25519 key pair

OPTIONS:
    --config <path>     Config file (default: config/guardian.yml)
    --level <1-5>       Anonymization level (default: 1)
    --sign              Enable digital signing
    --device-id <id>    Device identifier for signing
    --key-path <path>   Path to signing key
    -V, --version       Print version
    -h, --help          Print help"#,
        env!("CARGO_PKG_VERSION")
    );
}

/// `rust-guardian blur input.jpg output.jpg`
fn cmd_blur(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        anyhow::bail!("usage: rust-guardian blur <input> <output> [--level N] [--sign]");
    }

    let input = args[0].clone();
    let output = args[1].clone();

    let mut level: u8 = 1;
    let mut sign = false;
    let mut device_id = "default".to_string();
    let mut key_path: Option<String> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--level" if i + 1 < args.len() => {
                level = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            "--sign" => {
                sign = true;
                i += 1;
            }
            "--device-id" if i + 1 < args.len() => {
                device_id = args[i + 1].clone();
                i += 2;
            }
            "--key-path" if i + 1 < args.len() => {
                key_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(run_blur(&input, &output, level, sign, &device_id, key_path.as_deref()))
}

async fn run_blur(
    input: &str,
    output: &str,
    level: u8,
    sign: bool,
    device_id: &str,
    key_path: Option<&str>,
) -> Result<()> {
    let input_path = Path::new(input);
    let output_path = Path::new(output);

    let capture: Box<dyn CaptureSource> = if input_path.is_dir() {
        Box::new(guardian_capture::DirectoryCapture::new(input_path)?)
    } else {
        Box::new(guardian_capture::FileCapture::new(input_path))
    };

    // Resolve model path relative to the binary or use default
    let default_model = find_model_path("face_detection_yunet_2023mar.onnx");
    let detector_config = DetectorConfig {
        model_path: default_model.clone(),
        backend: "ort".to_string(),
        input_width: 640,
        input_height: 640,
        confidence_threshold: 0.5,
        nms_threshold: 0.4,
        target_labels: vec!["face".to_string()],
        quantization: None,
    };
    let detector: Arc<dyn InferenceBackend> =
        Arc::from(guardian_detector::select_backend(&detector_config));

    let masker: Arc<dyn Masker> = Arc::new(guardian_masker::PrivacyMasker::new());

    let signer: Option<Arc<dyn Signer>> = if sign {
        let kp = key_path.unwrap_or("keys/");
        let signer = guardian_signer::Ed25519ChainSigner::from_key_file(
            &Path::new(kp).join(format!("{}.key", device_id)),
            device_id,
        )?;
        Some(Arc::new(signer) as Arc<dyn Signer>)
    } else {
        None
    };

    let output_sink: Arc<dyn OutputSink> = if output_path.extension().is_some() {
        Arc::new(guardian_output::SingleFileOutputSink::new(output_path))
    } else {
        Arc::new(guardian_output::FileOutputSink::new(output_path, "frame")?)
    };

    let config = GuardianConfig {
        capture: CaptureConfig {
            source: CaptureSourceType::File,
            path: input.to_string(),
            width: None,
            height: None,
            fps: None,
        },
        detector: detector_config,
        masker: MaskerConfig {
            level,
            legal_review_required: if level >= 4 { Some(true) } else { None },
        },
        signer: None,
        audio: None,
        output: OutputConfig { sinks: vec![] },
        api: None,
        thermal: None,
        ota: None,
        audit: None,
        agent: None,
    };

    if level >= 4 {
        eprintln!(
            "WARNING: Level {} may require legal review.\n\
             See EDPB Opinion 05/2014 on Anonymisation Techniques.",
            level
        );
    }

    let mut engine = Engine::new(config, capture, detector, masker, signer, vec![output_sink]);

    info!(input, output, level, sign, "starting anonymization");
    engine.run().await?;
    info!(output, "anonymization complete");
    Ok(())
}

fn cmd_stream(args: &[String]) -> Result<()> {
    if args.is_empty() {
        anyhow::bail!("usage: rust-guardian stream <source_url> [--output <path>]");
    }
    eprintln!("Stream mode not yet available for source: {}", args[0]);
    eprintln!("RTSP/V4L2 support requires Phase 2+ dependencies.");
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<()> {
    if args.is_empty() {
        anyhow::bail!("usage: rust-guardian verify <signature_dir> [--key <pubkey_path>]");
    }

    let sig_dir = Path::new(&args[0]);
    let key_path = if args.len() >= 3 && args[1] == "--key" {
        Some(Path::new(&args[2]))
    } else {
        None
    };

    let mut sig_files: Vec<_> = std::fs::read_dir(sig_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .to_str()
                .is_some_and(|s| s.ends_with(".sig.json"))
        })
        .collect();
    sig_files.sort_by_key(|e| e.file_name());

    if sig_files.is_empty() {
        eprintln!("No signature files found in {}", sig_dir.display());
        return Ok(());
    }

    let mut signatures: Vec<PrivacySignature> = Vec::new();
    for entry in &sig_files {
        let content = std::fs::read_to_string(entry.path())?;
        let sig: PrivacySignature = serde_json::from_str(&content)?;
        signatures.push(sig);
    }

    if let Some(kp) = key_path {
        let key_bytes = std::fs::read(kp)?;
        if key_bytes.len() != 32 {
            anyhow::bail!("invalid public key: expected 32 bytes");
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&key_bytes);
        let verifying_key = ed25519_dalek::VerifyingKey::from_bytes(&arr)?;
        let verifier = guardian_signer::SignatureVerifier::new(verifying_key);

        let result = verifier.verify_chain(&signatures)?;
        if result.valid {
            println!("Chain VALID: {} signatures verified", result.verified_count);
        } else {
            println!(
                "Chain BROKEN at frame {}: {} of {} verified",
                result.break_at.unwrap_or(0),
                result.verified_count,
                signatures.len()
            );
            std::process::exit(1);
        }
    } else {
        println!("Checking chain linkage ({} signatures)...", signatures.len());
        for i in 1..signatures.len() {
            if matches!(signatures[i].chain_status, ChainStatus::Normal)
                && signatures[i].prev_frame_hash != signatures[i - 1].frame_hash
            {
                println!("Chain BROKEN at frame {} (hash mismatch)", i);
                std::process::exit(1);
            }
        }
        println!("Chain linkage OK ({} frames)", signatures.len());
    }

    Ok(())
}

fn cmd_keygen(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        anyhow::bail!("usage: rust-guardian keygen <output_dir> <device_id>");
    }

    let dir = Path::new(&args[0]);
    let device_id = &args[1];

    let (_sk, pk) = guardian_signer::generate_key_pair(dir, device_id)?;
    println!("Key pair generated:");
    println!("  Private: {}/{}.key", dir.display(), device_id);
    println!("  Public:  {}/{}.pub", dir.display(), device_id);
    println!("  Public key (hex): {}", hex::encode(pk.to_bytes()));
    Ok(())
}
