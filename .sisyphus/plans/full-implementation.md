# Rust-Guardian: Full Implementation Plan (40% -> 100%)

**Created**: 2026-03-30
**Baseline**: 12 crates, 5,700 LOC, 57 tests, builds clean
**Target**: Production-ready edge privacy filter with real ML inference

---

## Critical Path

```
Wave 1 (ML inference) -> Wave 2 (real capture + stream mode) -> Wave 3 (Wasm policy + config reload)
-> Wave 4 (mTLS + metrics) -> Wave 5 (OTA A/B + synthetic replacement) -> Wave 6 (CI/CD + deploy)
-> Wave 7 (tools + models) -> Wave 8 (docs + fleet dashboard)
```

**The single most important dependency**: Nothing meaningful works until Wave 1 delivers real detection. Every downstream feature (masking accuracy, audit correctness, stream mode) depends on the detector returning real bounding boxes.

---

## Wave 1: ML Inference (THE critical gap)

**Rationale**: The entire product exists to detect and anonymize. StubDetector returning empty means 0% of the value proposition works. Everything else is infrastructure around this core.

### Task 1A: ONNX Runtime backend for guardian-detector

**Crate**: `guardian-detector`
**Files**:
- `guardian-detector/src/onnx_backend.rs` (new) — OnnxDetector implementing the Detector trait from shared_types
- `guardian-detector/src/lib.rs` (modify) — re-export OnnxDetector, feature-gate behind `onnx` feature
- `guardian-detector/Cargo.toml` (modify) — add `ort = "2"` dep under `[features] onnx = ["ort"]`
- `guardian-detector/src/preprocessing.rs` (new) — image resize, normalize, HWC->CHW, BGR->RGB conversion to input tensor
- `guardian-detector/src/postprocessing.rs` (new) — parse raw ONNX output tensors into Vec<Detection>, apply confidence threshold + NMS (reuse existing NMS from tracker module)

**Acceptance criteria**:
- `cargo test --features onnx -p guardian-detector` passes
- Unit test: load a known ONNX model, feed a 640x480 test image with a face, assert at least 1 Detection with confidence > 0.5
- Integration test: OnnxDetector implements Detector trait, can be used polymorphically
- `OnnxDetector::new(model_path, device: CPU)` constructor works

**Estimated LOC**: 450

### Task 1B: YuNet face detection model integration

**Crate**: `guardian-detector`
**Files**:
- `models/yunet_n_640_640.onnx` (new) — download YuNet ONNX from OpenCV Zoo (MIT license, ~250KB)
- `guardian-detector/src/yunet.rs` (new) — YuNet-specific pre/post processing (output format: [N, 15] with bbox + landmarks + score)
- `guardian-detector/tests/yunet_integration.rs` (new) — end-to-end test with real image
- `testdata/face_sample.jpg` (new) — test image with known face locations

**Acceptance criteria**:
- `cargo test --features onnx -p guardian-detector yunet` passes
- Detects faces in test image with IoU > 0.7 against ground truth bbox
- Inference time < 100ms on CPU for 640x640 input
- Returns category = "face" in Detection struct

**Estimated LOC**: 200

### Task 1C: Wire real detector into CLI blur command

**Crate**: `guardian-cli` (or whichever crate holds the CLI)
**Files**:
- `guardian-cli/src/main.rs` (modify) — replace StubDetector with OnnxDetector when `onnx` feature enabled
- `guardian-core/src/pipeline.rs` (modify, if needed) — ensure Pipeline accepts any Detector trait object
- `guardian-cli/Cargo.toml` (modify) — add `onnx` to default features or make it selectable

**Acceptance criteria**:
- `cargo run --features onnx -- blur testdata/face_sample.jpg output.jpg` produces an image where faces are actually blurred
- Visual verification: face region is obscured, non-face regions are untouched
- Exit code 0, audit log written

**Estimated LOC**: 80

### Task 1D: Detector feature-flag abstraction layer

**Crate**: `guardian-detector`
**Files**:
- `guardian-detector/src/backend.rs` (new) — `DetectorBackend` enum {Onnx, Ncnn, TfLite, Stub}, factory function `create_detector(config) -> Box<dyn Detector>`
- `guardian-detector/src/lib.rs` (modify) — expose factory

**Acceptance criteria**:
- `create_detector(BackendConfig::Stub)` returns StubDetector (existing)
- `create_detector(BackendConfig::Onnx { model_path })` returns OnnxDetector (when feature enabled)
- Compile-time error if you request Onnx without the feature flag
- Unit test for factory dispatch

**Estimated LOC**: 100

---

## Wave 2: Real Capture + Stream Mode

**Rationale**: With detection working, we need real input sources. File input exists; now add V4L2 (webcam) and RTSP (IP camera) for the edge use case. Stream mode CLI ties it together.

**Depends on**: Wave 1 (need real detection for meaningful stream processing)

### Task 2A: V4L2 capture backend

**Crate**: `guardian-capture`
**Files**:
- `guardian-capture/src/v4l2.rs` (new) — V4l2Source implementing the capture Source trait, uses `v4l` crate
- `guardian-capture/Cargo.toml` (modify) — add `v4l = "0.14"` behind `v4l2` feature, target_os = "linux" cfg
- `guardian-capture/src/lib.rs` (modify) — re-export, feature gate

**Acceptance criteria**:
- Compiles on Linux with `--features v4l2`
- Compiles on macOS/Windows without the feature (no build break)
- Unit test with mock device (or integration test gated behind `#[cfg(feature = "v4l2_hw_test")]`)
- Implements `Source` trait: `next_frame() -> Result<Frame>`
- Configurable resolution and FPS

**Estimated LOC**: 200

### Task 2B: RTSP capture backend

**Crate**: `guardian-capture`
**Files**:
- `guardian-capture/src/rtsp.rs` (new) — RtspSource implementing Source trait, uses `retina` crate for RTSP + H.264 decode
- `guardian-capture/Cargo.toml` (modify) — add `retina = "0.4"` behind `rtsp` feature
- `guardian-capture/src/lib.rs` (modify) — re-export

**Acceptance criteria**:
- `cargo build --features rtsp -p guardian-capture` succeeds
- Integration test with local RTSP test server (or gated behind `#[cfg(feature = "rtsp_hw_test")]`)
- Handles connection drop and reconnect (3 retries with backoff)
- Extracts H.264 NAL units, decodes to raw frames

**Estimated LOC**: 300

### Task 2C: Stream mode CLI command

**Crate**: `guardian-cli`
**Files**:
- `guardian-cli/src/commands/stream.rs` (new) — `guardian stream --source v4l2:///dev/video0 --output rtsp://... --policy default.yaml`
- `guardian-cli/src/main.rs` (modify) — register stream subcommand
- `guardian-core/src/pipeline.rs` (modify, if needed) — ensure pipeline supports continuous frame loop, not just single-image

**Acceptance criteria**:
- `guardian stream --source file:///path/to/video.mp4 --output file:///path/to/out/` processes frames continuously
- Ctrl+C triggers graceful shutdown (existing shutdown logic)
- FPS counter printed to stderr every 5 seconds
- `--dry-run` flag processes 10 frames and exits

**Estimated LOC**: 250

### Task 2D: Capture source factory

**Crate**: `guardian-capture`
**Files**:
- `guardian-capture/src/factory.rs` (new) — `create_source(uri: &str) -> Result<Box<dyn Source>>` parses URI scheme (file://, v4l2://, rtsp://)
- `guardian-capture/src/lib.rs` (modify) — expose factory

**Acceptance criteria**:
- `create_source("file:///path/to/img.jpg")` returns FileSource
- `create_source("v4l2:///dev/video0")` returns V4l2Source (with feature)
- `create_source("rtsp://...")` returns RtspSource (with feature)
- Unknown scheme returns descriptive error
- Unit tests for URI parsing

**Estimated LOC**: 80

---

## Wave 3: Wasm Policy Engine + Config Hot-Reload

**Rationale**: These are independent features that enhance runtime flexibility. Wasm policies allow user-defined logic without recompilation. Hot-reload prevents downtime for config changes on edge devices.

**Depends on**: Wave 2 (stream mode needs to be running for hot-reload to matter)

### Task 3A: Wasm policy engine with wasmtime

**Crate**: `guardian-agent`
**Files**:
- `guardian-agent/src/wasm_runtime.rs` (new) — WasmPolicyRuntime using `wasmtime` crate, implementing PolicyEngine trait
- `guardian-agent/src/wasm_abi.rs` (new) — host functions exposed to Wasm (get_time, get_zone, get_thermal_state, log)
- `guardian-agent/Cargo.toml` (modify) — add `wasmtime = "19"` behind `wasm` feature
- `guardian-agent/src/lib.rs` (modify) — re-export, keep plain Rust PolicyRuntime as fallback
- `policies/example_policy.wat` (new) — example WAT policy for testing

**Acceptance criteria**:
- Load a `.wasm` policy module at runtime
- Policy receives frame metadata (timestamp, zone_id, thermal_state) and returns masking level (0-5)
- Unit test: compile WAT to Wasm, load, execute, verify correct masking level output
- Wasm execution timeout (100ms max per frame) to prevent infinite loops
- Memory sandbox: Wasm module limited to 1MB

**Estimated LOC**: 400

### Task 3B: Wasm policy SDK (Rust guest library)

**Crate**: `guardian-policy-sdk` (new crate)
**Files**:
- `guardian-policy-sdk/Cargo.toml` (new) — `[lib] crate-type = ["cdylib"]`, target `wasm32-wasi`
- `guardian-policy-sdk/src/lib.rs` (new) — `#[no_mangle] pub extern "C" fn evaluate(...)` ABI + helper macros
- `policies/time_based.rs` (new) — example: higher anonymization during business hours

**Acceptance criteria**:
- `cargo build --target wasm32-wasi -p guardian-policy-sdk` produces a `.wasm` file
- The produced Wasm runs correctly in WasmPolicyRuntime from Task 3A
- README in crate documents the ABI contract

**Estimated LOC**: 150

### Task 3C: Config hot-reload via file watcher

**Crate**: `guardian-core`
**Files**:
- `guardian-core/src/config_watcher.rs` (new) — uses `notify` crate to watch config YAML, sends update via tokio::watch channel
- `guardian-core/Cargo.toml` (modify) — add `notify = "6"`
- `guardian-core/src/engine.rs` (modify) — subscribe to config watch channel, apply new config between frames without restart

**Acceptance criteria**:
- Modify `config.yaml` while stream is running; new masking level takes effect within 2 seconds
- Invalid config change is rejected with warning log, old config preserved
- Unit test: mock file change event, verify config update propagates
- No frame drops during config switch

**Estimated LOC**: 200

---

## Wave 4: mTLS Transport + Prometheus Metrics

**Rationale**: Security (mTLS) and observability (metrics) are prerequisites for production deployment. Independent of each other.

**Depends on**: Wave 2 (API server and stream mode must exist)

### Task 4A: mTLS for API server

**Crate**: `guardian-api`
**Files**:
- `guardian-api/src/tls.rs` (new) — TLS config builder using `rustls` + `axum-server`, loads CA cert + server cert + server key
- `guardian-api/src/server.rs` (modify) — conditionally bind with TLS when certs configured
- `guardian-api/Cargo.toml` (modify) — add `rustls = "0.23"`, `axum-server = { version = "0.7", features = ["tls-rustls"] }`
- `deploy/certs/generate_test_certs.sh` (new) — script to generate test CA + certs via openssl

**Acceptance criteria**:
- `guardian-api` starts with mTLS when `tls.cert_path`, `tls.key_path`, `tls.ca_path` configured
- Client without valid cert gets connection refused
- Client with valid cert gets 200 OK
- Falls back to plain HTTP when TLS not configured
- Integration test with self-signed certs

**Estimated LOC**: 200

### Task 4B: Prometheus metrics endpoint

**Crate**: `guardian-api`
**Files**:
- `guardian-api/src/metrics.rs` (new) — `metrics_handler()` returning Prometheus text format
- `guardian-core/src/metrics.rs` (new) — global metrics registry using `prometheus` crate: `frames_processed_total`, `detections_total`, `inference_duration_seconds`, `pipeline_duration_seconds`, `thermal_throttle_events_total`, `active_streams_gauge`
- `guardian-core/Cargo.toml` (modify) — add `prometheus = "0.13"`
- `guardian-api/src/router.rs` (modify) — mount `GET /metrics`
- `guardian-detector/src/onnx_backend.rs` (modify) — record inference duration histogram
- `guardian-core/src/pipeline.rs` (modify) — record pipeline duration histogram

**Acceptance criteria**:
- `curl http://localhost:PORT/metrics` returns valid Prometheus text format
- All 6 metrics listed above are present
- Histogram buckets are sensible for edge (10ms, 25ms, 50ms, 100ms, 250ms, 500ms, 1s)
- Grafana can scrape and display (verified manually)

**Estimated LOC**: 250

### Task 4C: mTLS for inter-device communication

**Crate**: `guardian-core`
**Files**:
- `guardian-core/src/transport.rs` (new) — mutual TLS client for device-to-device or device-to-cloud communication (audit log upload, OTA check)
- `guardian-core/Cargo.toml` (modify) — add `reqwest = { version = "0.12", features = ["rustls-tls"] }`

**Acceptance criteria**:
- Outbound HTTPS requests use client cert when configured
- Cert rotation: reload certs on SIGHUP without restart
- Unit test with mock TLS server

**Estimated LOC**: 150

---

## Wave 5: OTA A/B Partition + Synthetic Replacement

**Rationale**: These are independent quality improvements. OTA needs A/B for safe rollback on edge devices. Synthetic replacement (Level 4 masking) is a product differentiator.

**Depends on**: Wave 1 (synthetic needs detection), Wave 4 (OTA needs mTLS for secure download)

### Task 5A: OTA A/B partition manager

**Crate**: `guardian-ota`
**Files**:
- `guardian-ota/src/partition.rs` (new) — A/B partition state machine: active/standby/rollback, persisted to `/var/lib/guardian/partition.json`
- `guardian-ota/src/updater.rs` (modify) — integrate partition manager: download to standby, verify, swap active, auto-rollback on boot failure (3 consecutive fails)
- `guardian-ota/src/bootcount.rs` (new) — boot counter for rollback detection

**Acceptance criteria**:
- Unit test: simulate update cycle: download -> verify -> swap -> boot success -> confirm
- Unit test: simulate boot failure -> auto-rollback to previous partition
- Partition state survives process restart (persisted)
- Max 2 partitions (no unbounded disk growth)

**Estimated LOC**: 300

### Task 5B: Synthetic face replacement (Level 4 masking)

**Crate**: `guardian-masker`
**Files**:
- `guardian-masker/src/synthetic.rs` (new) — replace detected face with a synthetic average face, preserving head pose angle
- `models/synthetic_face_template.png` (new) — neutral synthetic face template (256x256, CC0 license)
- `guardian-masker/src/level4.rs` (modify or new) — integrate synthetic replacement into the masking level enum

**Acceptance criteria**:
- Level 4 masking produces a synthetic face overlay instead of color fill
- Synthetic face is scaled and positioned to match detection bbox
- Alpha blending at edges (no hard rectangle boundary)
- Visual test: output image looks natural at a glance (synthetic face, not a rectangle)
- Performance: < 5ms per face on CPU

**Estimated LOC**: 200

---

## Wave 6: CI/CD + Deployment Configs

**Rationale**: Before expanding to more backends (NCNN, TFLite), lock down CI to prevent regressions. Deploy configs needed for real-world installation.

**Depends on**: Waves 1-5 (CI should test everything built so far)

### Task 6A: GitHub Actions CI pipeline

**Files**:
- `.github/workflows/ci.yml` (new) — matrix build: {os: [ubuntu-latest, macos-latest], features: [default, onnx]}
- `.github/workflows/ci.yml` — steps: checkout, rust toolchain (stable), cargo fmt check, cargo clippy, cargo test, cargo build --release

**Acceptance criteria**:
- Push to `main` or PR triggers CI
- All 57+ existing tests pass
- Clippy warnings = 0 (deny warnings)
- Fmt check passes
- Build artifacts cached between runs
- Badge in README

**Estimated LOC**: 80

### Task 6B: Docker multi-stage build

**Files**:
- `deploy/docker/Dockerfile.cpu` (new) — multi-stage: builder (rust:1.77) + runtime (debian:bookworm-slim), copies binary + models
- `deploy/docker/Dockerfile.cuda` (new) — same but with NVIDIA CUDA base image + ort CUDA support
- `deploy/docker/docker-compose.yml` (new) — guardian-api + prometheus + grafana stack
- `deploy/docker/.dockerignore` (new)

**Acceptance criteria**:
- `docker build -f deploy/docker/Dockerfile.cpu -t guardian:cpu .` succeeds
- Container runs `guardian blur testdata/face_sample.jpg /tmp/out.jpg` correctly
- Final image size < 200MB (CPU variant)
- Non-root user in container
- Health check endpoint configured

**Estimated LOC**: 120

### Task 6C: systemd service unit

**Files**:
- `deploy/systemd/guardian.service` (new) — systemd unit for stream mode daemon
- `deploy/systemd/guardian.conf` (new) — environment file (model path, config path, log level)
- `deploy/systemd/install.sh` (new) — install script: copy binary, create user, enable service

**Acceptance criteria**:
- `systemctl start guardian` starts the stream mode
- `systemctl stop guardian` triggers graceful shutdown
- Auto-restart on crash (Restart=on-failure)
- Logs to journald with structured tracing

**Estimated LOC**: 60

### Task 6D: Cross-compilation setup for ARM (RPi)

**Files**:
- `.cargo/config.toml` (new or modify) — target definitions for `aarch64-unknown-linux-gnu` and `armv7-unknown-linux-gnueabihf`
- `deploy/cross/Cross.toml` (new) — cross-rs configuration
- `.github/workflows/cross.yml` (new) — CI job for ARM cross-compilation

**Acceptance criteria**:
- `cross build --target aarch64-unknown-linux-gnu --release` succeeds
- Binary runs on Raspberry Pi 4 (manual verification or QEMU in CI)
- ONNX Runtime ARM build included

**Estimated LOC**: 50

---

## Wave 7: Additional ML Backends + Tools

**Rationale**: NCNN for lightweight edge (RPi without ONNX Runtime overhead), TFLite for Coral TPU. Tools for model optimization.

**Depends on**: Wave 6 (cross-compilation for ARM), Wave 1 (detector abstraction)

### Task 7A: NCNN backend for guardian-detector

**Crate**: `guardian-detector`
**Files**:
- `guardian-detector/src/ncnn_backend.rs` (new) — NcnnDetector implementing Detector trait, uses `ncnn-rs` crate
- `guardian-detector/Cargo.toml` (modify) — add `ncnn-rs` behind `ncnn` feature
- `guardian-detector/src/backend.rs` (modify) — add NCNN to factory

**Acceptance criteria**:
- `cargo build --features ncnn -p guardian-detector` succeeds
- Same YuNet model (converted to NCNN format) detects faces
- Inference time < 200ms on RPi 4 (4-thread)
- Implements same Detector trait — pipeline code unchanged

**Estimated LOC**: 250

### Task 7B: TFLite backend for guardian-detector

**Crate**: `guardian-detector`
**Files**:
- `guardian-detector/src/tflite_backend.rs` (new) — TfLiteDetector implementing Detector trait
- `guardian-detector/Cargo.toml` (modify) — add `tflite` behind `tflite` feature
- `guardian-detector/src/backend.rs` (modify) — add TFLite to factory

**Acceptance criteria**:
- `cargo build --features tflite -p guardian-detector` succeeds
- YuNet TFLite model detects faces
- EdgeTPU delegate works when Coral connected (feature-gated hw test)

**Estimated LOC**: 250

### Task 7C: Model quantization tool

**Files**:
- `tools/quantize.py` (new) — ONNX model quantization (FP32 -> FP16, INT8 with calibration)
- `tools/requirements.txt` (new) — onnxruntime, onnx, numpy
- `tools/calibrate.py` (new) — generate calibration data from sample images for INT8 quantization

**Acceptance criteria**:
- `python tools/quantize.py --input models/yunet.onnx --output models/yunet_int8.onnx --precision int8 --calibration testdata/`
- Quantized model is smaller (at least 2x for INT8)
- Accuracy drop < 5% mAP on test set

**Estimated LOC**: 200

### Task 7D: Model conversion tool (ONNX -> NCNN/TFLite)

**Files**:
- `tools/convert_ncnn.py` (new) — ONNX to NCNN param+bin conversion
- `tools/convert_tflite.py` (new) — ONNX to TFLite conversion
- `tools/requirements.txt` (modify) — add dependencies

**Acceptance criteria**:
- Converted models produce same detections (IoU > 0.95) as original ONNX
- Output files placed in `models/` with correct naming convention

**Estimated LOC**: 150

---

## Wave 8: Documentation + Compliance + Fleet Dashboard

**Rationale**: Final wave. Docs are needed for compliance (GDPR DPIA is legally required). Fleet dashboard is enterprise feature (lowest priority for MVP).

**Depends on**: All previous waves (docs describe what exists)

### Task 8A: Threat model document

**Files**:
- `docs/THREAT_MODEL.md` (new) — STRIDE analysis: edge device threats, model tampering, audit log integrity, supply chain (OTA), network (mTLS), physical access

**Acceptance criteria**:
- Covers all 6 STRIDE categories
- Each threat has: description, likelihood, impact, mitigation (referencing actual code: signer, mTLS, audit, OTA verification)
- Reviewed against OWASP IoT Top 10

**Estimated LOC**: 300 (markdown)

### Task 8B: DPIA template

**Files**:
- `docs/DPIA_TEMPLATE.md` (new) — Data Protection Impact Assessment template per GDPR Art. 35
- Sections: processing description, necessity assessment, risk assessment, mitigation measures

**Acceptance criteria**:
- Follows ICO DPIA template structure
- References guardian-audit GDPR features (data minimization, retention, subject rights)
- Fill-in-the-blank sections for deployer-specific details

**Estimated LOC**: 200 (markdown)

### Task 8C: Compliance matrix

**Files**:
- `docs/COMPLIANCE_MATRIX.md` (new) — matrix of requirements vs. implementation status for GDPR, CCPA, PIPL, LGPD

**Acceptance criteria**:
- Table format: Requirement | GDPR Article | Implementation | Status | Notes
- All GDPR Chapter III rights covered (access, rectification, erasure, portability, objection)
- Maps to guardian-api GDPR endpoints

**Estimated LOC**: 200 (markdown)

### Task 8D: Fleet management dashboard (basic)

**Crate**: `guardian-dashboard` (new crate, or separate repo)
**Files**:
- `guardian-dashboard/src/main.rs` (new) — Axum server serving static HTML + REST API
- `guardian-dashboard/src/api.rs` (new) — device registration, status aggregation, config push
- `guardian-dashboard/static/index.html` (new) — minimal SPA (vanilla JS or htmx) showing device list, status, metrics
- `guardian-dashboard/src/device_registry.rs` (new) — SQLite-backed device inventory

**Acceptance criteria**:
- Dashboard shows list of registered devices with last-seen timestamp
- Each device shows: status (online/offline), current FPS, thermal state, model version
- Push config update to a device (calls device's guardian-api)
- Basic auth on dashboard

**Estimated LOC**: 600

### Task 8E: Architecture documentation

**Files**:
- `docs/ARCHITECTURE.md` (new) — crate dependency graph, data flow diagram, trait hierarchy, feature flag matrix

**Acceptance criteria**:
- Mermaid diagrams for: crate graph, frame pipeline flow, auth flow
- Feature flag table: feature name, crates affected, purpose
- Deployment topology diagram (single device, fleet)

**Estimated LOC**: 250 (markdown)

---

## Summary Table

| Wave | Duration | Tasks | Total LOC | Cumulative Progress |
|------|----------|-------|-----------|-------------------|
| 1 — ML Inference | 2 weeks | 4 (1A-1D) | ~830 | 55% |
| 2 — Real Capture + Stream | 2 weeks | 4 (2A-2D) | ~830 | 65% |
| 3 — Wasm + Hot-Reload | 2 weeks | 3 (3A-3C) | ~750 | 72% |
| 4 — mTLS + Metrics | 1.5 weeks | 3 (4A-4C) | ~600 | 78% |
| 5 — OTA A/B + Synthetic | 1.5 weeks | 2 (5A-5B) | ~500 | 83% |
| 6 — CI/CD + Deploy | 1 week | 4 (6A-6D) | ~310 | 88% |
| 7 — ML Backends + Tools | 2 weeks | 4 (7A-7D) | ~850 | 94% |
| 8 — Docs + Dashboard | 2 weeks | 5 (8A-8E) | ~1,550 | 100% |
| **Total** | **~14 weeks** | **29 tasks** | **~6,220** | |

**Final codebase**: ~11,900 LOC (5,700 existing + 6,220 new), ~30 tasks, production-ready

---

## Dependency Graph (Mermaid)

```mermaid
graph TD
    W1A[1A: ONNX Backend] --> W1C[1C: Wire to CLI]
    W1B[1B: YuNet Model] --> W1C
    W1A --> W1D[1D: Detector Factory]

    W1C --> W2C[2C: Stream CLI]
    W1D --> W7A[7A: NCNN Backend]
    W1D --> W7B[7B: TFLite Backend]

    W2A[2A: V4L2] --> W2D[2D: Source Factory]
    W2B[2B: RTSP] --> W2D
    W2D --> W2C

    W2C --> W3C[3C: Config Hot-Reload]
    W2C --> W3A[3A: Wasm Runtime]
    W3A --> W3B[3B: Wasm SDK]

    W2C --> W4A[4A: mTLS API]
    W2C --> W4B[4B: Prometheus]
    W4A --> W4C[4C: mTLS Transport]

    W1C --> W5B[5B: Synthetic Replacement]
    W4C --> W5A[5A: OTA A/B]

    W5A --> W6A[6A: CI]
    W5B --> W6A
    W6A --> W6B[6B: Docker]
    W6A --> W6C[6C: systemd]
    W6A --> W6D[6D: Cross-compile ARM]

    W6D --> W7A
    W7A --> W7C[7C: Quantization]
    W7A --> W7D[7D: Conversion]

    W6A --> W8A[8A: Threat Model]
    W6A --> W8B[8B: DPIA]
    W6A --> W8C[8C: Compliance Matrix]
    W6A --> W8E[8E: Architecture Docs]
    W4B --> W8D[8D: Fleet Dashboard]
```

---

## Risk Register

| Risk | Impact | Mitigation |
|------|--------|-----------|
| `ort` crate v2 API breaking changes | Wave 1 blocked | Pin exact version, test with `cargo update --dry-run` |
| YuNet ONNX model format mismatch | Wave 1 delayed | Download from OpenCV Zoo (canonical source), validate tensor shapes in test |
| V4L2 crate doesn't support target camera | Wave 2 limited | Fall back to `nokhwa` crate as alternative |
| wasmtime binary size bloat (20MB+) | Binary too large for edge | Use `wasmtime` with `cranelift` feature only, strip debug symbols |
| NCNN cross-compilation fails | Wave 7 blocked | Use pre-built NCNN static libs from GitHub releases |
| ONNX Runtime ARM build issues | Wave 6D blocked | Use `ort` crate's `download-binaries` feature which handles platform detection |
