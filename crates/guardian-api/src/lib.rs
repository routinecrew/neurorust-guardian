//! guardian-api — REST API + SSE real-time events.
//!
//! Axum-based API server providing:
//! - Health check and system status
//! - Configuration management
//! - Real-time event streaming via SSE
//! - Data subject rights endpoints (GDPR)

use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use guardian_core::contracts::*;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use tokio::sync::broadcast;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::info;

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub event_sender: EventSender,
    pub device_id: String,
    pub start_time: std::time::Instant,
    pub config: GuardianConfig,
}

/// Health response.
#[derive(Serialize, Deserialize)]
struct HealthResponse {
    status: String,
    version: String,
    device_id: String,
    uptime_secs: u64,
}

/// Status response.
#[derive(Serialize)]
struct StatusResponse {
    device_id: String,
    uptime_secs: u64,
    anonymization_level: u8,
    signer_enabled: bool,
    thermal_enabled: bool,
    ota_enabled: bool,
}

/// Data subject request.
#[derive(Deserialize)]
struct DataSubjectRequest {
    request_type: String, // "access" | "deletion" | "portability"
    subject_id: String,
    #[serde(default)]
    #[allow(dead_code)]
    description: Option<String>,
}

/// Data subject response.
#[derive(Serialize)]
struct DataSubjectResponse {
    request_id: String,
    status: String,
    message: String,
}

/// Build the API router.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/api/v1/health", get(health_handler))
        .route("/api/v1/status", get(status_handler))
        .route("/api/v1/events/stream", get(sse_handler))
        .route(
            "/api/v1/data-subject/request",
            post(data_subject_handler),
        )
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Start the API server.
pub async fn start_server(state: AppState, address: &str) -> Result<()> {
    let router = build_router(state);
    let listener = tokio::net::TcpListener::bind(address).await?;
    info!(address, "API server started");
    axum::serve(listener, router).await?;
    Ok(())
}

/// Start the API server with graceful shutdown.
pub async fn start_server_with_shutdown(
    state: AppState,
    address: &str,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    let router = build_router(state);
    let listener = tokio::net::TcpListener::bind(address).await?;
    info!(address, "API server started");

    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = shutdown.changed().await;
        })
        .await?;

    info!("API server stopped");
    Ok(())
}

// ============================================================
// Handlers
// ============================================================

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        device_id: state.device_id.clone(),
        uptime_secs: state.start_time.elapsed().as_secs(),
    })
}

async fn status_handler(State(state): State<AppState>) -> Json<StatusResponse> {
    Json(StatusResponse {
        device_id: state.device_id.clone(),
        uptime_secs: state.start_time.elapsed().as_secs(),
        anonymization_level: state.config.masker.level,
        signer_enabled: state
            .config
            .signer
            .as_ref()
            .is_some_and(|s| s.enabled),
        thermal_enabled: state
            .config
            .thermal
            .as_ref()
            .is_some_and(|t| t.enabled),
        ota_enabled: state.config.ota.as_ref().is_some_and(|o| o.enabled),
    })
}

async fn sse_handler(
    State(state): State<AppState>,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let rx = state.event_sender.subscribe();

    let stream = async_stream::stream! {
        let mut rx = rx;
        loop {
            match rx.recv().await {
                Ok(event) => {
                    let json = serde_json::to_string(&event).unwrap_or_default();
                    let event_type = match &event {
                        GuardianEvent::Detection { .. } => "detection",
                        GuardianEvent::FrameProcessed { .. } => "frame_processed",
                        GuardianEvent::SignatureCreated { .. } => "signature_created",
                        GuardianEvent::ChainReset { .. } => "chain_reset",
                        GuardianEvent::AccuracyWarning { .. } => "accuracy_warning",
                        GuardianEvent::ThermalWarning { .. } => "thermal_warning",
                        GuardianEvent::OtaUpdate { .. } => "ota_update",
                        GuardianEvent::PolicyChanged { .. } => "policy_changed",
                        GuardianEvent::AuditLog { .. } => "audit_log",
                        GuardianEvent::SystemStatus { .. } => "system_status",
                    };
                    yield Ok(Event::default().event(event_type).data(json));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    };

    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn data_subject_handler(
    State(state): State<AppState>,
    Json(request): Json<DataSubjectRequest>,
) -> impl IntoResponse {
    let request_id = uuid::Uuid::new_v4().to_string();

    info!(
        request_id = %request_id,
        request_type = %request.request_type,
        subject_id = %request.subject_id,
        "data subject request received"
    );

    // Emit audit event
    let _ = state.event_sender.send(GuardianEvent::AuditLog {
        timestamp_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64,
        action: format!("data_subject_{}", request.request_type),
        details: format!(
            "subject={}, request_id={}",
            request.subject_id, request_id
        ),
    });

    let message = match request.request_type.as_str() {
        "access" => {
            "Access request recorded. Audit logs containing detection coordinates \
             for the specified subject will be compiled within 30 days."
        }
        "deletion" => {
            "Deletion request recorded. Note: Rust-Guardian does not store original \
             frames (SecureBytes purge). Only audit log coordinates may reference the subject."
        }
        "portability" => {
            "Portability request recorded. Detection metadata will be exported \
             in machine-readable JSON format within 30 days."
        }
        _ => "Unknown request type. Supported: access, deletion, portability.",
    };

    (
        StatusCode::ACCEPTED,
        Json(DataSubjectResponse {
            request_id,
            status: "accepted".to_string(),
            message: message.to_string(),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn test_state() -> AppState {
        let (sender, _) = broadcast::channel(16);
        AppState {
            event_sender: sender,
            device_id: "test-device".to_string(),
            start_time: std::time::Instant::now(),
            config: guardian_core::mock::test_config(),
        }
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let state = test_state();
        let app = build_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let health: HealthResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(health.status, "ok");
        assert_eq!(health.device_id, "test-device");
    }

    #[tokio::test]
    async fn test_status_endpoint() {
        let state = test_state();
        let app = build_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_data_subject_request() {
        let state = test_state();
        let app = build_router(state);

        let body = serde_json::json!({
            "request_type": "access",
            "subject_id": "user-123"
        });

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/data-subject/request")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::ACCEPTED);
    }
}
