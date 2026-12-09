//! Axum HTTP routes for Python-free BiRefNet-JAX server inference.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use birefnet_core::{compose_rgba_cutout, encode_png_luma, encode_png_rgba, mask_to_luma};
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::engine::{PjrtEngine, ServerInfo};

const MAX_IMAGE_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
struct AppState {
    engine: Arc<PjrtEngine>,
}

#[derive(Debug, Deserialize)]
struct SegmentQuery {
    /// Output format: `"rgba"` (default) or `"mask"`.
    #[serde(default = "default_format")]
    format: String,
    /// Whether to apply two-pass blur-fusion foreground refinement (default `true`).
    #[serde(default = "default_refine")]
    refine: bool,
}

fn default_format() -> String {
    "rgba".to_owned()
}

const fn default_refine() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    #[serde(flatten)]
    info: ServerInfo,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

/// Builds the Axum router exposing `GET /health` and `POST /segment`.
pub fn build_router(engine: Arc<PjrtEngine>) -> Router {
    let state = AppState { engine };
    Router::new()
        .route("/health", get(health_handler))
        .route("/segment", post(segment_handler))
        .layer(DefaultBodyLimit::max(MAX_IMAGE_BODY_BYTES))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok",
        info: state.engine.info().clone(),
    })
}

async fn segment_handler(
    State(state): State<AppState>,
    Query(query): Query<SegmentQuery>,
    body: Bytes,
) -> Response {
    if body.is_empty() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "request body must contain image bytes",
        );
    }

    let decoded = match tokio::task::spawn_blocking(move || image::load_from_memory(&body)).await {
        Ok(Ok(img)) => img.to_rgb8(),
        Ok(Err(err)) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                &format!("invalid input image: {err}"),
            );
        }
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("image decode task failed: {err}"),
            );
        }
    };

    let result = match state.engine.segment_rgb(&decoded).await {
        Ok(res) => res,
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("PJRT inference failed: {err:#}"),
            );
        }
    };

    let width = decoded.width();
    let height = decoded.height();
    let format = query.format;
    let refine = query.refine;
    let inference_ms = result.inference_time.as_secs_f64() * 1000.0;
    let alpha = result.alpha;

    let png_res = tokio::task::spawn_blocking(move || match format.as_str() {
        "mask" => {
            let luma = mask_to_luma(&alpha, width, height)?;
            encode_png_luma(&luma)
        }
        "rgba" => {
            let rgba = compose_rgba_cutout(&decoded, &alpha, refine)?;
            encode_png_rgba(&rgba)
        }
        other => Err(birefnet_core::Error::from(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("unsupported format '{other}' (expected 'rgba' or 'mask')"),
        ))),
    })
    .await;

    let png_bytes = match png_res {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) if err.is_io() => {
            return json_error(StatusCode::BAD_REQUEST, &err.to_string());
        }
        Ok(Err(err)) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("postprocessing failed: {err}"),
            );
        }
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("postprocessing task failed: {err}"),
            );
        }
    };

    info!(
        width,
        height,
        inference_ms = format_args!("{inference_ms:.2}"),
        output_bytes = png_bytes.len(),
        "served segmentation request"
    );

    let mut response = (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "image/png")],
        png_bytes,
    )
        .into_response();
    if let Ok(val) = HeaderValue::from_str(&format!("{inference_ms:.2}")) {
        response.headers_mut().insert("x-inference-ms", val);
    }
    response
}

fn json_error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(ErrorBody {
            error: message.to_owned(),
        }),
    )
        .into_response()
}
