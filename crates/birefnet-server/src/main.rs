//! Python-free BiRefNet-JAX server binary backed by the OpenXLA PJRT C API.

mod engine;
mod http;

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use birefnet_core::{DType, compose_rgba_cutout, f32_to_dtype_bytes, mask_to_luma};
use clap::{Parser, Subcommand};
use mimalloc::MiMalloc;
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::engine::{PjrtEngine, PjrtPluginSource};
use crate::http::build_router;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Debug, Parser)]
#[command(
    name = "birefnet-server",
    about = "Python-free BiRefNet-JAX server inference over OpenXLA PJRT (AOT .pjrt or portable StableHLO)."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start an Axum HTTP server exposing `GET /health` and `POST /segment`.
    Serve {
        /// Exported `birefnet-jax` bundle directory (`--format pjrt` or `--format vhlo`).
        #[arg(long)]
        bundle: PathBuf,
        /// PJRT plugin: `"cpu"` (built-in) or path to a shared library (e.g. `xla_cuda_plugin.so`).
        #[arg(long, default_value = "cpu", env = "BIREFNET_PJRT_PLUGIN")]
        plugin: String,
        /// Socket address to listen on.
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
    },
    /// Run a single-shot PJRT inference on a local image (useful for smoke & parity checks).
    Infer {
        /// Exported `birefnet-jax` bundle directory (`--format pjrt` or `--format vhlo`).
        #[arg(long)]
        bundle: PathBuf,
        /// PJRT plugin: `"cpu"` (built-in) or path to a shared library (e.g. `xla_cuda_plugin.so`).
        #[arg(long, default_value = "cpu", env = "BIREFNET_PJRT_PLUGIN")]
        plugin: String,
        /// Input RGB image file.
        input: PathBuf,
        /// Output RGBA cutout PNG path.
        #[arg(short, long)]
        output: PathBuf,
        /// Optional grayscale alpha mask PNG output path.
        #[arg(long)]
        mask_output: Option<PathBuf>,
        /// Disable two-pass blur-fusion foreground color refinement.
        #[arg(long)]
        no_refine: bool,
        /// Optional path to write raw little-endian float32 logits for parity testing.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Serve {
            bundle,
            plugin,
            bind,
        } => {
            let engine = Arc::new(PjrtEngine::spawn(
                &bundle,
                PjrtPluginSource::parse(&plugin),
            )?);
            let app = build_router(Arc::clone(&engine));
            let listener = tokio::net::TcpListener::bind(bind)
                .await
                .with_context(|| format!("failed to bind {bind}"))?;
            info!(
                addr = %bind,
                model = %engine.info().model_name,
                platform = %engine.info().platform_name,
                device = %engine.info().device_kind,
                mode = engine.info().artifact_mode,
                "BiRefNet PJRT HTTP server listening"
            );
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
                .context("HTTP server failed")?;
        }
        Command::Infer {
            bundle,
            plugin,
            input,
            output,
            mask_output,
            no_refine,
            dump_logits,
        } => {
            let engine = PjrtEngine::spawn(&bundle, PjrtPluginSource::parse(&plugin))?;
            let rgb = image::open(&input)
                .with_context(|| format!("failed to read input image {}", input.display()))?
                .to_rgb8();

            let result = engine.segment_rgb(&rgb).await?;
            info!(
                inference_ms = format_args!("{:.2}", result.inference_time.as_secs_f64() * 1000.0),
                platform = %engine.info().platform_name,
                device = %engine.info().device_kind,
                "PJRT inference complete"
            );

            if let Some(logits_path) = dump_logits {
                if let Some(parent) = logits_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&logits_path, f32_to_dtype_bytes(&result.logits, DType::F32))
                    .with_context(|| {
                        format!("failed to write logits to {}", logits_path.display())
                    })?;
            }

            if let Some(mask_path) = mask_output {
                if let Some(parent) = mask_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                let mask_img = mask_to_luma(&result.alpha, rgb.width(), rgb.height())?;
                mask_img
                    .save(&mask_path)
                    .with_context(|| format!("failed to save mask {}", mask_path.display()))?;
            }

            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let rgba = compose_rgba_cutout(&rgb, &result.alpha, !no_refine)?;
            rgba.save(&output)
                .with_context(|| format!("failed to save cutout {}", output.display()))?;
            info!(output = %output.display(), "saved RGBA cutout");
        }
    }

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("received Ctrl-C, shutting down server");
}
