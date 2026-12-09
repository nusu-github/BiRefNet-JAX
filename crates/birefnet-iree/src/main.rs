//! Standalone Python-free BiRefNet-JAX client CLI backed by IREE (`.vmfb` HAL/VM runtime).

mod engine;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use birefnet_core::{DType, compose_rgba_cutout, f32_to_dtype_bytes, mask_to_luma};
use clap::Parser;
use mimalloc::MiMalloc;
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::engine::{IreeDriver, IreeEngine};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp"];

#[derive(Debug, Parser)]
#[command(
    name = "birefnet-iree",
    about = "Python-free BiRefNet-JAX inference over IREE (.vmfb) for CPU, Vulkan, and Metal."
)]
struct Cli {
    /// IREE bundle directory created by `birefnet-jax export --format iree`.
    #[arg(long)]
    bundle: PathBuf,

    /// Input image file or directory of images.
    input: PathBuf,

    /// Output RGBA cutout PNG file (single image) or output directory (batch directory).
    #[arg(short, long)]
    output: PathBuf,

    /// Optional grayscale alpha mask PNG file (single image) or directory.
    #[arg(long)]
    mask_output: Option<PathBuf>,

    /// IREE HAL runtime driver (`auto` matches `target_backend` from `metadata.json`).
    #[arg(long, value_enum, default_value_t = IreeDriver::Auto)]
    driver: IreeDriver,

    /// Disable two-pass blur-fusion foreground color refinement.
    #[arg(long)]
    no_refine: bool,

    /// Optional path to dump raw little-endian float32 logits (single-image mode) for parity checks.
    #[arg(long)]
    dump_logits: Option<PathBuf>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let engine = IreeEngine::load(&cli.bundle, cli.driver)?;
    let images = collect_input_images(&cli.input)?;
    let is_batch = cli.input.is_dir() || images.len() > 1;

    if is_batch {
        fs::create_dir_all(&cli.output)?;
        if let Some(mask_dir) = &cli.mask_output {
            fs::create_dir_all(mask_dir)?;
        }
    }

    for img_path in &images {
        let rgb = image::open(img_path)
            .with_context(|| format!("failed to read input image {}", img_path.display()))?
            .to_rgb8();

        let result = engine.segment_rgb(&rgb)?;
        info!(
            input = %img_path.display(),
            inference_ms = format_args!("{:.2}", result.inference_time.as_secs_f64() * 1000.0),
            "IREE inference complete"
        );

        if let Some(logits_path) = &cli.dump_logits
            && !is_batch
        {
            ensure_parent_dir(logits_path)?;
            fs::write(logits_path, f32_to_dtype_bytes(&result.logits, DType::F32))
                .with_context(|| format!("failed to write logits to {}", logits_path.display()))?;
        }

        if let Some(mask_dest) = &cli.mask_output {
            let dest = if is_batch {
                let stem = img_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image");
                mask_dest.join(format!("{stem}_mask.png"))
            } else {
                mask_dest.clone()
            };
            ensure_parent_dir(&dest)?;
            let mask_img = mask_to_luma(&result.alpha, rgb.width(), rgb.height())?;
            mask_img
                .save(&dest)
                .with_context(|| format!("failed to save mask {}", dest.display()))?;
        }

        let rgba_dest = if is_batch {
            let stem = img_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("image");
            cli.output.join(format!("{stem}_rgba.png"))
        } else {
            cli.output.clone()
        };
        ensure_parent_dir(&rgba_dest)?;
        let rgba = compose_rgba_cutout(&rgb, &result.alpha, !cli.no_refine)?;
        rgba.save(&rgba_dest)
            .with_context(|| format!("failed to save cutout {}", rgba_dest.display()))?;
    }

    info!(count = images.len(), output = %cli.output.display(), "IREE segmentation complete");
    Ok(())
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn collect_input_images(input: &Path) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(input)? {
            let path = entry?.path();
            if path.is_file()
                && let Some(ext) = path.extension().and_then(|e| e.to_str())
                && IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
            {
                files.push(path);
            }
        }
        files.sort();
        if files.is_empty() {
            bail!("no supported image files found in {}", input.display());
        }
        return Ok(files);
    }
    bail!("input path does not exist: {}", input.display())
}
