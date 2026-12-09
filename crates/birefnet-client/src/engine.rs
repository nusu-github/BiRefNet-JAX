//! Google LiteRT 2.x on-device inference adapter (XNNPACK CPU + ML Drift GPU).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use birefnet_core::{ArtifactKind, BundleMetadata, postprocess_mask, preprocess_rgb};
use clap::ValueEnum;
use image::RgbImage;
use litert::{
    Accelerators, CompilationOptions, CompiledModel, ElementType, Environment, LogSeverity, Model,
    TensorBuffer, set_global_log_severity,
};
use tracing::info;

/// Hardware accelerator preference for Google LiteRT compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AcceleratorMode {
    /// Prefer ML Drift GPU accelerator and fall back to XNNPACK CPU automatically.
    Auto,
    /// Force XNNPACK CPU execution.
    Cpu,
    /// Require GPU accelerator (ML Drift WebGPU/Metal/OpenCL).
    Gpu,
}

impl AcceleratorMode {
    fn to_litert(self) -> Accelerators {
        match self {
            Self::Auto => Accelerators::GPU | Accelerators::CPU,
            Self::Cpu => Accelerators::CPU,
            Self::Gpu => Accelerators::GPU,
        }
    }
}

/// Output of a single on-device BiRefNet segmentation run.
#[derive(Debug)]
pub struct ClientSegmentationResult {
    /// Raw float32 logits at model output resolution.
    pub logits: Vec<f32>,
    /// Postprocessed `[0.0, 1.0]` alpha matte resized to the original input image size.
    pub alpha: Vec<f32>,
    /// Pure LiteRT execution time (`CompiledModel::run`).
    pub inference_time: Duration,
}

/// Compiled LiteRT model plus reusable host tensor buffers.
pub struct LitertEngine {
    compiled: CompiledModel,
    inputs: Vec<TensorBuffer>,
    outputs: Vec<TensorBuffer>,
    input_hw: (usize, usize),
    output_hw: (usize, usize),
    fully_accelerated: bool,
    model_label: String,
}

impl std::fmt::Debug for LitertEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LitertEngine")
            .field("model_label", &self.model_label)
            .field("input_hw", &self.input_hw)
            .field("output_hw", &self.output_hw)
            .field("fully_accelerated", &self.fully_accelerated)
            .finish_non_exhaustive()
    }
}

impl LitertEngine {
    /// Loads a `.tflite` model (from either a `birefnet-jax export --format litert` bundle
    /// directory or a standalone `.tflite` file) and compiles it for the requested accelerator.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file is missing, has an unexpected tensor signature, or
    /// fails LiteRT compilation.
    pub fn load(model_or_bundle: &Path, accelerator: AcceleratorMode) -> Result<Self> {
        let _ = set_global_log_severity(LogSeverity::Error);

        let (tflite_path, model_label) = resolve_model_path(model_or_bundle)?;
        let load_start = Instant::now();

        let env = Environment::new().context("failed to initialize LiteRT environment")?;
        let model = Model::from_file(&tflite_path)
            .with_context(|| format!("failed to load LiteRT model {}", tflite_path.display()))?;
        let sig = model
            .signature(0)
            .context("LiteRT model does not expose signature 0")?;

        if sig.input_count()? != 1 || sig.output_count()? != 1 {
            bail!(
                "expected 1 input and 1 output tensor, got {} -> {}",
                sig.input_count()?,
                sig.output_count()?
            );
        }

        let in_shape = sig.input_shape(0)?;
        let out_shape = sig.output_shape(0)?;
        if in_shape.element_type != ElementType::Float32
            || out_shape.element_type != ElementType::Float32
        {
            bail!(
                "birefnet-client expects float32 I/O tensors, got {:?} -> {:?}",
                in_shape.element_type,
                out_shape.element_type
            );
        }

        let [in_b, in_h, in_w, in_c] = parse_nhwc_dims(&in_shape.dims, "input")?;
        let [out_b, out_h, out_w, out_c] = parse_nhwc_dims(&out_shape.dims, "output")?;
        if in_b != 1 || out_b != 1 || in_c != 3 || out_c != 1 {
            bail!(
                "expected [1, H, W, 3] -> [1, H, W, 1] NHWC tensors, got {:?} -> {:?}",
                in_shape.dims,
                out_shape.dims
            );
        }

        let input_buf = TensorBuffer::managed_host(&env, &in_shape)
            .context("failed to allocate LiteRT input tensor buffer")?;
        let output_buf = TensorBuffer::managed_host(&env, &out_shape)
            .context("failed to allocate LiteRT output tensor buffer")?;

        let options = CompilationOptions::new()
            .context("failed to allocate LiteRT compilation options")?
            .with_accelerators(accelerator.to_litert())
            .context("failed to configure LiteRT accelerators")?;
        let compiled = CompiledModel::new(env, model, &options)
            .context("failed to compile LiteRT model for requested accelerator")?;

        let fully_accelerated = compiled.is_fully_accelerated().unwrap_or(false);
        info!(
            elapsed_ms = load_start.elapsed().as_millis(),
            model = %model_label,
            input_hw = ?(in_h, in_w),
            output_hw = ?(out_h, out_w),
            ?accelerator,
            fully_accelerated,
            "LiteRT compiled model ready"
        );

        Ok(Self {
            compiled,
            inputs: vec![input_buf],
            outputs: vec![output_buf],
            input_hw: (in_h, in_w),
            output_hw: (out_h, out_w),
            fully_accelerated,
            model_label,
        })
    }

    /// Runs raw NHWC `f32` inference through LiteRT and returns raw `f32` logits.
    ///
    /// # Errors
    ///
    /// Returns an error if input length mismatches the model signature or execution fails.
    pub fn infer_logits(&mut self, input_f32: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let expected_in = self.input_hw.0 * self.input_hw.1 * 3;
        if input_f32.len() != expected_in {
            bail!(
                "input length mismatch: expected {expected_in} floats for {}x{}x3, got {}",
                self.input_hw.0,
                self.input_hw.1,
                input_f32.len()
            );
        }

        let mut write_guard = self.inputs[0]
            .lock_for_write::<f32>()
            .context("failed to lock LiteRT input buffer")?;
        write_guard.copy_from_slice(input_f32);
        drop(write_guard);

        let start = Instant::now();
        self.compiled
            .run(&mut self.inputs, &mut self.outputs)
            .context("LiteRT CompiledModel::run failed")?;
        let elapsed = start.elapsed();

        let logits = {
            let guard = self.outputs[0]
                .lock_for_read::<f32>()
                .context("failed to lock LiteRT output buffer")?;
            guard.to_vec()
        };
        Ok((logits, elapsed))
    }

    /// Runs full preprocessing, LiteRT inference, and `align_corners=True` mask postprocessing.
    ///
    /// # Errors
    ///
    /// Returns an error if preprocessing, LiteRT execution, or postprocessing fails.
    pub fn segment_rgb(&mut self, rgb: &RgbImage) -> Result<ClientSegmentationResult> {
        let orig_h = rgb.height() as usize;
        let orig_w = rgb.width() as usize;
        let input_f32 = preprocess_rgb(rgb, self.input_hw.0, self.input_hw.1)?;
        let (logits, inference_time) = self.infer_logits(&input_f32)?;
        let alpha = postprocess_mask(&logits, self.output_hw.0, self.output_hw.1, orig_h, orig_w)?;

        Ok(ClientSegmentationResult {
            logits,
            alpha,
            inference_time,
        })
    }
}

fn resolve_model_path(path: &Path) -> Result<(PathBuf, String)> {
    if path.is_dir() {
        let meta = BundleMetadata::load_from_dir(path)
            .with_context(|| format!("failed to load bundle metadata from {}", path.display()))?;
        match meta.resolve_artifact(path)? {
            ArtifactKind::LitertModel(model_path) => Ok((model_path, meta.model_name)),
            other => bail!(
                "bundle {} contains {}, not a LiteRT .tflite model (use `birefnet-server` for PJRT/StableHLO bundles)",
                path.display(),
                other.path().display()
            ),
        }
    } else if path.is_file() {
        let label = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("litert")
            .to_owned();
        Ok((path.to_path_buf(), label))
    } else {
        bail!("LiteRT model or bundle path not found: {}", path.display())
    }
}

fn parse_nhwc_dims(dims: &[i32], label: &str) -> Result<[usize; 4]> {
    if dims.len() != 4 {
        bail!("expected 4D NHWC {label} shape, got {dims:?}");
    }
    let mut out = [0_usize; 4];
    for (slot, &d) in out.iter_mut().zip(dims) {
        *slot = usize::try_from(d)
            .map_err(|_err| anyhow::anyhow!("non-positive {label} dimension {d} in {dims:?}"))?;
    }
    Ok(out)
}
