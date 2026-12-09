//! IREE HAL/VM runtime adapter executing AOT-compiled `.vmfb` modules from JAX StableHLO.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use birefnet_core::{ArtifactKind, BundleMetadata, DType, postprocess_mask, preprocess_rgb};
use clap::ValueEnum;
use eerie::runtime::{BufferView, DeviceSpec, Function, Program, Runtime};
use half::{bf16, f16};
use image::RgbImage;
use tracing::info;

/// IREE HAL runtime driver selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum IreeDriver {
    /// Automatically infer the HAL driver from `metadata.json`'s `target_backend`.
    Auto,
    /// Multi-threaded CPU execution (`local-task`).
    LocalTask,
    /// Single-threaded synchronous CPU execution (`local-sync`).
    LocalSync,
    /// Cross-platform Vulkan GPU execution (`vulkan`).
    Vulkan,
    /// Apple Metal GPU execution (`metal`, macOS/iOS only).
    Metal,
    /// NVIDIA CUDA GPU execution (`cuda`, requires `eerie/cuda`).
    Cuda,
}

impl IreeDriver {
    fn resolve(self, target_backend: Option<&str>) -> Result<(DeviceSpec, &'static str)> {
        match self {
            Self::Auto => match target_backend.unwrap_or("llvm-cpu") {
                "llvm-cpu" | "vmvx" => Ok((DeviceSpec::local_task(), "local-task")),
                "vulkan-spirv" => Ok((DeviceSpec::vulkan(), "vulkan")),
                "metal-spirv" => Ok((DeviceSpec::metal(), "metal")),
                "cuda" => Ok((DeviceSpec::cuda(), "cuda")),
                other => bail!(
                    "cannot infer IREE HAL driver for target_backend '{other}'; pass --driver explicitly"
                ),
            },
            Self::LocalTask => Ok((DeviceSpec::local_task(), "local-task")),
            Self::LocalSync => Ok((DeviceSpec::local_sync(), "local-sync")),
            Self::Vulkan => Ok((DeviceSpec::vulkan(), "vulkan")),
            Self::Metal => Ok((DeviceSpec::metal(), "metal")),
            Self::Cuda => Ok((DeviceSpec::cuda(), "cuda")),
        }
    }
}

/// Output of a single IREE BiRefNet segmentation run.
#[derive(Debug)]
pub struct IreeSegmentationResult {
    /// Raw float32 logits at model output resolution.
    pub logits: Vec<f32>,
    /// Postprocessed `[0.0, 1.0]` alpha matte resized to the original input image size.
    pub alpha: Vec<f32>,
    /// Pure IREE execution time (buffer upload + VM invoke + host readback).
    pub inference_time: Duration,
}

/// Loaded IREE runtime, VMFB program, and resolved entry function.
pub struct IreeEngine {
    runtime: Runtime,
    _program: Program,
    function: Function,
    metadata: BundleMetadata,
    driver_name: &'static str,
    entry_function: String,
}

impl std::fmt::Debug for IreeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IreeEngine")
            .field("model", &self.metadata.model_name)
            .field("driver", &self.driver_name)
            .field("entry_function", &self.entry_function)
            .field("input_shape", &self.metadata.input_shape)
            .field("output_shape", &self.metadata.output_shape)
            .finish_non_exhaustive()
    }
}

impl IreeEngine {
    /// Loads a `birefnet-jax export --format iree` bundle directory onto an IREE HAL device.
    ///
    /// # Errors
    ///
    /// Returns an error if bundle metadata is invalid, the `.vmfb` file is missing, the HAL
    /// driver cannot be initialized, or the entry function cannot be resolved.
    pub fn load(bundle_dir: &Path, driver: IreeDriver) -> Result<Self> {
        let load_start = Instant::now();
        let metadata = BundleMetadata::load_from_dir(bundle_dir).with_context(|| {
            format!(
                "failed to load bundle metadata from {}",
                bundle_dir.display()
            )
        })?;
        let vmfb_path = match metadata.resolve_artifact(bundle_dir)? {
            ArtifactKind::IreeVmfb(path) => path,
            other => bail!(
                "bundle {} contains {}, not an IREE .vmfb module",
                bundle_dir.display(),
                other.path().display()
            ),
        };

        let (spec, driver_name) = driver.resolve(metadata.target_backend.as_deref())?;
        let entry_function = metadata
            .entry_function
            .clone()
            .unwrap_or_else(|| "jit_infer.main".to_owned());

        let vmfb_bytes = fs::read(&vmfb_path)
            .with_context(|| format!("failed to read VMFB {}", vmfb_path.display()))?;

        let runtime = Runtime::new(spec)
            .map_err(|err| anyhow!("failed to initialize IREE '{driver_name}' runtime: {err:?}"))?;
        let program = runtime
            .load_vmfb(&vmfb_bytes)
            .map_err(|err| anyhow!("failed to load IREE VMFB module: {err:?}"))?;
        let function = program.function(&entry_function).map_err(|err| {
            anyhow!("failed to resolve IREE function '{entry_function}': {err:?}")
        })?;

        info!(
            elapsed_ms = load_start.elapsed().as_millis(),
            model = %metadata.model_name,
            vmfb_bytes = vmfb_bytes.len(),
            driver = driver_name,
            entry = %entry_function,
            "IREE VMFB ready"
        );

        Ok(Self {
            runtime,
            _program: program,
            function,
            metadata,
            driver_name,
            entry_function,
        })
    }

    /// Runs raw NHWC `f32` inference through IREE and returns raw `f32` logits.
    ///
    /// # Errors
    ///
    /// Returns an error if input length mismatches the bundle metadata or IREE invocation fails.
    pub fn infer_logits(&self, input_f32: &[f32]) -> Result<(Vec<f32>, Duration)> {
        if input_f32.len() != self.metadata.input_len() {
            bail!(
                "input length mismatch: expected {} floats for {:?}, got {}",
                self.metadata.input_len(),
                self.metadata.input_shape,
                input_f32.len()
            );
        }

        let start = Instant::now();
        let shape = &self.metadata.input_shape;
        let logits = match (self.metadata.input_dtype, self.metadata.output_dtype) {
            (DType::F32, DType::F32) => {
                let input = self
                    .runtime
                    .buffer_view(shape, input_f32)
                    .map_err(|err| anyhow!("IREE f32 buffer upload failed: {err:?}"))?;
                let output: BufferView<f32> = self
                    .function
                    .invoke_one([&input])
                    .map_err(|err| anyhow!("IREE invoke_one<f32> failed: {err:?}"))?;
                output
                    .read()
                    .map_err(|err| anyhow!("IREE f32 readback failed: {err:?}"))?
            }
            (DType::F16, DType::F16) => {
                let host_f16: Vec<f16> = input_f32.iter().map(|&v| f16::from_f32(v)).collect();
                let input = self
                    .runtime
                    .buffer_view(shape, &host_f16)
                    .map_err(|err| anyhow!("IREE f16 buffer upload failed: {err:?}"))?;
                let output: BufferView<f16> = self
                    .function
                    .invoke_one([&input])
                    .map_err(|err| anyhow!("IREE invoke_one<f16> failed: {err:?}"))?;
                let out_f16 = output
                    .read()
                    .map_err(|err| anyhow!("IREE f16 readback failed: {err:?}"))?;
                out_f16.into_iter().map(f16::to_f32).collect()
            }
            (DType::Bf16, DType::Bf16) => {
                let host_bf16: Vec<bf16> = input_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                let input = self
                    .runtime
                    .buffer_view(shape, &host_bf16)
                    .map_err(|err| anyhow!("IREE bf16 buffer upload failed: {err:?}"))?;
                let output: BufferView<bf16> = self
                    .function
                    .invoke_one([&input])
                    .map_err(|err| anyhow!("IREE invoke_one<bf16> failed: {err:?}"))?;
                let out_bf16 = output
                    .read()
                    .map_err(|err| anyhow!("IREE bf16 readback failed: {err:?}"))?;
                out_bf16.into_iter().map(bf16::to_f32).collect()
            }
            (in_dt, out_dt) => {
                bail!("unsupported mixed IREE I/O dtypes: {in_dt} -> {out_dt}")
            }
        };

        Ok((logits, start.elapsed()))
    }

    /// Runs full preprocessing, IREE inference, and `align_corners=True` mask postprocessing.
    ///
    /// # Errors
    ///
    /// Returns an error if preprocessing, IREE execution, or postprocessing fails.
    pub fn segment_rgb(&self, rgb: &RgbImage) -> Result<IreeSegmentationResult> {
        let (in_h, in_w) = self.metadata.input_hw();
        let (out_h, out_w) = self.metadata.output_hw();
        let orig_h = rgb.height() as usize;
        let orig_w = rgb.width() as usize;

        let input_f32 = preprocess_rgb(rgb, in_h, in_w)?;
        let (logits, inference_time) = self.infer_logits(&input_f32)?;
        let alpha = postprocess_mask(&logits, out_h, out_w, orig_h, orig_w)?;

        Ok(IreeSegmentationResult {
            logits,
            alpha,
            inference_time,
        })
    }
}
