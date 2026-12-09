//! OpenXLA PJRT runtime adapter hosting either AOT `.pjrt` or portable StableHLO bundles.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use birefnet_core::{
    ArtifactKind, BundleMetadata, DType, dtype_bytes_to_f32, f32_to_dtype_bytes, postprocess_mask,
    preprocess_rgb,
};
use image::RgbImage;
use ryft_pjrt::protos::{CompilationOptions, ExecutableCompilationOptions, Precision};
use ryft_pjrt::{
    BufferType, ClientOptions, ExecutionDeviceInputs, ExecutionInput, Program, load_cpu_plugin,
    load_plugin,
};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};
use tracing::info;

/// Source of the PJRT plugin shared library loaded by [`PjrtEngine`].
#[derive(Debug, Clone)]
pub enum PjrtPluginSource {
    /// Built-in XLA CPU PJRT plugin bundled with `ryft-pjrt`.
    Cpu,
    /// External PJRT C API plugin shared library (e.g. `xla_cuda_plugin.so`, `libtpu.so`).
    Library(PathBuf),
}

impl PjrtPluginSource {
    /// Parses a CLI `--plugin` value (`"cpu"` or a filesystem path to a PJRT `.so`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        if raw.eq_ignore_ascii_case("cpu") {
            Self::Cpu
        } else {
            Self::Library(PathBuf::from(raw))
        }
    }
}

/// Static runtime metadata exposed via `/health` and startup logs.
#[derive(Debug, Clone, Serialize)]
pub struct ServerInfo {
    /// Logical BiRefNet model name from `metadata.json`.
    pub model_name: String,
    /// Whether the executable was loaded AOT (`pjrt`) or compiled from StableHLO (`stablehlo`).
    pub artifact_mode: &'static str,
    /// PJRT platform reported by the active plugin (e.g. `cpu`, `cuda`, `tpu`).
    pub platform_name: String,
    /// PJRT platform version string.
    pub platform_version: String,
    /// Kind of the primary addressable device.
    pub device_kind: String,
    /// Static NHWC input shape `[1, H, W, 3]`.
    pub input_shape: [usize; 4],
    /// Static input element dtype.
    pub input_dtype: DType,
    /// Static NHWC output shape `[1, H, W, 1]`.
    pub output_shape: [usize; 4],
    /// Static output element dtype.
    pub output_dtype: DType,
}

/// Output of a single BiRefNet segmentation run.
#[derive(Debug)]
pub struct SegmentationResult {
    /// Raw float32 logits at model output resolution.
    pub logits: Vec<f32>,
    /// Postprocessed `[0.0, 1.0]` alpha matte resized to the original input image size.
    pub alpha: Vec<f32>,
    /// Pure PJRT execution time (host-to-device + execute + device-to-host).
    pub inference_time: Duration,
}

struct InferJob {
    input_bytes: Vec<u8>,
    reply: oneshot::Sender<Result<(Vec<f32>, Duration)>>,
}

/// Thread-safe handle to a dedicated PJRT worker thread executing BiRefNet.
#[derive(Debug, Clone)]
pub struct PjrtEngine {
    inner: Arc<PjrtEngineInner>,
}

struct PjrtEngineInner {
    metadata: BundleMetadata,
    info: ServerInfo,
    tx: Option<mpsc::Sender<InferJob>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for PjrtEngineInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtEngineInner")
            .field("metadata", &self.metadata)
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Drop for PjrtEngineInner {
    fn drop(&mut self) {
        // Close the job channel first so the worker loop exits and releases PJRT/CUDA resources
        // cleanly before process exit handlers run.
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl PjrtEngine {
    /// Loads a PJRT plugin and model bundle on a dedicated worker thread.
    ///
    /// Supports both AOT `executable.pjrt` bundles (`PJRT_Executable_DeserializeAndLoad`) and
    /// portable StableHLO VHLO bytecode bundles (`PJRT_Client_Compile`).
    ///
    /// # Errors
    ///
    /// Returns an error if bundle metadata is invalid, the plugin fails to load, or PJRT
    /// compilation/deserialization fails.
    pub fn spawn(bundle_dir: &Path, plugin_source: PjrtPluginSource) -> Result<Self> {
        let metadata = BundleMetadata::load_from_dir(bundle_dir).with_context(|| {
            format!(
                "failed to load bundle metadata from {}",
                bundle_dir.display()
            )
        })?;
        let artifact = metadata.resolve_artifact(bundle_dir)?;
        if matches!(
            artifact,
            ArtifactKind::LitertModel(_) | ArtifactKind::IreeVmfb(_)
        ) {
            bail!(
                "bundle {} is not a PJRT/StableHLO bundle; use `birefnet-client` (LiteRT) or `birefnet-iree` (IREE)",
                bundle_dir.display()
            );
        }

        let (tx, rx) = mpsc::channel::<InferJob>(16);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<ServerInfo>>(1);
        let worker_meta = metadata.clone();

        let worker = std::thread::Builder::new()
            .name("pjrt-worker".to_owned())
            .spawn(move || run_pjrt_worker(&worker_meta, &artifact, &plugin_source, &init_tx, rx))
            .context("failed to spawn PJRT worker thread")?;

        let info = init_rx.recv().map_err(|_err| {
            anyhow!("PJRT worker thread terminated unexpectedly during startup")
        })??;

        Ok(Self {
            inner: Arc::new(PjrtEngineInner {
                metadata,
                info,
                tx: Some(tx),
                worker: Some(worker),
            }),
        })
    }

    /// Returns metadata describing the loaded PJRT backend and model.
    #[must_use]
    pub fn info(&self) -> &ServerInfo {
        &self.inner.info
    }

    /// Runs raw NHWC `f32` tensor inference through PJRT and returns raw `f32` logits.
    ///
    /// # Errors
    ///
    /// Returns an error if input length does not match `metadata.input_len()` or PJRT execution fails.
    pub async fn infer_logits(&self, input_f32: &[f32]) -> Result<(Vec<f32>, Duration)> {
        if input_f32.len() != self.inner.metadata.input_len() {
            bail!(
                "input length mismatch: expected {} floats for {:?}, got {}",
                self.inner.metadata.input_len(),
                self.inner.metadata.input_shape,
                input_f32.len()
            );
        }
        let input_bytes = f32_to_dtype_bytes(input_f32, self.inner.metadata.input_dtype);
        let (reply_tx, reply_rx) = oneshot::channel();
        let tx = self
            .inner
            .tx
            .as_ref()
            .ok_or_else(|| anyhow!("PJRT worker is shutting down"))?;
        tx.send(InferJob {
            input_bytes,
            reply: reply_tx,
        })
        .await
        .map_err(|_err| anyhow!("PJRT worker channel closed"))?;
        reply_rx
            .await
            .map_err(|_err| anyhow!("PJRT worker dropped response"))?
    }

    /// Runs full preprocessing, PJRT inference, and `align_corners=True` mask postprocessing.
    ///
    /// # Errors
    ///
    /// Returns an error if preprocessing, PJRT execution, or postprocessing fails.
    pub async fn segment_rgb(&self, rgb: &RgbImage) -> Result<SegmentationResult> {
        let (in_h, in_w) = self.inner.metadata.input_hw();
        let (out_h, out_w) = self.inner.metadata.output_hw();
        let orig_h = rgb.height() as usize;
        let orig_w = rgb.width() as usize;

        let input_f32 = preprocess_rgb(rgb, in_h, in_w)?;
        let (logits, inference_time) = self.infer_logits(&input_f32).await?;
        let alpha = postprocess_mask(&logits, out_h, out_w, orig_h, orig_w)?;

        Ok(SegmentationResult {
            logits,
            alpha,
            inference_time,
        })
    }
}

fn dtype_to_pjrt(dtype: DType) -> BufferType {
    match dtype {
        DType::F32 => BufferType::F32,
        DType::F16 => BufferType::F16,
        DType::Bf16 => BufferType::BF16,
    }
}

fn open_pjrt_client(
    plugin_source: &PjrtPluginSource,
) -> Result<(ryft_pjrt::Client<'static>, String, String)> {
    let plugin = match plugin_source {
        PjrtPluginSource::Cpu => {
            info!("loading built-in XLA CPU PJRT plugin");
            load_cpu_plugin().context("failed to load built-in CPU PJRT plugin")?
        }
        PjrtPluginSource::Library(path) => {
            info!(plugin = %path.display(), "loading external PJRT plugin");
            load_plugin(path)
                .with_context(|| format!("failed to load PJRT plugin {}", path.display()))?
        }
    };
    let client = plugin
        .client(ClientOptions::default())
        .context("failed to initialize PJRT client")?;
    let platform_name = client
        .platform_name()
        .context("failed to query PJRT platform name")?
        .into_owned();
    let platform_version = client
        .platform_version()
        .context("failed to query PJRT platform version")?
        .into_owned();
    Ok((client, platform_name, platform_version))
}

fn load_or_compile<'c>(
    client: &'c ryft_pjrt::Client<'static>,
    artifact: &ArtifactKind,
    platform_name: &str,
) -> Result<(ryft_pjrt::LoadedExecutable<'c>, &'static str)> {
    let bytes = fs::read(artifact.path())
        .with_context(|| format!("failed to read artifact {}", artifact.path().display()))?;

    match artifact {
        ArtifactKind::PjrtExecutable(_) => {
            info!(
                bytes = bytes.len(),
                platform = %platform_name,
                "deserializing AOT PJRT executable"
            );
            let exec = client
                .deserialize_and_load_executable(&bytes, None)
                .context("PJRT_Executable_DeserializeAndLoad failed")?;
            Ok((exec, "pjrt-aot"))
        }
        ArtifactKind::StablehloBytecode(_) => {
            info!(
                bytes = bytes.len(),
                platform = %platform_name,
                "compiling portable StableHLO bytecode via PJRT_Client_Compile"
            );
            let program = Program::Mlir { bytecode: bytes };
            let options = CompilationOptions {
                executable_build_options: Some(ExecutableCompilationOptions {
                    device_ordinal: -1,
                    replica_count: 1,
                    partition_count: 1,
                    ..Default::default()
                }),
                matrix_unit_operand_precision: Precision::Default as i32,
                ..Default::default()
            };
            let exec = client
                .compile(&program, &options)
                .context("PJRT_Client_Compile failed")?;
            Ok((exec, "stablehlo-compile"))
        }
        ArtifactKind::LitertModel(_) | ArtifactKind::IreeVmfb(_) => {
            bail!("unexpected non-PJRT artifact in PJRT worker")
        }
    }
}

/// Resolves the `jax.export` multi-platform `platform_index` scalar argument when compiling
/// a portable StableHLO bundle exported with more than one platform (e.g. `cpu,cuda,tpu`).
fn resolve_platform_index(
    artifact: &ArtifactKind,
    platforms: &[String],
    active_platform: &str,
) -> Result<Option<i32>> {
    if !matches!(artifact, ArtifactKind::StablehloBytecode(_)) || platforms.len() <= 1 {
        return Ok(None);
    }
    let lower = active_platform.to_ascii_lowercase();
    let normalized = if lower == "gpu" {
        "cuda"
    } else {
        lower.as_str()
    };
    let idx = platforms
        .iter()
        .position(|p| p.eq_ignore_ascii_case(normalized) || p.eq_ignore_ascii_case(active_platform))
        .ok_or_else(|| {
            anyhow!(
                "active PJRT platform '{active_platform}' is not present in bundle platforms {platforms:?}"
            )
        })?;
    let idx_i32 =
        i32::try_from(idx).map_err(|_err| anyhow!("platform index {idx} overflows i32"))?;
    Ok(Some(idx_i32))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal PJRT worker helper keeping client/executable lifetimes explicit"
)]
fn execute_job(
    client: &ryft_pjrt::Client<'static>,
    loaded: &ryft_pjrt::LoadedExecutable<'_>,
    device: &ryft_pjrt::Device<'_>,
    platform_index: Option<i32>,
    input_bytes: &[u8],
    in_type: BufferType,
    dims: [u64; 4],
    output_dtype: DType,
) -> Result<(Vec<f32>, Duration)> {
    let start = Instant::now();
    let mut exec_inputs = Vec::with_capacity(2);
    if let Some(pidx) = platform_index {
        let pidx_bytes = pidx.to_ne_bytes();
        let pidx_buf = client
            .buffer(
                pidx_bytes.as_slice(),
                BufferType::I32,
                &[] as &[u64],
                None,
                device.clone(),
                None,
            )
            .context("PJRT platform_index buffer transfer failed")?;
        exec_inputs.push(ExecutionInput {
            buffer: pidx_buf,
            donatable: false,
        });
    }
    let input_buf = client
        .buffer(input_bytes, in_type, dims, None, device.clone(), None)
        .context("PJRT host-to-device buffer transfer failed")?;
    exec_inputs.push(ExecutionInput {
        buffer: input_buf,
        donatable: false,
    });

    let dev_inputs = ExecutionDeviceInputs {
        inputs: &exec_inputs,
        ..Default::default()
    };
    let mut outputs = loaded
        .execute(vec![dev_inputs], 0, None, None, None, None)
        .context("PJRT_LoadedExecutable_Execute failed")?;
    let mut first = outputs
        .drain(..)
        .next()
        .ok_or_else(|| anyhow!("PJRT execution returned no device outputs"))?;
    first
        .done
        .r#await()
        .context("PJRT execution event failed")?;

    let out_buf = first
        .outputs
        .drain(..)
        .next()
        .ok_or_else(|| anyhow!("PJRT execution returned no output tensor"))?;
    let host_bytes = out_buf
        .copy_to_host(None)
        .context("PJRT device-to-host transfer failed")?
        .r#await()
        .context("PJRT device-to-host event failed")?;
    let logits = dtype_bytes_to_f32(&host_bytes, output_dtype)?;
    Ok((logits, start.elapsed()))
}

fn run_pjrt_worker(
    metadata: &BundleMetadata,
    artifact: &ArtifactKind,
    plugin_source: &PjrtPluginSource,
    init_tx: &std::sync::mpsc::SyncSender<Result<ServerInfo>>,
    mut rx: mpsc::Receiver<InferJob>,
) {
    let load_start = Instant::now();
    let (client, platform_name, platform_version) = match open_pjrt_client(plugin_source) {
        Ok(tuple) => tuple,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let platform_index = match resolve_platform_index(artifact, &metadata.platforms, &platform_name)
    {
        Ok(idx) => idx,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let (loaded, artifact_mode) = match load_or_compile(&client, artifact, &platform_name) {
        Ok(pair) => pair,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let device = match loaded
        .addressable_devices()
        .context("failed to query executable addressable devices")
        .and_then(|devs| {
            devs.into_iter()
                .next()
                .ok_or_else(|| anyhow!("PJRT executable has no addressable devices"))
        }) {
        Ok(d) => d,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let device_kind = match device.kind().context("failed to query PJRT device kind") {
        Ok(kind) => kind.into_owned(),
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    info!(
        elapsed_ms = load_start.elapsed().as_millis(),
        platform = %platform_name,
        device = %device_kind,
        mode = artifact_mode,
        "PJRT executable ready"
    );

    let info = ServerInfo {
        model_name: metadata.model_name.clone(),
        artifact_mode,
        platform_name,
        platform_version,
        device_kind,
        input_shape: metadata.input_shape,
        input_dtype: metadata.input_dtype,
        output_shape: metadata.output_shape,
        output_dtype: metadata.output_dtype,
    };
    if init_tx.send(Ok(info)).is_err() {
        return;
    }

    let dims: [u64; 4] = metadata.input_shape.map(|d| d as u64);
    let in_type = dtype_to_pjrt(metadata.input_dtype);

    while let Some(job) = rx.blocking_recv() {
        let res = execute_job(
            &client,
            &loaded,
            &device,
            platform_index,
            &job.input_bytes,
            in_type,
            dims,
            metadata.output_dtype,
        );
        let _ = job.reply.send(res);
    }
}
