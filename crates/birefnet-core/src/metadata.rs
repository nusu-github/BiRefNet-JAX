//! Bundle metadata schemas shared across PJRT, StableHLO VHLO, and LiteRT exports.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Floating-point element type supported at BiRefNet model boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE-754 32-bit floating point (`float32`).
    #[serde(rename = "float32", alias = "f32")]
    F32,
    /// IEEE-754 16-bit floating point (`float16`).
    #[serde(rename = "float16", alias = "f16")]
    F16,
    /// Brain 16-bit floating point (`bfloat16`).
    #[serde(rename = "bfloat16", alias = "bf16")]
    Bf16,
}

impl DType {
    /// Returns the element size in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// Returns the canonical JAX dtype name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F16 => "float16",
            Self::Bf16 => "bfloat16",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolved primary artifact inside an exported BiRefNet-JAX bundle directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactKind {
    /// AOT-compiled raw PJRT executable (`executable.pjrt`).
    PjrtExecutable(PathBuf),
    /// Portable raw StableHLO VHLO bytecode (`model.vhlo`).
    StablehloBytecode(PathBuf),
    /// Google LiteRT flatbuffer model (`model.tflite`).
    LitertModel(PathBuf),
    /// Ahead-of-time compiled IREE VM FlatBuffer module (`model.vmfb`).
    IreeVmfb(PathBuf),
}

impl ArtifactKind {
    /// Returns the path to the artifact file on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::PjrtExecutable(p)
            | Self::StablehloBytecode(p)
            | Self::LitertModel(p)
            | Self::IreeVmfb(p) => p,
        }
    }
}

/// Parsed `metadata.json` from a `birefnet-jax export` directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleMetadata {
    /// Logical model preset name (e.g. `BiRefNet_lite`).
    pub model_name: String,
    /// Static 4D NHWC input shape `[B, H, W, 3]`.
    pub input_shape: [usize; 4],
    /// Input tensor element type.
    pub input_dtype: DType,
    /// Static 4D NHWC output shape `[B, H, W, 1]`.
    pub output_shape: [usize; 4],
    /// Output tensor element type.
    pub output_dtype: DType,
    /// Optional target platform for AOT PJRT bundles.
    #[serde(default)]
    pub platform: Option<String>,
    /// Optional target device kind for AOT PJRT bundles.
    #[serde(default)]
    pub device_kind: Option<String>,
    /// Optional target platforms for portable StableHLO bundles.
    #[serde(default)]
    pub platforms: Vec<String>,
    /// Optional JAX version recorded at export time.
    #[serde(default)]
    pub jax_version: String,
    /// Optional AOT PJRT executable filename.
    #[serde(default)]
    pub executable_filename: Option<String>,
    /// Optional StableHLO VHLO bytecode filename.
    #[serde(default)]
    pub bytecode_filename: Option<String>,
    /// Optional LiteRT `.tflite` filename.
    #[serde(default)]
    pub model_filename: Option<String>,
    /// Optional LiteRT signature name.
    #[serde(default)]
    pub signature_name: Option<String>,
    /// Optional IREE `.vmfb` filename.
    #[serde(default)]
    pub vmfb_filename: Option<String>,
    /// Optional IREE HAL target backend (e.g. `llvm-cpu`, `vulkan-spirv`).
    #[serde(default)]
    pub target_backend: Option<String>,
    /// Optional IREE entry function name (e.g. `jit_infer.main`).
    #[serde(default)]
    pub entry_function: Option<String>,
}

impl BundleMetadata {
    /// Loads and validates `metadata.json` from an exported bundle directory.
    ///
    /// # Errors
    ///
    /// Returns an error if `metadata.json` cannot be read, contains invalid JSON, or violates
    /// BiRefNet's expected 4D NHWC single-image shape invariants (`[1, H, W, 3] -> [1, H, W, 1]`).
    pub fn load_from_dir(bundle_dir: impl AsRef<Path>) -> Result<Self> {
        let meta_path = bundle_dir.as_ref().join("metadata.json");
        let raw = fs::read_to_string(&meta_path)?;
        let meta: Self = serde_json::from_str(&raw).map_err(|err| {
            Error::metadata(format!("failed to parse {}: {err}", meta_path.display()))
        })?;
        meta.validate()?;
        Ok(meta)
    }

    /// Validates NHWC input/output shape invariants.
    ///
    /// # Errors
    ///
    /// Returns an error if batch size is not 1, channel counts are not `3 -> 1`, or spatial
    /// dimensions are zero.
    pub fn validate(&self) -> Result<()> {
        let [in_b, in_h, in_w, in_c] = self.input_shape;
        let [out_b, out_h, out_w, out_c] = self.output_shape;
        if in_b != 1 || out_b != 1 {
            return Err(Error::metadata(format!(
                "only batch size 1 is supported, got input {:?} and output {:?}",
                self.input_shape, self.output_shape
            )));
        }
        if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
            return Err(Error::metadata(format!(
                "spatial dimensions must be positive, got input {:?} and output {:?}",
                self.input_shape, self.output_shape
            )));
        }
        if in_c != 3 || out_c != 1 {
            return Err(Error::metadata(format!(
                "expected NHWC RGB input (C=3) and 1-channel mask output (C=1), got {:?} -> {:?}",
                self.input_shape, self.output_shape
            )));
        }
        Ok(())
    }

    /// Resolves the primary model artifact file inside `bundle_dir`.
    ///
    /// # Errors
    ///
    /// Returns an error if no recognized artifact field is declared or the file does not exist.
    pub fn resolve_artifact(&self, bundle_dir: impl AsRef<Path>) -> Result<ArtifactKind> {
        let root = bundle_dir.as_ref();
        let artifact = if let Some(name) = &self.executable_filename {
            ArtifactKind::PjrtExecutable(root.join(name))
        } else if let Some(name) = &self.bytecode_filename {
            ArtifactKind::StablehloBytecode(root.join(name))
        } else if let Some(name) = &self.model_filename {
            ArtifactKind::LitertModel(root.join(name))
        } else if let Some(name) = &self.vmfb_filename {
            ArtifactKind::IreeVmfb(root.join(name))
        } else {
            return Err(Error::metadata(
                "metadata.json does not declare executable_filename, bytecode_filename, model_filename, or vmfb_filename",
            ));
        };

        if !artifact.path().is_file() {
            return Err(Error::metadata(format!(
                "declared model artifact not found: {}",
                artifact.path().display()
            )));
        }
        Ok(artifact)
    }

    /// Returns static model input `(height, width)`.
    #[must_use]
    pub const fn input_hw(&self) -> (usize, usize) {
        (self.input_shape[1], self.input_shape[2])
    }

    /// Returns static model output `(height, width)`.
    #[must_use]
    pub const fn output_hw(&self) -> (usize, usize) {
        (self.output_shape[1], self.output_shape[2])
    }

    /// Returns total input element count (`B * H * W * C`).
    #[must_use]
    pub const fn input_len(&self) -> usize {
        self.input_shape[0] * self.input_shape[1] * self.input_shape[2] * self.input_shape[3]
    }

    /// Returns total output element count (`B * H * W * C`).
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.output_shape[0] * self.output_shape[1] * self.output_shape[2] * self.output_shape[3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pjrt_vhlo_and_litert_metadata() {
        let pjrt_json = r#"{
            "model_name": "BiRefNet_lite",
            "platform": "gpu",
            "device_kind": "NVIDIA GeForce RTX 2060",
            "input_shape": [1, 512, 512, 3],
            "input_dtype": "float16",
            "output_shape": [1, 512, 512, 1],
            "output_dtype": "float16",
            "executable_filename": "executable.pjrt",
            "jax_version": "0.12.1"
        }"#;
        let pjrt: BundleMetadata = serde_json::from_str(pjrt_json).unwrap();
        pjrt.validate().unwrap();
        assert_eq!(pjrt.input_dtype, DType::F16);
        assert_eq!(pjrt.input_hw(), (512, 512));
        assert_eq!(pjrt.executable_filename.as_deref(), Some("executable.pjrt"));

        let vhlo_json = r#"{
            "model_name": "BiRefNet_lite",
            "platforms": ["cpu", "cuda", "tpu"],
            "input_shape": [1, 256, 256, 3],
            "input_dtype": "bfloat16",
            "output_shape": [1, 256, 256, 1],
            "output_dtype": "bfloat16",
            "bytecode_filename": "model.vhlo"
        }"#;
        let vhlo: BundleMetadata = serde_json::from_str(vhlo_json).unwrap();
        vhlo.validate().unwrap();
        assert_eq!(vhlo.input_dtype, DType::Bf16);
        assert_eq!(vhlo.bytecode_filename.as_deref(), Some("model.vhlo"));

        let litert_json = r#"{
            "model_name": "BiRefNet_lite",
            "input_shape": [1, 256, 256, 3],
            "input_dtype": "float32",
            "output_shape": [1, 256, 256, 1],
            "output_dtype": "float32",
            "model_filename": "model.tflite",
            "signature_name": "serving_default"
        }"#;
        let litert: BundleMetadata = serde_json::from_str(litert_json).unwrap();
        litert.validate().unwrap();
        assert_eq!(litert.output_dtype, DType::F32);
        assert_eq!(litert.model_filename.as_deref(), Some("model.tflite"));

        let iree_json = r#"{
            "model_name": "BiRefNet_lite",
            "target_backend": "vulkan-spirv",
            "input_shape": [1, 256, 256, 3],
            "input_dtype": "float32",
            "output_shape": [1, 256, 256, 1],
            "output_dtype": "float32",
            "vmfb_filename": "model.vmfb",
            "entry_function": "jit_infer.main"
        }"#;
        let iree: BundleMetadata = serde_json::from_str(iree_json).unwrap();
        iree.validate().unwrap();
        assert_eq!(iree.vmfb_filename.as_deref(), Some("model.vmfb"));
        assert_eq!(iree.entry_function.as_deref(), Some("jit_infer.main"));
    }

    #[test]
    fn rejects_invalid_channel_or_batch_shapes() {
        let bad_json = r#"{
            "model_name": "bad",
            "input_shape": [2, 64, 64, 3],
            "input_dtype": "float32",
            "output_shape": [2, 64, 64, 1],
            "output_dtype": "float32"
        }"#;
        let meta: BundleMetadata = serde_json::from_str(bad_json).unwrap();
        let err = meta.validate().unwrap_err();
        assert!(err.is_metadata());
    }
}
