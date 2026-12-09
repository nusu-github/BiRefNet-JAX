//! Shared pure-Rust image processing, tensor marshaling, and bundle metadata for BiRefNet-JAX.
//!
//! This crate has zero FFI dependencies and contains all domain logic shared between the
//! PJRT server (`birefnet-server`) and the LiteRT client (`birefnet-client`).

mod error;
mod image_ops;
mod metadata;
mod tensor;

#[doc(inline)]
pub use crate::error::{Error, Result};
#[doc(inline)]
pub use crate::image_ops::{
    IMAGENET_MEAN, IMAGENET_STD, compose_rgba_cutout, encode_png_luma, encode_png_rgba,
    mask_to_luma, postprocess_mask, preprocess_rgb,
};
#[doc(inline)]
pub use crate::metadata::{ArtifactKind, BundleMetadata, DType};
#[doc(inline)]
pub use crate::tensor::{dtype_bytes_to_f32, f32_to_dtype_bytes};
