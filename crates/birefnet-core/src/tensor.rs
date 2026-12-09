//! Conversion between host `f32` buffers and packed native-endian tensor bytes.

use half::{bf16, f16};

use crate::error::{Error, Result};
use crate::metadata::DType;

/// Packs an `f32` slice into native-endian bytes matching `dtype`.
#[must_use]
pub fn f32_to_dtype_bytes(values: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * dtype.byte_size());
    match dtype {
        DType::F32 => {
            for &v in values {
                out.extend_from_slice(&v.to_ne_bytes());
            }
        }
        DType::F16 => {
            for &v in values {
                out.extend_from_slice(&f16::from_f32(v).to_ne_bytes());
            }
        }
        DType::Bf16 => {
            for &v in values {
                out.extend_from_slice(&bf16::from_f32(v).to_ne_bytes());
            }
        }
    }
    out
}

/// Unpacks native-endian tensor bytes of `dtype` into `f32`.
///
/// # Errors
///
/// Returns an error if `bytes.len()` is not a multiple of `dtype.byte_size()`.
pub fn dtype_bytes_to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    let elem_size = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(Error::shape(format!(
            "byte length {} is not a multiple of {} ({} bytes)",
            bytes.len(),
            dtype,
            elem_size
        )));
    }

    let mut out = Vec::with_capacity(bytes.len() / elem_size);
    match dtype {
        DType::F32 => {
            for &arr in bytes.as_chunks::<4>().0 {
                out.push(f32::from_ne_bytes(arr));
            }
        }
        DType::F16 => {
            for &arr in bytes.as_chunks::<2>().0 {
                out.push(f16::from_ne_bytes(arr).to_f32());
            }
        }
        DType::Bf16 => {
            for &arr in bytes.as_chunks::<2>().0 {
                out.push(bf16::from_ne_bytes(arr).to_f32());
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_f32_f16_bf16() {
        let src = [-3.5_f32, -0.25, 0.0, 0.5, 1.25, 42.0];

        let b32 = f32_to_dtype_bytes(&src, DType::F32);
        assert_eq!(dtype_bytes_to_f32(&b32, DType::F32).unwrap(), src);

        let b16 = f32_to_dtype_bytes(&src, DType::F16);
        let r16 = dtype_bytes_to_f32(&b16, DType::F16).unwrap();
        for (a, b) in src.iter().zip(&r16) {
            assert!((a - b).abs() < 1e-2, "f16 mismatch: {a} vs {b}");
        }

        let bbf = f32_to_dtype_bytes(&src, DType::Bf16);
        let rbf = dtype_bytes_to_f32(&bbf, DType::Bf16).unwrap();
        for (a, b) in src.iter().zip(&rbf) {
            assert!((a - b).abs() < 0.5, "bf16 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn rejects_unaligned_byte_slices() {
        let err = dtype_bytes_to_f32(&[0_u8; 3], DType::F32).unwrap_err();
        assert!(err.is_shape());
    }
}
