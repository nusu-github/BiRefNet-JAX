//! ImageNet NHWC preprocessing, `align_corners=True` mask postprocessing, and RGBA cutouts.

use std::io::Cursor;

use image::imageops::FilterType;
use image::{GrayImage, ImageFormat, RgbImage, Rgba, RgbaImage};

use crate::error::{Error, Result};

/// ImageNet channel means (RGB order) matching `birefnet_jax.inference.IMAGENET_MEAN`.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// ImageNet channel standard deviations (RGB order) matching `birefnet_jax.inference.IMAGENET_STD`.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const BLUR_EPS: f32 = 1e-5;
const COARSE_BLUR_RADIUS: usize = 90;
const FINE_BLUR_RADIUS: usize = 6;

/// Resizes an RGB image to `(target_height, target_width)` and applies ImageNet normalization.
///
/// Returns a contiguous NHWC `f32` vector of length `target_height * target_width * 3`.
///
/// # Errors
///
/// Returns an error if `target_height` or `target_width` is zero or exceeds `u32::MAX`.
pub fn preprocess_rgb(
    rgb: &RgbImage,
    target_height: usize,
    target_width: usize,
) -> Result<Vec<f32>> {
    if target_height == 0 || target_width == 0 {
        return Err(Error::shape(
            "target_height and target_width must be positive",
        ));
    }
    let dst_h = u32::try_from(target_height)
        .map_err(|_err| Error::shape("target_height exceeds u32::MAX"))?;
    let dst_w = u32::try_from(target_width)
        .map_err(|_err| Error::shape("target_width exceeds u32::MAX"))?;

    let resized = if rgb.height() == dst_h && rgb.width() == dst_w {
        rgb.clone()
    } else {
        image::imageops::resize(rgb, dst_w, dst_h, FilterType::Triangle)
    };

    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_std = [
        1.0_f32 / IMAGENET_STD[0],
        1.0_f32 / IMAGENET_STD[1],
        1.0_f32 / IMAGENET_STD[2],
    ];

    let mut out = Vec::with_capacity(target_height * target_width * 3);
    for px in resized.pixels() {
        let [r, g, b] = px.0;
        out.push((f32::from(r) * inv_255 - IMAGENET_MEAN[0]) * inv_std[0]);
        out.push((f32::from(g) * inv_255 - IMAGENET_MEAN[1]) * inv_std[1]);
        out.push((f32::from(b) * inv_255 - IMAGENET_MEAN[2]) * inv_std[2]);
    }
    Ok(out)
}

/// Applies sigmoid to raw model logits and resizes to `(orig_h, orig_w)` with `align_corners=True`.
///
/// Matches `birefnet_jax.inference.postprocess_mask` semantics.
///
/// # Errors
///
/// Returns an error if `logits.len() != model_h * model_w` or any dimension is zero.
pub fn postprocess_mask(
    logits: &[f32],
    model_h: usize,
    model_w: usize,
    orig_h: usize,
    orig_w: usize,
) -> Result<Vec<f32>> {
    if model_h == 0 || model_w == 0 || orig_h == 0 || orig_w == 0 {
        return Err(Error::shape("mask dimensions must be positive"));
    }
    let expected = model_h
        .checked_mul(model_w)
        .ok_or_else(|| Error::shape("model mask dimensions overflow"))?;
    if logits.len() != expected {
        return Err(Error::shape(format!(
            "expected {expected} logits for {model_h}x{model_w}, got {}",
            logits.len()
        )));
    }

    let probs: Vec<f32> = logits
        .iter()
        .map(|&v| 1.0_f32 / (1.0_f32 + (-v).exp()))
        .collect();
    if model_h == orig_h && model_w == orig_w {
        return Ok(probs);
    }

    Ok(bilinear_resize_2d_align_corners(
        &probs, model_h, model_w, orig_h, orig_w,
    ))
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "image dimensions fit cleanly in f32 mantissa and non-negative floor indices"
)]
fn bilinear_resize_2d_align_corners(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; out_h * out_w];
    let y_scale = if out_h > 1 {
        (in_h - 1) as f32 / (out_h - 1) as f32
    } else {
        0.0
    };
    let x_scale = if out_w > 1 {
        (in_w - 1) as f32 / (out_w - 1) as f32
    } else {
        0.0
    };

    for oy in 0..out_h {
        let cy = oy as f32 * y_scale;
        let y0 = (cy.floor() as usize).min(in_h - 1);
        let y1 = (y0 + 1).min(in_h - 1);
        let ay = cy - y0 as f32;
        let row0 = y0 * in_w;
        let row1 = y1 * in_w;
        let dst_row = oy * out_w;

        for ox in 0..out_w {
            let cx = ox as f32 * x_scale;
            let x0 = (cx.floor() as usize).min(in_w - 1);
            let x1 = (x0 + 1).min(in_w - 1);
            let ax = cx - x0 as f32;

            let v00 = src[row0 + x0];
            let v01 = src[row0 + x1];
            let v10 = src[row1 + x0];
            let v11 = src[row1 + x1];

            let top = v00 + (v01 - v00) * ax;
            let bot = v10 + (v11 - v10) * ax;
            dst[dst_row + ox] = (top + (bot - top) * ay).clamp(0.0, 1.0);
        }
    }
    dst
}

/// Converts a `[0.0, 1.0]` float alpha matte to an 8-bit grayscale [`GrayImage`].
///
/// # Errors
///
/// Returns an error if `alpha.len() != width * height`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "values are clamped to [0.0, 255.0] before casting to u8"
)]
pub fn mask_to_luma(alpha: &[f32], width: u32, height: u32) -> Result<GrayImage> {
    let expected = (width as usize) * (height as usize);
    if alpha.len() != expected {
        return Err(Error::shape(format!(
            "expected {expected} alpha values for {width}x{height}, got {}",
            alpha.len()
        )));
    }
    let bytes: Vec<u8> = alpha
        .iter()
        .map(|&a| (a.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    GrayImage::from_raw(width, height, bytes)
        .ok_or_else(|| Error::shape("failed to build grayscale image from alpha buffer"))
}

/// Composes an RGBA foreground cutout from an RGB image and float alpha matte in `[0.0, 1.0]`.
///
/// When `refine_foreground` is `true`, applies the same two-pass blur-fusion foreground color
/// estimation as `birefnet_jax.inference.estimate_foreground_blur_fusion`.
///
/// # Errors
///
/// Returns an error if `alpha.len() != rgb.width() * rgb.height()`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "values are clamped to [0.0, 255.0] before casting to u8"
)]
pub fn compose_rgba_cutout(
    rgb: &RgbImage,
    alpha: &[f32],
    refine_foreground: bool,
) -> Result<RgbaImage> {
    let width = rgb.width() as usize;
    let height = rgb.height() as usize;
    if alpha.len() != width * height {
        return Err(Error::shape(format!(
            "expected {} alpha values for {width}x{height}, got {}",
            width * height,
            alpha.len()
        )));
    }

    let mut out = RgbaImage::new(rgb.width(), rgb.height());
    if !refine_foreground {
        for (idx, (src_px, dst_px)) in rgb.pixels().zip(out.pixels_mut()).enumerate() {
            let [red, green, blue] = src_px.0;
            let alpha_u8 = (alpha[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            *dst_px = Rgba([red, green, blue, alpha_u8]);
        }
        return Ok(out);
    }

    let img_f32: Vec<f32> = rgb
        .as_raw()
        .iter()
        .map(|&v| f32::from(v) / 255.0_f32)
        .collect();
    let alpha_clamped: Vec<f32> = alpha.iter().map(|&a| a.clamp(0.0, 1.0)).collect();

    let (fg_coarse, bg_coarse) = blur_fusion_step(
        &img_f32,
        &img_f32,
        &img_f32,
        &alpha_clamped,
        height,
        width,
        COARSE_BLUR_RADIUS,
    );
    let (fg_fine, _) = blur_fusion_step(
        &img_f32,
        &fg_coarse,
        &bg_coarse,
        &alpha_clamped,
        height,
        width,
        FINE_BLUR_RADIUS,
    );

    for (idx, dst_px) in out.pixels_mut().enumerate() {
        let base = idx * 3;
        let red = (fg_fine[base].clamp(0.0, 1.0) * 255.0).round() as u8;
        let green = (fg_fine[base + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let blue = (fg_fine[base + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
        let alpha_u8 = (alpha_clamped[idx] * 255.0).round() as u8;
        *dst_px = Rgba([red, green, blue, alpha_u8]);
    }
    Ok(out)
}

fn blur_fusion_step(
    image: &[f32],
    fg: &[f32],
    bg: &[f32],
    alpha: &[f32],
    height: usize,
    width: usize,
    ksize: usize,
) -> (Vec<f32>, Vec<f32>) {
    let pixel_count = height * width;
    let blurred_alpha = box_blur_1ch(alpha, height, width, ksize);

    let mut fg_weighted = vec![0.0_f32; pixel_count * 3];
    let mut bg_weighted = vec![0.0_f32; pixel_count * 3];
    for (idx, &alpha_val) in alpha.iter().enumerate().take(pixel_count) {
        let inv_alpha = 1.0 - alpha_val;
        let base = idx * 3;
        for ch in 0..3 {
            fg_weighted[base + ch] = fg[base + ch] * alpha_val;
            bg_weighted[base + ch] = bg[base + ch] * inv_alpha;
        }
    }

    let mut foreground_blur = box_blur_3ch(&fg_weighted, height, width, ksize);
    let mut background_blur = box_blur_3ch(&bg_weighted, height, width, ksize);
    let mut refined_fg = vec![0.0_f32; pixel_count * 3];

    for (idx, &alpha_val) in alpha.iter().enumerate().take(pixel_count) {
        let inv_alpha = 1.0 - alpha_val;
        let alpha_mean = blurred_alpha[idx];
        let fg_norm = 1.0 / (alpha_mean + BLUR_EPS);
        let bg_norm = 1.0 / ((1.0 - alpha_mean) + BLUR_EPS);
        let base = idx * 3;
        for ch in 0..3 {
            let fg_est = foreground_blur[base + ch] * fg_norm;
            let bg_est = background_blur[base + ch] * bg_norm;
            foreground_blur[base + ch] = fg_est;
            background_blur[base + ch] = bg_est;
            let val =
                fg_est + alpha_val * (image[base + ch] - alpha_val * fg_est - inv_alpha * bg_est);
            refined_fg[base + ch] = val.clamp(0.0, 1.0);
        }
    }

    (refined_fg, background_blur)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "box blur kernel sizes are tiny integers (<= 90)"
)]
fn box_blur_1ch(src: &[f32], h: usize, w: usize, ksize: usize) -> Vec<f32> {
    if ksize <= 1 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let left = ksize / 2;
    let right = ksize - 1 - left;

    // Horizontal pass with clamped border padding via 1D prefix sums.
    let mut horiz = vec![0.0_f32; h * w];
    let mut prefix = vec![0.0_f32; w + 1];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        prefix[0] = 0.0;
        for x in 0..w {
            prefix[x + 1] = prefix[x] + row[x];
        }
        let dst_row = &mut horiz[y * w..(y + 1) * w];
        for (x, slot) in dst_row.iter_mut().enumerate() {
            let x0 = x.saturating_sub(left);
            let x1 = (x + right).min(w - 1);
            let sum = prefix[x1 + 1] - prefix[x0];
            *slot = sum / (x1 - x0 + 1) as f32;
        }
    }

    // Vertical pass.
    let mut out = vec![0.0_f32; h * w];
    let mut col_prefix = vec![0.0_f32; h + 1];
    for x in 0..w {
        col_prefix[0] = 0.0;
        for y in 0..h {
            col_prefix[y + 1] = col_prefix[y] + horiz[y * w + x];
        }
        for y in 0..h {
            let y0 = y.saturating_sub(left);
            let y1 = (y + right).min(h - 1);
            let sum = col_prefix[y1 + 1] - col_prefix[y0];
            out[y * w + x] = sum / (y1 - y0 + 1) as f32;
        }
    }
    out
}

fn box_blur_3ch(src: &[f32], h: usize, w: usize, ksize: usize) -> Vec<f32> {
    let n = h * w;
    let mut channels = [
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    ];
    for px in src.as_chunks::<3>().0 {
        channels[0].push(px[0]);
        channels[1].push(px[1]);
        channels[2].push(px[2]);
    }
    let blurred = [
        box_blur_1ch(&channels[0], h, w, ksize),
        box_blur_1ch(&channels[1], h, w, ksize),
        box_blur_1ch(&channels[2], h, w, ksize),
    ];
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        out.push(blurred[0][i]);
        out.push(blurred[1][i]);
        out.push(blurred[2][i]);
    }
    out
}

/// Encodes an [`RgbaImage`] into PNG bytes.
///
/// # Errors
///
/// Returns an error if PNG encoding fails.
pub fn encode_png_rgba(img: &RgbaImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

/// Encodes a [`GrayImage`] into PNG bytes.
///
/// # Errors
///
/// Returns an error if PNG encoding fails.
pub fn encode_png_luma(img: &GrayImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    #[test]
    fn preprocess_normalizes_uniform_image_to_expected_imagenet_values() {
        let rgb = RgbImage::from_pixel(4, 4, Rgb([255, 0, 128]));
        let tensor = preprocess_rgb(&rgb, 2, 2).unwrap();
        assert_eq!(tensor.len(), 2 * 2 * 3);

        let exp_r = (1.0_f32 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        let exp_g = (0.0_f32 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        let exp_b = (128.0_f32 / 255.0_f32 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];

        for px in tensor.as_chunks::<3>().0 {
            assert!((px[0] - exp_r).abs() < 1e-4);
            assert!((px[1] - exp_g).abs() < 1e-4);
            assert!((px[2] - exp_b).abs() < 1e-4);
        }
    }

    #[test]
    fn postprocess_align_corners_preserves_exact_corner_probabilities() {
        // 2x2 logits with distinct corners: sigmoid(0) = 0.5, sigmoid(+-4) ≈ 0.982 / 0.018.
        let logits = [-4.0_f32, 0.0, 0.0, 4.0];
        let out = postprocess_mask(&logits, 2, 2, 5, 5).unwrap();
        assert_eq!(out.len(), 25);

        let sig = |x: f32| 1.0_f32 / (1.0_f32 + (-x).exp());
        assert!((out[0] - sig(-4.0)).abs() < 1e-6);
        assert!((out[4] - sig(0.0)).abs() < 1e-6);
        assert!((out[20] - sig(0.0)).abs() < 1e-6);
        assert!((out[24] - sig(4.0)).abs() < 1e-6);
        // Center pixel must equal the average of all 4 corners.
        let center_expected = (sig(-4.0) + sig(0.0) + sig(0.0) + sig(4.0)) * 0.25;
        assert!((out[12] - center_expected).abs() < 1e-6);
    }

    #[test]
    fn cutout_preserves_dimensions_and_alpha_channel() {
        let rgb = RgbImage::from_pixel(8, 6, Rgb([200, 100, 50]));
        let alpha = vec![0.5_f32; 48];
        let direct = compose_rgba_cutout(&rgb, &alpha, false).unwrap();
        assert_eq!(direct.dimensions(), (8, 6));
        assert_eq!(direct.get_pixel(0, 0).0, [200, 100, 50, 128]);

        let refined = compose_rgba_cutout(&rgb, &alpha, true).unwrap();
        assert_eq!(refined.dimensions(), (8, 6));
        assert_eq!(refined.get_pixel(3, 2).0[3], 128);
        // Uniform foreground color stays uniform under blur fusion.
        assert!((i16::from(refined.get_pixel(3, 2).0[0]) - 200).abs() <= 2);
    }
}
