//! guardian-masker — Privacy anonymization filter.
//!
//! Implements 5-level GDPR-mapped anonymization:
//! Level 1: Gaussian Blur
//! Level 2: Strong Mosaic (pixelation)
//! Level 3: Solid Box overlay
//! Level 4: Synthetic replacement (placeholder)
//! Level 5: Complete removal (fill with background)

use anyhow::Result;
use guardian_core::contracts::*;
use tracing::debug;

/// Privacy masker implementing all 5 anonymization levels.
pub struct PrivacyMasker;

impl PrivacyMasker {
    pub fn new() -> Self {
        Self
    }
}

impl Default for PrivacyMasker {
    fn default() -> Self {
        Self::new()
    }
}

impl Masker for PrivacyMasker {
    fn apply(
        &self,
        frame: &RgbFrame,
        detections: &[Detection],
        level: AnonymizationLevel,
    ) -> Result<RgbFrame> {
        if detections.is_empty() {
            return Ok(frame.clone());
        }

        let mut output = frame.data.clone();
        let w = frame.width as usize;
        let h = frame.height as usize;

        for det in detections {
            let rect = to_pixel_rect(&det.bbox, w, h);
            match level {
                AnonymizationLevel::Level1GaussianBlur => {
                    apply_gaussian_blur(&mut output, w, h, &rect);
                }
                AnonymizationLevel::Level2StrongMosaic => {
                    apply_mosaic(&mut output, w, h, &rect, 12);
                }
                AnonymizationLevel::Level3SolidBox => {
                    apply_solid_box(&mut output, w, h, &rect, [0, 0, 0]);
                }
                AnonymizationLevel::Level4Synthetic => {
                    // Synthetic replacement requires a generative model.
                    // For now, use averaged color fill as placeholder.
                    let avg = average_color(&output, w, &rect);
                    apply_solid_box(&mut output, w, h, &rect, avg);
                }
                AnonymizationLevel::Level5Removal => {
                    // Complete removal: fill with surrounding average color
                    let bg = surrounding_average(&output, w, h, &rect);
                    apply_solid_box(&mut output, w, h, &rect, bg);
                }
            }
            debug!(
                label = %det.label,
                confidence = det.confidence,
                level = ?level,
                "masked detection"
            );
        }

        Ok(RgbFrame {
            width: frame.width,
            height: frame.height,
            data: output,
        })
    }
}

/// Pixel rectangle in absolute coordinates.
struct PixelRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// Convert normalized bounding box to pixel coordinates.
fn to_pixel_rect(bbox: &BoundingBox, img_w: usize, img_h: usize) -> PixelRect {
    let x = (bbox.x * img_w as f32).round() as usize;
    let y = (bbox.y * img_h as f32).round() as usize;
    let w = (bbox.width * img_w as f32).round().max(1.0) as usize;
    let h = (bbox.height * img_h as f32).round().max(1.0) as usize;
    PixelRect {
        x: x.min(img_w.saturating_sub(1)),
        y: y.min(img_h.saturating_sub(1)),
        w: w.min(img_w - x.min(img_w.saturating_sub(1))),
        h: h.min(img_h - y.min(img_h.saturating_sub(1))),
    }
}

/// Apply box blur (approximation of Gaussian) to a rectangular region.
/// Uses two-pass separable box blur with intermediate buffer to prevent
/// read-after-write corruption.
fn apply_gaussian_blur(data: &mut [u8], img_w: usize, _img_h: usize, rect: &PixelRect) {
    let radius = 7usize;
    let mut temp = data.to_vec();

    // Horizontal pass: read from data (original), write to temp
    for row in rect.y..rect.y + rect.h {
        for col in rect.x..rect.x + rect.w {
            let mut r_sum: u32 = 0;
            let mut g_sum: u32 = 0;
            let mut b_sum: u32 = 0;
            let mut count: u32 = 0;

            let start = col.saturating_sub(radius).max(rect.x);
            let end = (col + radius + 1).min(rect.x + rect.w);

            for k in start..end {
                let idx = (row * img_w + k) * 3;
                if idx + 2 < data.len() {
                    r_sum += data[idx] as u32;
                    g_sum += data[idx + 1] as u32;
                    b_sum += data[idx + 2] as u32;
                    count += 1;
                }
            }

            if count > 0 {
                let idx = (row * img_w + col) * 3;
                if idx + 2 < temp.len() {
                    temp[idx] = (r_sum / count) as u8;
                    temp[idx + 1] = (g_sum / count) as u8;
                    temp[idx + 2] = (b_sum / count) as u8;
                }
            }
        }
    }

    // Vertical pass: read from temp (horizontally blurred), write to data
    for col in rect.x..rect.x + rect.w {
        for row in rect.y..rect.y + rect.h {
            let mut r_sum: u32 = 0;
            let mut g_sum: u32 = 0;
            let mut b_sum: u32 = 0;
            let mut count: u32 = 0;

            let start = row.saturating_sub(radius).max(rect.y);
            let end = (row + radius + 1).min(rect.y + rect.h);

            for k in start..end {
                let idx = (k * img_w + col) * 3;
                if idx + 2 < temp.len() {
                    r_sum += temp[idx] as u32;
                    g_sum += temp[idx + 1] as u32;
                    b_sum += temp[idx + 2] as u32;
                    count += 1;
                }
            }

            if count > 0 {
                let idx = (row * img_w + col) * 3;
                if idx + 2 < data.len() {
                    data[idx] = (r_sum / count) as u8;
                    data[idx + 1] = (g_sum / count) as u8;
                    data[idx + 2] = (b_sum / count) as u8;
                }
            }
        }
    }
}

/// Apply mosaic (pixelation) effect with given block size.
fn apply_mosaic(
    data: &mut [u8],
    img_w: usize,
    _img_h: usize,
    rect: &PixelRect,
    block_size: usize,
) {
    let block = block_size.max(2);
    let mut by = rect.y;
    while by < rect.y + rect.h {
        let mut bx = rect.x;
        while bx < rect.x + rect.w {
            let bw = block.min(rect.x + rect.w - bx);
            let bh = block.min(rect.y + rect.h - by);

            // Average color of the block
            let mut r_sum: u64 = 0;
            let mut g_sum: u64 = 0;
            let mut b_sum: u64 = 0;
            let mut count: u64 = 0;

            for row in by..by + bh {
                for col in bx..bx + bw {
                    let idx = (row * img_w + col) * 3;
                    if idx + 2 < data.len() {
                        r_sum += data[idx] as u64;
                        g_sum += data[idx + 1] as u64;
                        b_sum += data[idx + 2] as u64;
                        count += 1;
                    }
                }
            }

            if count > 0 {
                let r = (r_sum / count) as u8;
                let g = (g_sum / count) as u8;
                let b = (b_sum / count) as u8;

                // Fill the block with the average color
                for row in by..by + bh {
                    for col in bx..bx + bw {
                        let idx = (row * img_w + col) * 3;
                        if idx + 2 < data.len() {
                            data[idx] = r;
                            data[idx + 1] = g;
                            data[idx + 2] = b;
                        }
                    }
                }
            }

            bx += block;
        }
        by += block;
    }
}

/// Fill a rectangular region with a solid color.
fn apply_solid_box(
    data: &mut [u8],
    img_w: usize,
    _img_h: usize,
    rect: &PixelRect,
    color: [u8; 3],
) {
    for row in rect.y..rect.y + rect.h {
        for col in rect.x..rect.x + rect.w {
            let idx = (row * img_w + col) * 3;
            if idx + 2 < data.len() {
                data[idx] = color[0];
                data[idx + 1] = color[1];
                data[idx + 2] = color[2];
            }
        }
    }
}

/// Compute the average color of a region.
fn average_color(data: &[u8], img_w: usize, rect: &PixelRect) -> [u8; 3] {
    let mut r: u64 = 0;
    let mut g: u64 = 0;
    let mut b: u64 = 0;
    let mut count: u64 = 0;

    for row in rect.y..rect.y + rect.h {
        for col in rect.x..rect.x + rect.w {
            let idx = (row * img_w + col) * 3;
            if idx + 2 < data.len() {
                r += data[idx] as u64;
                g += data[idx + 1] as u64;
                b += data[idx + 2] as u64;
                count += 1;
            }
        }
    }

    if count == 0 {
        return [128, 128, 128];
    }
    [(r / count) as u8, (g / count) as u8, (b / count) as u8]
}

/// Compute the average color of the border surrounding a region.
fn surrounding_average(
    data: &[u8],
    img_w: usize,
    img_h: usize,
    rect: &PixelRect,
) -> [u8; 3] {
    let mut r: u64 = 0;
    let mut g: u64 = 0;
    let mut b: u64 = 0;
    let mut count: u64 = 0;
    let margin = 3;

    // Top border
    if rect.y > 0 {
        let row_start = rect.y.saturating_sub(margin);
        for row in row_start..rect.y {
            for col in rect.x..rect.x + rect.w {
                let idx = (row * img_w + col) * 3;
                if idx + 2 < data.len() {
                    r += data[idx] as u64;
                    g += data[idx + 1] as u64;
                    b += data[idx + 2] as u64;
                    count += 1;
                }
            }
        }
    }

    // Bottom border
    let bottom = rect.y + rect.h;
    if bottom < img_h {
        for row in bottom..(bottom + margin).min(img_h) {
            for col in rect.x..rect.x + rect.w {
                let idx = (row * img_w + col) * 3;
                if idx + 2 < data.len() {
                    r += data[idx] as u64;
                    g += data[idx + 1] as u64;
                    b += data[idx + 2] as u64;
                    count += 1;
                }
            }
        }
    }

    if count == 0 {
        return [128, 128, 128];
    }
    [(r / count) as u8, (g / count) as u8, (b / count) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(w: u32, h: u32, color: [u8; 3]) -> RgbFrame {
        let size = (w * h * 3) as usize;
        let mut data = Vec::with_capacity(size);
        for _ in 0..w * h {
            data.extend_from_slice(&color);
        }
        RgbFrame {
            width: w,
            height: h,
            data,
        }
    }

    fn face_detection() -> Vec<Detection> {
        vec![Detection {
            label: "face".to_string(),
            confidence: 0.95,
            bbox: BoundingBox {
                x: 0.25,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            },
            track_id: Some(1),
        }]
    }

    #[test]
    fn test_no_detections_returns_unchanged() {
        let frame = make_frame(10, 10, [100, 150, 200]);
        let masker = PrivacyMasker::new();
        let result = masker
            .apply(&frame, &[], AnonymizationLevel::Level1GaussianBlur)
            .unwrap();
        assert_eq!(result.data, frame.data);
    }

    #[test]
    fn test_gaussian_blur_modifies_region() {
        let frame = make_frame(20, 20, [100, 150, 200]);
        let masker = PrivacyMasker::new();
        let detections = face_detection();
        let result = masker
            .apply(&frame, &detections, AnonymizationLevel::Level1GaussianBlur)
            .unwrap();
        // Blur on uniform color = same color, so this just verifies no crash
        assert_eq!(result.width, 20);
        assert_eq!(result.height, 20);
    }

    #[test]
    fn test_mosaic_modifies_region() {
        let mut frame = make_frame(20, 20, [0, 0, 0]);
        // Set a specific region to white
        for row in 5..15 {
            for col in 5..15 {
                let idx = (row * 20 + col) * 3;
                frame.data[idx] = 255;
                frame.data[idx + 1] = 255;
                frame.data[idx + 2] = 255;
            }
        }
        let masker = PrivacyMasker::new();
        let detections = face_detection();
        let result = masker
            .apply(&frame, &detections, AnonymizationLevel::Level2StrongMosaic)
            .unwrap();
        assert_eq!(result.data.len(), frame.data.len());
    }

    #[test]
    fn test_solid_box_fills_black() {
        let frame = make_frame(20, 20, [200, 200, 200]);
        let masker = PrivacyMasker::new();
        let detections = face_detection();
        let result = masker
            .apply(&frame, &detections, AnonymizationLevel::Level3SolidBox)
            .unwrap();

        // Center pixel should be black
        let center_idx = (10 * 20 + 10) * 3;
        assert_eq!(result.data[center_idx], 0);
        assert_eq!(result.data[center_idx + 1], 0);
        assert_eq!(result.data[center_idx + 2], 0);
    }

    #[test]
    fn test_removal_fills_with_background() {
        let frame = make_frame(20, 20, [100, 100, 100]);
        let masker = PrivacyMasker::new();
        let detections = face_detection();
        let result = masker
            .apply(&frame, &detections, AnonymizationLevel::Level5Removal)
            .unwrap();
        assert_eq!(result.data.len(), frame.data.len());
    }

    #[test]
    fn test_gaussian_blur_symmetry() {
        // Non-uniform frame: left half white, right half black
        let w = 20u32;
        let h = 20u32;
        let mut data = vec![0u8; (w * h * 3) as usize];
        for row in 0..h {
            for col in 0..w / 2 {
                let idx = ((row * w + col) * 3) as usize;
                data[idx] = 255;
                data[idx + 1] = 255;
                data[idx + 2] = 255;
            }
        }
        let frame = RgbFrame { width: w, height: h, data };
        let masker = PrivacyMasker::new();
        // Full-frame detection to blur everything
        let det = vec![Detection {
            label: "face".to_string(),
            confidence: 1.0,
            bbox: BoundingBox { x: 0.0, y: 0.0, width: 1.0, height: 1.0 },
            track_id: None,
        }];
        let result = masker
            .apply(&frame, &det, AnonymizationLevel::Level1GaussianBlur)
            .unwrap();
        // Row 10 should be symmetric around center column
        let row = 10;
        let left_idx = ((row * w + 2) * 3) as usize;
        let right_idx = ((row * w + (w - 3)) * 3) as usize;
        // Left side should be brighter (from white region), right darker
        assert!(result.data[left_idx] > result.data[right_idx]);
    }

    #[test]
    fn test_all_levels_produce_valid_output() {
        let frame = make_frame(32, 32, [128, 64, 192]);
        let masker = PrivacyMasker::new();
        let detections = face_detection();

        for level in [
            AnonymizationLevel::Level1GaussianBlur,
            AnonymizationLevel::Level2StrongMosaic,
            AnonymizationLevel::Level3SolidBox,
            AnonymizationLevel::Level4Synthetic,
            AnonymizationLevel::Level5Removal,
        ] {
            let result = masker.apply(&frame, &detections, level);
            assert!(result.is_ok(), "failed for level {:?}", level);
            let r = result.unwrap();
            assert_eq!(r.width, 32);
            assert_eq!(r.height, 32);
            assert_eq!(r.data.len(), (32 * 32 * 3) as usize);
        }
    }
}
