//! YuNet face detection — multi-scale anchor-free decoding.
//!
//! YuNet 2023 model from OpenCV Zoo (MIT license).
//! Input: [1, 3, 640, 640] float32 (BGR, 0-255)
//! Outputs (per stride 8/16/32):
//!   - cls_{stride}  [1, N, 1] — classification score
//!   - obj_{stride}  [1, N, 1] — objectness score
//!   - bbox_{stride} [1, N, 4] — bounding box (cx, cy, w, h) relative to anchor
//!   - kps_{stride}  [1, N, 10] — 5 keypoints (x, y) pairs

use guardian_core::contracts::{BoundingBox, Detection};

/// Strides for the 3 detection scales.
const STRIDES: [usize; 3] = [8, 16, 32];

/// Decode multi-scale YuNet outputs into Detection structs.
///
/// Each scale has cls, obj, bbox, kps tensors. We process all 3 scales
/// and merge detections.
pub fn decode_multiscale(
    cls_outputs: &[&[f32]; 3],   // cls_8, cls_16, cls_32
    obj_outputs: &[&[f32]; 3],   // obj_8, obj_16, obj_32
    bbox_outputs: &[&[f32]; 3],  // bbox_8, bbox_16, bbox_32
    input_w: usize,
    input_h: usize,
    conf_threshold: f32,
) -> Vec<Detection> {
    let mut detections = Vec::new();

    for (scale_idx, &stride) in STRIDES.iter().enumerate() {
        let feat_h = input_h / stride;
        let feat_w = input_w / stride;
        let n = feat_h * feat_w;

        let cls = cls_outputs[scale_idx];
        let obj = obj_outputs[scale_idx];
        let bbox = bbox_outputs[scale_idx];

        for i in 0..n {
            // Score = sigmoid(cls) * sigmoid(obj)
            let cls_score = sigmoid(cls[i]);
            let obj_score = sigmoid(obj[i]);
            let score = (cls_score * obj_score).sqrt();

            if score < conf_threshold {
                continue;
            }

            // Grid position
            let grid_y = i / feat_w;
            let grid_x = i % feat_w;

            // Decode bbox: center-offset format
            let cx = (grid_x as f32 + bbox[i * 4]) * stride as f32;
            let cy = (grid_y as f32 + bbox[i * 4 + 1]) * stride as f32;
            let w = bbox[i * 4 + 2].exp() * stride as f32;
            let h = bbox[i * 4 + 3].exp() * stride as f32;

            // Convert to normalized coordinates (0..1)
            let x = ((cx - w / 2.0) / input_w as f32).clamp(0.0, 1.0);
            let y = ((cy - h / 2.0) / input_h as f32).clamp(0.0, 1.0);
            let bw = (w / input_w as f32).min(1.0 - x);
            let bh = (h / input_h as f32).min(1.0 - y);

            if bw < 1e-4 || bh < 1e-4 {
                continue;
            }

            detections.push(Detection {
                label: "face".to_string(),
                confidence: score,
                bbox: BoundingBox {
                    x,
                    y,
                    width: bw,
                    height: bh,
                },
                track_id: None,
            });
        }
    }

    detections
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Preprocess an RGB frame for YuNet inference.
///
/// Returns CHW float32 array (BGR, 0-255 range).
pub fn preprocess_yunet(
    rgb_data: &[u8],
    img_w: u32,
    img_h: u32,
    target_w: usize,
    target_h: usize,
) -> (Vec<f32>, f32, f32) {
    let scale_x = target_w as f32 / img_w as f32;
    let scale_y = target_h as f32 / img_h as f32;

    let mut chw = vec![0.0f32; 3 * target_h * target_w];

    for ty in 0..target_h {
        for tx in 0..target_w {
            let sx = tx as f32 / scale_x;
            let sy = ty as f32 / scale_y;

            let x0 = (sx as usize).min(img_w as usize - 1);
            let y0 = (sy as usize).min(img_h as usize - 1);

            let src_idx = (y0 * img_w as usize + x0) * 3;
            let r = rgb_data[src_idx] as f32;
            let g = rgb_data[src_idx + 1] as f32;
            let b = rgb_data[src_idx + 2] as f32;

            // BGR order for YuNet
            let pixel_idx = ty * target_w + tx;
            chw[pixel_idx] = b;
            chw[target_h * target_w + pixel_idx] = g;
            chw[2 * target_h * target_w + pixel_idx] = r;
        }
    }

    (chw, scale_x, scale_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-5);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn test_decode_empty_scores() {
        let n8 = (640 / 8) * (640 / 8);   // 6400
        let n16 = (640 / 16) * (640 / 16); // 1600
        let n32 = (640 / 32) * (640 / 32); // 400

        let cls_8 = vec![-10.0f32; n8];
        let cls_16 = vec![-10.0f32; n16];
        let cls_32 = vec![-10.0f32; n32];

        let obj_8 = vec![-10.0f32; n8];
        let obj_16 = vec![-10.0f32; n16];
        let obj_32 = vec![-10.0f32; n32];

        let bbox_8 = vec![0.0f32; n8 * 4];
        let bbox_16 = vec![0.0f32; n16 * 4];
        let bbox_32 = vec![0.0f32; n32 * 4];

        let dets = decode_multiscale(
            &[&cls_8, &cls_16, &cls_32],
            &[&obj_8, &obj_16, &obj_32],
            &[&bbox_8, &bbox_16, &bbox_32],
            640,
            640,
            0.5,
        );
        assert!(dets.is_empty());
    }

    #[test]
    fn test_preprocess_dimensions() {
        let img_w = 640u32;
        let img_h = 480u32;
        let rgb = vec![128u8; (img_w * img_h * 3) as usize];
        let (chw, sx, sy) = preprocess_yunet(&rgb, img_w, img_h, 640, 640);
        assert_eq!(chw.len(), 3 * 640 * 640);
        assert!((sx - 1.0).abs() < 1e-5);
        assert!((sy - 640.0 / 480.0).abs() < 1e-3);
    }
}
