use half::{bf16, f16};

use crate::types::GgmlType;

/// Exact non-linear 4-bit lookup table used by ggml IQ4_NL and IQ4_XS.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize a packed GGML tensor row or buffer into `out` (`out.len() == num_elements`).
pub fn dequantize_row(ggml_type: GgmlType, src: &[u8], out: &mut [f32]) {
    match ggml_type {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => dequantize_q8_0(src, out),
        GgmlType::Q4_0 => dequantize_q4_0(src, out),
        GgmlType::Q4K => dequantize_q4_k(src, out),
        GgmlType::Q6K => dequantize_q6_k(src, out),
        GgmlType::IQ4NL => dequantize_iq4_nl(src, out),
        GgmlType::IQ4XS => dequantize_iq4_xs(src, out),
        other => {
            panic!("Unsupported dequantization type in hawk-gguf: {other:?}");
        }
    }
}

/// Dequantize GGML Q8_0 (32 elements per 34-byte block: f16 scale + 32 × i8).
pub fn dequantize_q8_0(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (block, dst) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for i in 0..32 {
            dst[i] = (block[2 + i] as i8) as f32 * d;
        }
    }
}

/// Dequantize GGML Q4_0 (32 elements per 18-byte block: f16 scale + 16 packed bytes).
/// Low nibbles -> indices 0..16, high nibbles -> indices 16..32, offset -8.
pub fn dequantize_q4_0(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (block, dst) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for j in 0..16 {
            let byte = block[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            dst[j] = lo as f32 * d;
            dst[j + 16] = hi as f32 * d;
        }
    }
}

/// Unpack 6-bit scale & min from Q4_K `scales[12]` array (matches ggml `get_scale_min_k4`).
#[inline(always)]
pub fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Dequantize GGML Q4_K (256 elements per 144-byte super-block: f16 d, f16 dmin, 12B scales, 128B qs).
pub fn dequantize_q4_k(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block, dst) in src.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..144];

        let mut is = 0usize;
        let mut out_idx = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;

            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_base = chunk * 32;
            for l in 0..32 {
                dst[out_idx + l] = d1 * (qs[q_base + l] & 0x0F) as f32 - min1;
            }
            for l in 0..32 {
                dst[out_idx + 32 + l] = d2 * (qs[q_base + l] >> 4) as f32 - min2;
            }

            out_idx += 64;
            is += 2;
        }
    }
}

/// Dequantize GGML Q6_K (256 elements per 210-byte super-block: 128B ql, 64B qh, 16B i8 scales, f16 d).
pub fn dequantize_q6_k(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block, dst) in src.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

        for half_idx in 0..2 {
            let ql_off = half_idx * 64;
            let qh_off = half_idx * 32;
            let sc_off = half_idx * 8;
            let y_off = half_idx * 128;

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4)) as i32 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4)) as i32 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4)) as i32 - 32;

                dst[y_off + l] = d * (sc[sc_off + is] as i8) as f32 * q1 as f32;
                dst[y_off + l + 32] = d * (sc[sc_off + is + 2] as i8) as f32 * q2 as f32;
                dst[y_off + l + 64] = d * (sc[sc_off + is + 4] as i8) as f32 * q3 as f32;
                dst[y_off + l + 96] = d * (sc[sc_off + is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// Dequantize GGML IQ4_NL (32 elements per 18-byte block: f16 d + 16 packed bytes via KVALUES_IQ4NL).
pub fn dequantize_iq4_nl(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (block, dst) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for j in 0..16 {
            let byte = block[2 + j];
            dst[j] = d * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            dst[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
}

/// Dequantize GGML IQ4_XS (256 elements per 136-byte super-block: f16 d, u16 scales_h, [u8;4] scales_l, [u8;128] qs).
pub fn dequantize_iq4_xs(src: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block, dst) in src.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (((scales_h >> (2 * ib)) & 0x03) << 4) as u8) as i32;
            let dl = d * (ls - 32) as f32;
            let q_base = ib * 16;
            let y_base = ib * 32;
            for j in 0..16 {
                let byte = qs[q_base + j];
                dst[y_base + j] = dl * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                dst[y_base + j + 16] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            }
        }
    }
}

/// Quantize f32 slice (length divisible by 32) into GGML Q8_0 bytes.
pub fn quantize_f32_to_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q8_0 input length must be a multiple of 32");
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for chunk in src.chunks_exact(32) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in chunk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Quantize f32 slice (length divisible by 32) into GGML Q4_0 bytes.
pub fn quantize_f32_to_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q4_0 input length must be a multiple of 32");
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for chunk in src.chunks_exact(32) {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            if v.abs() > max_abs {
                max_abs = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = (chunk[j] * inv_d + 8.5).floor().clamp(0.0, 15.0) as u8;
            let x1 = (chunk[j + 16] * inv_d + 8.5).floor().clamp(0.0, 15.0) as u8;
            out.push(x0 | (x1 << 4));
        }
    }
    out
}

/// Quantize f32 slice (length divisible by 256) into GGML Q4_K super-blocks (144 bytes / 256 elems).
pub fn quantize_f32_to_q4_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 256, 0, "Q4_K input length must be a multiple of 256");
    let mut out = Vec::with_capacity((src.len() / 256) * 144);
    for super_block in src.chunks_exact(256) {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        for b in 0..8 {
            let sub = &super_block[b * 32..(b + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            sub_mins[b] = -min_v;
            sub_scales[b] = (max_v - min_v) / 15.0;
        }

        let max_scale = sub_scales.iter().copied().fold(0.0f32, f32::max);
        let max_min = sub_mins.iter().copied().fold(0.0f32, f32::max);

        let d = max_scale / 63.0;
        let dmin = max_min / 63.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut q_scales = [0u8; 8];
        let mut q_mins = [0u8; 8];
        for b in 0..8 {
            q_scales[b] = (sub_scales[b] * inv_d).round().clamp(0.0, 63.0) as u8;
            q_mins[b] = (sub_mins[b] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        // Pack 8x6-bit scales & 8x6-bit mins into 12 bytes matching get_scale_min_k4
        let mut scales_packed = [0u8; 12];
        for j in 0..4 {
            scales_packed[j] = q_scales[j] | ((q_scales[j + 4] >> 4) << 6);
            scales_packed[j + 4] = q_mins[j] | ((q_mins[j + 4] >> 4) << 6);
            scales_packed[j + 8] = (q_scales[j + 4] & 0x0F) | ((q_mins[j + 4] & 0x0F) << 4);
        }

        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(dmin).to_le_bytes());
        out.extend_from_slice(&scales_packed);

        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let b_lo = chunk * 2;
            let b_hi = chunk * 2 + 1;
            let d_lo = d * q_scales[b_lo] as f32;
            let m_lo = dmin * q_mins[b_lo] as f32;
            let inv_lo = if d_lo > 0.0 { 1.0 / d_lo } else { 0.0 };

            let d_hi = d * q_scales[b_hi] as f32;
            let m_hi = dmin * q_mins[b_hi] as f32;
            let inv_hi = if d_hi > 0.0 { 1.0 / d_hi } else { 0.0 };

            let base_lo = b_lo * 32;
            let base_hi = b_hi * 32;
            for l in 0..32 {
                let q0 = ((super_block[base_lo + l] + m_lo) * inv_lo)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                let q1 = ((super_block[base_hi + l] + m_hi) * inv_hi)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                qs[chunk * 32 + l] = q0 | (q1 << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_q8_0() {
        let input: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let encoded = quantize_f32_to_q8_0(&input);
        assert_eq!(encoded.len(), 68);
        let mut decoded = vec![0.0f32; 64];
        dequantize_row(GgmlType::Q8_0, &encoded, &mut decoded);
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 0.03, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn roundtrip_q4_k() {
        let input: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.5 - 0.25)
            .collect();
        let encoded = quantize_f32_to_q4_k(&input);
        assert_eq!(encoded.len(), 288);
        let mut decoded = vec![0.0f32; 512];
        dequantize_row(GgmlType::Q4K, &encoded, &mut decoded);
        let mse: f32 = input
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / input.len() as f32;
        assert!(mse < 0.02, "Q4_K roundtrip MSE too high: {mse}");
    }

    #[test]
    fn roundtrip_q4_0() {
        let input: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.04).collect();
        let encoded = quantize_f32_to_q4_0(&input);
        let mut decoded = vec![0.0f32; 64];
        dequantize_row(GgmlType::Q4_0, &encoded, &mut decoded);
        let mse: f32 = input
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / input.len() as f32;
        assert!(mse < 0.05, "Q4_0 roundtrip MSE too high: {mse}");
    }
}
