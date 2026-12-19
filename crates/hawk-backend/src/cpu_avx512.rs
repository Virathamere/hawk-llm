use half::{bf16, f16};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use hawk_gguf::{get_scale_min_k4, GgmlType, KVALUES_IQ4NL};

use crate::hardware::HardwareProfile;

/// High-performance Zen 4 AVX-512 / AVX2 CPU backend optimized for AMD Ryzen 7 H 255.
/// Uses a dedicated physical-core thread pool (8 threads on H 255) and fused dequant+dot kernels
/// to stream RAM-resident Qwen4 MoE experts at full DDR5-5600 / LPDDR5x-7500 bandwidth.
pub struct CpuAvx512Backend {
    pool: ThreadPool,
    pub num_threads: usize,
    pub has_avx512f: bool,
    pub has_avx2_fma: bool,
}

impl CpuAvx512Backend {
    pub fn new(hw: &HardwareProfile, threads_override: Option<usize>) -> anyhow::Result<Self> {
        let num_threads = threads_override
            .unwrap_or(hw.recommended_decode_threads)
            .max(1);
        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("hawk-zen4-{i}"))
            .build()?;

        Ok(Self {
            pool,
            num_threads,
            has_avx512f: hw.has_avx512f && hw.has_fma,
            has_avx2_fma: hw.has_avx2 && hw.has_fma,
        })
    }

    pub fn simd_name(&self) -> &'static str {
        if self.has_avx512f {
            "AVX-512F+FMA"
        } else if self.has_avx2_fma {
            "AVX2+FMA"
        } else {
            "Scalar"
        }
    }

    /// Quantized Matrix-Vector multiply: `out[r] = dot(W[r, ..], x)` for `r in 0..rows`.
    /// `weight_bytes` stores `rows` contiguous GGML-encoded rows of length `cols`.
    pub fn matvec(
        &self,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), rows);
        let row_bytes = ggml_type.byte_size(cols);
        debug_assert!(weight_bytes.len() >= rows * row_bytes);

        let use_avx512 = self.has_avx512f;
        let use_avx2 = self.has_avx2_fma;

        // Avoid Rayon dispatch overhead on very tiny matrices (e.g., Hyper-Connection mixers 4x4)
        if rows < 32 || self.num_threads == 1 {
            for r in 0..rows {
                let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                out[r] = dot_quantized_row(ggml_type, row, x, use_avx512, use_avx2);
            }
            return;
        }

        self.pool.install(|| {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                *dst = dot_quantized_row(ggml_type, row, x, use_avx512, use_avx2);
            });
        });
    }

    /// Accumulating quantized Matrix-Vector multiply: `out[r] += scale * dot(W[r, ..], x)`.
    /// Ideal for combining Top-8 routed MoE expert outputs without extra temporary buffers.
    pub fn matvec_acc(
        &self,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) {
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), rows);
        let row_bytes = ggml_type.byte_size(cols);
        let use_avx512 = self.has_avx512f;
        let use_avx2 = self.has_avx2_fma;

        if rows < 32 || self.num_threads == 1 {
            for r in 0..rows {
                let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                out[r] += scale * dot_quantized_row(ggml_type, row, x, use_avx512, use_avx2);
            }
            return;
        }

        self.pool.install(|| {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                *dst += scale * dot_quantized_row(ggml_type, row, x, use_avx512, use_avx2);
            });
        });
    }

    /// 4-way register-blocked batched GEMM for prefill and MoE expert bucketing:
    /// Computes `out[m * rows + r] = dot(W[r, ..], x[m * cols .. (m+1) * cols])`.
    /// Dequantizes each weight block ONCE per 4 tokens, cutting DDR5 traffic by 4x on Zen 4!
    pub fn gemm_batch(
        &self,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        batch_size: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) {
        if batch_size == 0 {
            return;
        }
        if batch_size == 1 {
            self.matvec(ggml_type, weight_bytes, rows, cols, &x_flat[..cols], &mut out_flat[..rows]);
            return;
        }

        debug_assert_eq!(x_flat.len(), batch_size * cols);
        debug_assert_eq!(out_flat.len(), batch_size * rows);
        let row_bytes = ggml_type.byte_size(cols);
        let use_avx512 = self.has_avx512f;
        let use_avx2 = self.has_avx2_fma;

        // Compute row-major transposed results in parallel over output rows, then scatter cleanly
        let row_results: Vec<Vec<f32>> = self.pool.install(|| {
            (0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let mut res = vec![0.0f32; batch_size];
                    let mut m = 0usize;
                    while m + 4 <= batch_size {
                        let x0 = &x_flat[m * cols..(m + 1) * cols];
                        let x1 = &x_flat[(m + 1) * cols..(m + 2) * cols];
                        let x2 = &x_flat[(m + 2) * cols..(m + 3) * cols];
                        let x3 = &x_flat[(m + 3) * cols..(m + 4) * cols];
                        let vals = dot_quantized_row_4x(
                            ggml_type, row, x0, x1, x2, x3, use_avx512, use_avx2,
                        );
                        res[m] = vals[0];
                        res[m + 1] = vals[1];
                        res[m + 2] = vals[2];
                        res[m + 3] = vals[3];
                        m += 4;
                    }
                    while m < batch_size {
                        let xm = &x_flat[m * cols..(m + 1) * cols];
                        res[m] = dot_quantized_row(ggml_type, row, xm, use_avx512, use_avx2);
                        m += 1;
                    }
                    res
                })
                .collect()
        });

        for r in 0..rows {
            let rr = &row_results[r];
            for m in 0..batch_size {
                out_flat[m * rows + r] = rr[m];
            }
        }
    }

    /// Fused RMSNorm with optional `+weight_offset` (0.0 standard, 1.0 Qwen4/Gemma zero-centered variant).
    pub fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, weight_offset: f32, out: &mut [f32]) {
        debug_assert_eq!(x.len(), weight.len());
        debug_assert_eq!(x.len(), out.len());
        let sq_sum = self.dot_f32_slice(x, x);
        let inv_rms = 1.0 / (sq_sum / x.len() as f32 + eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv_rms * (weight[i] + weight_offset);
        }
    }

    /// Fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        debug_assert_eq!(gate.len(), up.len());
        debug_assert_eq!(gate.len(), out.len());
        for i in 0..gate.len() {
            let g = gate[i];
            out[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
    }

    #[inline]
    pub fn dot_f32_slice(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if self.has_avx512f {
                // SAFETY: runtime-verified AVX-512F + FMA
                return unsafe { dot_f32_avx512(a, b) };
            }
            if self.has_avx2_fma {
                // SAFETY: runtime-verified AVX2 + FMA
                return unsafe { dot_f32_avx2(a, b) };
            }
        }
        dot_f32_scalar(a, b)
    }
}

#[inline]
fn dot_quantized_row(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    x: &[f32],
    use_avx512: bool,
    use_avx2: bool,
) -> f32 {
    match ggml_type {
        GgmlType::F32 => {
            // Fast path if aligned, fallback if unaligned
            if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(row_bytes) {
                #[cfg(target_arch = "x86_64")]
                {
                    if use_avx512 {
                        return unsafe { dot_f32_avx512(floats, x) };
                    }
                    if use_avx2 {
                        return unsafe { dot_f32_avx2(floats, x) };
                    }
                }
                dot_f32_scalar(floats, x)
            } else {
                let mut sum = 0.0f32;
                for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
                    let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    sum = w.mul_add(xv, sum);
                }
                sum
            }
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                let w = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                sum = w.mul_add(xv, sum);
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                let w = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                sum = w.mul_add(xv, sum);
            }
            sum
        }
        GgmlType::Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx512 {
                    return unsafe { dot_q8_0_avx512(row_bytes, x) };
                }
            }
            dot_q8_0_scalar(row_bytes, x)
        }
        GgmlType::Q4_0 => dot_q4_0_scalar(row_bytes, x),
        GgmlType::Q4K => {
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx512 {
                    return unsafe { dot_q4_k_avx512(row_bytes, x) };
                }
            }
            dot_q4_k_scalar(row_bytes, x)
        }
        GgmlType::Q6K => dot_q6_k_scalar(row_bytes, x),
        GgmlType::IQ4NL => dot_iq4_nl_scalar(row_bytes, x),
        GgmlType::IQ4XS => dot_iq4_xs_scalar(row_bytes, x),
        other => {
            // Generic fallback via dequantize_row
            let mut tmp = vec![0.0f32; x.len()];
            hawk_gguf::dequantize_row(other, row_bytes, &mut tmp);
            dot_f32_scalar(&tmp, x)
        }
    }
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        sum0 = a[base].mul_add(b[base], sum0);
        sum1 = a[base + 1].mul_add(b[base + 1], sum1);
        sum2 = a[base + 2].mul_add(b[base + 2], sum2);
        sum3 = a[base + 3].mul_add(b[base + 3], sum3);
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..a.len() {
        sum = a[i].mul_add(b[i], sum);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        let va0 = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
        let vb0 = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);

        let va1 = unsafe { _mm512_loadu_ps(a.as_ptr().add(i + 16)) };
        let vb1 = unsafe { _mm512_loadu_ps(b.as_ptr().add(i + 16)) };
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
        i += 32;
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    while i + 16 <= n {
        let va = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm512_fmadd_ps(va, vb, acc0);
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc0);
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    sum
}

/// Fused AVX-512F Q8_0 dot product: loads 16 signed int8 weights directly into a ZMM register,
/// sign-extends to i32 -> f32, FMA-accumulates against 16 x values, and scales by f16 `d`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q8_0_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut total = 0.0f32;
    for (block, x_chunk) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let q_ptr = block[2..].as_ptr() as *const __m128i;

        // First 16 weights
        let q0_i8 = unsafe { _mm_loadu_si128(q_ptr) };
        let q0_i32 = _mm512_cvtepi8_epi32(q0_i8);
        let q0_f32 = _mm512_cvtepi32_ps(q0_i32);
        let x0 = unsafe { _mm512_loadu_ps(x_chunk.as_ptr()) };

        // Second 16 weights
        let q1_i8 = unsafe { _mm_loadu_si128(q_ptr.add(1)) };
        let q1_i32 = _mm512_cvtepi8_epi32(q1_i8);
        let q1_f32 = _mm512_cvtepi32_ps(q1_i32);
        let x1 = unsafe { _mm512_loadu_ps(x_chunk.as_ptr().add(16)) };

        let prod = _mm512_fmadd_ps(q1_f32, x1, _mm512_mul_ps(q0_f32, x0));
        total = d.mul_add(_mm512_reduce_add_ps(prod), total);
    }
    total
}

fn dot_q8_0_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut bsum = 0.0f32;
        for i in 0..32 {
            bsum = ((block[2 + i] as i8) as f32).mul_add(x_chunk[i], bsum);
        }
        total = d.mul_add(bsum, total);
    }
    total
}

fn dot_q4_0_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let b = block[2 + j];
            let lo = (b & 0x0F) as i32 - 8;
            let hi = (b >> 4) as i32 - 8;
            bsum = (lo as f32).mul_add(x_chunk[j], bsum);
            bsum = (hi as f32).mul_add(x_chunk[j + 16], bsum);
        }
        total = d.mul_add(bsum, total);
    }
    total
}

/// Fused AVX-512F Q4_K super-block dot product: processes 16 packed bytes (32 nibbles) per iteration
/// directly in 512-bit ZMM registers for peak Ryzen 7 H 255 MoE expert throughput.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q4_k_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm512_set1_epi32(0x0F);
    let mut total = 0.0f32;

    for (block, x_sb) in row_bytes.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..144];

        let mut is = 0usize;
        let mut x_off = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;

            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_ptr = qs[chunk * 32..].as_ptr() as *const __m128i;
            let mut sum_q1 = _mm512_setzero_ps();
            let mut sum_x1 = _mm512_setzero_ps();
            let mut sum_q2 = _mm512_setzero_ps();
            let mut sum_x2 = _mm512_setzero_ps();

            for half in 0..2 {
                let raw = unsafe { _mm_loadu_si128(q_ptr.add(half)) };
                let u32s = _mm512_cvtepu8_epi32(raw);
                let q_lo = _mm512_cvtepi32_ps(_mm512_and_si512(u32s, mask_lo));
                let q_hi = _mm512_cvtepi32_ps(_mm512_srli_epi32(u32s, 4));

                let x1 = unsafe { _mm512_loadu_ps(x_sb.as_ptr().add(x_off + half * 16)) };
                let x2 = unsafe { _mm512_loadu_ps(x_sb.as_ptr().add(x_off + 32 + half * 16)) };

                sum_q1 = _mm512_fmadd_ps(q_lo, x1, sum_q1);
                sum_x1 = _mm512_add_ps(x1, sum_x1);
                sum_q2 = _mm512_fmadd_ps(q_hi, x2, sum_q2);
                sum_x2 = _mm512_add_ps(x2, sum_x2);
            }

            total += d1 * _mm512_reduce_add_ps(sum_q1) - min1 * _mm512_reduce_add_ps(sum_x1);
            total += d2 * _mm512_reduce_add_ps(sum_q2) - min2 * _mm512_reduce_add_ps(sum_x2);

            x_off += 64;
            is += 2;
        }
    }
    total
}

fn dot_q4_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_sb) in row_bytes.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..144];

        let mut is = 0usize;
        let mut x_off = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;

            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_base = chunk * 32;
            let mut sq1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sq2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let qb = qs[q_base + l];
                let x1 = x_sb[x_off + l];
                let x2 = x_sb[x_off + 32 + l];
                sq1 = ((qb & 0x0F) as f32).mul_add(x1, sq1);
                sx1 += x1;
                sq2 = ((qb >> 4) as f32).mul_add(x2, sq2);
                sx2 += x2;
            }
            total += (d1 * sq1 - min1 * sx1) + (d2 * sq2 - min2 * sx2);
            x_off += 64;
            is += 2;
        }
    }
    total
}

fn dot_q6_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_sb) in row_bytes.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();
        let mut sb_sum = 0.0f32;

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

                sb_sum += (sc[sc_off + is] as i8) as f32 * q1 as f32 * x_sb[y_off + l];
                sb_sum += (sc[sc_off + is + 2] as i8) as f32 * q2 as f32 * x_sb[y_off + l + 32];
                sb_sum += (sc[sc_off + is + 4] as i8) as f32 * q3 as f32 * x_sb[y_off + l + 64];
                sb_sum += (sc[sc_off + is + 6] as i8) as f32 * q4 as f32 * x_sb[y_off + l + 96];
            }
        }
        total = d.mul_add(sb_sum, total);
    }
    total
}

fn dot_iq4_nl_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let b = block[2 + j];
            bsum = (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32).mul_add(x_chunk[j], bsum);
            bsum = (KVALUES_IQ4NL[(b >> 4) as usize] as f32).mul_add(x_chunk[j + 16], bsum);
        }
        total = d.mul_add(bsum, total);
    }
    total
}

fn dot_iq4_xs_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_sb) in row_bytes.chunks_exact(136).zip(x.chunks_exact(256)) {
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
            let mut bsum = 0.0f32;
            for j in 0..16 {
                let b = qs[q_base + j];
                bsum = (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32).mul_add(x_sb[y_base + j], bsum);
                bsum = (KVALUES_IQ4NL[(b >> 4) as usize] as f32)
                    .mul_add(x_sb[y_base + j + 16], bsum);
            }
            total = dl.mul_add(bsum, total);
        }
    }
    total
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_quantized_row_4x(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    use_avx512: bool,
    use_avx2: bool,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        match ggml_type {
            GgmlType::Q8_0 => return unsafe { dot_q8_0_4x_avx512(row_bytes, x0, x1, x2, x3) },
            GgmlType::Q4K => return unsafe { dot_q4_k_4x_avx512(row_bytes, x0, x1, x2, x3) },
            GgmlType::F32 => {
                if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(row_bytes) {
                    return unsafe { dot_f32_4x_avx512(floats, x0, x1, x2, x3) };
                }
            }
            _ => {}
        }
    }
    [
        dot_quantized_row(ggml_type, row_bytes, x0, use_avx512, use_avx2),
        dot_quantized_row(ggml_type, row_bytes, x1, use_avx512, use_avx2),
        dot_quantized_row(ggml_type, row_bytes, x2, use_avx512, use_avx2),
        dot_quantized_row(ggml_type, row_bytes, x3, use_avx512, use_avx2),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_f32_4x_avx512(
    w: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = w.len();
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let vw = unsafe { _mm512_loadu_ps(w.as_ptr().add(i)) };
        a0 = _mm512_fmadd_ps(vw, unsafe { _mm512_loadu_ps(x0.as_ptr().add(i)) }, a0);
        a1 = _mm512_fmadd_ps(vw, unsafe { _mm512_loadu_ps(x1.as_ptr().add(i)) }, a1);
        a2 = _mm512_fmadd_ps(vw, unsafe { _mm512_loadu_ps(x2.as_ptr().add(i)) }, a2);
        a3 = _mm512_fmadd_ps(vw, unsafe { _mm512_loadu_ps(x3.as_ptr().add(i)) }, a3);
        i += 16;
    }
    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    while i < n {
        let wi = w[i];
        out[0] = wi.mul_add(x0[i], out[0]);
        out[1] = wi.mul_add(x1[i], out[1]);
        out[2] = wi.mul_add(x2[i], out[2]);
        out[3] = wi.mul_add(x3[i], out[3]);
        i += 1;
    }
    out
}

/// 4-token-shared AVX-512F Q8_0 dot product: loads & converts each 32-element block ONCE for 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q8_0_4x_avx512(
    row_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut totals = [0.0f32; 4];
    for (b_idx, block) in row_bytes.chunks_exact(34).enumerate() {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let q_ptr = block[2..].as_ptr() as *const __m128i;
        let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(q_ptr) }));
        let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(q_ptr.add(1)) }));
        let off = b_idx * 32;

        for (slot, x) in [x0, x1, x2, x3].into_iter().enumerate() {
            let v0 = unsafe { _mm512_loadu_ps(x.as_ptr().add(off)) };
            let v1 = unsafe { _mm512_loadu_ps(x.as_ptr().add(off + 16)) };
            let acc = _mm512_fmadd_ps(q1, v1, _mm512_mul_ps(q0, v0));
            totals[slot] = d.mul_add(_mm512_reduce_add_ps(acc), totals[slot]);
        }
    }
    totals
}

/// 4-token-shared AVX-512F Q4_K super-block dot product: unpacks nibbles & scales ONCE for 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q4_k_4x_avx512(
    row_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mask_lo = _mm512_set1_epi32(0x0F);
    let mut totals = [0.0f32; 4];
    let xs = [x0, x1, x2, x3];

    for (sb_idx, block) in row_bytes.chunks_exact(144).enumerate() {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..144];
        let sb_off = sb_idx * 256;

        let mut is = 0usize;
        let mut x_off = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_ptr = qs[chunk * 32..].as_ptr() as *const __m128i;
            // Unpack both 16-byte halves ONCE and reuse across all 4 tokens
            let u0 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(q_ptr) });
            let qlo0 = _mm512_cvtepi32_ps(_mm512_and_si512(u0, mask_lo));
            let qhi0 = _mm512_cvtepi32_ps(_mm512_srli_epi32(u0, 4));

            let u1 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(q_ptr.add(1)) });
            let qlo1 = _mm512_cvtepi32_ps(_mm512_and_si512(u1, mask_lo));
            let qhi1 = _mm512_cvtepi32_ps(_mm512_srli_epi32(u1, 4));

            for (slot, x) in xs.into_iter().enumerate() {
                let p1_0 = unsafe { _mm512_loadu_ps(x.as_ptr().add(sb_off + x_off)) };
                let p1_1 = unsafe { _mm512_loadu_ps(x.as_ptr().add(sb_off + x_off + 16)) };
                let p2_0 = unsafe { _mm512_loadu_ps(x.as_ptr().add(sb_off + x_off + 32)) };
                let p2_1 = unsafe { _mm512_loadu_ps(x.as_ptr().add(sb_off + x_off + 48)) };

                let sq1 = _mm512_fmadd_ps(qlo1, p1_1, _mm512_mul_ps(qlo0, p1_0));
                let sx1 = _mm512_add_ps(p1_0, p1_1);
                let sq2 = _mm512_fmadd_ps(qhi1, p2_1, _mm512_mul_ps(qhi0, p2_0));
                let sx2 = _mm512_add_ps(p2_0, p2_1);

                totals[slot] += d1 * _mm512_reduce_add_ps(sq1) - min1 * _mm512_reduce_add_ps(sx1);
                totals[slot] += d2 * _mm512_reduce_add_ps(sq2) - min2 * _mm512_reduce_add_ps(sx2);
            }

            x_off += 64;
            is += 2;
        }
    }
    totals
}

#[cfg(test)]
mod tests {
    use super::*;
    use hawk_gguf::{dequantize_row, quantize_f32_to_q4_k, quantize_f32_to_q8_0};

    #[test]
    fn avx512_matches_scalar_q8_0_and_q4_k() {
        let hw = HardwareProfile::detect();
        let backend = CpuAvx512Backend::new(&hw, Some(2)).unwrap();

        let rows = 64;
        let cols = 512;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.073).sin()) * 0.8)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.11).cos()) * 0.5).collect();

        // Q8_0 verification
        let q8 = quantize_f32_to_q8_0(&weights);
        let mut out_q8 = vec![0.0f32; rows];
        backend.matvec(GgmlType::Q8_0, &q8, rows, cols, &x, &mut out_q8);

        let mut deq_q8 = vec![0.0f32; rows * cols];
        dequantize_row(GgmlType::Q8_0, &q8, &mut deq_q8);
        for r in 0..rows {
            let ref_val = dot_f32_scalar(&deq_q8[r * cols..(r + 1) * cols], &x);
            assert!(
                (out_q8[r] - ref_val).abs() < 1e-3,
                "Q8_0 row {r} mismatch: {} vs {}",
                out_q8[r],
                ref_val
            );
        }

        // Q4_K verification
        let q4k = quantize_f32_to_q4_k(&weights);
        let mut out_q4k = vec![0.0f32; rows];
        backend.matvec(GgmlType::Q4K, &q4k, rows, cols, &x, &mut out_q4k);

        let mut deq_q4k = vec![0.0f32; rows * cols];
        dequantize_row(GgmlType::Q4K, &q4k, &mut deq_q4k);
        for r in 0..rows {
            let ref_val = dot_f32_scalar(&deq_q4k[r * cols..(r + 1) * cols], &x);
            assert!(
                (out_q4k[r] - ref_val).abs() < 1e-3,
                "Q4_K row {r} mismatch: {} vs {}",
                out_q4k[r],
                ref_val
            );
        }

        // 4-way batched GEMM verification (batch_size = 7 -> 1x4 + 3 remainder)
        let batch = 7usize;
        let mut x_batch = Vec::with_capacity(batch * cols);
        for m in 0..batch {
            for c in 0..cols {
                x_batch.push(((m * 13 + c) as f32 * 0.09).sin() * 0.4);
            }
        }
        let mut out_batch_q4k = vec![0.0f32; batch * rows];
        backend.gemm_batch(GgmlType::Q4K, &q4k, rows, cols, batch, &x_batch, &mut out_batch_q4k);
        for m in 0..batch {
            let mut single = vec![0.0f32; rows];
            backend.matvec(GgmlType::Q4K, &q4k, rows, cols, &x_batch[m * cols..(m + 1) * cols], &mut single);
            for r in 0..rows {
                assert!(
                    (out_batch_q4k[m * rows + r] - single[r]).abs() < 1e-3,
                    "gemm_batch Q4_K mismatch at m={m}, r={r}"
                );
            }
        }
    }
}
