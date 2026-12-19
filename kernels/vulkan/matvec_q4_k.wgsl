// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Q4_K fused dequantize + GEMV compute shader.
// GGML Q4_K super-block = 144 bytes (36 u32 words) for 256 elements:
//   [0..2] f16 d, [2..4] f16 dmin, [4..16] scales[12], [16..144] qs[128].

struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q4k_words: array<u32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_vec: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

fn read_u8(byte_offset: u32) -> u32 {
    let word = q4k_words[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn get_scale_min_k4(j: u32, scales_base: u32) -> vec2<f32> {
    if (j < 4u) {
        let sc = read_u8(scales_base + j) & 63u;
        let mn = read_u8(scales_base + j + 4u) & 63u;
        return vec2<f32>(f32(sc), f32(mn));
    } else {
        let s_hi = read_u8(scales_base + j + 4u);
        let s_lo0 = read_u8(scales_base + j - 4u);
        let s_lo1 = read_u8(scales_base + j);
        let sc = (s_hi & 0x0Fu) | ((s_lo0 >> 6u) << 4u);
        let mn = (s_hi >> 4u) | ((s_lo1 >> 6u) << 4u);
        return vec2<f32>(f32(sc), f32(mn));
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) {
        return;
    }

    let tid = lid.x;
    let row_byte_base = row * params.blocks_per_row * 144u;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < params.blocks_per_row) {
        let b_off = row_byte_base + blk * 144u;
        let ddmin = unpack2x16float(q4k_words[b_off >> 2u]);
        let d = ddmin.x;
        let dmin = ddmin.y;
        let scales_base = b_off + 4u;
        let qs_base = b_off + 16u;
        let x_block_base = blk * 256u;

        var is_idx: u32 = 0u;
        var out_idx: u32 = 0u;
        for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm1 = get_scale_min_k4(is_idx, scales_base);
            let d1 = d * sm1.x;
            let m1 = dmin * sm1.y;

            let sm2 = get_scale_min_k4(is_idx + 1u, scales_base);
            let d2 = d * sm2.x;
            let m2 = dmin * sm2.y;

            let q_chunk = qs_base + chunk * 32u;
            var sum_q1: f32 = 0.0;
            var sum_x1: f32 = 0.0;
            var sum_q2: f32 = 0.0;
            var sum_x2: f32 = 0.0;

            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qbyte = read_u8(q_chunk + l);
                let x1 = input_vec[x_block_base + out_idx + l];
                let x2 = input_vec[x_block_base + out_idx + 32u + l];
                sum_q1 = fma(f32(qbyte & 0x0Fu), x1, sum_q1);
                sum_x1 = sum_x1 + x1;
                sum_q2 = fma(f32(qbyte >> 4u), x2, sum_q2);
                sum_x2 = sum_x2 + x2;
            }

            acc = acc + (d1 * sum_q1 - m1 * sum_x1) + (d2 * sum_q2 - m2 * sum_x2);
            out_idx = out_idx + 64u;
            is_idx = is_idx + 2u;
        }

        blk = blk + 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    if (tid < 32u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 2u]; }
    workgroupBarrier();

    if (tid == 0u) {
        output_vec[row] = shared_sum[0] + shared_sum[1];
    }
}
