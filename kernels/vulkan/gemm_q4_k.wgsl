// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Batched Q4_K GEMM compute shader for prefill.
// Unpacks each 144-byte Q4_K super-block ONCE and accumulates across 4 prompt tokens (vec4<f32>).

struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    batch_size: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q4k_words: array<u32>;
@group(0) @binding(2) var<storage, read> input_mat: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_mat: array<f32>;

var<workgroup> shared_sum: array<vec4<f32>, 64>;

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
    let m_base = wg_id.y * 4u;
    if (row >= params.rows || m_base >= params.batch_size) {
        return;
    }

    let tid = lid.x;
    let row_byte_base = row * params.blocks_per_row * 144u;
    let x0_base = m_base * params.cols;
    let x1_base = min(m_base + 1u, params.batch_size - 1u) * params.cols;
    let x2_base = min(m_base + 2u, params.batch_size - 1u) * params.cols;
    let x3_base = min(m_base + 3u, params.batch_size - 1u) * params.cols;

    var acc = vec4<f32>(0.0);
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
            var sum_q1 = vec4<f32>(0.0);
            var sum_x1 = vec4<f32>(0.0);
            var sum_q2 = vec4<f32>(0.0);
            var sum_x2 = vec4<f32>(0.0);

            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qbyte = read_u8(q_chunk + l);
                let col1 = x_block_base + out_idx + l;
                let col2 = col1 + 32u;

                let xv1 = vec4<f32>(
                    input_mat[x0_base + col1],
                    input_mat[x1_base + col1],
                    input_mat[x2_base + col1],
                    input_mat[x3_base + col1],
                );
                let xv2 = vec4<f32>(
                    input_mat[x0_base + col2],
                    input_mat[x1_base + col2],
                    input_mat[x2_base + col2],
                    input_mat[x3_base + col2],
                );

                sum_q1 = fma(vec4<f32>(f32(qbyte & 0x0Fu)), xv1, sum_q1);
                sum_x1 = sum_x1 + xv1;
                sum_q2 = fma(vec4<f32>(f32(qbyte >> 4u)), xv2, sum_q2);
                sum_x2 = sum_x2 + xv2;
            }

            acc = acc + (vec4<f32>(d1) * sum_q1 - vec4<f32>(m1) * sum_x1)
                      + (vec4<f32>(d2) * sum_q2 - vec4<f32>(m2) * sum_x2);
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
        let total = shared_sum[0] + shared_sum[1];
        if (m_base < params.batch_size) { output_mat[m_base * params.rows + row] = total.x; }
        if (m_base + 1u < params.batch_size) { output_mat[(m_base + 1u) * params.rows + row] = total.y; }
        if (m_base + 2u < params.batch_size) { output_mat[(m_base + 2u) * params.rows + row] = total.z; }
        if (m_base + 3u < params.batch_size) { output_mat[(m_base + 3u) * params.rows + row] = total.w; }
    }
}
