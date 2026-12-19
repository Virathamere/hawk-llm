// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Batched Q8_0 GEMM compute shader for prefill.
// Dequantizes each 34-byte Q8_0 weight block ONCE and multiplies against 4 prompt tokens (vec4<f32>).

struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    batch_size: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q8_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> input_mat: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_mat: array<f32>;

var<workgroup> shared_sum: array<vec4<f32>, 64>;

fn read_u8(byte_offset: u32) -> u32 {
    let word = q8_bytes[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_i8(byte_offset: u32) -> f32 {
    let b = read_u8(byte_offset);
    return f32(select(i32(b), i32(b) - 256, b >= 128u));
}

fn read_f16(byte_offset: u32) -> f32 {
    let lo = read_u8(byte_offset);
    let hi = read_u8(byte_offset + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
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
    let row_byte_base = row * params.blocks_per_row * 34u;
    let x0_base = m_base * params.cols;
    let x1_base = min(m_base + 1u, params.batch_size - 1u) * params.cols;
    let x2_base = min(m_base + 2u, params.batch_size - 1u) * params.cols;
    let x3_base = min(m_base + 3u, params.batch_size - 1u) * params.cols;

    var acc = vec4<f32>(0.0);
    var blk = tid;
    while (blk < params.blocks_per_row) {
        let b_off = row_byte_base + blk * 34u;
        let d = read_f16(b_off);
        let c_base = blk * 32u;
        var bdot = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            let q = read_i8(b_off + 2u + i);
            let col = c_base + i;
            let xv = vec4<f32>(
                input_mat[x0_base + col],
                input_mat[x1_base + col],
                input_mat[x2_base + col],
                input_mat[x3_base + col],
            );
            bdot = fma(vec4<f32>(q), xv, bdot);
        }
        acc = fma(vec4<f32>(d), bdot, acc);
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
