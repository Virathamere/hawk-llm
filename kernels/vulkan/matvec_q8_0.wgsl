// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Q8_0 fused dequantize + GEMV compute shader.
// GGML Q8_0 block = 34 bytes (2 bytes f16 scale + 32 bytes i8 quants) for 32 elements.
// Byte-addressed through packed u32 storage buffer to avoid CPU-side decompression.

struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q8_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_vec: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

fn read_u8(byte_offset: u32) -> u32 {
    let word = q8_bytes[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_i8(byte_offset: u32) -> f32 {
    let b = read_u8(byte_offset);
    let signed_val = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(signed_val);
}

fn read_f16(byte_offset: u32) -> f32 {
    let lo = read_u8(byte_offset);
    let hi = read_u8(byte_offset + 1u);
    let bits = lo | (hi << 8u);
    return unpack2x16float(bits).x;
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
    let row_byte_base = row * params.blocks_per_row * 34u;
    var acc: f32 = 0.0;

    var blk = tid;
    while (blk < params.blocks_per_row) {
        let b_off = row_byte_base + blk * 34u;
        let d = read_f16(b_off);
        let x_base = blk * 32u;
        var block_dot: f32 = 0.0;
        for (var i: u32 = 0u; i < 32u; i = i + 1u) {
            let q = read_i8(b_off + 2u + i);
            block_dot = fma(q, input_vec[x_base + i], block_dot);
        }
        acc = fma(d, block_dot, acc);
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
