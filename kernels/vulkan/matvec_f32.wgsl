// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Wave32-aligned F32 GEMV compute shader.
// Each workgroup computes one output row using 64 threads (2x RDNA3 Wave32) with LDS reduction.

struct Params {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_vec: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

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
    let base = row * params.cols;
    var acc: f32 = 0.0;

    var col = tid;
    while (col < params.cols) {
        acc = fma(weights[base + col], input_vec[col], acc);
        col = col + 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    // Tree reduction in LDS (optimal for RDNA 3 dual Wave32)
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
