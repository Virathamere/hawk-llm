// Hawk-LLM RDNA 3 (Radeon 780M / gfx1103) Batched F32 GEMM compute shader for prefill.
// Computes C[m, row] = dot(W[row, ..], X[m, ..]) for m in [0..batch_size), row in [0..rows).
// Processes TILE_M = 4 tokens per workgroup so each weight element is read ONCE for 4 tokens!

struct Params {
    rows: u32,
    cols: u32,
    batch_size: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> input_mat: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_mat: array<f32>;

var<workgroup> shared_sum: array<vec4<f32>, 64>;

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
    let w_base = row * params.cols;
    let m0 = m_base;
    let m1 = min(m_base + 1u, params.batch_size - 1u);
    let m2 = min(m_base + 2u, params.batch_size - 1u);
    let m3 = min(m_base + 3u, params.batch_size - 1u);

    let x0_base = m0 * params.cols;
    let x1_base = m1 * params.cols;
    let x2_base = m2 * params.cols;
    let x3_base = m3 * params.cols;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var col = tid;
    while (col < params.cols) {
        let w = weights[w_base + col];
        let xv = vec4<f32>(
            input_mat[x0_base + col],
            input_mat[x1_base + col],
            input_mat[x2_base + col],
            input_mat[x3_base + col],
        );
        acc = fma(vec4<f32>(w), xv, acc);
        col = col + 64u;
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
