// Hawk-LLM RDNA 3 fused RMSNorm compute shader (Qwen4 uses +1.0 weight offset variant optionally).

struct Params {
    dim: u32,
    eps: f32,
    weight_offset: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_vec: array<f32>;
@group(0) @binding(2) var<storage, read> weight_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_vec: array<f32>;

var<workgroup> shared_sq: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var local_sq: f32 = 0.0;
    var i = tid;
    while (i < params.dim) {
        let v = input_vec[i];
        local_sq = fma(v, v, local_sq);
        i = i + 64u;
    }

    shared_sq[tid] = local_sq;
    workgroupBarrier();

    if (tid < 32u) { shared_sq[tid] = shared_sq[tid] + shared_sq[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { shared_sq[tid] = shared_sq[tid] + shared_sq[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { shared_sq[tid] = shared_sq[tid] + shared_sq[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { shared_sq[tid] = shared_sq[tid] + shared_sq[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { shared_sq[tid] = shared_sq[tid] + shared_sq[tid + 2u]; }
    workgroupBarrier();

    let mean_sq = (shared_sq[0] + shared_sq[1]) / f32(params.dim);
    let inv_rms = inverseSqrt(mean_sq + params.eps);

    i = tid;
    while (i < params.dim) {
        output_vec[i] = input_vec[i] * inv_rms * (weight_vec[i] + params.weight_offset);
        i = i + 64u;
    }
}
