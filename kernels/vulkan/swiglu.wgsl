// Hawk-LLM RDNA 3 fused SwiGLU (SiLU(gate) * up) compute shader for MoE & shared experts.

struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate_vec: array<f32>;
@group(0) @binding(2) var<storage, read> up_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    let g = gate_vec[idx];
    let silu = g / (1.0 + exp(-g));
    out_vec[idx] = silu * up_vec[idx];
}
