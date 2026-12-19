// Hawk-LLM Qwen4 (qwen4exp) Gated DeltaNet recurrent step kernel for RDNA 3 (Radeon 780M).
// Updates recurrent state matrix S[head, d_k, d_v]:
//   1. Decay:  S <- alpha * S
//   2. Predict: v_hat[j] = sum_i S[i, j] * k[i]
//   3. Delta:  S[i, j] += beta * k[i] * (v[j] - v_hat[j])
//   4. Readout: y[j] = sigmoid(z[j]) * sum_i S[i, j] * q[i]
// Note: Qwen4 uses SIGMOID in the output gate (unlike Qwen3.5 which used SiLU).

struct Params {
    num_heads: u32,
    head_dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q_vec: array<f32>;
@group(0) @binding(2) var<storage, read> k_vec: array<f32>;
@group(0) @binding(3) var<storage, read> v_vec: array<f32>;
@group(0) @binding(4) var<storage, read> z_gate: array<f32>;
@group(0) @binding(5) var<storage, read> alpha_beta: array<vec2<f32>>; // (alpha, beta) per head
@group(0) @binding(6) var<storage, read_write> state_mat: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_vec: array<f32>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg_id.x;
    if (head >= params.num_heads) {
        return;
    }

    let d = params.head_dim;
    let ab = alpha_beta[head];
    let alpha = ab.x;
    let beta = ab.y;
    let vec_base = head * d;
    let state_base = head * d * d;

    var j = lid.x;
    while (j < d) {
        // Compute predicted v_hat[j] = sum_i (alpha * S[i, j]) * k[i]
        var v_hat: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let s_ij = state_mat[state_base + i * d + j] * alpha;
            state_mat[state_base + i * d + j] = s_ij;
            v_hat = fma(s_ij, k_vec[vec_base + i], v_hat);
        }

        let delta = beta * (v_vec[vec_base + j] - v_hat);
        var out_val: f32 = 0.0;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let s_new = fma(k_vec[vec_base + i], delta, state_mat[state_base + i * d + j]);
            state_mat[state_base + i * d + j] = s_new;
            out_val = fma(s_new, q_vec[vec_base + i], out_val);
        }

        // Qwen4 numerical gate: SIGMOID (not SiLU)
        let z = z_gate[vec_base + j];
        let gate = 1.0 / (1.0 + exp(-z));
        out_vec[vec_base + j] = out_val * gate;

        j = j + 32u;
    }
}
