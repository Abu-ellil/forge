// Rotary position embedding (llama "normal" layout: half-split).
// One thread per (head, i) with i in 0..head_dim/2.

struct Params {
    n_heads: u32,
    head_dim: u32,
    pos: u32,
    freq_base: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.head_dim / 2u;
    let idx = gid.x;
    if (idx >= p.n_heads * half) {
        return;
    }
    let h = idx / half;
    let i = idx % half;
    let theta = f32(p.pos) * pow(p.freq_base, -2.0 * f32(i) / f32(p.head_dim));
    let c = cos(theta);
    let s = sin(theta);
    let base = h * p.head_dim;
    let x0 = q[base + i];
    let x1 = q[base + i + half];
    q[base + i] = x0 * c - x1 * s;
    q[base + i + half] = x0 * s + x1 * c;
}
