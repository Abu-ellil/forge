// Causal attention for one head per workgroup.
// Computes scores against the KV cache, softmaxes them, then the weighted
// sum over the value vectors.
//
// One workgroup (256 threads) per query head. Shared scores fit in 16 KiB,
// so the context is limited to MAX_CTX positions for this kernel version.

const MAX_CTX: u32 = 4096u;

struct Params {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    kv_dim: u32,
    pos: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> scores: array<f32, MAX_CTX>;
var<workgroup> red: array<f32, 256>;
var<workgroup> vpart: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    let t = lid.x;
    let groups = p.n_head / p.n_head_kv;
    let kvh = h / groups;
    let hd = p.head_dim;
    let n = p.pos + 1u;
    let scale = 1.0 / sqrt(f32(hd));

    // scores[t] = q_h . k_t
    var i = t;
    loop {
        if (i >= n) {
            break;
        }
        var s = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            s += q[h * hd + d] * k_cache[i * p.kv_dim + kvh * hd + d];
        }
        scores[i] = s * scale;
        i += 256u;
    }
    workgroupBarrier();

    // max
    var local_max = -1e30;
    i = t;
    loop {
        if (i >= n) {
            break;
        }
        local_max = max(local_max, scores[i]);
        i += 256u;
    }
    red[t] = local_max;
    workgroupBarrier();
    var s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (t < s) {
            red[t] = max(red[t], red[t + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let m = red[0];
    workgroupBarrier();

    // exp + sum
    var local_sum = 0.0;
    i = t;
    loop {
        if (i >= n) {
            break;
        }
        let e = exp(scores[i] - m);
        scores[i] = e;
        local_sum += e;
        i += 256u;
    }
    red[t] = local_sum;
    workgroupBarrier();
    s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (t < s) {
            red[t] = red[t] + red[t + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv = 1.0 / red[0];
    workgroupBarrier();
    i = t;
    loop {
        if (i >= n) {
            break;
        }
        scores[i] = scores[i] * inv;
        i += 256u;
    }
    workgroupBarrier();

    // weighted sum of values: split each output dim across `subs` threads
    let subs = max(1u, 256u / hd);
    let dim = t % hd;
    let sub = t / hd;
    if (dim < hd && sub < subs) {
        var acc = 0.0;
        var j = sub;
        loop {
            if (j >= n) {
                break;
            }
            acc += scores[j] * v_cache[j * p.kv_dim + kvh * hd + dim];
            j += subs;
        }
        vpart[sub * hd + dim] = acc;
    }
    workgroupBarrier();
    if (t < hd) {
        var total = 0.0;
        for (var s2 = 0u; s2 < subs; s2 = s2 + 1u) {
            total += vpart[s2 * hd + t];
        }
        out[h * hd + t] = total;
    }
}
