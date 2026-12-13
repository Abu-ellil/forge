// RMS normalization over one row: out = x / rms(x) * w
// One workgroup of 256 threads per row, n can be up to 8192.

struct Params {
    n: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let t = lid.x;
    let base = row * p.n;

    var ss = 0.0;
    var i = t;
    loop {
        if (i >= p.n) {
            break;
        }
        let v = x[base + i];
        ss += v * v;
        i += 256u;
    }
    red[t] = ss;
    workgroupBarrier();
    var s = 128u;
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
    let scale = 1.0 / sqrt(red[0] / f32(p.n) + p.eps);

    i = t;
    loop {
        if (i >= p.n) {
            break;
        }
        out[base + i] = x[base + i] * scale * w[i];
        i += 256u;
    }
}
