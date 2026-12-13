// Generic quantized matrix-vector product: y = W * x for any ggml type.
// One workgroup (256 threads) per output row; thread t decodes element
// t mod 256 of each block and accumulates against x.

struct Params {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    block_size: u32,
    block_bytes: u32,
    gx: u32,
    _pad0: u32,
    _pad1: u32,
};

// Baked in per quantization type when the pipeline is created, so the type
// switch below is specialized away by the shader compiler.
override ty_id: u32 = 0u;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;

// 1 = add bias[row] to the result, 1 = accumulate into y instead of overwrite
override has_bias: u32 = 0u;
override accumulate: u32 = 0u;

var<workgroup> red: array<f32, 1024>;

fn ld8(byte_off: u32) -> u32 {
    return (w[byte_off / 4u] >> ((byte_off % 4u) * 8u)) & 0xFFu;
}

fn ld16(byte_off: u32) -> u32 {
    return ld8(byte_off) | (ld8(byte_off + 1u) << 8u);
}

fn ld32(byte_off: u32) -> u32 {
    return ld8(byte_off) | (ld8(byte_off + 1u) << 8u) | (ld8(byte_off + 2u) << 16u) | (ld8(byte_off + 3u) << 24u);
}

fn f16_to_f32(bits: u32) -> f32 {
    let s = (bits & 0x8000u) << 16u;
    let e = (bits >> 10u) & 0x1Fu;
    let m = bits & 0x3FFu;
    var out: u32;
    if (e == 0u) {
        if (m == 0u) {
            out = s;
        } else {
            var ee = 113u;
            var mm = m;
            loop {
                if ((mm & 0x400u) != 0u) {
                    break;
                }
                mm = mm << 1u;
                ee = ee - 1u;
            }
            out = s | (ee << 23u) | ((mm & 0x3FFu) << 13u);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13u);
    } else {
        out = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return bitcast<f32>(out);
}

fn i8(v: u32) -> i32 {
    return i32(v << 24u) >> 24u;
}

// get_scale_min_k4
fn sck4(j: u32, sb: u32) -> vec2<u32> {
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = ld8(sb + j) & 63u;
        mn = ld8(sb + j + 4u) & 63u;
    } else {
        sc = (ld8(sb + j + 4u) & 0xFu) | ((ld8(sb + j - 4u) >> 6u) << 4u);
        mn = (ld8(sb + j + 4u) >> 4u) | ((ld8(sb + j) >> 6u) << 4u);
    }
    return vec2<u32>(sc, mn);
}

// Unpacked 6-bit Q3_K scale for index i (0..15).
fn q3k_scale(i: u32, sb: u32) -> f32 {
    var aux = array<u32, 4>();
    for (var k = 0u; k < 3u; k = k + 1u) {
        aux[k] = ld32(sb + 4u * k);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
    aux[3] = ((aux[1] >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0u) & 0x03030303u) << 4u);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
    let word = aux[i / 4u];
    let byte = (word >> ((i % 4u) * 8u)) & 0xFFu;
    return f32(byte) - 32.0;
}

var<private> KVALUES: array<i32, 16> = array<i32, 16>(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

// Decode element `e` (0..block_size) of one block located at byte offset `blk`.
fn decode(blk: u32, e: u32) -> f32 {
    let ty = ty_id;
    if (ty == 0u) { // F32
        return bitcast<f32>(ld32(blk + e * 4u));
    }
    if (ty == 1u) { // F16
        return f16_to_f32(ld16(blk + e * 2u));
    }
    if (ty == 30u) { // BF16
        return bitcast<f32>(ld16(blk + e * 2u) << 16u);
    }
    if (ty == 20u) { // IQ4_NL
        let d = f16_to_f32(ld16(blk));
        let q = ld8(blk + 2u + e % 16u);
        let nib = select((q >> 4u) & 0xFu, q & 0xFu, e < 16u);
        return d * f32(KVALUES[nib]);
    }
    if (ty == 8u) { // Q8_0
        let d = f16_to_f32(ld16(blk));
        return d * f32(i8(ld8(blk + 2u + e)));
    }
    if (ty == 2u) { // Q4_0
        let d = f16_to_f32(ld16(blk));
        let q = ld8(blk + 2u + e % 16u);
        let v = select(f32(q >> 4u), f32(q & 0xFu), e < 16u) - 8.0;
        return d * v;
    }
    if (ty == 3u) { // Q4_1
        let d = f16_to_f32(ld16(blk));
        let m = f16_to_f32(ld16(blk + 2u));
        let q = ld8(blk + 4u + e % 16u);
        let v = select(f32(q >> 4u), f32(q & 0xFu), e < 16u);
        return d * v + m;
    }
    if (ty == 6u || ty == 7u) { // Q5_0 / Q5_1
        let is51 = ty == 7u;
        let d = f16_to_f32(ld16(blk));
        let m = select(0.0, f16_to_f32(ld16(blk + 2u)), is51);
        let qh_off = select(2u, 4u, is51);
        let qs_off = select(6u, 8u, is51);
        let qh = ld32(blk + qh_off);
        let j = e % 16u;
        let q = ld8(blk + qs_off + j);
        let hb = select((qh >> (j + 16u)) & 1u, (qh >> j) & 1u, e < 16u);
        let v = select(f32(q >> 4u), f32(q & 0xFu), e < 16u) + f32(hb) * 16.0;
        let base = select(16.0, 0.0, is51);
        return d * (v - base) + m;
    }
    if (ty == 10u) { // Q2_K
        let d = f16_to_f32(ld16(blk + 80u));
        let dmin = f16_to_f32(ld16(blk + 82u));
        let n = e / 128u;
        let r = e % 128u;
        let j = r / 32u;
        let l = r % 32u;
        let half = l / 16u;
        let is = n * 8u + j * 2u + half;
        let sc = ld8(blk + is);
        let dl = d * f32(sc & 0xFu);
        let ml = dmin * f32(sc >> 4u);
        let q = (ld8(blk + 16u + n * 32u + half * 16u + (l % 16u)) >> (2u * j)) & 3u;
        return dl * f32(q) - ml;
    }
    if (ty == 11u) { // Q3_K
        let d_all = f16_to_f32(ld16(blk + 108u));
        let n = e / 128u;
        let r = e % 128u;
        let j = r / 32u;
        let l = r % 32u;
        let half = l / 16u;
        let lp = l % 16u;
        let is = n * 8u + j * 2u + half;
        let m = 1u << (n * 4u + j);
        let q = (ld8(blk + 32u + n * 32u + half * 16u + lp) >> (2u * j)) & 3u;
        let h = ld8(blk + half * 16u + lp);
        let sub = select(4.0, 0.0, (h & m) != 0u);
        return d_all * q3k_scale(is, blk + 96u) * (f32(q) - sub);
    }
    if (ty == 12u || ty == 13u) { // Q4_K / Q5_K
        let is5 = ty == 13u;
        let d = f16_to_f32(ld16(blk));
        let dmin = f16_to_f32(ld16(blk + 2u));
        let g = e / 64u;
        let within = e % 64u;
        let half = within / 32u;
        let l = within % 32u;
        let is = 2u * g + half;
        let scm = sck4(is, blk + 4u);
        let qs_off = select(16u, 48u, is5);
        var q = ld8(blk + qs_off + g * 32u + l);
        q = select(q >> 4u, q & 0xFu, half == 0u);
        if (is5) {
            let u = (1u + half) << (2u * g);
            q = q + select(0u, 16u, (ld8(blk + 16u + l) & u) != 0u);
        }
        return d * f32(scm.x) * f32(q) - dmin * f32(scm.y);
    }
    if (ty == 14u) { // Q6_K
        let d = f16_to_f32(ld16(blk + 208u));
        let g = e / 128u;
        let within = e % 128u;
        let quarter = within / 32u;
        let l = within % 32u;
        let qo = g * 64u + (quarter % 2u) * 32u + l;
        let qb = ld8(blk + qo);
        let nib = select(qb >> 4u, qb & 0xFu, quarter < 2u);
        let h = ld8(blk + 128u + g * 32u + l);
        let hb = (h >> (2u * quarter)) & 3u;
        let q = i32(nib | (hb << 4u)) - 32;
        let sc = f32(i8(ld8(blk + 192u + g * 8u + l / 16u + 2u * quarter)));
        return d * sc * f32(q);
    }
    if (ty == 15u) { // Q8_K
        let d = bitcast<f32>(ld32(blk));
        return d * f32(i8(ld8(blk + 4u + e)));
    }
    return 0.0;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // 4 output rows per workgroup: independent accumulator chains hide
    // memory latency and the reduction is shared by all four.
    let row0 = (wid.x + wid.y * p.gx) * 4u;
    if (row0 >= p.n_out) {
        return;
    }
    let t = lid.x;
    let bs = p.block_size;
    let rb = p.row_bytes;

    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    var e = t;
    loop {
        if (e >= p.n_in) {
            break;
        }
        let b = e / bs;
        let within = e % bs;
        let base = row0 * rb + b * p.block_bytes;
        let xv = x[e];
        if (row0 + 0u < p.n_out) {
            acc0 += decode(base, within) * xv;
        }
        if (row0 + 1u < p.n_out) {
            acc1 += decode(base + rb, within) * xv;
        }
        if (row0 + 2u < p.n_out) {
            acc2 += decode(base + 2u * rb, within) * xv;
        }
        if (row0 + 3u < p.n_out) {
            acc3 += decode(base + 3u * rb, within) * xv;
        }
        e += 256u;
    }

    red[t] = acc0;
    red[256u + t] = acc1;
    red[512u + t] = acc2;
    red[768u + t] = acc3;
    workgroupBarrier();
    var s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (t < s) {
            red[t] = red[t] + red[t + s];
            red[256u + t] = red[256u + t] + red[256u + t + s];
            red[512u + t] = red[512u + t] + red[512u + t + s];
            red[768u + t] = red[768u + t] + red[768u + t + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (t == 0u) {
        if (row0 + 0u < p.n_out) {
            y[row0] = finish(row0, red[0]);
        }
        if (row0 + 1u < p.n_out) {
            y[row0 + 1u] = finish(row0 + 1u, red[256]);
        }
        if (row0 + 2u < p.n_out) {
            y[row0 + 2u] = finish(row0 + 2u, red[512]);
        }
        if (row0 + 3u < p.n_out) {
            y[row0 + 3u] = finish(row0 + 3u, red[768]);
        }
    }
}

fn finish(row: u32, acc: f32) -> f32 {
    var v = acc;
    if (has_bias != 0u) {
        v = v + bias[row];
    }
    if (accumulate != 0u) {
        v = v + y[row];
    }
    return v;
}
