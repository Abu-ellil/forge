// Fast matvec for the common K-quant types (Q4_K, Q6_K).
//
// Layout: 256 threads per workgroup. `tpr` threads cooperate on one output
// row, `rows_per_wg = 256/tpr` rows are processed per workgroup. Each lane
// handles whole 32-element chunks of a row, so block scales are decoded once
// per 32 elements and the quant bytes are read as u32 words.

struct Params {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    block_size: u32,
    block_bytes: u32,
    gx: u32,
    rows_per_wg: u32,
    tpr: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;

override ty_id: u32 = 12u;
override has_bias: u32 = 0u;
override accumulate: u32 = 0u;

var<workgroup> red: array<f32, 256>;

fn ld8(byte_off: u32) -> u32 {
    return (w[byte_off / 4u] >> ((byte_off % 4u) * 8u)) & 0xFFu;
}

fn ld16(byte_off: u32) -> u32 {
    return ld8(byte_off) | (ld8(byte_off + 1u) << 8u);
}

// 4 bytes at an arbitrary byte offset (shift = (byte_off % 4) * 8).
fn read_word(byte_off: u32, shift: u32) -> u32 {
    if (shift == 0u) {
        return w[byte_off / 4u];
    }
    return (w[byte_off / 4u] >> shift) | (w[byte_off / 4u + 1u] << (32u - shift));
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

// One 32-element chunk of a Q4_K block. Q4_K blocks are 144 bytes so word
// reads are always aligned.
fn chunk_q4k(blk: u32, c: u32) -> f32 {
    let d = f16_to_f32(ld16(blk));
    let dmin = f16_to_f32(ld16(blk + 2u));
    let e0 = c * 32u;
    let el = e0 % 256u;
    let g = el / 64u;
    let half = (el % 64u) / 32u;
    let scm = sck4(2u * g + half, blk + 4u);
    let qbase = (blk + 16u + g * 32u) / 4u;
    let ds = d * f32(scm.x);
    let dm = dmin * f32(scm.y);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let word = w[qbase + k];
        let xw = x[e0 / 4u + k];
        let xa = array<f32, 4>(xw.x, xw.y, xw.z, xw.w);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let qb = (word >> (j * 8u)) & 0xFFu;
            let q = select(qb >> 4u, qb & 0xFu, half == 0u);
            acc += (ds * f32(q) - dm) * xa[j];
        }
    }
    return acc;
}

// One 32-element chunk of a Q6_K block. Q6_K blocks are 210 bytes, so word
// reads may straddle two words (handled by read_word).
fn chunk_q6k(blk: u32, c: u32) -> f32 {
    let d = f16_to_f32(ld16(blk + 208u));
    let e0 = c * 32u;
    let el = e0 % 256u;
    let g = el / 128u;
    let quarter = (el % 128u) / 32u;
    let qoff = blk + g * 64u + (quarter % 2u) * 32u;
    let hoff = blk + 128u + g * 32u;
    let sbase = blk + 192u + g * 8u + 2u * quarter;
    let shift = (qoff % 4u) * 8u;
    let s0 = f32(i32(ld8(sbase) << 24u) >> 24u);
    let s1 = f32(i32(ld8(sbase + 1u) << 24u) >> 24u);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let qword = read_word(qoff + k * 4u, shift);
        let hword = read_word(hoff + k * 4u, shift);
        let xw = x[e0 / 4u + k];
        let xa = array<f32, 4>(xw.x, xw.y, xw.z, xw.w);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let l = k * 4u + j;
            let qbyte = (qword >> (j * 8u)) & 0xFFu;
            let nib = select(qbyte >> 4u, qbyte & 0xFu, quarter < 2u);
            let hb = ((hword >> (j * 8u)) >> (2u * quarter)) & 3u;
            let q = i32(nib | (hb << 4u)) - 32;
            let sc = select(s1, s0, l < 16u);
            acc += d * sc * f32(q) * xa[j];
        }
    }
    return acc;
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

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let tpr = p.tpr;
    let r = t / tpr;
    let lane = t % tpr;
    let row = (wid.x + wid.y * p.gx) * p.rows_per_wg + r;
    let in_range = r < p.rows_per_wg && row < p.n_out;

    var acc = 0.0;
    if (in_range) {
        let n_chunks = (p.n_in + 31u) / 32u;
        let base = row * p.row_bytes;
        var c = lane;
        loop {
            if (c >= n_chunks) {
                break;
            }
            let blk = base + (c * 32u / p.block_size) * p.block_bytes;
            if (ty_id == 12u) {
                acc += chunk_q4k(blk, c);
            } else {
                acc += chunk_q6k(blk, c);
            }
            c += tpr;
        }
    }

    red[t] = acc;
    workgroupBarrier();
    var s = tpr / 2u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lane < s) {
            red[r * tpr + lane] = red[r * tpr + lane] + red[r * tpr + lane + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lane == 0u && in_range) {
        y[row] = finish(row, red[r * tpr]);
    }
}
