// Quantized matrix-vector product: y = W * x, W in Q6_K.
// One workgroup (256 threads) per output row.

struct Params {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> red: array<f32, 256>;

fn ld8(byte_off: u32) -> u32 {
    return (w[byte_off / 4u] >> ((byte_off % 4u) * 8u)) & 0xFFu;
}

fn ld16(byte_off: u32) -> u32 {
    return ld8(byte_off) | (ld8(byte_off + 1u) << 8u);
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

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= p.n_out) {
        return;
    }
    let t = lid.x;
    let base = row * p.row_bytes;

    // element position inside a 256-element block
    let g = t / 128u;        // 128-element half
    let within = t % 128u;
    let quarter = within / 32u; // 0..3
    let l = within % 32u;
    let is = l / 16u;

    var acc = 0.0;
    let nblocks = p.n_in / 256u;
    for (var b = 0u; b < nblocks; b = b + 1u) {
        let blk = base + b * 210u;
        let d = f16_to_f32(ld16(blk + 208u));

        // ql byte offset
        var qo: u32;
        if (quarter == 0u || quarter == 2u) {
            qo = g * 64u + l;
        } else {
            qo = g * 64u + 32u + l;
        }
        let qb = ld8(blk + qo);
        var nib: u32;
        if (quarter == 0u || quarter == 1u) {
            nib = qb & 0xFu;
        } else {
            nib = qb >> 4u;
        }
        let h = ld8(blk + 128u + g * 32u + l);
        let hb = (h >> (2u * quarter)) & 3u;
        let q = i32(nib | (hb << 4u)) - 32;

        let sc_byte = ld8(blk + 192u + g * 8u + is + 2u * quarter);
        let sc = f32(i32(sc_byte << 24u) >> 24u); // sign-extend i8

        acc += d * sc * f32(q) * x[b * 256u + t];
    }

    red[t] = acc;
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
    if (t == 0u) {
        y[row] = red[0];
    }
}
