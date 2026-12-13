// Quantized matrix-vector product: y = W * x, W in Q4_K.
// One workgroup (256 threads) per output row. Thread t handles element t of
// every 256-element block; partial sums are reduced in shared memory.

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
    let g = t / 64u;          // 64-element group
    let within = t % 64u;
    let half = within / 32u;  // low / high nibble
    let l = within % 32u;
    let is = 2u * g + half;   // scale index

    var acc = 0.0;
    let nblocks = p.n_in / 256u;
    for (var b = 0u; b < nblocks; b = b + 1u) {
        let blk = base + b * 144u;
        let d = f16_to_f32(ld16(blk));
        let dmin = f16_to_f32(ld16(blk + 2u));

        var sc: u32;
        var mn: u32;
        let sb = blk + 4u;
        if (is < 4u) {
            sc = ld8(sb + is) & 63u;
            mn = ld8(sb + is + 4u) & 63u;
        } else {
            sc = (ld8(sb + is + 4u) & 0xFu) | ((ld8(sb + is - 4u) >> 6u) << 4u);
            mn = (ld8(sb + is + 4u) >> 4u) | ((ld8(sb + is) >> 6u) << 4u);
        }

        let qb = ld8(blk + 16u + g * 32u + l);
        var q: u32;
        if (half == 0u) {
            q = qb & 0xFu;
        } else {
            q = qb >> 4u;
        }
        let val = d * f32(sc) * f32(q) - dmin * f32(mn);
        acc += val * x[b * 256u + t];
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
