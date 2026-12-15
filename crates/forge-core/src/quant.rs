//! ggml tensor types and dequantization to f32.
//!
//! GGUF stores tensors in ggml's quantized block formats. Each format packs a
//! fixed number of weights (`blck` elements) into a fixed number of bytes.
//! This module knows the block layout of every format we care about and can
//! expand a tensor to `f32` (used as the reference implementation the GPU
//! kernels are validated against).

use crate::error::{Error, Result};
use crate::iq_tables::*;

/// `grid8` returns the 8 quantized bytes stored in a u64 grid entry.
#[inline]
fn g8(grid: &[u64], idx: usize) -> [u8; 8] {
    grid[idx].to_le_bytes()
}

/// `grid4` returns the 4 quantized bytes stored in a u32 grid entry.
#[inline]
fn g4(grid: &[u32], idx: usize) -> [u8; 4] {
    grid[idx].to_le_bytes()
}

#[inline]
fn grid8_signed(grid: &[u64], idx: usize) -> [i8; 8] {
    let b = g8(grid, idx);
    [
        b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8, b[4] as i8, b[5] as i8, b[6] as i8,
        b[7] as i8,
    ]
}

#[inline]
fn iq_sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// ggml tensor type ids as stored in GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    BF16,
    Q1_0,
    Q2_0,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> GgmlType {
        use GgmlType::*;
        match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => BF16,
            41 => Q1_0,
            42 => Q2_0,
            other => Unknown(other),
        }
    }

    pub fn id(&self) -> u32 {
        use GgmlType::*;
        match self {
            F32 => 0,
            F16 => 1,
            Q4_0 => 2,
            Q4_1 => 3,
            Q5_0 => 6,
            Q5_1 => 7,
            Q8_0 => 8,
            Q8_1 => 9,
            Q2K => 10,
            Q3K => 11,
            Q4K => 12,
            Q5K => 13,
            Q6K => 14,
            Q8K => 15,
            Iq2Xxs => 16,
            Iq2Xs => 17,
            Iq3Xxs => 18,
            Iq1S => 19,
            Iq4Nl => 20,
            Iq3S => 21,
            Iq2S => 22,
            Iq4Xs => 23,
            I8 => 24,
            I16 => 25,
            I32 => 26,
            I64 => 27,
            F64 => 28,
            Iq1M => 29,
            BF16 => 30,
            Q1_0 => 41,
            Q2_0 => 42,
            Unknown(v) => *v,
        }
    }

    pub fn name(&self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq3Xxs => "IQ3_XXS",
            Iq1S => "IQ1_S",
            Iq4Nl => "IQ4_NL",
            Iq3S => "IQ3_S",
            Iq2S => "IQ2_S",
            Iq4Xs => "IQ4_XS",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            F64 => "F64",
            Iq1M => "IQ1_M",
            BF16 => "BF16",
            Q1_0 => "Q1_0",
            Q2_0 => "Q2_0",
            Unknown(_) => "UNKNOWN",
        }
    }

    /// Number of elements per block.
    pub fn block_size(&self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | BF16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | Iq4Nl => 32,
            Q1_0 => 128,
            Q2_0 => 64,
            Q2K | Q3K | Q4K | Q5K | Q6K | Q8K | Iq2Xxs | Iq2Xs | Iq3Xxs | Iq1S | Iq3S | Iq2S
            | Iq4Xs | Iq1M => 256,
            Unknown(_) => 1,
        }
    }

    /// Number of bytes per block.
    pub fn block_bytes(&self) -> usize {
        use GgmlType::*;
        match self {
            F32 => 4,
            F16 => 2,
            BF16 => 2,
            I8 => 1,
            I16 => 2,
            I32 => 4,
            I64 => 8,
            F64 => 8,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 36,
            Q2K => 84,
            Q3K => 110,
            Q4K => 144,
            Q5K => 176,
            Q6K => 210,
            Q8K => 292,
            Iq2Xxs => 66,
            Iq2Xs => 74,
            Iq3Xxs => 98,
            Iq1S => 50,
            Iq4Nl => 18,
            Iq3S => 110,
            Iq2S => 82,
            Iq4Xs => 136,
            Iq1M => 56,
            Q1_0 => 18,
            Q2_0 => 18,
            Unknown(_) => 1,
        }
    }

    /// Total bytes needed to store `n` elements of this type.
    pub fn nbytes(&self, n: usize) -> usize {
        let bs = self.block_size();
        debug_assert_eq!(n % bs, 0, "element count not a multiple of block size");
        (n / bs) * self.block_bytes()
    }
}

/// IEEE 754 binary16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1f;
    let mant = (h as u32) & 0x3ff;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal: renormalize
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// bfloat16 -> f32 (just the top 16 bits of an f32).
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// `get_scale_min_k4` from ggml: unpack one (scale, min) pair from the 12-byte
/// scale blob of Q4_K / Q5_K.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize `src` (raw blocks) into `dst` (f32), interpreting it as `ty`.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let bs = ty.block_size();
    if dst.len() % bs != 0 {
        return Err(Error::Format(format!(
            "dequantize: {} elements is not a multiple of block size {}",
            dst.len(),
            bs
        )));
    }
    if src.len() < ty.nbytes(dst.len()) {
        return Err(Error::Format("dequantize: source buffer too small".into()));
    }

    use GgmlType::*;
    match ty {
        F32 => {
            for (i, chunk) in src.chunks_exact(4).take(dst.len()).enumerate() {
                dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        F16 => {
            for (i, chunk) in src.chunks_exact(2).take(dst.len()).enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        BF16 => {
            for (i, chunk) in src.chunks_exact(2).take(dst.len()).enumerate() {
                dst[i] = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        Q4_0 => {
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let q = blk[2 + j];
                    y[j] = d * ((q & 0xF) as f32 - 8.0);
                    y[j + 16] = d * ((q >> 4) as f32 - 8.0);
                }
            }
        }
        Q4_1 => {
            for (bi, blk) in src.chunks_exact(20).enumerate() {
                let d = f16_at(blk, 0);
                let m = f16_at(blk, 2);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let q = blk[4 + j];
                    y[j] = d * (q & 0xF) as f32 + m;
                    y[j + 16] = d * (q >> 4) as f32 + m;
                }
            }
        }
        Q5_0 => {
            for (bi, blk) in src.chunks_exact(22).enumerate() {
                let d = f16_at(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let q = blk[6 + j];
                    let lo = (q & 0xF) as i32 | (((qh >> j) & 1) as i32) << 4;
                    let hi = (q >> 4) as i32 | (((qh >> (j + 16)) & 1) as i32) << 4;
                    y[j] = d * (lo - 16) as f32;
                    y[j + 16] = d * (hi - 16) as f32;
                }
            }
        }
        Q5_1 => {
            for (bi, blk) in src.chunks_exact(24).enumerate() {
                let d = f16_at(blk, 0);
                let m = f16_at(blk, 2);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let q = blk[8 + j];
                    let lo = (q & 0xF) as i32 | (((qh >> j) & 1) as i32) << 4;
                    let hi = (q >> 4) as i32 | (((qh >> (j + 16)) & 1) as i32) << 4;
                    y[j] = d * lo as f32 + m;
                    y[j + 16] = d * hi as f32 + m;
                }
            }
        }
        Q8_0 => {
            for (bi, blk) in src.chunks_exact(34).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..32 {
                    y[j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        Q2K => {
            for (bi, blk) in src.chunks_exact(84).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_at(blk, 80);
                let min = f16_at(blk, 82);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                let mut is = 0;
                let mut qoff = 0;
                for n in (0..256).step_by(128) {
                    let mut shift = 0;
                    for j in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for l in 0..16 {
                            let q = (qs[qoff + l] >> shift) & 3;
                            y[n + j * 32 + l] = dl * q as f32 - ml;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for l in 0..16 {
                            let q = (qs[qoff + 16 + l] >> shift) & 3;
                            y[n + j * 32 + 16 + l] = dl * q as f32 - ml;
                        }
                        shift += 2;
                    }
                    qoff += 32;
                }
            }
        }
        Q3K => {
            for (bi, blk) in src.chunks_exact(110).enumerate() {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales_raw = &blk[96..108];
                let d_all = f16_at(blk, 108);

                // Unpack the 16 6-bit scales exactly like ggml does:
                // 12 bytes hold 16 values: low 4 bits in bytes 0..8,
                // high 2 bits packed in bytes 8..12.
                let mut aux = [0u32; 4];
                for i in 0..3 {
                    aux[i] = u32::from_le_bytes([
                        scales_raw[i * 4],
                        scales_raw[i * 4 + 1],
                        scales_raw[i * 4 + 2],
                        scales_raw[i * 4 + 3],
                    ]);
                }
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
                aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
                aux[0] = (aux[0] & 0x0f0f_0f0f) | (((tmp >> 0) & 0x0303_0303) << 4);
                aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
                let mut scales = [0u8; 16];
                for i in 0..4 {
                    scales[i * 4..i * 4 + 4].copy_from_slice(&aux[i].to_le_bytes());
                }

                let y = &mut dst[bi * 256..bi * 256 + 256];
                let mut is = 0;
                let mut m = 1u8;
                let mut qoff = 0;
                for n in (0..256).step_by(128) {
                    let mut shift = 0;
                    for j in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let q = ((qs[qoff + l] >> shift) & 3) as i8
                                - if hmask[l] & m != 0 { 0 } else { 4 };
                            y[n + j * 32 + l] = dl * q as f32;
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let q = ((qs[qoff + 16 + l] >> shift) & 3) as i8
                                - if hmask[16 + l] & m != 0 { 0 } else { 4 };
                            y[n + j * 32 + 16 + l] = dl * q as f32;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                    qoff += 32;
                }
            }
        }
        Q4K => {
            for (bi, blk) in src.chunks_exact(144).enumerate() {
                let d = f16_at(blk, 0);
                let min = f16_at(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let y = &mut dst[bi * 256..bi * 256 + 256];
                let mut is = 0;
                let mut qoff = 0;
                for j in (0..256).step_by(64) {
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * sc as f32;
                    let m1 = min * m as f32;
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc as f32;
                    let m2 = min * m as f32;
                    for l in 0..32 {
                        let q = qs[qoff + l];
                        y[j + l] = d1 * (q & 0xF) as f32 - m1;
                        y[j + 32 + l] = d2 * (q >> 4) as f32 - m2;
                    }
                    qoff += 32;
                    is += 2;
                }
            }
        }
        Q5K => {
            for (bi, blk) in src.chunks_exact(176).enumerate() {
                let d = f16_at(blk, 0);
                let min = f16_at(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let y = &mut dst[bi * 256..bi * 256 + 256];
                let mut is = 0;
                let mut qoff = 0;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in (0..256).step_by(64) {
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * sc as f32;
                    let m1 = min * m as f32;
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc as f32;
                    let m2 = min * m as f32;
                    for l in 0..32 {
                        let q = qs[qoff + l];
                        let hi1 = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                        let hi2 = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                        y[j + l] = d1 * ((q & 0xF) as f32 + hi1) - m1;
                        y[j + 32 + l] = d2 * ((q >> 4) as f32 + hi2) - m2;
                    }
                    qoff += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        Q6K => {
            for (bi, blk) in src.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_at(blk, 208);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                let mut ql_off = 0;
                let mut qh_off = 0;
                let mut sc_off = 0;
                for n in (0..256).step_by(128) {
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qh[qh_off + l];
                        let q1 = ((ql[ql_off + l] & 0xF) as i8 | (((h >> 0) & 3) as i8) << 4) - 32;
                        let q2 = ((ql[ql_off + 32 + l] & 0xF) as i8 | (((h >> 2) & 3) as i8) << 4) - 32;
                        let q3 = ((ql[ql_off + l] >> 4) as i8 | (((h >> 4) & 3) as i8) << 4) - 32;
                        let q4 =
                            ((ql[ql_off + 32 + l] >> 4) as i8 | (((h >> 6) & 3) as i8) << 4) - 32;
                        let s = |i: usize| scales[sc_off + i] as i8 as f32;
                        y[n + l] = d * s(is) * q1 as f32;
                        y[n + l + 32] = d * s(is + 2) * q2 as f32;
                        y[n + l + 64] = d * s(is + 4) * q3 as f32;
                        y[n + l + 96] = d * s(is + 6) * q4 as f32;
                    }
                    ql_off += 64;
                    qh_off += 32;
                    sc_off += 8;
                }
            }
        }
        Q8K => {
            for (bi, blk) in src.chunks_exact(292).enumerate() {
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for j in 0..256 {
                    y[j] = d * (blk[4 + j] as i8) as f32;
                }
            }
        }
        Iq4Nl => {
            const KVALUES: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let q = blk[2 + j];
                    y[j] = d * KVALUES[(q & 0xF) as usize] as f32;
                    y[j + 16] = d * KVALUES[(q >> 4) as usize] as f32;
                }
            }
        }
        Iq2Xxs => {
            for (bi, blk) in src.chunks_exact(66).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib32 in 0..8 {
                    let a0 = u16::from_le_bytes([blk[2 + 4 * ib32], blk[3 + 4 * ib32]]) as u32;
                    let a1 = u16::from_le_bytes([blk[4 + 4 * ib32], blk[5 + 4 * ib32]]) as u32;
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    let ab = [
                        (a0 & 0xFF) as u8,
                        (a0 >> 8) as u8,
                        (a1 & 0xFF) as u8,
                        (a1 >> 8) as u8,
                    ];
                    for l in 0..4 {
                        let grid = g8(&IQ2XXS_GRID, ab[l] as usize);
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            y[ib32 * 32 + l * 8 + j] = db * grid[j] as f32 * iq_sign(signs, j);
                        }
                    }
                }
            }
        }
        Iq2Xs => {
            for (bi, blk) in src.chunks_exact(74).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib32 in 0..8 {
                    let sc = blk[66 + ib32];
                    let db = [
                        d * (0.5 + (sc & 0xF) as f32) * 0.25,
                        d * (0.5 + (sc >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let word = u16::from_le_bytes([
                            blk[2 + 4 * ib32 + l],
                            blk[3 + 4 * ib32 + l],
                        ]) as usize;
                        let idx = word & 511;
                        let signs = KSIGNS_IQ2XS[(word >> 9) & 127];
                        let grid = g8(&IQ2XS_GRID, idx);
                        for j in 0..8 {
                            y[ib32 * 32 + l * 8 + j] =
                                db[l / 2] * grid[j] as f32 * iq_sign(signs, j);
                        }
                    }
                }
            }
        }
        Iq2S => {
            for (bi, blk) in src.chunks_exact(82).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib32 in 0..8 {
                    let sc = blk[74 + ib32];
                    let db = [
                        d * (0.5 + (sc & 0xF) as f32) * 0.25,
                        d * (0.5 + (sc >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let qs = blk[2 + 4 * ib32 + l] as usize;
                        let qh = blk[66 + ib32] as usize;
                        let idx = qs | ((qh << (8 - 2 * l)) & 0x300);
                        let signs = blk[34 + 4 * ib32 + l];
                        let grid = g8(&IQ2S_GRID, idx);
                        for j in 0..8 {
                            y[ib32 * 32 + l * 8 + j] =
                                db[l / 2] * grid[j] as f32 * iq_sign(signs, j);
                        }
                    }
                }
            }
        }
        Iq3Xxs => {
            for (bi, blk) in src.chunks_exact(98).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib32 in 0..8 {
                    let aux = u32::from_le_bytes([
                        blk[66 + 4 * ib32],
                        blk[67 + 4 * ib32],
                        blk[68 + 4 * ib32],
                        blk[69 + 4 * ib32],
                    ]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = g4(&IQ3XXS_GRID, blk[2 + 8 * ib32 + 2 * l] as usize);
                        let g2 = g4(&IQ3XXS_GRID, blk[2 + 8 * ib32 + 2 * l + 1] as usize);
                        for j in 0..4 {
                            y[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * iq_sign(signs, j);
                            y[ib32 * 32 + l * 8 + j + 4] =
                                db * g2[j] as f32 * iq_sign(signs, j + 4);
                        }
                    }
                }
            }
        }
        Iq3S => {
            for (bi, blk) in src.chunks_exact(110).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib32 in (0..8).step_by(2) {
                    let sc = blk[106 + ib32 / 2];
                    let db = [
                        d * (1.0 + 2.0 * (sc & 0xF) as f32),
                        d * (1.0 + 2.0 * (sc >> 4) as f32),
                    ];
                    for half in 0..2 {
                        let qbase = 2 + 8 * (ib32 + half);
                        let sbase = 74 + 4 * (ib32 + half);
                        let qh = blk[66 + ib32 + half] as usize;
                        for l in 0..4 {
                            let g1 = g4(
                                &IQ3S_GRID,
                                blk[qbase + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256),
                            );
                            let g2 = g4(
                                &IQ3S_GRID,
                                blk[qbase + 2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256),
                            );
                            let signs = blk[sbase + l];
                            for j in 0..4 {
                                let o = (ib32 + half) * 32 + l * 8;
                                y[o + j] = db[half] * g1[j] as f32 * iq_sign(signs, j);
                                y[o + j + 4] = db[half] * g2[j] as f32 * iq_sign(signs, j + 4);
                            }
                        }
                    }
                }
            }
        }
        Iq1S => {
            for (bi, blk) in src.chunks_exact(50).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let qh = u16::from_le_bytes([blk[2 + 2 * ib], blk[3 + 2 * ib]]);
                    let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
                    let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                    for l in 0..4 {
                        let idx =
                            blk[34 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
                        let grid = grid8_signed(&IQ1S_GRID, idx);
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = dl * (grid[j] as f32 + delta);
                        }
                    }
                }
            }
        }
        Iq1M => {
            for (bi, blk) in src.chunks_exact(56).enumerate() {
                let sc = [
                    u16::from_le_bytes([blk[48], blk[49]]),
                    u16::from_le_bytes([blk[50], blk[51]]),
                    u16::from_le_bytes([blk[52], blk[53]]),
                    u16::from_le_bytes([blk[54], blk[55]]),
                ];
                let scale_bits = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00F0)
                    | ((sc[2] >> 4) & 0x0F00)
                    | (sc[3] & 0xF000);
                let d = f16_to_f32(scale_bits as u16);
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) as f32 + 1.0);
                    let dl2 =
                        d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) as f32 + 1.0);
                    let qh0 = blk[32 + 2 * ib] as usize;
                    let qh1 = blk[33 + 2 * ib] as usize;
                    let idx = [
                        blk[4 * ib] as usize | ((qh0 << 8) & 0x700),
                        blk[4 * ib + 1] as usize | ((qh0 << 4) & 0x700),
                        blk[4 * ib + 2] as usize | ((qh1 << 8) & 0x700),
                        blk[4 * ib + 3] as usize | ((qh1 << 4) & 0x700),
                    ];
                    let delta = [
                        if qh0 & 0x08 != 0 { -0.125 } else { 0.125 },
                        if qh0 & 0x80 != 0 { -0.125 } else { 0.125 },
                        if qh1 & 0x08 != 0 { -0.125 } else { 0.125 },
                        if qh1 & 0x80 != 0 { -0.125 } else { 0.125 },
                    ];
                    for l in 0..4 {
                        let grid = grid8_signed(&IQ1S_GRID, idx[l]);
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = if l < 2 { dl1 } else { dl2 }
                                * (grid[j] as f32 + delta[l]);
                        }
                    }
                }
            }
        }
        Iq4Xs => {
            for (bi, blk) in src.chunks_exact(136).enumerate() {
                let d = f16_at(blk, 0);
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
                let y = &mut dst[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        let q = blk[8 + 16 * ib + j];
                        y[ib * 32 + j] = dl * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
                        y[ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                    }
                }
            }
        }
        Q1_0 => {
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 128..bi * 128 + 128];
                for j in 0..128 {
                    let bit = (blk[2 + j / 8] >> (j % 8)) & 1;
                    y[j] = if bit != 0 { d } else { -d };
                }
            }
        }
        Q2_0 => {
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = f16_at(blk, 0);
                let y = &mut dst[bi * 64..bi * 64 + 64];
                for j in 0..64 {
                    let q = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
                    y[j] = (q as i32 - 1) as f32 * d;
                }
            }
        }
        I8 => {
            for (i, b) in src.iter().take(dst.len()).enumerate() {
                dst[i] = *b as i8 as f32;
            }
        }
        I16 => {
            for (i, c) in src.chunks_exact(2).take(dst.len()).enumerate() {
                dst[i] = i16::from_le_bytes([c[0], c[1]]) as f32;
            }
        }
        I32 => {
            for (i, c) in src.chunks_exact(4).take(dst.len()).enumerate() {
                dst[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32;
            }
        }
        I64 => {
            for (i, c) in src.chunks_exact(8).take(dst.len()).enumerate() {
                dst[i] = i64::from_le_bytes(c.try_into().unwrap()) as f32;
            }
        }
        F64 => {
            for (i, c) in src.chunks_exact(8).take(dst.len()).enumerate() {
                dst[i] = f64::from_le_bytes(c.try_into().unwrap()) as f32;
            }
        }
        other => {
            return Err(Error::Unsupported(format!(
                "dequantize: type {} not implemented yet",
                other.name()
            )))
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
        // subnormal
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn q4_0_dequant() {
        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        blk[2] = 0x21; // low=1 high=2
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q4_0, &blk, &mut out).unwrap();
        assert_eq!(out[0], -7.0);
        assert_eq!(out[16], -6.0);
        assert_eq!(out[1], -8.0);
    }

    #[test]
    fn q6_k_dequant() {
        let mut blk = [0u8; 210];
        for s in blk[192..208].iter_mut() {
            *s = 1;
        }
        blk[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        let mut out = [0f32; 256];
        dequantize(GgmlType::Q6K, &blk, &mut out).unwrap();
        for v in out {
            assert_eq!(v, -32.0);
        }
    }

    #[test]
    fn q4_k_dequant() {
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        blk[2..4].copy_from_slice(&0x3c00u16.to_le_bytes()); // dmin = 1.0
        for s in blk[4..8].iter_mut() {
            *s = 1;
        }
        for s in blk[8..12].iter_mut() {
            *s = 1;
        }
        let mut out = [0f32; 256];
        dequantize(GgmlType::Q4K, &blk, &mut out).unwrap();
        // first 128 values belong to scale pairs that decode to (1,1) -> -1
        for v in &out[..128] {
            assert_eq!(*v, -1.0);
        }
        // second half decodes to (0,0) -> 0
        for v in &out[128..] {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn nbytes_math() {
        assert_eq!(GgmlType::Q4K.nbytes(256), 144);
        assert_eq!(GgmlType::Q6K.nbytes(512), 420);
        assert_eq!(GgmlType::F32.nbytes(10), 40);
    }
}
