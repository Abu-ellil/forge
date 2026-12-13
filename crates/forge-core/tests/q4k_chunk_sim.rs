//! Simulate the fast Q4_K chunk logic in Rust and compare with dequantize.

use forge_core::quant::{dequantize, GgmlType};

fn f16(b: &[u8], off: usize) -> f32 {
    // reuse the real implementation through dequantize of a 1-element F16? simpler: local copy
    let h = u16::from_le_bytes([b[off], b[off + 1]]);
    forge_core::quant::f16_to_f32(h)
}

fn sck4(j: usize, q: &[u8]) -> (u32, u32) {
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (
            ((q[j + 4] & 0xF) as u32) | ((q[j - 4] as u32 >> 6) << 4),
            ((q[j + 4] >> 4) as u32) | ((q[j] as u32 >> 6) << 4),
        )
    }
}

fn chunk_q4k_sim(blk: &[u8], x: &[f32], c: usize) -> f32 {
    let d = f16(blk, 0);
    let dmin = f16(blk, 2);
    let e0 = c * 32;
    let g = e0 / 64;
    let half = (e0 % 64) / 32;
    let (sc, mn) = sck4(2 * g + half, &blk[4..16]);
    let ds = d * sc as f32;
    let dm = dmin * mn as f32;
    let mut acc = 0.0;
    let qbase = 16 + g * 32;
    for k in 0..8 {
        let word = u32::from_le_bytes(blk[qbase + k * 4..qbase + k * 4 + 4].try_into().unwrap());
        for j in 0..4 {
            let qb = (word >> (j * 8)) & 0xFF;
            let q = if half == 0 { qb & 0xF } else { qb >> 4 };
            acc += (ds * q as f32 - dm) * x[e0 + k * 4 + j];
        }
    }
    acc
}

#[test]
fn q4k_chunk_matches_dequant() {
    // one random block with sane scales
    let mut seed = 7u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut blk = vec![0u8; 144];
    for b in blk.iter_mut() {
        *b = (rnd() % 256) as u8;
    }
    blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    blk[2..4].copy_from_slice(&0x3000u16.to_le_bytes());

    let mut full = [0f32; 256];
    dequantize(GgmlType::Q4K, &blk, &mut full).unwrap();

    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin()).collect();

    let mut ref_acc = 0f32;
    for i in 0..256 {
        ref_acc += full[i] * x[i];
    }

    let mut sim_acc = 0f32;
    for c in 0..8 {
        sim_acc += chunk_q4k_sim(&blk, &x, c);
    }

    println!("ref {ref_acc} sim {sim_acc}");
    assert!((ref_acc - sim_acc).abs() < 1e-2 * ref_acc.abs().max(1.0));
}
