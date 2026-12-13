//! Debug the fast Q4_K kernel row by row.

use forge_core::quant::GgmlType;
use forge_cpu::matmul::matvec as matvec_cpu;
use forge_vk::context::Gpu;
use forge_vk::kernel::Recorder;
use forge_vk::matvec::Matvec;

fn synth(ty: GgmlType, n_out: usize, n_in: usize) -> Vec<u8> {
    let mut seed = 42u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut w = Vec::new();
    for _ in 0..n_out {
        for _ in 0..n_in / ty.block_size() {
            let start = w.len();
            for _ in 0..ty.block_bytes() {
                w.push((rnd() % 256) as u8);
            }
            let d: u16 = 0x3800;
            let m: u16 = 0x3000;
            w[start..start + 2].copy_from_slice(&d.to_le_bytes());
            if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1) {
                w[start + 2..start + 4].copy_from_slice(&m.to_le_bytes());
            }
        }
    }
    w
}

#[test]
fn q4k_rows() {
    let n_in = 2048usize;
    let n_out = 8usize;
    let ty = GgmlType::Q4K;
    let w = synth(ty, n_out, n_in);
    let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.01).sin()).collect();

    let mut y_cpu = vec![0f32; n_out];
    matvec_cpu(ty, &w, &x, &mut y_cpu).unwrap();

    let gpu = Gpu::new().unwrap();
    let mv = Matvec::new(&gpu, ty, false, false).unwrap();
    let words: Vec<u32> = w
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let wbuf = gpu.storage_buffer(&words, "w");
    let xbuf = gpu.storage_buffer(&x, "x");
    let ybuf = gpu.empty_buffer((n_out * 4) as u64, "y");
    let bias = gpu.storage_buffer(&[0f32; 16], "bias");
    let mut rec = Recorder::new(&gpu);
    mv.encode(&mut rec, &wbuf, &xbuf, &ybuf, &bias, n_in as u32, n_out as u32);
    rec.submit();
    let raw = gpu.read_buffer(&ybuf, (n_out * 4) as u64);
    let y_gpu: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    for i in 0..n_out {
        println!(
            "row {i}: cpu {:+.6} gpu {:+.6} diff {:+.6}",
            y_cpu[i],
            y_gpu[i],
            y_gpu[i] - y_cpu[i]
        );
    }
    for i in 0..n_out {
        assert!((y_cpu[i] - y_gpu[i]).abs() < 1e-3 * y_cpu[i].abs().max(1.0), "row {i}");
    }
}
