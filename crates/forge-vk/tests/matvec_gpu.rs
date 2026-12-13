//! Validate the GPU matvec kernel against the CPU reference for every
//! quantization type the engine can dequantize.

use forge_core::quant::GgmlType;
use forge_cpu::matmul::matvec as matvec_cpu;
use forge_vk::context::Gpu;
use forge_vk::matvec::Matvec;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn byte(&mut self) -> u8 {
        (self.next() & 0xFF) as u8
    }
    fn f32(&mut self) -> f32 {
        (self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Random but *finite and sane* bytes for one block of `ty`.
fn synth_block(ty: GgmlType, rng: &mut Lcg, out: &mut Vec<u8>) {
    let n = ty.block_bytes();
    let start = out.len();
    for _ in 0..n {
        out.push(rng.byte());
    }
    let b = &mut out[start..start + n];
    let mut set_f16 = |b: &mut [u8], off: usize, bits: u16| {
        b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
    };
    match ty {
        GgmlType::F32 => {
            for i in 0..n / 4 {
                let v = (rng.next() as f32 / u32::MAX as f32) - 0.5;
                b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::F16 => {
            for i in 0..n / 2 {
                set_f16(b, i * 2, 0x3800 | (rng.next() as u16 & 0x3FF));
            }
        }
        GgmlType::BF16 => {
            for i in 0..n / 2 {
                set_f16(b, i * 2, 0x3F00 | (rng.next() as u16 & 0x7F));
            }
        }
        GgmlType::Q8K => {
            let d = 0.01f32;
            b[0..4].copy_from_slice(&d.to_le_bytes());
        }
        GgmlType::Q2K => {
            set_f16(b, 80, 0x3800);
            set_f16(b, 82, 0x3000);
        }
        GgmlType::Q3K => set_f16(b, 108, 0x3800),
        GgmlType::Q4K | GgmlType::Q5K => {
            set_f16(b, 0, 0x3800);
            set_f16(b, 2, 0x3000);
        }
        GgmlType::Q4_1 | GgmlType::Q5_1 => {
            set_f16(b, 0, 0x3800);
            set_f16(b, 2, 0x3000);
        }
        GgmlType::Q6K => set_f16(b, 208, 0x3800),
        _ => set_f16(b, 0, 0x3800), // types with a leading f16 scale
    }
}

fn synth_weights(ty: GgmlType, n_out: usize, n_in: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let blocks_per_row = n_in / ty.block_size();
    let mut w = Vec::new();
    for _ in 0..n_out {
        for _ in 0..blocks_per_row {
            synth_block(ty, &mut rng, &mut w);
        }
    }
    w
}

const ALL_TYPES: &[GgmlType] = &[
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Iq4Nl,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Q8K,
];

#[test]
fn matvec_all_types_match_cpu() {
    let gpu = Gpu::new().expect("gpu");
    eprintln!(
        "adapter: {} ({:?}, {:?})",
        gpu.info.name, gpu.info.device_type, gpu.info.backend
    );

    let n_in = 2048usize;
    let n_out = 32usize;
    let mut rng = Lcg(7);
    let x: Vec<f32> = (0..n_in).map(|_| rng.f32()).collect();
    let xbuf = gpu.storage_buffer(&x, "x");

    for &ty in ALL_TYPES {
        let w = synth_weights(ty, n_out, n_in, 42);

        let mut y_cpu = vec![0f32; n_out];
        matvec_cpu(ty, &w, &x, &mut y_cpu).unwrap();

        let mv = Matvec::new(&gpu, ty, false, false).unwrap();
        let words: Vec<u32> = w
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let wbuf = gpu.storage_buffer(&words, "w");
        let ybuf = gpu.empty_buffer((n_out * 4) as u64, "y");
        let dummy_bias = gpu.storage_buffer(&[0f32; 4], "bias");
        let mut rec = forge_vk::kernel::Recorder::new(&gpu);
        mv.encode(&mut rec, &wbuf, &xbuf, &ybuf, &dummy_bias, n_in as u32, n_out as u32);
        rec.submit();

        let raw = gpu.read_buffer(&ybuf, (n_out * 4) as u64);
        let y_gpu: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let scale = y_cpu.iter().fold(1e-6f32, |a, &v| a.max(v.abs()));
        let mut maxerr = 0f32;
        for i in 0..n_out {
            assert!(y_gpu[i].is_finite(), "{} row {i}: non-finite", ty.name());
            maxerr = maxerr.max((y_cpu[i] - y_gpu[i]).abs());
        }
        let rel = maxerr / scale;
        eprintln!("{:<6} max err {maxerr:e} rel {rel:e}", ty.name());
        assert!(rel < 1e-3, "{}: mismatch rel {rel:e}", ty.name());
    }
}
