//! Compare the dequantized contents of two GGUF files tensor by tensor.
//! Usage: compare_tensors <a.gguf> <b.gguf> [threshold]

use forge_core::gguf::Gguf;
use forge_core::quant::dequantize;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = Gguf::open(&args[1]).expect("open a");
    let b = Gguf::open(&args[2]).expect("open b");
    let threshold: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1e-2);

    let mut checked = 0;
    let mut bad = 0;
    for t in &a.tensors {
        let Some(tb) = b.tensor_info(&t.name) else {
            println!("{:<40} missing in b", t.name);
            continue;
        };
        if t.nelements() != tb.nelements() {
            println!("{:<40} ne mismatch {} vs {}", t.name, t.nelements(), tb.nelements());
            continue;
        }
        let n = t.nelements() as usize;
        let mut va = vec![0f32; n];
        let mut vb = vec![0f32; n];
        if let Err(e) = dequantize(t.ty, a.tensor_data(t), &mut va) {
            println!("{:<40} dequant a failed: {e}", t.name);
            continue;
        }
        if let Err(e) = dequantize(tb.ty, b.tensor_data(tb), &mut vb) {
            println!("{:<40} dequant b failed: {e}", t.name);
            continue;
        }
        checked += 1;
        let mut max = 0f32;
        let mut at = 0usize;
        let mut bad_count = 0usize;
        for i in 0..n {
            let d = (va[i] - vb[i]).abs();
            if d > max {
                max = d;
                at = i;
            }
            if d > threshold {
                bad_count += 1;
            }
        }
        if max > threshold {
            bad += 1;
            println!(
                "{:<40} {} vs {}: max diff {:e} at {} ({} elems over threshold, {:.1}%)",
                t.name,
                t.ty.name(),
                tb.ty.name(),
                max,
                at,
                bad_count,
                100.0 * bad_count as f64 / n as f64
            );
        }
    }
    println!("checked {checked} tensors, {bad} mismatched");
}
