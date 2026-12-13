//! Debug a single tensor: print mine vs reference values.
//! Usage: tensor_diff <a.gguf> <b.gguf> <tensor name> [count]

use forge_core::gguf::Gguf;
use forge_core::quant::dequantize;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = Gguf::open(&args[1]).unwrap();
    let b = Gguf::open(&args[2]).unwrap();
    let name = &args[3];
    let count: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);

    let ta = a.tensor_info(name).unwrap();
    let tb = b.tensor_info(name).unwrap();
    let n = ta.nelements() as usize;
    let mut va = vec![0f32; n];
    let mut vb = vec![0f32; n];
    dequantize(ta.ty, a.tensor_data(ta), &mut va).unwrap();
    dequantize(tb.ty, b.tensor_data(tb), &mut vb).unwrap();

    println!("{} {} vs {}", name, ta.ty.name(), tb.ty.name());
    let mut shown = 0;
    for i in 0..n {
        let d = (va[i] - vb[i]).abs();
        if d > 1e-2 {
            println!(
                "idx {:7} block {:4} pos {:3}: mine {:+.6} ref {:+.6} diff {:+.6}",
                i,
                i / 256,
                i % 256,
                va[i],
                vb[i],
                va[i] - vb[i]
            );
            shown += 1;
            if shown >= count {
                break;
            }
        }
    }
}
