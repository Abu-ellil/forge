//! Quantized matrix-vector products on the CPU.
//!
//! Weights stay in their GGUF (quantized) form; each block is dequantized into
//! a small stack buffer and dotted with the input vector. This is memory-band
//! efficient (we read the quantized weights once) and exact enough for the
//! reference implementation.

use forge_core::quant::{dequantize, GgmlType};
use forge_core::Result;
use rayon::prelude::*;

/// `y = W * x` where W is `n_out x n_in`, stored row-major quantized as `ty`.
/// Rows are independent, so they are spread across the thread pool.
pub fn matvec(ty: GgmlType, w: &[u8], x: &[f32], y: &mut [f32]) -> Result<()> {
    let n_in = x.len();
    let n_out = y.len();
    let bs = ty.block_size();
    if n_in % bs != 0 {
        return Err(forge_core::Error::Format(format!(
            "matvec: input width {n_in} is not a multiple of block size {bs} for {}",
            ty.name()
        )));
    }
    let row_bytes = ty.nbytes(n_in);
    if w.len() < row_bytes * n_out {
        return Err(forge_core::Error::Format("matvec: weight buffer too small".into()));
    }

    let _ = y
        .par_iter_mut()
        .enumerate()
        .map_init(
            || vec![0f32; bs],
            |buf, (o, yo)| -> Result<()> {
                let row = &w[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = 0f32;
                for (bi, blk) in row.chunks_exact(ty.block_bytes()).enumerate() {
                    dequantize(ty, blk, buf)?;
                    let xb = &x[bi * bs..(bi + 1) * bs];
                    for i in 0..bs {
                        acc += buf[i] * xb[i];
                    }
                }
                *yo = acc;
                Ok(())
            },
        )
        .try_for_each(|r| r)?;
    Ok(())
}

/// Dequantize a single row (`n` elements) of a matrix stored as `ty`.
pub fn row_to_f32(ty: GgmlType, row: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    dequantize(ty, &row[..ty.nbytes(n)], &mut out[..n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_matvec() {
        // W = [[1, 2], [3, 4]] stored row-major, x = [1, 1]
        let w: Vec<u8> = [1f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let x = [1.0f32, 1.0];
        let mut y = [0f32; 2];
        matvec(GgmlType::F32, &w, &x, &mut y).unwrap();
        assert_eq!(y, [3.0, 7.0]);
    }
}
