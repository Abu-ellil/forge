//! Quantized matrix-vector product on the GPU.

use forge_core::quant::GgmlType;

use crate::context::Gpu;
use crate::kernel::{Kernel, Recorder};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    block_size: u32,
    block_bytes: u32,
    gx: u32,
    _pad0: u32,
    _pad1: u32,
}

/// A matvec pipeline specialized for one quantization type and one
/// combination of epilogue options.
pub struct Matvec {
    pub kernel: Kernel,
    ty: GgmlType,
}

impl Matvec {
    pub fn new(gpu: &Gpu, ty: GgmlType, has_bias: bool, accumulate: bool) -> Option<Matvec> {
        if matches!(ty, GgmlType::Unknown(_)) {
            return None;
        }
        let mut consts: Vec<(&str, f64)> = vec![("ty_id", ty.id() as f64)];
        if has_bias {
            consts.push(("has_bias", 1.0));
        }
        if accumulate {
            consts.push(("accumulate", 1.0));
        }
        Some(Matvec {
            kernel: Kernel::new_with_constants(
                gpu,
                "matvec_generic",
                include_str!("../shaders/matvec_generic.wgsl"),
                "main",
                &consts,
            ),
            ty,
        })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// Encode `y = W * x (+ bias) (+ y)` where `w` is the quantized weight
    /// buffer (`n_out x n_in`).
    pub fn encode(
        &self,
        rec: &mut Recorder,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        bias: &wgpu::Buffer,
        n_in: u32,
        n_out: u32,
    ) {
        let row_bytes = self.ty.nbytes(n_in as usize) as u32;
        let n_wg = n_out.div_ceil(4);
        let gx = n_wg.min(65535);
        let gy = n_wg.div_ceil(gx);
        let params = Params {
            n_in,
            n_out,
            row_bytes,
            block_size: self.ty.block_size() as u32,
            block_bytes: self.ty.block_bytes() as u32,
            gx,
            _pad0: 0,
            _pad1: 0,
        };
        self.kernel.encode(
            rec,
            bytemuck::bytes_of(&params),
            &[w, x, y, bias],
            (gx, gy, 1),
        );
    }
}
