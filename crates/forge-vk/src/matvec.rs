//! Quantized matrix-vector product on the GPU.

use forge_core::quant::GgmlType;

use crate::context::Gpu;
use crate::kernel::Kernel;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    block_size: u32,
    block_bytes: u32,
    ty: u32,
    gx: u32,
    _pad: u32,
}

pub struct Matvec {
    kernel: Kernel,
    ty: GgmlType,
}

impl Matvec {
    pub fn new(gpu: &Gpu, ty: GgmlType) -> Option<Matvec> {
        if matches!(ty, GgmlType::Unknown(_)) {
            return None;
        }
        Some(Matvec {
            kernel: Kernel::new(
                gpu,
                "matvec_generic",
                include_str!("../shaders/matvec_generic.wgsl"),
                "main",
            ),
            ty,
        })
    }

    /// `w` is the quantized weight buffer (`n_out x n_in`), `x` the input
    /// vector and `y` the output vector.
    pub fn run(
        &self,
        gpu: &Gpu,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        n_in: u32,
        n_out: u32,
    ) {
        let row_bytes = self.ty.nbytes(n_in as usize) as u32;
        let gx = n_out.min(65535);
        let gy = n_out.div_ceil(gx);
        let params = Params {
            n_in,
            n_out,
            row_bytes,
            block_size: self.ty.block_size() as u32,
            block_bytes: self.ty.block_bytes() as u32,
            ty: self.ty.id(),
            gx,
            _pad: 0,
        };
        let ubuf = gpu.uniform_buffer(&[params], "matvec params");
        let bg = self.kernel.bind(
            gpu,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y.as_entire_binding(),
                },
            ],
        );
        self.kernel.dispatch(gpu, &bg, (gx, gy, 1));
    }
}
