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
    rows_per_wg: u32,
    tpr: u32,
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
        let src = match ty {
            GgmlType::Q4K | GgmlType::Q6K => include_str!("../shaders/matvec_fast.wgsl"),
            _ => include_str!("../shaders/matvec_generic.wgsl"),
        };
        Some(Matvec {
            kernel: Kernel::new_with_constants(gpu, "matvec", src, "main", &consts),
            ty,
        })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// Build the bind group and dispatch geometry for `y = W * x`.
    pub fn bind(
        &self,
        gpu: &Gpu,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        bias: &wgpu::Buffer,
        n_in: u32,
        n_out: u32,
    ) -> MatvecBinding {
        self.bind_at(
            gpu,
            w,
            crate::kernel::bb(x, 0, None),
            crate::kernel::bb(y, 0, None),
            bias,
            n_in,
            n_out,
        )
    }

    /// Like `bind` but the input/output vectors may be slices of larger
    /// buffers (used by batched prefill).
    pub fn bind_at(
        &self,
        gpu: &Gpu,
        w: &wgpu::Buffer,
        x: wgpu::BufferBinding<'_>,
        y: wgpu::BufferBinding<'_>,
        bias: &wgpu::Buffer,
        n_in: u32,
        n_out: u32,
    ) -> MatvecBinding {
        let row_bytes = self.ty.nbytes(n_in as usize) as u32;
        let fast = matches!(self.ty, GgmlType::Q4K | GgmlType::Q6K);
        let (tpr, rows_per_wg) = if fast {
            let chunks = (n_in as usize).div_ceil(32);
            let tpr = chunks.next_power_of_two().min(256).max(1) as u32;
            (tpr, 256 / tpr)
        } else {
            (256, 4)
        };
        let n_wg = n_out.div_ceil(rows_per_wg);
        let gx = n_wg.min(65535);
        let gy = n_wg.div_ceil(gx);
        let params = Params {
            n_in,
            n_out,
            row_bytes,
            block_size: self.ty.block_size() as u32,
            block_bytes: self.ty.block_bytes() as u32,
            gx,
            rows_per_wg,
            tpr,
        };
        let ubuf = gpu.uniform_bytes(bytemuck::bytes_of(&params), "matvec params");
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
                    resource: wgpu::BindingResource::Buffer(x),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(y),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bias.as_entire_binding(),
                },
            ],
        );
        MatvecBinding {
            bg,
            groups: (gx, gy, 1),
        }
    }

    pub fn dispatch(&self, pg: &mut crate::kernel::PassGroup, b: &MatvecBinding) {
        pg.dispatch(&self.kernel, &b.bg, b.groups);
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
        let b = self.bind(rec.gpu, w, x, y, bias, n_in, n_out);
        rec.dispatch(&self.kernel, &b.bg, b.groups);
    }
}

pub struct MatvecBinding {
    pub bg: wgpu::BindGroup,
    pub groups: (u32, u32, u32),
}
