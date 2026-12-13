//! Isolate kernel throughput from per-pass overhead for the matvec kernel.

use std::time::Instant;

use forge_core::quant::GgmlType;
use forge_vk::context::Gpu;
use forge_vk::kernel::Recorder;
use forge_vk::matvec::Matvec;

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

fn bench(gpu: &Gpu, ty: GgmlType, n_in: u32, n_out: u32, iters: u32) {
    let row_bytes = ty.nbytes(n_in as usize) as u32;
    let w_bytes = row_bytes as usize * n_out as usize;
    let w = gpu.storage_buffer_bytes(&vec![1u8; w_bytes], "w");
    let x = gpu.storage_buffer(&vec![0.01f32; n_in as usize], "x");
    let y = gpu.empty_buffer(n_out as u64 * 4, "y");
    let bias = gpu.storage_buffer(&[0f32; 4], "bias");
    let mv = Matvec::new(gpu, ty, false, false).unwrap();

    let wait = |gpu: &Gpu| {
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    };

    // A: one pass + one submit per dispatch (current engine behaviour)
    let t = Instant::now();
    for _ in 0..iters {
        let mut rec = Recorder::new(gpu);
        mv.encode(&mut rec, &w, &x, &y, &bias, n_in, n_out);
        rec.submit();
    }
    wait(gpu);
    let dt = t.elapsed().as_secs_f32();
    println!(
        "{:<6} {n_out}x{n_in} {:>5} MiB: A {:.3} ms/dispatch, {:.0} MiB/s",
        ty.name(),
        w_bytes / 1024 / 1024,
        dt * 1000.0 / iters as f32,
        (w_bytes * iters as usize) as f32 / dt / 1048576.0
    );

    // B: single pass, many dispatches, one submit
    let params = Params {
        n_in,
        n_out,
        row_bytes,
        block_size: ty.block_size() as u32,
        block_bytes: ty.block_bytes() as u32,
        gx: n_out.div_ceil(4).min(65535),
        _pad0: 0,
        _pad1: 0,
    };
    let ubuf = gpu.uniform_buffer(&[params], "params");
    let bg = mv.kernel.bind(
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
            wgpu::BindGroupEntry {
                binding: 4,
                resource: bias.as_entire_binding(),
            },
        ],
    );
    // C: one pass per dispatch but a single submit at the end (engine-like)
    let t = Instant::now();
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for _ in 0..iters {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&mv.kernel.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let gx = n_out.div_ceil(4).min(65535);
            let gy = n_out.div_ceil(4).div_ceil(gx);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    }
    wait(gpu);
    let dt = t.elapsed().as_secs_f32();
    println!(
        "{:<6} {n_out}x{n_in}: C {:.3} ms/dispatch, {:.0} MiB/s (separate passes, one submit)",
        ty.name(),
        dt * 1000.0 / iters as f32,
        (w_bytes * iters as usize) as f32 / dt / 1048576.0
    );

    let t = Instant::now();
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&mv.kernel.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let gx = n_out.div_ceil(4).min(65535);
            let gy = n_out.div_ceil(4).div_ceil(gx);
            for _ in 0..iters {
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        gpu.queue.submit(Some(enc.finish()));
    }
    wait(gpu);
    let dt = t.elapsed().as_secs_f32();
    println!(
        "{:<6} {n_out}x{n_in}: B {:.3} ms/dispatch, {:.0} MiB/s (single pass x{iters})",
        ty.name(),
        dt * 1000.0 / iters as f32,
        (w_bytes * iters as usize) as f32 / dt / 1048576.0
    );
}

fn main() {
    let gpu = Gpu::new().unwrap();
    println!("{} ({:?})", gpu.info.name, gpu.info.backend);
    bench(&gpu, GgmlType::F32, 896, 151936, 10);
    bench(&gpu, GgmlType::Q8_0, 896, 151936, 300);
    bench(&gpu, GgmlType::Q4K, 4096, 4096, 300);
}
