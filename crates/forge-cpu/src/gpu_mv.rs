//! Minimal GPU matvec backend for Qwen4: weights on Vulkan, control flow on CPU.

use std::collections::HashMap;

use forge_core::quant::GgmlType;
use forge_core::Result;
use wgpu::util::DeviceExt;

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

struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct GpuMatvec {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<u32, Pipeline>,
    weights: HashMap<String, wgpu::Buffer>,
}

impl GpuMatvec {
    pub fn new() -> std::result::Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no Vulkan adapter: {e}"))?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("forge-qwen4-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| format!("request_device: {e}"))?;

        let src = include_str!("../../forge-vk/shaders/matvec_generic.wgsl");
        let types: &[u32] = &[0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 41, 42];
        let mut pipelines = HashMap::new();
        for &id in types {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("matvec"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("matvec"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("ty_id", id as f64)],
                    zero_initialize_workgroup_memory: true,
                },
                cache: None,
            });
            let layout = pipeline.get_bind_group_layout(0);
            pipelines.insert(id, Pipeline { pipeline, layout });
        }

        Ok(Self {
            device,
            queue,
            pipelines,
            weights: HashMap::new(),
        })
    }

    fn ensure_weight(&mut self, name: &str, bytes: &[u8]) {
        if self.weights.contains_key(name) {
            return;
        }
        let mut padded = bytes.to_vec();
        while padded.len() % 4 != 0 {
            padded.push(0);
        }
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: &padded,
                usage: wgpu::BufferUsages::STORAGE,
            });
        self.weights.insert(name.to_string(), buffer);
    }

    /// `y = W*x` for tensor `name`, using the bytes from `bytes` to upload on
    /// first use. `x_off`/`y_off` are element offsets (for expert slices).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec(
        &mut self,
        name: &str,
        ty: GgmlType,
        bytes: &[u8],
        n_in: usize,
        n_out: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<()> {
        self.ensure_weight(name, bytes);
        let w = self.weights.get(name).unwrap();
        let ny = (n_out * 4) as u64;

        let xbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ybuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y"),
            size: ny,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: ny,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bias = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bias"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let params = Params {
            n_in: n_in as u32,
            n_out: n_out as u32,
            row_bytes: ty.nbytes(n_in) as u32,
            block_size: ty.block_size() as u32,
            block_bytes: ty.block_bytes() as u32,
            gx: (n_out as u32).div_ceil(4).min(65535),
            _pad0: 0,
            _pad1: 0,
        };
        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let p = self.pipelines.get(&ty.id()).ok_or_else(|| {
            forge_core::Error::Unsupported(format!("gpu matvec for {}", ty.name()))
        })?;
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.layout,
            entries: &[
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
                    resource: xbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ybuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bias.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n_out as u32).div_ceil(4), 1, 1);
        }
        enc.copy_buffer_to_buffer(&ybuf, 0, &staging, 0, ny);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| forge_core::Error::Format(format!("gpu map channel: {e}")))?
            .map_err(|e| forge_core::Error::Format(format!("gpu map: {e}")))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| forge_core::Error::Format(format!("gpu view: {e}")))?;
        y.copy_from_slice(bytemuck::cast_slice(&view[..ny as usize]));
        Ok(())
    }
}

/// Minimal block_on for wgpu futures.
fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct W(std::thread::Thread);
    impl Wake for W {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(W(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}
