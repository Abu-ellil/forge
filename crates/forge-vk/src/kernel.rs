//! Compute kernels and batched command recording.

use crate::context::Gpu;

pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

impl Kernel {
    pub fn new(gpu: &Gpu, label: &str, wgsl: &str, entry: &str) -> Kernel {
        Kernel::new_with_constants(gpu, label, wgsl, entry, &[])
    }

    pub fn new_with_constants(
        gpu: &Gpu,
        label: &str,
        wgsl: &str,
        entry: &str,
        constants: &[(&str, f64)],
    ) -> Kernel {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    zero_initialize_workgroup_memory: true,
                },
                cache: None,
            });
        let layout = pipeline.get_bind_group_layout(0);
        Kernel { pipeline, layout }
    }

    pub fn bind(&self, gpu: &Gpu, entries: &[wgpu::BindGroupEntry<'_>]) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries,
        })
    }

    /// Create a bind group for a uniform param block followed by `bufs`.
    pub fn prepare(
        &self,
        gpu: &Gpu,
        params: &[u8],
        bufs: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let bindings: Vec<wgpu::BufferBinding> =
            bufs.iter().map(|b| bb(b, 0, None)).collect();
        self.prepare_bufs(gpu, params, &bindings)
    }

    /// Like `prepare` but with explicit buffer bindings (offsets/sizes).
    pub fn prepare_bufs(
        &self,
        gpu: &Gpu,
        params: &[u8],
        bufs: &[wgpu::BufferBinding<'_>],
    ) -> wgpu::BindGroup {
        let ubuf = gpu.uniform_bytes(params, "params");
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: wgpu::BindingResource::Buffer(b.clone()),
            });
        }
        self.bind(gpu, &entries)
    }

    /// Encode a dispatch with a uniform param block followed by `bufs`.
    pub fn encode(
        &self,
        rec: &mut Recorder,
        params: &[u8],
        bufs: &[&wgpu::Buffer],
        groups: (u32, u32, u32),
    ) {
        let bg = self.prepare(rec.gpu, params, bufs);
        rec.dispatch(self, &bg, groups);
    }
}

/// Shorthand for a buffer binding at `offset` with an optional size.
pub fn bb(buf: &wgpu::Buffer, offset: u64, size: Option<u64>) -> wgpu::BufferBinding<'_> {
    wgpu::BufferBinding {
        buffer: buf,
        offset,
        size: size.map(wgpu::BufferSize::new).unwrap_or(None),
    }
}

/// Records many compute passes into a single command encoder so a whole
/// token step is one submission.
pub struct Recorder<'a> {
    pub gpu: &'a Gpu,
    enc: wgpu::CommandEncoder,
}

impl<'a> Recorder<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Recorder {
            gpu,
            enc: gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }),
        }
    }

    /// Record several dispatches into one compute pass. All buffers used in
    /// the group must be compatible (no dispatch may read a buffer another
    /// one writes).
    pub fn group(&mut self, f: impl FnOnce(&mut PassGroup)) {
        let mut pass = self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        let mut pg = PassGroup { pass: &mut pass };
        f(&mut pg);
    }

    pub fn dispatch(&mut self, kernel: &Kernel, bg: &wgpu::BindGroup, groups: (u32, u32, u32)) {
        self.group(|p| p.dispatch(kernel, bg, groups));
    }

    pub fn copy(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        self.enc.copy_buffer_to_buffer(src, src_off, dst, dst_off, size);
    }

    pub fn submit(self) -> Option<wgpu::SubmissionIndex> {
        self.gpu.queue.submit(Some(self.enc.finish()))
    }
}

pub struct PassGroup<'p, 'e> {
    pass: &'p mut wgpu::ComputePass<'e>,
}

impl PassGroup<'_, '_> {
    pub fn dispatch(&mut self, kernel: &Kernel, bg: &wgpu::BindGroup, groups: (u32, u32, u32)) {
        self.pass.set_pipeline(&kernel.pipeline);
        self.pass.set_bind_group(0, bg, &[]);
        self.pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }
}
