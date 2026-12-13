//! Validate a WGSL file without creating a pipeline: prints naga's error.

use forge_vk::context::{block_on, Gpu};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        "crates/forge-vk/shaders/matvec_fast.wgsl".to_string()
    });
    let src = std::fs::read_to_string(&path).unwrap();
    let gpu = Gpu::new().unwrap();
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("check"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
    let err = block_on(scope.pop());
    match err {
        Some(e) => println!("{e}"),
        None => println!("{path}: OK"),
    }
    let info = block_on(module.get_compilation_info());
    for msg in info.messages {
        println!("{:?}: {}", msg.message_type, msg.message);
        if let Some(loc) = msg.location {
            println!("  at line {} col {}", loc.line_number, loc.line_position);
        }
    }
}
