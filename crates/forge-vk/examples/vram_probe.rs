//! Probe how much device-local memory we can actually allocate.

use forge_vk::context::Gpu;

fn main() {
    let gpu = Gpu::new().unwrap();
    println!("{} ({:?})", gpu.info.name, gpu.info.backend);
    println!("max buffer size: {}", gpu.device.limits().max_buffer_size);

    let mode = std::env::args().nth(1).unwrap_or_default();
    let (step, count): (u64, u64) = match mode.as_str() {
        "small" => (16 * 1024 * 1024, 400),
        _ => (512 * 1024 * 1024, 14),
    };
    let mut held = Vec::new();
    let mut total = 0u64;
    for _ in 0..count {
        let buf = gpu.empty_buffer(step, "probe");
        held.push(buf);
        total += step;
        if total % (1024 * 1024 * 1024) == 0 {
            println!("cumulative {} MiB allocated", total / (1024 * 1024));
        }
    }
    println!("final: {} MiB in {} buffers", total / (1024 * 1024), held.len());
}
