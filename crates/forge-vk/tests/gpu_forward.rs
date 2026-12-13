//! Full GPU forward pass vs the CPU reference on a real model.
//!
//! Set FORGE_TEST_MODEL to a llama-family GGUF to test another model.

use forge_core::gguf::Gguf;
use forge_cpu::Engine;
use forge_vk::context::Gpu;
use forge_vk::gpu_model::GpuModel;

fn model_path() -> Option<String> {
    let p = std::env::var("FORGE_TEST_MODEL").unwrap_or_else(|_| {
        "D:\\AI-Models\\Models\\Qwen2.5-0.5B\\qwen2.5-0.5b-instruct-q2_k.gguf".to_string()
    });
    if std::path::Path::new(&p).exists() {
        Some(p)
    } else {
        None
    }
}

#[test]
fn gpu_logits_match_cpu() {
    let Some(path) = model_path() else {
        eprintln!("no test model found, skipping");
        return;
    };
    let g = Gguf::open(&path).unwrap();
    let prompt = [785u32, 6722, 315, 9625, 374];

    let mut cpu = Engine::new(&g).unwrap();
    let mut cpu_logits = Vec::new();
    for &t in &prompt {
        cpu_logits = cpu.forward(t).unwrap();
    }

    let gpu = Gpu::new().expect("gpu");
    eprintln!("adapter: {} ({:?})", gpu.info.name, gpu.info.backend);
    let mut gm = GpuModel::new(gpu, &g, 4096, usize::MAX).unwrap();
    // batched prefill must match sequential decoding
    let gpu_logits = gm.prefill(&prompt).unwrap();

    assert_eq!(cpu_logits.len(), gpu_logits.len());
    let n = cpu_logits.len();
    let mut maxerr = 0f32;
    let mut at = 0;
    for i in 0..n {
        assert!(gpu_logits[i].is_finite(), "logit {i} not finite");
        let d = (cpu_logits[i] - gpu_logits[i]).abs();
        if d > maxerr {
            maxerr = d;
            at = i;
        }
    }
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    eprintln!(
        "max abs logit diff {maxerr:e} at {at} (cpu {:+.4}, gpu {:+.4}); argmax cpu {} gpu {}",
        cpu_logits[at],
        gpu_logits[at],
        argmax(&cpu_logits),
        argmax(&gpu_logits)
    );
    assert_eq!(argmax(&cpu_logits), argmax(&gpu_logits), "argmax differs");
    assert!(maxerr < 1.0, "logits differ too much: {maxerr}");
}
