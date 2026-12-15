//! Command line interface for Forge.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use forge_core::gguf::{Gguf, MetaValue};
use forge_core::tokenizer::Tokenizer;
use forge_cpu::sampler::{sample, Rng};
use forge_cpu::{Engine, Qwen4Engine};
use forge_vk::context::Gpu;
use forge_vk::gpu_model::GpuModel;

struct Args {
    command: String,
    model: Option<String>,
    prompt: Option<String>,
    n_predict: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    ctx: Option<usize>,
    gpu: bool,
    n_gpu_layers: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        command: "run".into(),
        model: None,
        prompt: None,
        n_predict: 128,
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        seed: 0x5eed,
        ctx: None,
        gpu: false,
        n_gpu_layers: 0,
    };
    let mut it = std::env::args().skip(1).peekable();
    if let Some(first) = it.peek().cloned() {
        if matches!(first.as_str(), "run" | "info" | "tok") {
            a.command = it.next().unwrap();
        }
    }
    while let Some(arg) = it.next() {
        let mut val = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "-m" | "--model" => a.model = Some(val()?),
            "-p" | "--prompt" => a.prompt = Some(val()?),
            "-n" | "--n-predict" => a.n_predict = val()?.parse().map_err(|e| format!("{e}"))?,
            "--temp" | "-t" => a.temperature = val()?.parse().map_err(|e| format!("{e}"))?,
            "--top-k" => a.top_k = val()?.parse().map_err(|e| format!("{e}"))?,
            "--top-p" => a.top_p = val()?.parse().map_err(|e| format!("{e}"))?,
            "-c" | "--ctx" => a.ctx = Some(val()?.parse().map_err(|e| format!("{e}"))?),
            "--seed" => a.seed = val()?.parse().map_err(|e| format!("{e}"))?,
            "--gpu" => a.gpu = true,
            "-ngl" | "--n-gpu-layers" => {
                a.n_gpu_layers = val()?.parse().map_err(|e| format!("{e}"))?;
                a.gpu = true;
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(a)
}

fn print_help() {
    println!(
        "forge - GGUF inference engine

usage: forge [run|info|tok] -m <model.gguf> [options]

commands:
  run    generate text (default)
  info   print model metadata
  tok    tokenize the prompt and exit

options:
  -m, --model <path>   GGUF model file
  -p, --prompt <text>  prompt text
  -n, --n-predict <n>  tokens to generate (default 128)
  -t, --temp <f>       temperature (default 0.8, 0 = greedy)
      --top-k <k>      top-k sampling (default 40)
      --top-p <p>      nucleus sampling (default 0.95)
  -c, --ctx <n>        context length override
      --seed <n>       rng seed
      --gpu            run the model on the Vulkan GPU
  -ngl, --n-gpu-layers <n>  layers to offload (implies --gpu)"
    );
}

fn main() -> ExitCode {
    // Qwen4's decode path keeps several large activation buffers alive; give
    // it a roomy stack instead of relying on the platform default.
    let result = std::thread::Builder::new()
        .name("forge-cli".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(real_main)
        .expect("spawn forge-cli thread")
        .join()
        .unwrap_or_else(|_| Err("worker thread panicked".into()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<(), String> {
    let args = parse_args()?;
    let model_path = args
        .model
        .clone()
        .ok_or("no model given (use -m model.gguf)")?;

    let t_load = Instant::now();
    let g = Gguf::open(&model_path).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&g).map_err(|e| e.to_string())?;
    eprintln!(
        "loaded {} tensors, vocab {} in {:.2?}",
        g.tensors.len(),
        tok.vocab_size(),
        t_load.elapsed()
    );

    match args.command.as_str() {
        "info" => {
            for (k, v) in &g.metadata {
                let s = match v {
                    MetaValue::Array(a) => {
                        if a.len() <= 8 {
                            format!(
                                "[{}]",
                                a.iter()
                                    .map(|v| format!("{v:?}"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )
                        } else {
                            format!("[array of {}]", a.len())
                        }
                    },
                    MetaValue::Str(b) => match std::str::from_utf8(b) {
                        Ok(s) if s.len() < 80 => s.to_string(),
                        _ => format!("<{} bytes>", b.len()),
                    },
                    other => format!("{other:?}"),
                };
                println!("{k} = {s}");
            }
            println!("--- tensors ---");
            for t in &g.tensors {
                println!(
                    "{:<40} {:>8} dims {:?} ne={}",
                    t.name,
                    t.ty.name(),
                    t.dims,
                    t.nelements()
                );
            }
            Ok(())
        }
        "tok" => {
            let prompt = args.prompt.clone().unwrap_or_default();
            let ids = tok.encode(&prompt);
            println!("{ids:?}");
            println!("{:?}", tok.decode_str(&ids));
            Ok(())
        }
        "run" => {
            let prompt = args.prompt.clone().unwrap_or_default();
            let prompt_ids = tok.encode(&prompt);
            print!("{prompt}");
            std::io::stdout().flush().ok();

            if args.gpu {
                let ctx = args.ctx.unwrap_or(4096);
                let total_layers = forge_core::model::Config::from_gguf(&g)
                    .map_err(|e| e.to_string())?
                    .n_layer;
                let ngl = if args.n_gpu_layers == 0 {
                    total_layers
                } else {
                    args.n_gpu_layers.min(total_layers)
                };
                let gpu = Gpu::new()?;
                eprintln!(
                    "gpu: {} ({:?}) - {ngl}/{total_layers} layers",
                    gpu.info.name, gpu.info.backend
                );
                let gm = GpuModel::new(gpu, &g, ctx, ngl).map_err(|e| e.to_string())?;
                if ngl == total_layers {
                    let mut eng = gm;
                    eprintln!(
                        "arch {} layers {} embd {} heads {} kv-heads {} ff {} ctx {}",
                        eng.cfg.arch,
                        eng.cfg.n_layer,
                        eng.cfg.n_embd,
                        eng.cfg.n_head,
                        eng.cfg.n_head_kv,
                        eng.cfg.n_ff,
                        eng.max_ctx
                    );
                    generate(&mut eng, &prompt_ids, &tok, &args)
                } else {
                    let cpu = Engine::new_with_ctx(&g, args.ctx.unwrap_or(usize::MAX)).map_err(|e| e.to_string())?;
                    eprintln!(
                        "arch {} layers {} ({} gpu + {} cpu) embd {} heads {} kv-heads {} ff {}",
                        cpu.cfg.arch,
                        cpu.cfg.n_layer,
                        ngl,
                        total_layers - ngl,
                        cpu.cfg.n_embd,
                        cpu.cfg.n_head,
                        cpu.cfg.n_head_kv,
                        cpu.cfg.n_ff,
                    );
                    let mut hy = Hybrid {
                        cpu,
                        gpu: gm,
                        ngl,
                    };
                    generate(&mut hy, &prompt_ids, &tok, &args)
                }
            } else if forge_core::model::Config::from_gguf(&g)
                .map_err(|e| e.to_string())?
                .is_qwen4exp()
            {
                let mut eng = Qwen4Engine::new_with_ctx(&g, args.ctx.unwrap_or(usize::MAX))
                    .map_err(|e| e.to_string())?;
                if std::env::var("FORGE_QWEN4_GPU").is_ok() {
                    match forge_cpu::gpu_mv::GpuMatvec::new() {
                        Ok(gpu) => {
                            eprintln!("qwen4: Vulkan matvec backend enabled");
                            *eng.gpu.borrow_mut() = Some(gpu);
                        }
                        Err(e) => eprintln!("qwen4: GPU unavailable ({e}), using CPU"),
                    }
                }
                eprintln!(
                    "arch {} layers {} embd {} hc {} experts {} ff-exp {:?} ctx {}",
                    eng.cfg.arch,
                    eng.cfg.n_layer,
                    eng.cfg.n_embd,
                    eng.cfg.hc_mult,
                    eng.cfg.n_expert,
                    eng.cfg.n_ff_exp.first().copied().unwrap_or(0),
                    eng.cfg.n_ctx
                );
                generate(&mut eng, &prompt_ids, &tok, &args)
            } else {
                let mut eng = Engine::new_with_ctx(&g, args.ctx.unwrap_or(usize::MAX)).map_err(|e| e.to_string())?;
                if let Some(c) = args.ctx {
                    eng.cfg.n_ctx = c.min(eng.cfg.n_ctx);
                }
                eprintln!(
                    "arch {} layers {} embd {} heads {} kv-heads {} ff {} ctx {}",
                    eng.cfg.arch,
                    eng.cfg.n_layer,
                    eng.cfg.n_embd,
                    eng.cfg.n_head,
                    eng.cfg.n_head_kv,
                    eng.cfg.n_ff,
                    eng.cfg.n_ctx
                );
                generate(&mut eng, &prompt_ids, &tok, &args)
            }
        }
        other => Err(format!("unknown command {other}")),
    }
}

trait Forward {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String>;
    /// Process all but the last token without logits, then the last one.
    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String>;
}

impl Forward for Engine<'_> {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.forward(token).map_err(|e| e.to_string())
    }
    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.forward(t).map_err(|e| e.to_string())?;
        }
        Ok(logits)
    }
}

impl Forward for Qwen4Engine<'_> {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.forward(token).map_err(|e| e.to_string())
    }
    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.forward(t).map_err(|e| e.to_string())?;
        }
        Ok(logits)
    }
}

impl Forward for GpuModel<'_> {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.forward(token).map_err(|e| e.to_string())
    }
    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.prefill(tokens).map_err(|e| e.to_string())
    }
}

/// Model split across the GPU (first layers) and the CPU (rest).
struct Hybrid<'a> {
    cpu: Engine<'a>,
    gpu: GpuModel<'a>,
    ngl: usize,
}

impl Forward for Hybrid<'_> {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let pos = self.cpu.pos;
        let n_layer = self.cpu.cfg.n_layer;
        let n_embd = self.cpu.cfg.n_embd;
        let mut x = vec![0f32; n_embd];
        self.cpu.embed(token, &mut x).map_err(|e| e.to_string())?;
        let mut x = self
            .gpu
            .forward_layers_from_cpu(&x, pos, self.ngl)
            .map_err(|e| e.to_string())?;
        self.cpu
            .run_layers(&mut x, self.ngl, n_layer, pos)
            .map_err(|e| e.to_string())?;
        let logits = self.cpu.final_logits(&x).map_err(|e| e.to_string())?;
        self.cpu.pos += 1;
        Ok(logits)
    }

    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.step(t)?;
        }
        Ok(logits)
    }
}

fn generate<F: Forward>(
    engine: &mut F,
    prompt_ids: &[u32],
    tok: &Tokenizer,
    args: &Args,
) -> Result<(), String> {
    let mut rng = Rng::new(args.seed);
    let mut pending: Vec<u8> = Vec::new();

    let t_prompt = Instant::now();
    let mut logits = if prompt_ids.is_empty() {
        engine.step(tok.bos.unwrap_or(0))?
    } else {
        engine.prompt(&prompt_ids)?
    };
    let prompt_time = t_prompt.elapsed();
    let n_prompt = prompt_ids.len().max(1);

    let t0 = Instant::now();
    let mut n_generated = 0usize;
    for _ in 0..args.n_predict {
        if std::env::var("FORGE_DEBUG").is_ok() {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for &i in idx.iter().take(5) {
                eprintln!(
                    "  top: id {i} {:?} logit {:.6}",
                    tok.decode(&[i as u32]),
                    logits[i]
                );
            }
        }
        let next = sample(&logits, args.temperature, args.top_k, args.top_p, &mut rng);
        if Some(next) == tok.eos {
            break;
        }
        pending.extend_from_slice(&tok.decode(&[next]));
        print_utf8(&mut pending);
        std::io::stdout().flush().ok();
        n_generated += 1;
        logits = match engine.step(next) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("\n{e}");
                break;
            }
        };
    }
    println!();
    let dt = t0.elapsed().as_secs_f32();
    eprintln!(
        "\nprompt: {} tokens in {:.2?} ({:.1} tok/s) | generate: {} tokens in {:.2}s = {:.2} tok/s",
        n_prompt,
        prompt_time,
        n_prompt as f32 / prompt_time.as_secs_f32().max(1e-6),
        n_generated,
        dt,
        n_generated as f32 / dt.max(1e-6)
    );
    Ok(())
}

/// Print as much valid UTF-8 as possible, keeping incomplete sequences.
fn print_utf8(pending: &mut Vec<u8>) {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                print!("{s}");
                pending.clear();
                return;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&pending[..valid]).unwrap();
                    print!("{s}");
                    pending.drain(..valid);
                }
                match e.error_len() {
                    Some(_) => {
                        // invalid byte sequence: replace one byte and retry
                        print!("\u{FFFD}");
                        pending.remove(0);
                    }
                    None => return, // incomplete tail: wait for more bytes
                }
            }
        }
    }
}
