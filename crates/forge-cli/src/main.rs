//! Command line interface for Forge.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use forge_core::gguf::{Gguf, MetaValue};
use forge_core::tokenizer::Tokenizer;
use forge_cpu::sampler::{sample, Rng};
use forge_cpu::Engine;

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
      --seed <n>       rng seed"
    );
}

fn main() -> ExitCode {
    match real_main() {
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
                    MetaValue::Array(a) => format!("[array of {}]", a.len()),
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
            let prompt = args.prompt.unwrap_or_default();
            let ids = tok.encode(&prompt);
            println!("{ids:?}");
            println!("{:?}", tok.decode_str(&ids));
            Ok(())
        }
        "run" => {
            let prompt = args.prompt.unwrap_or_default();
            let mut engine = Engine::new(&g).map_err(|e| e.to_string())?;
            if let Some(c) = args.ctx {
                engine.cfg.n_ctx = c.min(engine.cfg.n_ctx);
            }
            eprintln!(
                "arch {} layers {} embd {} heads {} kv-heads {} ff {} ctx {}",
                engine.cfg.arch,
                engine.cfg.n_layer,
                engine.cfg.n_embd,
                engine.cfg.n_head,
                engine.cfg.n_head_kv,
                engine.cfg.n_ff,
                engine.cfg.n_ctx
            );

            let prompt_ids = tok.encode(&prompt);
            print!("{prompt}");
            std::io::stdout().flush().ok();

            let mut rng = Rng::new(args.seed);
            let mut logits = Vec::new();
            let t0 = Instant::now();
            let mut n_generated = 0usize;
            let mut pending: Vec<u8> = Vec::new();

            for (i, &id) in prompt_ids.iter().enumerate() {
                logits = engine.forward(id).map_err(|e| e.to_string())?;
                if i + 1 == prompt_ids.len() {
                    break;
                }
            }
            if prompt_ids.is_empty() {
                let start = tok.bos.unwrap_or(0);
                logits = engine.forward(start).map_err(|e| e.to_string())?;
            }

            for _ in 0..args.n_predict {
                if std::env::var("FORGE_DEBUG").is_ok() {
                    let mut idx: Vec<usize> = (0..logits.len()).collect();
                    idx.sort_by(|&a, &b| {
                        logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    for &i in idx.iter().take(5) {
                        eprintln!("  top: id {i} {:?} logit {:.6}", tok.decode(&[i as u32]), logits[i]);
                    }
                }
                let next = sample(
                    &logits,
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    &mut rng,
                );
                if Some(next) == tok.eos {
                    break;
                }
                if std::env::var("FORGE_DEBUG").is_ok() {
                    eprintln!("id {next} -> {:?}", tok.decode(&[next]));
                }
                pending.extend_from_slice(&tok.decode(&[next]));
                print_utf8(&mut pending);
                std::io::stdout().flush().ok();
                n_generated += 1;
                logits = match engine.forward(next) {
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
                "\n{} tokens in {:.2}s = {:.2} tok/s",
                n_generated,
                dt,
                n_generated as f32 / dt.max(1e-6)
            );
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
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
