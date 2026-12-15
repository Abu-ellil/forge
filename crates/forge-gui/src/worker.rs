//! Background inference worker and its message protocol.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

use forge_core::gguf::Gguf;
use forge_core::tokenizer::Tokenizer;
use forge_cpu::sampler::{sample, Rng};
use forge_cpu::{Engine, Qwen4Engine};
use forge_vk::context::Gpu;
use forge_vk::gpu_model::GpuModel;

pub enum Command {
    Load {
        path: String,
        backend: Backend,
        ngl: usize,
        ctx: usize,
    },
    Send {
        text: String,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    },
    Stop,
    Unload,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Cpu,
    Gpu,
}

pub enum Event {
    Status(String),
    Loaded { info: String },
    Token(String),
    Done { stats: String },
    Error(String),
}

pub struct Worker {
    pub cmd_tx: std::sync::mpsc::Sender<Command>,
    pub evt_rx: Receiver<Event>,
}

impl Worker {
    pub fn spawn() -> Worker {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let (evt_tx, evt_rx) = std::sync::mpsc::channel();
        let stopping = Arc::new(AtomicBool::new(false));
        let stop_flag = stopping.clone();
        std::thread::Builder::new()
            .name("forge-inference".into())
            .spawn(move || run(cmd_rx, evt_tx, stop_flag))
            .expect("spawn inference thread");
        Worker { cmd_tx, evt_rx }
    }
}

/// Common interface over the four engine variants.
trait EngineApi {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String>;
    fn prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String>;
    fn description(&self) -> String;
}

macro_rules! impl_engine_api {
    ($t:ty) => {
        impl EngineApi for $t {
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
            fn description(&self) -> String {
                format!(
                    "{} · {} layers · {} embd · {} heads · {} ctx",
                    self.cfg.arch,
                    self.cfg.n_layer,
                    self.cfg.n_embd,
                    self.cfg.n_head,
                    self.cfg.n_ctx
                )
            }
        }
    };
}

impl_engine_api!(Engine<'static>);
impl_engine_api!(Qwen4Engine<'static>);
impl_engine_api!(GpuModel<'static>);

/// GPU/CPU layer split for llama-family models.
struct Hybrid<'a> {
    cpu: Engine<'a>,
    gpu: GpuModel<'a>,
    ngl: usize,
}

impl EngineApi for Hybrid<'_> {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let pos = self.cpu.pos;
        let n_layer = self.cpu.cfg.n_layer;
        let mut x = vec![0f32; self.cpu.cfg.n_embd];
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
    fn description(&self) -> String {
        format!(
            "{} · {} layers ({} GPU + {} CPU) · hybrid",
            self.cpu.cfg.arch,
            self.cpu.cfg.n_layer,
            self.ngl,
            self.cpu.cfg.n_layer - self.ngl
        )
    }
}

struct Loaded {
    engine: Box<dyn EngineApi + Send>,
    tok: Tokenizer,
    eos: Option<u32>,
    arch: String,
}

fn format_prompt(arch: &str, text: &str) -> String {
    if arch.contains("qwen") {
        format!(
            "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        )
    } else if arch.contains("llama") {
        format!("<|start_header_id|>user<|end_header_id|>\n\n{text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    } else {
        text.to_string()
    }
}

fn run(rx: Receiver<Command>, tx: Sender<Event>, stopping: Arc<AtomicBool>) {
    let mut loaded: Option<Loaded> = None;

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Load {
                path,
                backend,
                ngl,
                ctx,
            } => {
                loaded = None;
                let _ = tx.send(Event::Status("Loading GGUF…".into()));
                match load(&path, backend, ngl, ctx) {
                    Ok(l) => {
                        let info = l.engine.description();
                        loaded = Some(l);
                        let _ = tx.send(Event::Loaded { info });
                    }
                    Err(e) => {
                        let _ = tx.send(Event::Error(e));
                    }
                }
            }
            Command::Unload => {
                loaded = None;
                let _ = tx.send(Event::Status("Model unloaded".into()));
            }
            Command::Stop => stopping.store(true, Ordering::SeqCst),
            Command::Send {
                text,
                temperature: temp,
                top_k: k,
                top_p: p,
            } => {
                let Some(l) = loaded.as_mut() else {
                    let _ = tx.send(Event::Error("Load a model first".into()));
                    continue;
                };
                stopping.store(false, Ordering::SeqCst);
                let prompt = format_prompt(&l.arch, &text);
                let ids = l.tok.encode(&prompt);
                if ids.is_empty() {
                    let _ = tx.send(Event::Error("Empty prompt".into()));
                    continue;
                }
                let t0 = std::time::Instant::now();
                let logits = match l.engine.prompt(&ids) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Event::Error(e));
                        continue;
                    }
                };
                let prompt_time = t0.elapsed();
                let t1 = std::time::Instant::now();
                let mut rng = Rng::new(0x5eed);
                let mut n = 0usize;
                let mut pending: Vec<u8> = Vec::new();
                let mut logits = logits;
                loop {
                    if stopping.load(Ordering::SeqCst) {
                        break;
                    }
                    let next = sample(&logits, temp, k, p, &mut rng);
                    if Some(next) == l.eos {
                        break;
                    }
                    let bytes = l.tok.decode(&[next]);
                    pending.extend_from_slice(&bytes);
                    if let Some(s) = decode_utf8(&mut pending) {
                        let _ = tx.send(Event::Token(s));
                    }
                    n += 1;
                    if n >= 256 {
                        break;
                    }
                    logits = match l.engine.step(next) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = tx.send(Event::Error(e));
                            break;
                        }
                    };
                }
                if !pending.is_empty() {
                    let s = String::from_utf8_lossy(&pending).into_owned();
                    let _ = tx.send(Event::Token(s));
                }
                let dt = t1.elapsed().as_secs_f32();
                let _ = tx.send(Event::Done {
                    stats: format!(
                        "{} tokens in {:.2}s = {:.1} tok/s · prompt {} in {:.2?}",
                        n,
                        dt,
                        n as f32 / dt.max(1e-6),
                        ids.len(),
                        prompt_time
                    ),
                });
            }
        }
    }
}

/// Print the longest valid UTF-8 prefix; keep an incomplete tail.
fn decode_utf8(pending: &mut Vec<u8>) -> Option<String> {
    match std::str::from_utf8(pending) {
        Ok(s) => {
            let out = s.to_string();
            pending.clear();
            Some(out)
        }
        Err(e) => {
            let valid = e.valid_up_to();
            if valid == 0 {
                None
            } else {
                let s = std::str::from_utf8(&pending[..valid]).unwrap().to_string();
                pending.drain(..valid);
                Some(s)
            }
        }
    }
}

fn load(path: &str, backend: Backend, ngl: usize, ctx: usize) -> Result<Loaded, String> {
    let g = Gguf::open(path).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&g).map_err(|e| e.to_string())?;
    let cfg = forge_core::model::Config::from_gguf(&g).map_err(|e| e.to_string())?;
    let arch = cfg.arch.clone();
    let eos = tok.eos;

    // Inference engines borrow the GGUF for their lifetime; leak one copy per
    // loaded model so the trait object can be `'static`.
    let g: &'static Gguf = Box::leak(Box::new(g));

    let engine: Box<dyn EngineApi + Send> = if cfg.is_qwen4exp() {
        if backend == Backend::Gpu {
            return Err("Qwen4 runs on CPU only for now".into());
        }
        Box::new(Qwen4Engine::new_with_ctx(g, ctx).map_err(|e| e.to_string())?)
    } else {
        match backend {
            Backend::Gpu => Box::new(
                GpuModel::new(Gpu::new()?, g, ctx, usize::MAX).map_err(|e| e.to_string())?,
            ),
            Backend::Cpu => Box::new(
                Engine::new_with_ctx(g, ctx).map_err(|e| e.to_string())?,
            ),
            Backend::Auto => {
                if ngl > 0 && ngl < cfg.n_layer {
                    let gpu = GpuModel::new(Gpu::new()?, g, ctx, ngl).map_err(|e| e.to_string())?;
                    let cpu = Engine::new_with_ctx(g, ctx).map_err(|e| e.to_string())?;
                    Box::new(Hybrid { cpu, gpu, ngl })
                } else if ngl >= cfg.n_layer {
                    Box::new(
                        GpuModel::new(Gpu::new()?, g, ctx, ngl).map_err(|e| e.to_string())?,
                    )
                } else {
                    Box::new(Engine::new_with_ctx(g, ctx).map_err(|e| e.to_string())?)
                }
            }
        }
    };

    Ok(Loaded {
        engine,
        tok,
        eos,
        arch,
    })
}
