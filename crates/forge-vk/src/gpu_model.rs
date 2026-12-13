//! Full transformer forward pass on the GPU (Vulkan via wgpu).
//!
//! All weights stay quantized in VRAM storage buffers; each token is encoded
//! as a single submission with one compute pass per kernel.

use std::collections::HashMap;

use forge_core::gguf::Gguf;
use forge_core::model::{Config, TensorMap};
use forge_core::quant::{dequantize, GgmlType};
use forge_core::{Error, Result};

use crate::context::Gpu;
use crate::kernel::{bb, Kernel, Recorder};
use crate::matvec::Matvec;

/// The attention shader keeps the score row in workgroup memory.
pub const MAX_CTX_GPU: usize = 4096;

struct Kernels {
    rmsnorm: Kernel,
    rope: Kernel,
    attention: Kernel,
    silu_mul: Kernel,
    add: Kernel,
}

struct Layer {
    attn_norm: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    q_w: wgpu::Buffer,
    q_b: Option<wgpu::Buffer>,
    k_w: wgpu::Buffer,
    k_b: Option<wgpu::Buffer>,
    v_w: wgpu::Buffer,
    v_b: Option<wgpu::Buffer>,
    o_w: wgpu::Buffer,
    gate_w: wgpu::Buffer,
    up_w: wgpu::Buffer,
    down_w: wgpu::Buffer,
    q_ty: GgmlType,
    k_ty: GgmlType,
    v_ty: GgmlType,
    o_ty: GgmlType,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    k_cache: wgpu::Buffer,
    v_cache: wgpu::Buffer,
}

pub struct GpuModel<'a> {
    pub gpu: Gpu,
    pub g: &'a Gguf,
    pub cfg: Config,
    pub tm: TensorMap<'a>,
    pub max_ctx: usize,
    pub pos: usize,
    /// Tokens processed together during prefill.
    pub batch: usize,

    layers: Vec<Layer>,
    output_norm: wgpu::Buffer,
    output: wgpu::Buffer,
    output_ty: GgmlType,
    has_output: bool,

    x: wgpu::Buffer,
    xb: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    logits: wgpu::Buffer,

    kernels: Kernels,
    matvecs: HashMap<(u32, bool, bool), Matvec>,
    dummy_bias: wgpu::Buffer,
}

fn pad4(mut v: Vec<u8>) -> Vec<u8> {
    while v.len() % 4 != 0 {
        v.push(0);
    }
    v
}

impl<'a> GpuModel<'a> {
    pub fn new(gpu: Gpu, g: &'a Gguf, max_ctx: usize, n_gpu_layers: usize) -> Result<GpuModel<'a>> {
        let cfg = Config::from_gguf(g)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).min(MAX_CTX_GPU);
        let tm = TensorMap::new(g);
        if tm.get("blk.0.ffn_gate_inp.weight").is_some() {
            return Err(Error::Unsupported(
                "MoE models are not supported on the GPU backend yet; run without --gpu".into(),
            ));
        }

        let debug = std::env::var("FORGE_DEBUG").is_ok();
        let uploaded = std::cell::Cell::new(0u64);
        let last_flush = std::cell::Cell::new(0u64);
        let upload = |name: &str| -> Result<wgpu::Buffer> {
            let ti = tm.require(name)?;
            uploaded.set(uploaded.get() + ti.nbytes());
            if debug {
                eprintln!(
                    "upload {name} {} {} bytes (total {})",
                    ti.ty.name(),
                    ti.nbytes(),
                    uploaded.get()
                );
            }
            let buf = gpu.storage_buffer_bytes(&pad4(g.tensor_data(ti).to_vec()), name);
            // Flush the upload staging belt regularly so it does not pile up
            // alongside the real buffers in device memory.
            if uploaded.get() - last_flush.get() > 64 * 1024 * 1024 {
                gpu.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
                last_flush.set(uploaded.get());
            }
            Ok(buf)
        };
        let upload_opt = |name: &str| -> Result<Option<wgpu::Buffer>> {
            match tm.get(name) {
                Some(ti) => Ok(Some(
                    gpu.storage_buffer_bytes(&pad4(g.tensor_data(ti).to_vec()), name),
                )),
                None => Ok(None),
            }
        };
        let ty_of = |name: &str| -> Result<GgmlType> { Ok(tm.require(name)?.ty) };

        let n_embd = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        let n_vocab = cfg.n_vocab;
        let n_ff = cfg.n_ff;

        let mut matvecs: HashMap<(u32, bool, bool), Matvec> = HashMap::new();
        let mut ensure_mv = |gpu: &Gpu, ty: GgmlType, bias: bool, acc: bool| -> Result<()> {
            if !matvecs.contains_key(&(ty.id(), bias, acc)) {
                let mv = Matvec::new(gpu, ty, bias, acc)
                    .ok_or_else(|| Error::Unsupported(format!("gpu matvec for {}", ty.name())))?;
                matvecs.insert((ty.id(), bias, acc), mv);
            }
            Ok(())
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer.min(n_gpu_layers) {
            let p = |s: &str| format!("blk.{l}.{s}");
            let q_w = upload(&p("attn_q.weight"))?;
            let k_w = upload(&p("attn_k.weight"))?;
            let v_w = upload(&p("attn_v.weight"))?;
            let o_w = upload(&p("attn_output.weight"))?;
            let gate_w = upload(&p("ffn_gate.weight"))?;
            let up_w = upload(&p("ffn_up.weight"))?;
            let down_w = upload(&p("ffn_down.weight"))?;
            let attn_norm = upload(&p("attn_norm.weight"))?;
            let ffn_norm = upload(&p("ffn_norm.weight"))?;

            let q_ty = ty_of(&p("attn_q.weight"))?;
            let k_ty = ty_of(&p("attn_k.weight"))?;
            let v_ty = ty_of(&p("attn_v.weight"))?;
            let o_ty = ty_of(&p("attn_output.weight"))?;
            let gate_ty = ty_of(&p("ffn_gate.weight"))?;
            let up_ty = ty_of(&p("ffn_up.weight"))?;
            let down_ty = ty_of(&p("ffn_down.weight"))?;
            for ty in [q_ty, k_ty, v_ty, o_ty, gate_ty, up_ty, down_ty] {
                ensure_mv(&gpu, ty, false, false)?;
                ensure_mv(&gpu, ty, true, false)?;
                ensure_mv(&gpu, ty, false, true)?;
            }

            layers.push(Layer {
                attn_norm,
                ffn_norm,
                q_w,
                q_b: upload_opt(&p("attn_q.bias"))?,
                k_w,
                k_b: upload_opt(&p("attn_k.bias"))?,
                v_w,
                v_b: upload_opt(&p("attn_v.bias"))?,
                o_w,
                gate_w,
                up_w,
                down_w,
                q_ty,
                k_ty,
                v_ty,
                o_ty,
                gate_ty,
                up_ty,
                down_ty,
                k_cache: gpu.empty_buffer((max_ctx * kv_dim * 4) as u64, "k_cache"),
                v_cache: gpu.empty_buffer((max_ctx * kv_dim * 4) as u64, "v_cache"),
            });
        }

        let full_gpu = n_gpu_layers >= cfg.n_layer;
        let output_norm = upload("output_norm.weight")?;
        let has_output = full_gpu && tm.get("output.weight").is_some();
        let output = if !full_gpu {
            // the output projection runs on the CPU in split mode
            gpu.empty_buffer(4, "unused_output")
        } else if has_output {
            upload("output.weight")?
        } else {
            // tied embeddings: reuse the embedding matrix
            gpu.storage_buffer_bytes(&pad4(g.tensor_data(tm.require("token_embd.weight")?).to_vec()), "tied_output")
        };
        let output_ty = if !full_gpu {
            GgmlType::F32
        } else if has_output {
            ty_of("output.weight")?
        } else {
            ty_of("token_embd.weight")?
        };
        ensure_mv(&gpu, ty_of("token_embd.weight")?, false, false)?;
        ensure_mv(&gpu, output_ty, false, false)?;

        let f32buf = |gpu: &Gpu, n: usize, label: &str| gpu.empty_buffer((n * 4) as u64, label);

        let k = |label: &str, file: &str| -> Kernel {
            Kernel::new(&gpu, label, file, "main")
        };
        let kernels = Kernels {
            rmsnorm: k("rmsnorm", include_str!("../shaders/rmsnorm.wgsl")),
            rope: k("rope", include_str!("../shaders/rope.wgsl")),
            attention: k("attention", include_str!("../shaders/attention.wgsl")),
            silu_mul: k("silu_mul", include_str!("../shaders/silu_mul.wgsl")),
            add: k("add", include_str!("../shaders/add.wgsl")),
        };

        let q_dim = cfg.n_head * hd;
        let batch = std::env::var("FORGE_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16usize);
        let x = f32buf(&gpu, n_embd * batch, "x");
        let xb = f32buf(&gpu, n_embd * batch, "xb");
        let q = f32buf(&gpu, q_dim * batch, "q");
        let kk = f32buf(&gpu, kv_dim * batch, "k");
        let vv = f32buf(&gpu, kv_dim * batch, "v");
        let attn = f32buf(&gpu, q_dim * batch, "attn");
        let gate = f32buf(&gpu, n_ff * batch, "gate");
        let up = f32buf(&gpu, n_ff * batch, "up");
        let logits = f32buf(&gpu, n_vocab, "logits");
        let dummy_bias = gpu.storage_buffer(&vec![0f32; n_embd], "dummy_bias");

        Ok(GpuModel {
            gpu,
            g,
            cfg,
            tm,
            max_ctx,
            pos: 0,
            batch,
            layers,
            output_norm,
            output,
            output_ty,
            has_output,
            x,
            xb,
            q,
            k: kk,
            v: vv,
            attn,
            gate,
            up,
            logits,
            kernels,
            matvecs,
            dummy_bias,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    fn mv(&self, ty: GgmlType, bias: bool, acc: bool) -> &Matvec {
        self.matvecs
            .get(&(ty.id(), bias, acc))
            .expect("matvec variant")
    }

    /// Run one token; returns the vocabulary logits.
    /// Run one token; returns the vocabulary logits.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        self.run_batch(&[token], true)
    }

    /// Run one token without reading the logits back.
    pub fn forward_no_logits(&mut self, token: u32) -> Result<()> {
        self.run_batch(&[token], false).map(|_| ())
    }

    /// Process a prompt (many tokens) in one go; returns the logits of the
    /// last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run_batch(tokens, true)
    }

    fn run_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(Error::Format("context length exceeded".into()));
        }
        let n = tokens.len();
        let mut last = Vec::new();
        let batch = self.batch;
        for (ci, chunk) in tokens.chunks(batch).enumerate() {
            let base = self.pos;
            let last_chunk = (ci + 1) * batch >= n;
            self.encode_batch(chunk.len(), base, 0..self.layers.len(), Some(chunk), last_chunk && want_logits)?;
            self.pos += chunk.len();
            if last_chunk && want_logits {
                let raw = self
                    .gpu
                    .read_buffer(&self.logits, (self.cfg.n_vocab * 4) as u64);
                last = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
            }
        }
        Ok(last)
    }

    /// Run the first `n_layers` GPU layers starting from an activation
    /// vector produced on the CPU; returns the activation after those layers.
    pub fn forward_layers_from_cpu(
        &mut self,
        x: &[f32],
        base_pos: usize,
        n_layers: usize,
    ) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd;
        self.gpu
            .queue
            .write_buffer(&self.x, 0, bytemuck::cast_slice(x));
        self.encode_batch(1, base_pos, 0..n_layers, None, false)?;
        let raw = self.gpu.read_buffer(&self.x, (n_embd * 4) as u64);
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Encode all operations for a batch of tokens. Tokens of the batch are
    /// independent for every matvec, so their dispatches share compute passes
    /// and pipeline on the GPU.
    fn encode_batch(
        &self,
        nb: usize,
        base_pos: usize,
        layers: std::ops::Range<usize>,
        embed: Option<&[u32]>,
        want_logits: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let xdim = cfg.n_head * hd;
        let xo = |m: usize, width: usize| (m * width * 4) as u64;

        // embedding rows: one dequantized row per token (cheap, on the CPU)
        if let Some(tokens) = embed {
            let ti = self.tm.require("token_embd.weight")?;
            let row_bytes = ti.ty.nbytes(n_embd);
            let data = self.g.tensor_data(ti);
            let mut emb = vec![0f32; n_embd];
            for (m, &token) in tokens.iter().enumerate() {
                let start = token as usize * row_bytes;
                if start + row_bytes > data.len() {
                    return Err(Error::Format(format!("token {token} out of range")));
                }
                dequantize(ti.ty, &data[start..start + row_bytes], &mut emb)?;
                self.gpu
                    .queue
                    .write_buffer(&self.x, xo(m, n_embd), bytemuck::cast_slice(&emb));
            }
        }

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct NormP {
            n: u32,
            eps: f32,
        }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct RopeP {
            n_heads: u32,
            head_dim: u32,
            pos: u32,
            freq_base: f32,
        }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct AttnP {
            n_head: u32,
            n_head_kv: u32,
            head_dim: u32,
            kv_dim: u32,
            pos: u32,
            _pad1: u32,
            _pad2: u32,
            _pad3: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct N {
            n: u32,
        }

        let norm_params = NormP {
            n: n_embd as u32,
            eps: cfg.rms_eps,
        };
        let half = (hd / 2) as u32;
        let gq = (cfg.n_head as u32 * half).div_ceil(256);
        let gk = (cfg.n_head_kv as u32 * half).div_ceil(256);

        let mut rec = Recorder::new(&self.gpu);

        for layer in self.layers[layers].iter() {
            let q_bias = layer.q_b.as_ref().unwrap_or(&self.dummy_bias);
            let k_bias = layer.k_b.as_ref().unwrap_or(&self.dummy_bias);
            let v_bias = layer.v_b.as_ref().unwrap_or(&self.dummy_bias);

            // ---- attention norm (all tokens) ----
            rec.group(|pg| {
                for m in 0..nb {
                    let bg = self.kernels.rmsnorm.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&norm_params),
                        &[
                            bb(&self.x, xo(m, n_embd), None),
                            bb(&layer.attn_norm, 0, None),
                            bb(&self.xb, xo(m, n_embd), None),
                        ],
                    );
                    pg.dispatch(&self.kernels.rmsnorm, &bg, (1, 1, 1));
                }
            });

            // ---- qkv (all tokens, 3*nb dispatches pipelined) ----
            rec.group(|pg| {
                for m in 0..nb {
                    self.mv(layer.q_ty, true, false).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.q_ty, true, false, &layer.q_w,
                            &self.xb, xo(m, n_embd), &self.q, xo(m, xdim),
                            q_bias, n_embd as u32, xdim as u32,
                        ),
                    );
                    self.mv(layer.k_ty, true, false).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.k_ty, true, false, &layer.k_w,
                            &self.xb, xo(m, n_embd), &self.k, xo(m, kv_dim),
                            k_bias, n_embd as u32, kv_dim as u32,
                        ),
                    );
                    self.mv(layer.v_ty, true, false).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.v_ty, true, false, &layer.v_w,
                            &self.xb, xo(m, n_embd), &self.v, xo(m, kv_dim),
                            v_bias, n_embd as u32, kv_dim as u32,
                        ),
                    );
                }
            });

            // ---- rope (all tokens) ----
            rec.group(|pg| {
                for m in 0..nb {
                    let pos = (base_pos + m) as u32;
                    let rp_q = RopeP {
                        n_heads: cfg.n_head as u32,
                        head_dim: hd as u32,
                        pos,
                        freq_base: cfg.rope_theta,
                    };
                    let rp_k = RopeP {
                        n_heads: cfg.n_head_kv as u32,
                        ..rp_q
                    };
                    let bq = self.kernels.rope.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&rp_q),
                        &[bb(&self.q, xo(m, xdim), None)],
                    );
                    let bk = self.kernels.rope.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&rp_k),
                        &[bb(&self.k, xo(m, kv_dim), None)],
                    );
                    pg.dispatch(&self.kernels.rope, &bq, (gq, 1, 1));
                    pg.dispatch(&self.kernels.rope, &bk, (gk, 1, 1));
                }
            });

            // ---- KV cache ----
            for m in 0..nb {
                let off = ((base_pos + m) * kv_dim * 4) as u64;
                let sz = (kv_dim * 4) as u64;
                rec.copy(&self.k, xo(m, kv_dim), &layer.k_cache, off, sz);
                rec.copy(&self.v, xo(m, kv_dim), &layer.v_cache, off, sz);
            }

            // ---- attention (all tokens) ----
            rec.group(|pg| {
                for m in 0..nb {
                    let ap = AttnP {
                        n_head: cfg.n_head as u32,
                        n_head_kv: cfg.n_head_kv as u32,
                        head_dim: hd as u32,
                        kv_dim: kv_dim as u32,
                        pos: (base_pos + m) as u32,
                        _pad1: 0,
                        _pad2: 0,
                        _pad3: 0,
                    };
                    let bg = self.kernels.attention.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&ap),
                        &[
                            bb(&self.q, xo(m, xdim), None),
                            bb(&layer.k_cache, 0, None),
                            bb(&layer.v_cache, 0, None),
                            bb(&self.attn, xo(m, xdim), None),
                        ],
                    );
                    pg.dispatch(&self.kernels.attention, &bg, (cfg.n_head as u32, 1, 1));
                }
            });

            // ---- attention output projection + residual (all tokens) ----
            rec.group(|pg| {
                for m in 0..nb {
                    self.mv(layer.o_ty, false, true).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.o_ty, false, true, &layer.o_w,
                            &self.attn, xo(m, xdim), &self.x, xo(m, n_embd),
                            &self.dummy_bias, xdim as u32, n_embd as u32,
                        ),
                    );
                }
            });

            // ---- ffn norm ----
            rec.group(|pg| {
                for m in 0..nb {
                    let bg = self.kernels.rmsnorm.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&norm_params),
                        &[
                            bb(&self.x, xo(m, n_embd), None),
                            bb(&layer.ffn_norm, 0, None),
                            bb(&self.xb, xo(m, n_embd), None),
                        ],
                    );
                    pg.dispatch(&self.kernels.rmsnorm, &bg, (1, 1, 1));
                }
            });

            // ---- gate + up ----
            rec.group(|pg| {
                for m in 0..nb {
                    self.mv(layer.gate_ty, false, false).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.gate_ty, false, false, &layer.gate_w,
                            &self.xb, xo(m, n_embd), &self.gate, xo(m, n_ff),
                            &self.dummy_bias, n_embd as u32, n_ff as u32,
                        ),
                    );
                    self.mv(layer.up_ty, false, false).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.up_ty, false, false, &layer.up_w,
                            &self.xb, xo(m, n_embd), &self.up, xo(m, n_ff),
                            &self.dummy_bias, n_embd as u32, n_ff as u32,
                        ),
                    );
                }
            });

            // ---- silu * up ----
            rec.group(|pg| {
                let np = N { n: n_ff as u32 };
                for m in 0..nb {
                    let bg = self.kernels.silu_mul.prepare_bufs(
                        &self.gpu,
                        bytemuck::bytes_of(&np),
                        &[
                            bb(&self.gate, xo(m, n_ff), None),
                            bb(&self.up, xo(m, n_ff), None),
                        ],
                    );
                    pg.dispatch(&self.kernels.silu_mul, &bg, ((n_ff as u32).div_ceil(256), 1, 1));
                }
            });

            // ---- ffn down + residual ----
            rec.group(|pg| {
                for m in 0..nb {
                    self.mv(layer.down_ty, false, true).dispatch(
                        pg,
                        &self.mv_bind(
                            layer.down_ty, false, true, &layer.down_w,
                            &self.gate, xo(m, n_ff), &self.x, xo(m, n_embd),
                            &self.dummy_bias, n_ff as u32, n_embd as u32,
                        ),
                    );
                }
            });
        }

        // ---- final norm + output projection (last token only) ----
        if want_logits {
            let m = nb - 1;
            let bg = self.kernels.rmsnorm.prepare_bufs(
                &self.gpu,
                bytemuck::bytes_of(&norm_params),
                &[
                    bb(&self.x, xo(m, n_embd), None),
                    bb(&self.output_norm, 0, None),
                    bb(&self.xb, xo(m, n_embd), None),
                ],
            );
            rec.group(|pg| pg.dispatch(&self.kernels.rmsnorm, &bg, (1, 1, 1)));
            let b = self.mv(self.output_ty, false, false).bind_at(
                &self.gpu,
                &self.output,
                bb(&self.xb, xo(m, n_embd), None),
                bb(&self.logits, 0, None),
                &self.dummy_bias,
                n_embd as u32,
                cfg.n_vocab as u32,
            );
            rec.group(|pg| {
                self.mv(self.output_ty, false, false).dispatch(pg, &b);
            });
        }

        rec.submit();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mv_bind(
        &self,
        ty: GgmlType,
        bias: bool,
        acc: bool,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        xo: u64,
        y: &wgpu::Buffer,
        yo: u64,
        bias_buf: &wgpu::Buffer,
        n_in: u32,
        n_out: u32,
    ) -> crate::matvec::MatvecBinding {
        self.mv(ty, bias, acc).bind_at(
            &self.gpu,
            w,
            bb(x, xo, None),
            bb(y, yo, None),
            bias_buf,
            n_in,
            n_out,
        )
    }

    /// Number of layers whose weights live on the GPU.
    pub fn gpu_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn has_output(&self) -> bool {
        self.has_output
    }
}
