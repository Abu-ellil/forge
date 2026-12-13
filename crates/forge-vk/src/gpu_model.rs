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
use crate::kernel::{Kernel, Recorder};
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
    proj: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    down: wgpu::Buffer,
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
    pub fn new(gpu: Gpu, g: &'a Gguf, max_ctx: usize) -> Result<GpuModel<'a>> {
        let cfg = Config::from_gguf(g)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).min(MAX_CTX_GPU);
        let tm = TensorMap::new(g);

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
        for l in 0..cfg.n_layer {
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

        let output_norm = upload("output_norm.weight")?;
        let has_output = tm.get("output.weight").is_some();
        let output = if has_output {
            upload("output.weight")?
        } else {
            // tied embeddings: reuse the embedding matrix
            gpu.storage_buffer_bytes(&pad4(g.tensor_data(tm.require("token_embd.weight")?).to_vec()), "tied_output")
        };
        let output_ty = if has_output {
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
        let x = f32buf(&gpu, n_embd, "x");
        let xb = f32buf(&gpu, n_embd, "xb");
        let q = f32buf(&gpu, q_dim, "q");
        let kk = f32buf(&gpu, kv_dim, "k");
        let vv = f32buf(&gpu, kv_dim, "v");
        let attn = f32buf(&gpu, q_dim, "attn");
        let proj = f32buf(&gpu, n_embd, "proj");
        let gate = f32buf(&gpu, n_ff, "gate");
        let up = f32buf(&gpu, n_ff, "up");
        let down = f32buf(&gpu, n_embd, "down");
        let logits = f32buf(&gpu, n_vocab, "logits");
        let dummy_bias = gpu.storage_buffer(&vec![0f32; n_embd], "dummy_bias");

        Ok(GpuModel {
            gpu,
            g,
            cfg,
            tm,
            max_ctx,
            pos: 0,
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
            proj,
            gate,
            up,
            down,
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
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        self.run_token(token, true)
    }

    /// Run one token without reading the logits back (prompt processing).
    pub fn forward_no_logits(&mut self, token: u32) -> Result<()> {
        self.run_token(token, false).map(|_| ())
    }

    fn run_token(&mut self, token: u32, read_logits: bool) -> Result<Vec<f32>> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err(Error::Format("context length exceeded".into()));
        }
        let sub = self.encode_token(token, pos)?;
        let _ = sub;
        self.pos += 1;

        if !read_logits {
            return Ok(Vec::new());
        }
        let raw = self.gpu.read_buffer(&self.logits, (self.cfg.n_vocab * 4) as u64);
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn encode_token(&self, token: u32, pos: usize) -> Result<Option<wgpu::SubmissionIndex>> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let kv_dim = cfg.kv_dim();

        // embedding row (CPU dequant + upload: a single row, negligible)
        let ti = self.tm.require("token_embd.weight")?;
        let row_bytes = ti.ty.nbytes(cfg.n_embd);
        let data = self.g.tensor_data(ti);
        let start = token as usize * row_bytes;
        if start + row_bytes > data.len() {
            return Err(Error::Format(format!("token {token} out of range")));
        }
        let mut emb = vec![0f32; cfg.n_embd];
        dequantize(ti.ty, &data[start..start + row_bytes], &mut emb)?;
        self.gpu
            .queue
            .write_buffer(&self.x, 0, bytemuck::cast_slice(&emb));

        let mut rec = Recorder::new(&self.gpu);

        for (l, layer) in self.layers.iter().enumerate() {
            let _ = l;
            // ---- attention ----
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct NormP {
                n: u32,
                eps: f32,
            }
            self.kernels.rmsnorm.encode(
                &mut rec,
                bytemuck::bytes_of(&NormP {
                    n: cfg.n_embd as u32,
                    eps: cfg.rms_eps,
                }),
                &[&self.x, &layer.attn_norm, &self.xb],
                (1, 1, 1),
            );

            let q_bias = layer.q_b.as_ref().unwrap_or(&self.dummy_bias);
            let k_bias = layer.k_b.as_ref().unwrap_or(&self.dummy_bias);
            let v_bias = layer.v_b.as_ref().unwrap_or(&self.dummy_bias);
            let q_bind = self.mv(layer.q_ty, true, false).bind(
                &self.gpu,
                &layer.q_w,
                &self.xb,
                &self.q,
                q_bias,
                cfg.n_embd as u32,
                (cfg.n_head * hd) as u32,
            );
            let k_bind = self.mv(layer.k_ty, true, false).bind(
                &self.gpu,
                &layer.k_w,
                &self.xb,
                &self.k,
                k_bias,
                cfg.n_embd as u32,
                kv_dim as u32,
            );
            let v_bind = self.mv(layer.v_ty, true, false).bind(
                &self.gpu,
                &layer.v_w,
                &self.xb,
                &self.v,
                v_bias,
                cfg.n_embd as u32,
                kv_dim as u32,
            );
            rec.group(|pg| {
                self.mv(layer.q_ty, true, false).dispatch(pg, &q_bind);
                self.mv(layer.k_ty, true, false).dispatch(pg, &k_bind);
                self.mv(layer.v_ty, true, false).dispatch(pg, &v_bind);
            });

            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct RopeP {
                n_heads: u32,
                head_dim: u32,
                pos: u32,
                freq_base: f32,
            }
            let half = (hd / 2) as u32;
            let rp_q = RopeP {
                n_heads: cfg.n_head as u32,
                head_dim: hd as u32,
                pos: pos as u32,
                freq_base: cfg.rope_theta,
            };
            let rp_k = RopeP {
                n_heads: cfg.n_head_kv as u32,
                ..rp_q
            };
            let q_rope =
                self.kernels
                    .rope
                    .prepare(&self.gpu, bytemuck::bytes_of(&rp_q), &[&self.q]);
            let k_rope =
                self.kernels
                    .rope
                    .prepare(&self.gpu, bytemuck::bytes_of(&rp_k), &[&self.k]);
            let gq = (cfg.n_head as u32 * half).div_ceil(256);
            let gk = (cfg.n_head_kv as u32 * half).div_ceil(256);
            rec.group(|pg| {
                pg.dispatch(&self.kernels.rope, &q_rope, (gq, 1, 1));
                pg.dispatch(&self.kernels.rope, &k_rope, (gk, 1, 1));
            });

            rec.copy(&self.k, 0, &layer.k_cache, (pos * kv_dim * 4) as u64, (kv_dim * 4) as u64);
            rec.copy(&self.v, 0, &layer.v_cache, (pos * kv_dim * 4) as u64, (kv_dim * 4) as u64);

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
            self.kernels.attention.encode(
                &mut rec,
                bytemuck::bytes_of(&AttnP {
                    n_head: cfg.n_head as u32,
                    n_head_kv: cfg.n_head_kv as u32,
                    head_dim: hd as u32,
                    kv_dim: kv_dim as u32,
                    pos: pos as u32,
                    _pad1: 0,
                    _pad2: 0,
                    _pad3: 0,
                }),
                &[&self.q, &layer.k_cache, &layer.v_cache, &self.attn],
                (cfg.n_head as u32, 1, 1),
            );

            self.mv(layer.o_ty, false, true).encode(
                &mut rec,
                &layer.o_w,
                &self.attn,
                &self.x,
                &self.dummy_bias,
                (cfg.n_head * hd) as u32,
                cfg.n_embd as u32,
            );

            // ---- ffn ----
            self.kernels.rmsnorm.encode(
                &mut rec,
                bytemuck::bytes_of(&NormP {
                    n: cfg.n_embd as u32,
                    eps: cfg.rms_eps,
                }),
                &[&self.x, &layer.ffn_norm, &self.xb],
                (1, 1, 1),
            );
            let gate_bind = self.mv(layer.gate_ty, false, false).bind(
                &self.gpu,
                &layer.gate_w,
                &self.xb,
                &self.gate,
                &self.dummy_bias,
                cfg.n_embd as u32,
                cfg.n_ff as u32,
            );
            let up_bind = self.mv(layer.up_ty, false, false).bind(
                &self.gpu,
                &layer.up_w,
                &self.xb,
                &self.up,
                &self.dummy_bias,
                cfg.n_embd as u32,
                cfg.n_ff as u32,
            );
            rec.group(|pg| {
                self.mv(layer.gate_ty, false, false).dispatch(pg, &gate_bind);
                self.mv(layer.up_ty, false, false).dispatch(pg, &up_bind);
            });
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct N {
                n: u32,
            }
            self.kernels.silu_mul.encode(
                &mut rec,
                bytemuck::bytes_of(&N { n: cfg.n_ff as u32 }),
                &[&self.gate, &self.up],
                ((cfg.n_ff as u32).div_ceil(256), 1, 1),
            );
            self.mv(layer.down_ty, false, true).encode(
                &mut rec,
                &layer.down_w,
                &self.gate,
                &self.x,
                &self.dummy_bias,
                cfg.n_ff as u32,
                cfg.n_embd as u32,
            );
        }

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct NormP {
            n: u32,
            eps: f32,
        }
        self.kernels.rmsnorm.encode(
            &mut rec,
            bytemuck::bytes_of(&NormP {
                n: cfg.n_embd as u32,
                eps: cfg.rms_eps,
            }),
            &[&self.x, &self.output_norm, &self.xb],
            (1, 1, 1),
        );
        self.mv(self.output_ty, false, false).encode(
            &mut rec,
            &self.output,
            &self.xb,
            &self.logits,
            &self.dummy_bias,
            cfg.n_embd as u32,
            cfg.n_vocab as u32,
        );

        Ok(rec.submit())
    }

    /// Number of layers whose weights live on the GPU.
    pub fn gpu_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn has_output(&self) -> bool {
        self.has_output
    }
}
