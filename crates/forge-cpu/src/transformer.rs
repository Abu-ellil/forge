//! Reference transformer forward pass with a KV cache.

use forge_core::gguf::Gguf;
use forge_core::model::{Config, TensorMap};
use forge_core::quant::dequantize;
use forge_core::{Error, Result};

use crate::matmul::matvec;
use crate::ops::{add_inplace, dot, rms_norm, rope, silu, softmax};

/// Single-sequence inference engine.
pub struct Engine<'a> {
    pub g: &'a Gguf,
    pub cfg: Config,
    pub tm: TensorMap<'a>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pub pos: usize,
}

impl<'a> Engine<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        Self::new_with_ctx(g, usize::MAX)
    }

    /// Like `new` but caps the context length (and therefore the KV cache)
    /// before anything is allocated.
    pub fn new_with_ctx(g: &'a Gguf, max_ctx: usize) -> Result<Self> {
        let mut cfg = Config::from_gguf(g)?;
        cfg.n_ctx = cfg.n_ctx.min(max_ctx);
        if cfg.is_qwen4exp() {
            return Err(Error::Unsupported(
                "qwen4exp (Qwen4) inference is not implemented yet: hyper-connections, \
                 GatedDeltaNet linear-attention layers, QSA indexer attention and PLE \
                 n-gram embeddings are still missing. Loading (mmap/split) and config \
                 parsing for this architecture are done; the forward pass is next."
                    .into(),
            ));
        }
        if cfg.n_embd != cfg.n_head * cfg.head_dim {
            return Err(Error::Unsupported(format!(
                "n_embd {} != n_head {} * head_dim {}",
                cfg.n_embd, cfg.n_head, cfg.head_dim
            )));
        }
        let tm = TensorMap::new(g);
        let kv_dim = cfg.kv_dim();
        let k_cache = (0..cfg.n_layer)
            .map(|_| vec![0f32; cfg.n_ctx * kv_dim])
            .collect();
        let v_cache = (0..cfg.n_layer)
            .map(|_| vec![0f32; cfg.n_ctx * kv_dim])
            .collect();
        Ok(Engine {
            g,
            cfg,
            tm,
            k_cache,
            v_cache,
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.tm.require(name)?;
        let n = ti.nelements() as usize;
        let mut out = vec![0f32; n];
        dequantize(ti.ty, self.g.tensor_data(ti), &mut out)?;
        Ok(out)
    }

    fn mm(&self, name: &str, x: &[f32], y: &mut [f32]) -> Result<()> {
        let ti = self.tm.require(name)?;
        matvec(ti.ty, self.g.tensor_data(ti), x, y)
    }

    /// Matvec against expert `e` of a stacked expert tensor
    /// (`[in, out, n_expert]`).
    fn mm_expert(&self, name: &str, e: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let ti = self.tm.require(name)?;
        let slab = ti.ty.nbytes(ti.dims[0] as usize * ti.dims[1] as usize);
        let data = self.g.tensor_data(ti);
        let start = e * slab;
        if start + slab > data.len() {
            return Err(Error::Format(format!("expert {e} out of range in {name}")));
        }
        matvec(ti.ty, &data[start..start + slab], x, y)
    }

    fn maybe_bias(&self, name: &str, y: &mut [f32]) -> Result<()> {
        if self.tm.get(name).is_some() {
            let b = self.tensor_f32(name)?;
            add_inplace(y, &b);
        }
        Ok(())
    }

    pub fn embed(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let ti = self.tm.require("token_embd.weight")?;
        let n_embd = self.cfg.n_embd;
        let row_bytes = ti.ty.nbytes(n_embd);
        let data = self.g.tensor_data(ti);
        let start = token as usize * row_bytes;
        if start + row_bytes > data.len() {
            return Err(Error::Format(format!("token {token} out of range")));
        }
        dequantize(ti.ty, &data[start..start + row_bytes], out)
    }

    /// Run layers `start..end` on the activation vector `x` at position `pos`.
    pub fn run_layers(&mut self, x: &mut [f32], start: usize, end: usize, pos: usize) -> Result<()> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.kv_dim();

        let mut xb = vec![0f32; n_embd];
        let mut q = vec![0f32; cfg.n_head * hd];
        let mut k = vec![0f32; kv_dim];
        let mut v = vec![0f32; kv_dim];
        let mut attn = vec![0f32; cfg.n_head * hd];
        let mut proj = vec![0f32; n_embd];
        let mut gate = vec![0f32; cfg.n_ff];
        let mut up = vec![0f32; cfg.n_ff];
        let mut down = vec![0f32; n_embd];
        let mut scores = vec![0f32; pos + 1];

        let groups = cfg.n_head / cfg.n_head_kv;
        for l in start..end {
            let p = |s: &str| format!("blk.{l}.{s}");

            // ---- attention ----
            let norm_w = self.tensor_f32(&p("attn_norm.weight"))?;
            rms_norm(x, &norm_w, cfg.rms_eps, &mut xb);

            self.mm(&p("attn_q.weight"), &xb, &mut q)?;
            self.maybe_bias(&p("attn_q.bias"), &mut q)?;
            self.mm(&p("attn_k.weight"), &xb, &mut k)?;
            self.maybe_bias(&p("attn_k.bias"), &mut k)?;
            self.mm(&p("attn_v.weight"), &xb, &mut v)?;
            self.maybe_bias(&p("attn_v.bias"), &mut v)?;

            for h in 0..cfg.n_head {
                rope(&mut q[h * hd..(h + 1) * hd], pos, cfg.rope_theta);
            }
            for h in 0..cfg.n_head_kv {
                rope(&mut k[h * hd..(h + 1) * hd], pos, cfg.rope_theta);
            }

            let off = pos * kv_dim;
            self.k_cache[l][off..off + kv_dim].copy_from_slice(&k);
            self.v_cache[l][off..off + kv_dim].copy_from_slice(&v);

            attn.fill(0.0);
            let scale = 1.0 / (hd as f32).sqrt();
            for h in 0..cfg.n_head {
                let kvh = h / groups;
                let qh = &q[h * hd..(h + 1) * hd];
                for t in 0..=pos {
                    let kh = &self.k_cache[l][t * kv_dim + kvh * hd..][..hd];
                    scores[t] = dot(qh, kh) * scale;
                }
                softmax(&mut scores);
                let oh = &mut attn[h * hd..(h + 1) * hd];
                for t in 0..=pos {
                    let vh = &self.v_cache[l][t * kv_dim + kvh * hd..][..hd];
                    for i in 0..hd {
                        oh[i] += scores[t] * vh[i];
                    }
                }
            }

            self.mm(&p("attn_output.weight"), &attn, &mut proj)?;
            add_inplace(x, &proj);

            // ---- feed forward ----
            let norm_w = self.tensor_f32(&p("ffn_norm.weight"))?;
            rms_norm(x, &norm_w, cfg.rms_eps, &mut xb);

            if cfg.n_expert > 0 {
                // MoE: router -> top-k experts (+ optional shared expert)
                let mut router = vec![0f32; cfg.n_expert];
                self.mm(&p("ffn_gate_inp.weight"), &xb, &mut router)?;
                self.maybe_bias(&p("ffn_gate_inp.bias"), &mut router)?;
                softmax(&mut router);

                let mut idx: Vec<usize> = (0..cfg.n_expert).collect();
                idx.sort_by(|&a, &b| {
                    router[b]
                        .partial_cmp(&router[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let k = cfg.n_expert_used.max(1).min(cfg.n_expert);
                let selected = &idx[..k];
                let wsum: f32 = selected.iter().map(|&e| router[e]).sum();
                let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };

                for &e in selected {
                    let we = router[e] * inv;
                    self.mm_expert(&p("ffn_gate_exps.weight"), e, &xb, &mut gate)?;
                    self.mm_expert(&p("ffn_up_exps.weight"), e, &xb, &mut up)?;
                    for i in 0..cfg.n_ff {
                        gate[i] = silu(gate[i]) * up[i];
                    }
                    self.mm_expert(&p("ffn_down_exps.weight"), e, &gate, &mut down)?;
                    for i in 0..n_embd {
                        x[i] += down[i] * we;
                    }
                }

                // shared expert (Qwen-style), always active
                if self.tm.get(&p("ffn_gate_shexp.weight")).is_some() {
                    self.mm(&p("ffn_gate_shexp.weight"), &xb, &mut gate)?;
                    self.mm(&p("ffn_up_shexp.weight"), &xb, &mut up)?;
                    for i in 0..cfg.n_ff {
                        gate[i] = silu(gate[i]) * up[i];
                    }
                    self.mm(&p("ffn_down_shexp.weight"), &gate, &mut down)?;
                    add_inplace(x, &down);
                }
            } else {
                self.mm(&p("ffn_gate.weight"), &xb, &mut gate)?;
                self.mm(&p("ffn_up.weight"), &xb, &mut up)?;
                for i in 0..cfg.n_ff {
                    gate[i] = silu(gate[i]) * up[i];
                }
                self.mm(&p("ffn_down.weight"), &gate, &mut down)?;
                add_inplace(x, &down);
            }
        }
        Ok(())
    }

    /// Final norm + output projection.
    pub fn final_logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let mut xb = vec![0f32; cfg.n_embd];
        let norm_w = self.tensor_f32("output_norm.weight")?;
        rms_norm(x, &norm_w, cfg.rms_eps, &mut xb);
        let mut logits = vec![0f32; cfg.n_vocab];
        if self.tm.get("output.weight").is_some() {
            self.mm("output.weight", &xb, &mut logits)?;
        } else {
            self.mm("token_embd.weight", &xb, &mut logits)?;
        }
        Ok(logits)
    }

    /// Run one token through the model, returning vocabulary logits.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.pos;
        if pos >= self.cfg.n_ctx {
            return Err(Error::Format("context length exceeded".into()));
        }
        let mut x = vec![0f32; self.cfg.n_embd];
        self.embed(token, &mut x)?;
        self.run_layers(&mut x, 0, self.cfg.n_layer, pos)?;
        let logits = self.final_logits(&x)?;
        self.pos += 1;
        Ok(logits)
    }
}
