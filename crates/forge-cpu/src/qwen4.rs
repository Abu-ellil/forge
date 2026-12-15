//! Qwen4 (`qwen4exp`) forward pass on the CPU.
//!
//! Format of the residual stream: `hc` parallel streams of width `n_embd`
//! (stream-major), mixed down before each sublayer and scattered back after
//! it, following llama.cpp's `qwen4exp` graph (`build_hc_mix` /
//! `build_hc_combine`).
//!
//! Implemented: hyper-connections, GatedDeltaNet linear-attention layers
//! (decode form), QSA full-attention layers (indexer block selection over a
//! KV cache), PLE n-gram injection, and the Qwen4 FFN (softmax-routed MoE +
//! gated shared expert, or dense).
//!
//! Not yet: chunked-prefill forms of the linear/PLE convolutions (decode
//! only here), the MTP head, and the vision tower. Text-only files without
//! PLE run through the same code path.

use forge_core::gguf::Gguf;
use forge_core::model::{Config, TensorMap};
use forge_core::quant::dequantize;
use forge_core::quant::GgmlType;
use forge_core::{Error, Result};

use crate::matmul::matvec;
use crate::ops::{
    gated_delta_step, hc_combine, hc_mix_collapse, l2_norm_inplace, ple_rows, rms_norm, sigmoid,
    silu, softmax, softplus,
};

pub struct Qwen4Engine<'a> {
    pub g: &'a Gguf,
    pub cfg: Config,
    pub tm: TensorMap<'a>,
    pub pos: usize,
    /// Hyper-connection residual stream, stream-major `[hc][n_embd]`.
    res_hc: Vec<f32>,
    /// Per-layer causal-conv history: `[channels][d_conv - 1]`, oldest first.
    conv_hist: Vec<Vec<f32>>,
    /// Per-layer GatedDeltaNet states: `[n_v_heads][d_state][d_state]`
    /// (transposed layout, as in ggml's gated-delta-net op).
    ssm_state: Vec<Vec<f32>>,
    /// KV caches for full-attention (QSA) layers, grown on demand:
    /// `[pos * kv_dim ..]` per layer.
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    /// Raw indexer keys per full layer: `[pos * idx_dim ..]`.
    idx_k: Vec<Vec<f32>>,
    /// PLE dilated-conv history per layer: `[hc_dim][hist_len]`, oldest first.
    ple_hist: Vec<Vec<f32>>,
    /// Recent tokens, kept for the PLE n-gram hashing.
    token_hist: Vec<u32>,
    /// Optional Vulkan matvec backend; control flow stays on the CPU.
    pub gpu: std::cell::RefCell<Option<crate::gpu_mv::GpuMatvec>>,
}

impl<'a> Qwen4Engine<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        Self::new_with_ctx(g, usize::MAX)
    }

    pub fn new_with_ctx(g: &'a Gguf, max_ctx: usize) -> Result<Self> {
        let mut cfg = Config::from_gguf(g)?;
        cfg.n_ctx = cfg.n_ctx.min(max_ctx);
        if !cfg.is_qwen4exp() {
            return Err(Error::Unsupported(format!(
                "arch '{}' is not qwen4exp; use forge_cpu::Engine for llama-family models",
                cfg.arch
            )));
        }
        if cfg.hc_mult == 0 {
            return Err(Error::Format("hyper_connection.count missing/zero".into()));
        }
        let tm = TensorMap::new(g);

        let d = cfg.ssm_d_state;
        let conv_channels = 2 * d * cfg.ssm_n_group + d * cfg.ssm_dt_rank;
        let n_trunk = cfg.trunk_layers();
        let mut conv_hist = Vec::with_capacity(n_trunk);
        let mut ssm_state = Vec::with_capacity(n_trunk);
        for il in 0..n_trunk {
            if cfg.is_recurrent(il) {
                if d == 0 || cfg.ssm_d_conv == 0 {
                    return Err(Error::Format(
                        "recurrent layer but ssm.state_size/ssm.conv_kernel missing".into(),
                    ));
                }
                let hist_len = conv_channels * cfg.ssm_d_conv.saturating_sub(1);
                conv_hist.push(vec![0f32; hist_len]);
                ssm_state.push(vec![0f32; cfg.ssm_dt_rank * d * d]);
            } else {
                conv_hist.push(Vec::new());
                ssm_state.push(Vec::new());
            }
        }

        let hc_dim = cfg.hc_dim();
        Ok(Qwen4Engine {
            g,
            cfg,
            tm,
            pos: 0,
            res_hc: vec![0f32; hc_dim],
            conv_hist,
            ssm_state,
            kv_k: vec![Vec::new(); n_trunk],
            kv_v: vec![Vec::new(); n_trunk],
            idx_k: vec![Vec::new(); n_trunk],
            ple_hist: vec![Vec::new(); n_trunk],
            token_hist: Vec::new(),
            gpu: std::cell::RefCell::new(None),
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.res_hc.iter_mut().for_each(|v| *v = 0.0);
        for h in &mut self.conv_hist {
            h.iter_mut().for_each(|v| *v = 0.0);
        }
        for s in &mut self.ssm_state {
            s.iter_mut().for_each(|v| *v = 0.0);
        }
        for c in &mut self.kv_k {
            c.clear();
        }
        for c in &mut self.kv_v {
            c.clear();
        }
        for c in &mut self.idx_k {
            c.clear();
        }
        for h in &mut self.ple_hist {
            h.iter_mut().for_each(|v| *v = 0.0);
        }
        self.token_hist.clear();
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.tm.require(name)?;
        let mut out = vec![0f32; ti.nelements() as usize];
        dequantize(ti.ty, self.g.tensor_data(ti), &mut out)?;
        Ok(out)
    }

    fn mm(&self, name: &str, x: &[f32], y: &mut [f32]) -> Result<()> {
        let ti = self.tm.require(name)?;
        let data = self.g.tensor_data(ti);
        matvec(ti.ty, data, x, y)
    }

    /// GPU matvec where available; falls back to CPU on any error.
    fn mm_gpu(&self, name: &str, x: &[f32], y: &mut [f32]) -> Result<()> {
        let ti = self.tm.require(name)?.clone();
        let data = self.g.tensor_data(&ti);
        let gpu_ok = matches!(
            ti.ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::BF16
                | GgmlType::Iq4Nl
                | GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q2K
                | GgmlType::Q3K
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q8K
        );
        let big = (ti.dims[0] as u64) * (ti.dims[1] as u64) > 4_000_000;
        if let Some(gpu) = self.gpu.borrow_mut().as_mut().filter(|_| gpu_ok && big) {
            if std::env::var("FORGE_GPU_TRACE").is_ok() {
                eprintln!("gpu matvec {name} {}x{} {}", ti.dims[0], ti.dims[1], ti.ty.name());
            }
            let r = gpu.matvec(
                name,
                ti.ty,
                data,
                ti.dims[0] as usize,
                ti.dims[1] as usize,
                x,
                y,
            );
            if std::env::var("FORGE_GPU_TRACE").is_ok() {
                eprintln!("gpu matvec {name} done");
            }
            if r.is_ok() {
                if std::env::var("FORGE_GPU_VERIFY").is_ok() {
                    let mut cpu = vec![0f32; y.len()];
                    self.mm(name, x, &mut cpu)?;
                    let mut max = 0f32;
                    for i in 0..y.len() {
                        max = max.max((cpu[i] - y[i]).abs());
                    }
                    if max > 1e-2 {
                        eprintln!("GPU mismatch {name}: max {max:e} (n_in={}, n_out={})", ti.dims[0], ti.dims[1]);
                    }
                }
                return Ok(());
            }
            eprintln!("gpu matvec '{name}' failed: {:?}; falling back to CPU", r.err());
        }
        self.mm(name, x, y)
    }

    /// Matvec against either a merged `[a | b]` weight or the two separate
    /// tensors (the converter may write either form).
    fn mm_merged_or_split(
        &self,
        merged: &str,
        a: &str,
        b: &str,
        x: &[f32],
        out_a: &mut [f32],
        out_b: &mut [f32],
    ) -> Result<()> {
        if self.tm.get(merged).is_some() {
            let mut tmp = vec![0f32; out_a.len() + out_b.len()];
            self.mm_gpu(merged, x, &mut tmp)?;
            out_a.copy_from_slice(&tmp[..out_a.len()]);
            out_b.copy_from_slice(&tmp[out_a.len()..]);
        } else {
            self.mm_gpu(a, x, out_a)?;
            self.mm_gpu(b, x, out_b)?;
        }
        Ok(())
    }

    fn mm_expert(&self, name: &str, e: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let ti = self.tm.require(name)?;
        let slab_elems = ti.dims[0] as usize * ti.dims[1] as usize;
        let slab = ti.ty.nbytes(slab_elems);
        let data = self.g.tensor_data(ti);
        let start = e * slab;
        if start + slab > data.len() {
            return Err(Error::Format(format!("expert {e} out of range in {name}")));
        }
        matvec(ti.ty, &data[start..start + slab], x, y)
    }

    /// Hyper-connection mix: grouped RMSNorm over the streams, low-rank
    /// bottleneck, sigmoid gate collapse. Produces the mixed stream and the
    /// per-stream scatter weights (`inject`).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(&self,
        res: &[f32],
        norm_name: &str,
        down_name: &str,
        up_name: &str,
        inject_name: &str,
        down_inject_name: &str,
        mixed: &mut [f32],
        inject: &mut [f32],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let hc = cfg.hc_mult;
        let n = cfg.n_embd;
        let hc_lr = cfg.hc_low_rank;

        let gamma = self.tensor_f32(norm_name)?;
        let mut xn = vec![0f32; cfg.hc_dim()];
        for s in 0..hc {
            rms_norm(
                &res[s * n..(s + 1) * n],
                &gamma[s * n..(s + 1) * n],
                cfg.rms_eps,
                &mut xn[s * n..(s + 1) * n],
            );
        }

        // low-rank bottleneck (+ optional fused inject rows), scaled by 1/hc
        let mut lo = vec![0f32; hc_lr];
        if self.tm.get(down_inject_name).is_some() {
            let mut tmp = vec![0f32; hc_lr + hc];
            self.mm_gpu(down_inject_name, &xn, &mut tmp)?;
            let inv = 1.0 / hc as f32;
            for v in tmp.iter_mut() {
                *v *= inv;
            }
            lo.copy_from_slice(&tmp[..hc_lr]);
            inject.copy_from_slice(&tmp[hc_lr..]);
        } else {
            self.mm_gpu(down_name, &xn, &mut lo)?;
            let inv = 1.0 / hc as f32;
            for v in lo.iter_mut() {
                *v *= inv;
            }
            if self.tm.get(inject_name).is_some() {
                self.mm_gpu(inject_name, &xn, inject)?;
                let inv = 1.0 / hc as f32;
                for v in inject.iter_mut() {
                    *v *= inv;
                }
            } else {
                inject.fill(0.0);
            }
        }
        for v in lo.iter_mut() {
            *v = silu(*v);
        }

        let mut gate = vec![0f32; cfg.hc_dim()];
        self.mm_gpu(up_name, &lo, &mut gate)?;
        hc_mix_collapse(&xn, &gate, hc, n, mixed);
        Ok(())
    }

/// Qwen4 uses IM-RoPE over `rope_dim` (64) dimensions, pairing element `i`
/// with `i + rope_dim/2`; the exponent is `-2*i/rope_dim`.
fn rope_qwen(x: &mut [f32], pos: usize, theta_base: f32, rope_dim: usize) {
    let d = rope_dim.min(x.len());
    let half = d / 2;
    for i in 0..half {
        let theta = pos as f32 * theta_base.powf(-2.0 * i as f32 / d as f32);
        let (s, c) = theta.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

/// GatedDeltaNet linear attention for one token (decode step).
fn linear_attn(&mut self, cur: &[f32], il: usize, out: &mut [f32]) -> Result<()> {
        let cfg = &self.cfg;
        let d = cfg.ssm_d_state;
        let n_k_heads = cfg.ssm_n_group;
        let n_v_heads = cfg.ssm_dt_rank;
        let conv_channels = 2 * d * n_k_heads + d * n_v_heads;
        let value_dim = d * n_v_heads;
        let p = |s: &str| format!("blk.{il}.{s}");

        // qkv (convolved input) and z (output gate)
        let mut qkv = vec![0f32; conv_channels];
        let mut z = vec![0f32; value_dim];
        self.mm_merged_or_split(
            &p("attn_qkv_gate.weight"),
            &p("attn_qkv.weight"),
            &p("attn_gate.weight"),
            cur,
            &mut qkv,
            &mut z,
        )?;

        // beta / alpha projections
        let mut beta_raw = vec![0f32; n_v_heads];
        let mut alpha_raw = vec![0f32; n_v_heads];
        self.mm_merged_or_split(
            &p("ssm_beta_alpha.weight"),
            &p("ssm_beta.weight"),
            &p("ssm_alpha.weight"),
            cur,
            &mut beta_raw,
            &mut alpha_raw,
        )?;
        let dt_bias = self.tensor_f32(&p("ssm_dt.bias"))?;
        let a_vals = self.tensor_f32(&p("ssm_a"))?;

        // causal depthwise conv1d (state = previous d_conv-1 inputs/channel)
        let kernel = self.tensor_f32(&p("ssm_conv1d.weight"))?;
        let kk = cfg.ssm_d_conv;
        let mut conv_out = vec![0f32; conv_channels];
        {
            let hist = &mut self.conv_hist[il];
            for c in 0..conv_channels {
                let base = c * (kk - 1);
                let koff = c * kk;
                let mut acc = kernel[koff + kk - 1] * qkv[c];
                for i in 0..kk - 1 {
                    acc += kernel[koff + i] * hist[base + i];
                }
                conv_out[c] = silu(acc);
                if kk > 1 {
                    for i in 0..kk - 2 {
                        hist[base + i] = hist[base + i + 1];
                    }
                    hist[base + kk - 2] = qkv[c];
                }
            }
        }

        let q_dim = d * n_k_heads;
        let (q_conv, rest) = conv_out.split_at(q_dim);
        let (k_conv, v_conv) = rest.split_at(q_dim);

        let mut attn_out = vec![0f32; value_dim];
        let state = &mut self.ssm_state[il];
        let mut qh = vec![0f32; d];
        let mut kh = vec![0f32; d];
        let mut oh = vec![0f32; d];
        for h in 0..n_v_heads {
            let kh_idx = h % n_k_heads;
            qh.copy_from_slice(&q_conv[kh_idx * d..(kh_idx + 1) * d]);
            kh.copy_from_slice(&k_conv[kh_idx * d..(kh_idx + 1) * d]);
            let v_h = &v_conv[h * d..(h + 1) * d];
            l2_norm_inplace(&mut qh, cfg.rms_eps);
            l2_norm_inplace(&mut kh, cfg.rms_eps);

            let beta = sigmoid(beta_raw[h]);
            let gate_log = softplus(alpha_raw[h] + dt_bias[h]) * a_vals[h];
            let st = &mut state[h * d * d..(h + 1) * d * d];
            gated_delta_step(st, &qh, &kh, v_h, gate_log, beta, &mut oh);
            attn_out[h * d..(h + 1) * d].copy_from_slice(&oh);
        }

        // gated RMS norm: rms_norm(out) * sigmoid(z), per v-head
        let norm_w = self.tensor_f32(&p("ssm_norm.weight"))?;
        let mut normed = vec![0f32; value_dim];
        for h in 0..n_v_heads {
            rms_norm(
                &attn_out[h * d..(h + 1) * d],
                &norm_w,
                cfg.rms_eps,
                &mut normed[h * d..(h + 1) * d],
            );
            for i in 0..d {
                normed[h * d + i] *= sigmoid(z[h * d + i]);
            }
        }

        self.mm_gpu(&p("ssm_out.weight"), &normed, out)
    }

    /// Qwen4 FFN: softmax-routed MoE + sigmoid-gated shared expert (or dense).
    fn ffn(&self, cur: &[f32], il: usize, out: &mut [f32]) -> Result<()> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let p = |s: &str| format!("blk.{il}.{s}");
        out.fill(0.0);

        if cfg.n_expert == 0 {
            let n_ff = cfg.n_ff;
            let mut gate = vec![0f32; n_ff];
            let mut up = vec![0f32; n_ff];
            self.mm_gpu(&p("ffn_gate.weight"), cur, &mut gate)?;
            self.mm_gpu(&p("ffn_up.weight"), cur, &mut up)?;
            for i in 0..n_ff {
                gate[i] = silu(gate[i]) * up[i];
            }
            let mut down = vec![0f32; n_embd];
            self.mm_gpu(&p("ffn_down.weight"), &gate, &mut down)?;
            out.copy_from_slice(&down);
            return Ok(());
        }

        let n_ff_exp = cfg.n_ff_exp.get(il).copied().unwrap_or(cfg.n_ff);
        let mut logits = vec![0f32; cfg.n_expert];
        self.mm_gpu(&p("ffn_gate_inp.weight"), cur, &mut logits)?;
        softmax(&mut logits);

        let mut idx: Vec<usize> = (0..cfg.n_expert).collect();
        idx.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let used = cfg.n_expert_used.max(1).min(cfg.n_expert);
        let selected = &idx[..used];
        let wsum: f32 = selected.iter().map(|&e| logits[e]).sum();
        let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };

        let mut gate = vec![0f32; n_ff_exp];
        let mut up = vec![0f32; n_ff_exp];
        let mut down = vec![0f32; n_embd];
        let has_gate_up_merged = self.tm.get(&p("ffn_gate_up_exps.weight")).is_some();
        for &e in selected {
            let w_e = logits[e] * inv * cfg.expert_weights_scale;
            if has_gate_up_merged {
                let ti = self.tm.require(&p("ffn_gate_up_exps.weight"))?;
                let slab_elems = ti.dims[0] as usize * ti.dims[1] as usize;
                let slab = ti.ty.nbytes(slab_elems);
                let data = self.g.tensor_data(ti);
                let start = e * slab;
                if start + slab > data.len() {
                    return Err(Error::Format(format!("expert {e} out of range")));
                }
                let mut tmp = vec![0f32; 2 * n_ff_exp];
                matvec(ti.ty, &data[start..start + slab], cur, &mut tmp)?;
                gate.copy_from_slice(&tmp[..n_ff_exp]);
                up.copy_from_slice(&tmp[n_ff_exp..]);
            } else {
                self.mm_expert(&p("ffn_gate_exps.weight"), e, cur, &mut gate)?;
                self.mm_expert(&p("ffn_up_exps.weight"), e, cur, &mut up)?;
            }
            for i in 0..n_ff_exp {
                gate[i] = silu(gate[i]) * up[i];
            }
            self.mm_expert(&p("ffn_down_exps.weight"), e, &gate, &mut down)?;
            for i in 0..n_embd {
                out[i] += down[i] * w_e;
            }
        }

        // shared expert with its own sigmoid gate
        if self.tm.get(&p("ffn_up_shexp.weight")).is_some() {
            let n_ff_shexp = if cfg.n_ff_shexp > 0 { cfg.n_ff_shexp } else { n_ff_exp };
            let mut g = vec![0f32; n_ff_shexp];
            let mut u = vec![0f32; n_ff_shexp];
            self.mm_gpu(&p("ffn_gate_shexp.weight"), cur, &mut g)?;
            self.mm_gpu(&p("ffn_up_shexp.weight"), cur, &mut u)?;
            for i in 0..n_ff_shexp {
                g[i] = silu(g[i]) * u[i];
            }
            let mut dvec = vec![0f32; n_embd];
            self.mm_gpu(&p("ffn_down_shexp.weight"), &g, &mut dvec)?;

            let gate_w = self.tensor_f32(&p("ffn_gate_inp_shexp.weight"))?;
            let mut dot = 0f32;
            for i in 0..n_embd.min(gate_w.len()) {
                dot += gate_w[i] * cur[i];
            }
            let scale = sigmoid(dot);
            for i in 0..n_embd {
                out[i] += dvec[i] * scale;
            }
        }

        Ok(())
    }

    fn grouped_norm(&self, x: &[f32], gamma_name: &str, out: &mut [f32]) -> Result<()> {
        let gamma = self.tensor_f32(gamma_name)?;
        let n = self.cfg.n_embd;
        for s in 0..self.cfg.hc_mult {
            rms_norm(
                &x[s * n..(s + 1) * n],
                &gamma[s * n..(s + 1) * n],
                self.cfg.rms_eps,
                &mut out[s * n..(s + 1) * n],
            );
        }
        Ok(())
    }

    /// PLE n-gram embedding injection for one token (decode form).
    fn ple_step(&mut self, il: usize, token: u32) -> Result<()> {
        let (hc, n, hc_dim, ngram, per_gram, kern, eos) = {
            let c = &self.cfg;
            (
                c.hc_mult,
                c.n_embd,
                c.hc_dim(),
                c.ple_ngram_size,
                c.ple_heads_per_ngram,
                c.ple_conv_kernel,
                c.ple_eos_token_id,
            )
        };
        if kern == 0 || ngram < 2 || per_gram == 0 {
            return Err(Error::Format("PLE config incomplete (ple.conv_kernel/ngram_size/heads_per_ngram)".into()));
        }
        let p = |s: &str| format!("blk.{il}.{s}");

        let rows = ple_rows(
            token,
            &self.token_hist,
            eos,
            &self.cfg.ple_layer_multipliers,
            &self.cfg.ple_head_vocab_sizes,
            &self.cfg.ple_head_offsets,
            ngram,
            per_gram,
        );

        // gather hashed rows from the (huge, lazily paged) n-gram table
        let ti = self.tm.require("per_layer_token_embd.weight")?;
        let head_dim = ti.dims[0] as usize;
        let row_bytes = ti.ty.nbytes(head_dim);
        let data = self.g.tensor_data(ti);
        let mut emb = vec![0f32; rows.len() * head_dim];
        for (h, &r) in rows.iter().enumerate() {
            let start = r as usize * row_bytes;
            if start + row_bytes > data.len() {
                return Err(Error::Format(format!("PLE row {r} out of range")));
            }
            dequantize(
                ti.ty,
                &data[start..start + row_bytes],
                &mut emb[h * head_dim..(h + 1) * head_dim],
            )?;
        }
        if self.tm.get("per_layer_token_embd.scale").is_some() {
            let s = self.tensor_f32("per_layer_token_embd.scale")?[0];
            for v in emb.iter_mut() {
                *v *= s;
            }
        }

        let mut key = vec![0f32; hc_dim];
        let mut value = vec![0f32; n];
        self.mm_gpu(&p("ple_key.weight"), &emb, &mut key)?;
        self.mm_gpu(&p("ple_value.weight"), &emb, &mut value)?;

        let res_snapshot = self.res_hc.clone();
        let mut key_g = vec![0f32; hc_dim];
        let mut query_g = vec![0f32; hc_dim];
        self.grouped_norm(&key, &p("ple_norm_key.weight"), &mut key_g)?;
        self.grouped_norm(&res_snapshot, &p("ple_norm_query.weight"), &mut query_g)?;

        // per-stream signed-sqrt sigmoid gate
        let mut gated = vec![0f32; hc_dim];
        let inv_sqrt_n = 1.0 / (n as f32).sqrt();
        for s in 0..hc {
            let mut dot = 0f32;
            for d in 0..n {
                dot += key_g[s * n + d] * query_g[s * n + d];
            }
            let s_val = dot * inv_sqrt_n;
            let sign = if s_val > 0.0 {
                1.0
            } else if s_val < 0.0 {
                -1.0
            } else {
                0.0
            };
            let g = sigmoid(sign * s_val.abs().max(1e-6).sqrt());
            for d in 0..n {
                gated[s * n + d] = value[d] * g;
            }
        }

        let mut normalized = vec![0f32; hc_dim];
        self.grouped_norm(&gated.clone(), &p("ple_norm_conv.weight"), &mut normalized)?;

        // dilated causal depthwise conv over hc_dim channels
        let kernel = self.tensor_f32(&p("ple_conv1d.weight"))?;
        let dil = ngram;
        let hist_len = (kern - 1) * dil;
        if self.ple_hist[il].len() < hc_dim * hist_len {
            self.ple_hist[il].resize(hc_dim * hist_len, 0.0);
        }
        let mut conv_out = vec![0f32; hc_dim];
        {
            let hist = &self.ple_hist[il];
            for c in 0..hc_dim {
                let koff = c * kern;
                let mut acc = 0f32;
                for k in 0..kern {
                    let lag = (kern - 1 - k) * dil;
                    let v = if lag == 0 {
                        normalized[c]
                    } else if lag <= hist_len {
                        hist[c * hist_len + (hist_len - lag)]
                    } else {
                        0.0
                    };
                    acc += kernel[koff + k] * v;
                }
                conv_out[c] = silu(acc);
            }
        }
        {
            let hist = &mut self.ple_hist[il];
            for c in 0..hc_dim {
                let base = c * hist_len;
                if hist_len > 0 {
                    for i in 0..hist_len - 1 {
                        hist[base + i] = hist[base + i + 1];
                    }
                    hist[base + hist_len - 1] = normalized[c];
                }
            }
        }

        for i in 0..hc_dim {
            self.res_hc[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    /// QSA full attention for one token: q/k RMSNorm + RoPE, optional
    /// indexer block selection, gated output projection.
    #[allow(clippy::too_many_arguments)]
    fn full_attn(&mut self, cur: &[f32], il: usize, out: &mut [f32]) -> Result<()> {
        let (n_head, n_head_kv, hd, rope_dim, theta, eps, ratio, idx_dim, idx_heads, idx_topk, pos) = {
            let c = &self.cfg;
            (
                c.n_head,
                c.n_head_kv,
                c.head_dim,
                c.rope_dim,
                c.rope_theta,
                c.rms_eps,
                c.compress_ratios.get(il).copied().unwrap_or(0) as usize,
                c.indexer_dim,
                c.indexer_heads,
                c.indexer_top_k,
                self.pos,
            )
        };
        let kv_dim = n_head_kv * hd;
        let p = format!("blk.{il}");

        // wq packs [q | gate] per head
        let mut wq = vec![0f32; 2 * n_head * hd];
        self.mm_gpu(&format!("{p}.attn_q.weight"), cur, &mut wq)?;
        let mut qvec = vec![0f32; n_head * hd];
        let mut gate = vec![0f32; n_head * hd];
        for h in 0..n_head {
            qvec[h * hd..(h + 1) * hd].copy_from_slice(&wq[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&wq[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        let mut kvec = vec![0f32; kv_dim];
        let mut vvec = vec![0f32; kv_dim];
        self.mm_gpu(&format!("{p}.attn_k.weight"), cur, &mut kvec)?;
        self.mm_gpu(&format!("{p}.attn_v.weight"), cur, &mut vvec)?;

        let rope_len = |dim: usize| {
            let d = rope_dim.min(dim);
            d - (d % 2)
        };
        let q_norm_w = self.tensor_f32(&format!("{p}.attn_q_norm.weight"))?;
        let k_norm_w = self.tensor_f32(&format!("{p}.attn_k_norm.weight"))?;
        let mut tmp = vec![0f32; hd];
        for h in 0..n_head {
            let seg: Vec<f32> = qvec[h * hd..(h + 1) * hd].to_vec();
            rms_norm(&seg, &q_norm_w, eps, &mut tmp);
            qvec[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
            Self::rope_qwen(&mut qvec[h * hd..(h + 1) * hd], pos, theta, rope_dim);
        }
        for h in 0..n_head_kv {
            let seg: Vec<f32> = kvec[h * hd..(h + 1) * hd].to_vec();
            rms_norm(&seg, &k_norm_w, eps, &mut tmp);
            kvec[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
            Self::rope_qwen(&mut kvec[h * hd..(h + 1) * hd], pos, theta, rope_dim);
        }

        // store KV for this position
        {
            let need = (pos + 1) * kv_dim;
            if self.kv_k[il].len() < need {
                self.kv_k[il].resize(need, 0.0);
            }
            if self.kv_v[il].len() < need {
                self.kv_v[il].resize(need, 0.0);
            }
            self.kv_k[il][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&kvec);
            self.kv_v[il][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&vvec);
        }

        // indexer block selection (dense when no ratio / no indexer tensors)
        let n_tokens = pos + 1;
        let mut selected: Vec<usize> = (0..n_tokens).collect();
        let use_indexer = ratio > 0
            && idx_dim > 0
            && idx_heads > 0
            && std::env::var("FORGE_QWEN4_NO_INDEXER").is_err()
            && self.tm.get(&format!("{p}.indexer.k_proj.weight")).is_some();
        if use_indexer {
            let mut k_raw = vec![0f32; idx_dim];
            self.mm_gpu(&format!("{p}.indexer.k_proj.weight"), cur, &mut k_raw)?;
            {
                let need = (pos + 1) * idx_dim;
                if self.idx_k[il].len() < need {
                    self.idx_k[il].resize(need, 0.0);
                }
                self.idx_k[il][pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k_raw);
            }
            let n_blocks = n_tokens / ratio;
            let tail_start = n_blocks * ratio;

            let k_norm_w = self.tensor_f32(&format!("{p}.indexer.k_norm.weight"))?;
            let q_norm_w = self.tensor_f32(&format!("{p}.indexer.q_norm.weight"))?;
            let mut q_idx = vec![0f32; idx_heads * idx_dim];
            self.mm_gpu(&format!("{p}.indexer.q_proj.weight"), cur, &mut q_idx)?;
            let rd = rope_len(idx_dim);
            let mut itmp = vec![0f32; idx_dim];
            for h in 0..idx_heads {
                let seg: Vec<f32> = q_idx[h * idx_dim..(h + 1) * idx_dim].to_vec();
                rms_norm(&seg, &q_norm_w, eps, &mut itmp);
                q_idx[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&itmp);
                    if rd >= 2 {
                        Self::rope_qwen(&mut q_idx[h * idx_dim..(h + 1) * idx_dim], pos, theta, rd);
                    }
            }

            let inv_sqrt = 1.0 / (idx_dim as f32).sqrt();
            let mut scores = vec![0f32; n_blocks];
            let mut pooled = vec![0f32; idx_dim];
            let mut pooled_n = vec![0f32; idx_dim];
            for b in 0..n_blocks {
                pooled.fill(0.0);
                for t in b * ratio..(b + 1) * ratio {
                    let row = &self.idx_k[il][t * idx_dim..(t + 1) * idx_dim];
                    for i in 0..idx_dim {
                        pooled[i] += row[i];
                    }
                }
                for v in pooled.iter_mut() {
                    *v /= ratio as f32;
                }
                rms_norm(&pooled.clone(), &k_norm_w, eps, &mut pooled_n);
                if rd >= 2 {
                    crate::ops::rope(&mut pooled_n[..rd], b * ratio, theta);
                }
                let mut s = 0f32;
                for h in 0..idx_heads {
                    let mut dot = 0f32;
                    for i in 0..idx_dim {
                        dot += q_idx[h * idx_dim + i] * pooled_n[i];
                    }
                    s += dot.max(0.0) * inv_sqrt;
                }
                scores[b] = s;
            }

            let n_top = (idx_topk / ratio).min(n_blocks);
            let mut order: Vec<usize> = (0..n_blocks).collect();
            order.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut keep = vec![false; n_tokens];
            for &b in &order[..n_top] {
                for t in b * ratio..(b + 1) * ratio {
                    keep[t] = true;
                }
            }
            for t in tail_start..n_tokens {
                keep[t] = true;
            }
            selected = keep
                .iter()
                .enumerate()
                .filter(|(_, k)| **k)
                .map(|(i, _)| i)
                .collect();
        }

        // dense GQA attention over the selected cells
        let groups = if n_head_kv > 0 { (n_head / n_head_kv).max(1) } else { 1 };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attnout = vec![0f32; n_head * hd];
        let mut scores = vec![0f32; selected.len()];
        for h in 0..n_head {
            let kvh = (h / groups).min(n_head_kv.saturating_sub(1));
            let q_h = &qvec[h * hd..(h + 1) * hd];
            for (si, &t) in selected.iter().enumerate() {
                let kseg = &self.kv_k[il][t * kv_dim + kvh * hd..t * kv_dim + kvh * hd + hd];
                let mut dot = 0f32;
                for i in 0..hd {
                    dot += q_h[i] * kseg[i];
                }
                scores[si] = dot * scale;
            }
            softmax(&mut scores);
            for (si, &t) in selected.iter().enumerate() {
                let vseg = &self.kv_v[il][t * kv_dim + kvh * hd..t * kv_dim + kvh * hd + hd];
                for i in 0..hd {
                    attnout[h * hd + i] += scores[si] * vseg[i];
                }
            }
            for i in 0..hd {
                attnout[h * hd + i] *= sigmoid(gate[h * hd + i]);
            }
        }

        self.mm_gpu(&format!("{p}.attn_output.weight"), &attnout, out)
    }

    fn embed(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let ti = self.tm.require("token_embd.weight")?;
        let row_bytes = ti.ty.nbytes(self.cfg.n_embd);
        let data = self.g.tensor_data(ti);
        let start = token as usize * row_bytes;
        if start + row_bytes > data.len() {
            return Err(Error::Format(format!("token {token} out of range")));
        }
        dequantize(ti.ty, &data[start..start + row_bytes], out)
    }

    /// Run one token; returns vocabulary logits.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let (n_ctx, n, hc, n_layer, n_vocab) = {
            let c = &self.cfg;
            (c.n_ctx, c.n_embd, c.hc_mult, c.trunk_layers(), c.n_vocab)
        };
        if self.pos >= n_ctx {
            return Err(Error::Format("context length exceeded".into()));
        }

        let mut emb = vec![0f32; n];
        self.embed(token, &mut emb)?;
        for s in 0..hc {
            self.res_hc[s * n..(s + 1) * n].copy_from_slice(&emb);
        }

        let mut mixed = vec![0f32; n];
        let mut inject = vec![0f32; hc];
        let mut attn_out = vec![0f32; n];
        let mut ffn_out = vec![0f32; n];

        if std::env::var("FORGE_DEBUG").is_ok() {
            eprintln!(
                "qwen4: trunk={} recurrent={:?} ratios={:?} ple={:?} rope_dim={} hc={} idx={}/{}/{}",
                n_layer,
                &self.cfg.recurrent[..n_layer.min(self.cfg.recurrent.len())],
                &self.cfg.compress_ratios[..n_layer.min(self.cfg.compress_ratios.len())],
                self.cfg.ple_layers,
                self.cfg.rope_dim,
                hc,
                self.cfg.indexer_heads,
                self.cfg.indexer_dim,
                self.cfg.indexer_top_k
            );
        }

        for il in 0..n_layer {
            // Debug switches: disable one path at a time to localize mismatches.
            let skip_ple = std::env::var("FORGE_QWEN4_NO_PLE").is_ok();
            if self.cfg.ple_layers.contains(&il) && !skip_ple {
                self.ple_step(il, token)?;
            }
            let p = |s: &str| format!("blk.{il}.{s}");

            self.hc_mix(
                &self.res_hc.clone(),
                &p("hc_attn_norm.weight"),
                &p("hc_attn_down.weight"),
                &p("hc_attn_up.weight"),
                &p("hc_attn_inject.weight"),
                &p("hc_attn_down_inject.weight"),
                &mut mixed,
                &mut inject,
            )?;

            if self.cfg.is_recurrent(il) {
                self.linear_attn(&mixed.clone(), il, &mut attn_out)?;
            } else {
                self.full_attn(&mixed.clone(), il, &mut attn_out)?;
            }
            hc_combine(&mut self.res_hc, &attn_out, &inject);

            self.hc_mix(
                &self.res_hc.clone(),
                &p("hc_ffn_norm.weight"),
                &p("hc_ffn_down.weight"),
                &p("hc_ffn_up.weight"),
                &p("hc_ffn_inject.weight"),
                &p("hc_ffn_down_inject.weight"),
                &mut mixed,
                &mut inject,
            )?;
            self.ffn(&mixed.clone(), il, &mut ffn_out)?;
            hc_combine(&mut self.res_hc, &ffn_out, &inject);
        }

        // final hyper-connection mixer = output norm (no separate tensor)
        self.hc_mix(
            &self.res_hc.clone(),
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            "output_hc_inject.weight",
            "output_hc_down_inject.weight",
            &mut mixed,
            &mut inject,
        )?;

        let mut logits = vec![0f32; n_vocab];
        if self.tm.get("output.weight").is_some() {
            self.mm_gpu("output.weight", &mixed, &mut logits)?;
        } else {
            self.mm_gpu("token_embd.weight", &mixed, &mut logits)?;
        }

        self.pos += 1;
        self.token_hist.push(token);
        Ok(logits)
    }
}
