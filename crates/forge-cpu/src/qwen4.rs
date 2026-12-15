//! Qwen4 (`qwen4exp`) forward pass on the CPU.
//!
//! Format of the residual stream: `hc` parallel streams of width `n_embd`
//! (stream-major), mixed down before each sublayer and scattered back after
//! it, following llama.cpp's `qwen4exp` graph (`build_hc_mix` /
//! `build_hc_combine`).
//!
//! Implemented so far: hyper-connections, GatedDeltaNet linear-attention
//! layers (decode form), and the Qwen4 FFN (softmax-routed MoE + gated
//! shared expert, or dense).
//!
//! Not yet: QSA full-attention layers (indexer sparse attention) and the
//! PLE n-gram embedding layer. Both raise a clear `Unsupported` error.

use forge_core::gguf::Gguf;
use forge_core::model::{Config, TensorMap};
use forge_core::quant::dequantize;
use forge_core::{Error, Result};

use crate::matmul::matvec;
use crate::ops::{
    gated_delta_step, hc_combine, hc_mix_collapse, l2_norm_inplace, rms_norm, sigmoid, silu,
    softmax, softplus,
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
    /// Recent tokens, kept for the upcoming PLE implementation.
    token_hist: Vec<u32>,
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
        let mut conv_hist = Vec::with_capacity(cfg.n_layer);
        let mut ssm_state = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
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
            token_hist: Vec::new(),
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
        matvec(ti.ty, self.g.tensor_data(ti), x, y)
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
            self.mm(merged, x, &mut tmp)?;
            out_a.copy_from_slice(&tmp[..out_a.len()]);
            out_b.copy_from_slice(&tmp[out_a.len()..]);
        } else {
            self.mm(a, x, out_a)?;
            self.mm(b, x, out_b)?;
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
    fn hc_mix(
        &self,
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
            self.mm(down_inject_name, &xn, &mut tmp)?;
            let inv = 1.0 / hc as f32;
            for v in tmp.iter_mut() {
                *v *= inv;
            }
            lo.copy_from_slice(&tmp[..hc_lr]);
            inject.copy_from_slice(&tmp[hc_lr..]);
        } else {
            self.mm(down_name, &xn, &mut lo)?;
            let inv = 1.0 / hc as f32;
            for v in lo.iter_mut() {
                *v *= inv;
            }
            if self.tm.get(inject_name).is_some() {
                self.mm(inject_name, &xn, inject)?;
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
        self.mm(up_name, &lo, &mut gate)?;
        hc_mix_collapse(&xn, &gate, hc, n, mixed);
        Ok(())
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

        self.mm(&p("ssm_out.weight"), &normed, out)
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
            self.mm(&p("ffn_gate.weight"), cur, &mut gate)?;
            self.mm(&p("ffn_up.weight"), cur, &mut up)?;
            for i in 0..n_ff {
                gate[i] = silu(gate[i]) * up[i];
            }
            let mut down = vec![0f32; n_embd];
            self.mm(&p("ffn_down.weight"), &gate, &mut down)?;
            out.copy_from_slice(&down);
            return Ok(());
        }

        let n_ff_exp = cfg.n_ff_exp.get(il).copied().unwrap_or(cfg.n_ff);
        let mut logits = vec![0f32; cfg.n_expert];
        self.mm(&p("ffn_gate_inp.weight"), cur, &mut logits)?;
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
            let w_e = logits[e] * inv;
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
            self.mm(&p("ffn_gate_shexp.weight"), cur, &mut g)?;
            self.mm(&p("ffn_up_shexp.weight"), cur, &mut u)?;
            for i in 0..n_ff_shexp {
                g[i] = silu(g[i]) * u[i];
            }
            let mut dvec = vec![0f32; n_embd];
            self.mm(&p("ffn_down_shexp.weight"), &g, &mut dvec)?;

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
            (c.n_ctx, c.n_embd, c.hc_mult, c.n_layer, c.n_vocab)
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

        for il in 0..n_layer {
            if self.cfg.ple_layers.contains(&il) {
                return Err(Error::Unsupported(format!(
                    "PLE n-gram layer {il} not implemented yet"
                )));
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
                return Err(Error::Unsupported(format!(
                    "QSA full-attention layer {il} not implemented yet \
                     (indexer sparse attention)"
                )));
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
            "hc_head_norm.weight",
            "hc_head_down.weight",
            "hc_head_up.weight",
            "hc_head_inject.weight",
            "hc_head_down_inject.weight",
            &mut mixed,
            &mut inject,
        )?;

        let mut logits = vec![0f32; n_vocab];
        if self.tm.get("output.weight").is_some() {
            self.mm("output.weight", &mixed, &mut logits)?;
        } else {
            self.mm("token_embd.weight", &mixed, &mut logits)?;
        }

        self.pos += 1;
        self.token_hist.push(token);
        Ok(logits)
    }
}
