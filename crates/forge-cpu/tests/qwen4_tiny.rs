//! Tiny synthetic qwen4exp model: all-linear (GatedDeltaNet) layers,
//! hyper-connections, MoE + shared expert. Validates the Qwen4Engine wiring.

use forge_core::gguf::{Gguf, GGUF_MAGIC};
use forge_cpu::Qwen4Engine;

const N_EMBD: usize = 16;
const HC: usize = 2;
const HC_LR: usize = 4;
const HC_DIM: usize = HC * N_EMBD;
const N_LAYER: usize = 2;
const VOCAB: usize = 32;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const N_V: usize = 2;
const CONV_CH: usize = 2 * D_STATE * N_GROUP + D_STATE * N_V; // 48
const VALUE_DIM: usize = D_STATE * N_V; // 16
const D_CONV: usize = 4;
const N_EXPERT: usize = 4;
const FF_EXP: usize = 16;

fn put_string(b: &mut Vec<u8>, s: &[u8]) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s);
}
fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
    put_string(b, k.as_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    put_string(b, v.as_bytes());
}
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    put_string(b, k.as_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    put_string(b, k.as_bytes());
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}
fn kv_arr_u32(b: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_string(b, k.as_bytes());
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
}
fn kv_tokens(b: &mut Vec<u8>, n: usize) {
    put_string(b, b"tokenizer.ggml.tokens");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(n as u64).to_le_bytes());
    for i in 0..n {
        put_string(b, format!("t{i}").as_bytes());
    }
}

fn weight(seed: usize) -> f32 {
    let x = (seed as f32 * 12.9898).sin() * 43758.5453;
    let f = x - x.floor();
    (f - 0.5) * 0.2
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    data: Vec<f32>,
}

fn t(name: &str, dims: &[u64], seed: usize) -> Tensor {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let neg = name.ends_with("ssm_a");
    let data = (0..n)
        .map(|i| {
            let w = weight(seed + i);
            if neg {
                -(w.abs() + 0.2)
            } else {
                w
            }
        })
        .collect();
    Tensor {
        name: name.to_string(),
        dims: dims.to_vec(),
        data,
    }
}

fn build() -> Vec<u8> {
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut seed = 1usize;
    let mut push = |tensors: &mut Vec<Tensor>, name: String, dims: &[u64]| {
        seed += 1000;
        tensors.push(t(&name, dims, seed));
    };

    push(&mut tensors, "token_embd.weight".into(), &[N_EMBD as u64, VOCAB as u64]);
    push(&mut tensors, "hc_head_norm.weight".into(), &[N_EMBD as u64, HC as u64]);
    push(&mut tensors, "hc_head_down.weight".into(), &[HC_DIM as u64, HC_LR as u64]);
    push(&mut tensors, "hc_head_up.weight".into(), &[HC_LR as u64, HC_DIM as u64]);

    for l in 0..N_LAYER {
        let p = |s: &str| format!("blk.{l}.{s}");
        let spec: &[(&str, &[u64])] = &[
            ("hc_attn_norm.weight", &[N_EMBD as u64, HC as u64]),
            ("hc_attn_down.weight", &[HC_DIM as u64, HC_LR as u64]),
            ("hc_attn_up.weight", &[HC_LR as u64, HC_DIM as u64]),
            ("hc_attn_inject.weight", &[HC_DIM as u64, HC as u64]),
            ("attn_qkv.weight", &[N_EMBD as u64, CONV_CH as u64]),
            ("attn_gate.weight", &[N_EMBD as u64, VALUE_DIM as u64]),
            ("ssm_conv1d.weight", &[D_CONV as u64, CONV_CH as u64]),
            ("ssm_dt.bias", &[N_V as u64]),
            ("ssm_a", &[N_V as u64]),
            ("ssm_beta.weight", &[N_EMBD as u64, N_V as u64]),
            ("ssm_alpha.weight", &[N_EMBD as u64, N_V as u64]),
            ("ssm_norm.weight", &[D_STATE as u64]),
            ("ssm_out.weight", &[VALUE_DIM as u64, N_EMBD as u64]),
            ("hc_ffn_norm.weight", &[N_EMBD as u64, HC as u64]),
            ("hc_ffn_down.weight", &[HC_DIM as u64, HC_LR as u64]),
            ("hc_ffn_up.weight", &[HC_LR as u64, HC_DIM as u64]),
            ("hc_ffn_inject.weight", &[HC_DIM as u64, HC as u64]),
            ("ffn_gate_inp.weight", &[N_EMBD as u64, N_EXPERT as u64]),
            (
                "ffn_gate_exps.weight",
                &[N_EMBD as u64, FF_EXP as u64, N_EXPERT as u64],
            ),
            (
                "ffn_up_exps.weight",
                &[N_EMBD as u64, FF_EXP as u64, N_EXPERT as u64],
            ),
            (
                "ffn_down_exps.weight",
                &[FF_EXP as u64, N_EMBD as u64, N_EXPERT as u64],
            ),
            ("ffn_gate_inp_shexp.weight", &[N_EMBD as u64]),
            ("ffn_gate_shexp.weight", &[N_EMBD as u64, FF_EXP as u64]),
            ("ffn_up_shexp.weight", &[N_EMBD as u64, FF_EXP as u64]),
            ("ffn_down_shexp.weight", &[FF_EXP as u64, N_EMBD as u64]),
        ];
        for (name, dims) in spec {
            push(&mut tensors, p(name), dims);
        }
    }

    let mut b = Vec::new();
    b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&24u64.to_le_bytes());
    kv_str(&mut b, "general.architecture", "qwen4exp");
    kv_u32(&mut b, "qwen4exp.embedding_length", N_EMBD as u32);
    kv_u32(&mut b, "qwen4exp.block_count", N_LAYER as u32);
    kv_u32(&mut b, "qwen4exp.feed_forward_length", 32);
    kv_u32(&mut b, "qwen4exp.context_length", 64);
    kv_u32(&mut b, "qwen4exp.attention.head_count", 2);
    kv_u32(&mut b, "qwen4exp.attention.head_count_kv", 1);
    kv_u32(&mut b, "qwen4exp.attention.key_length", 8);
    kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    kv_f32(&mut b, "qwen4exp.rope.freq_base", 1_000_000.0);
    kv_u32(&mut b, "qwen4exp.expert_count", N_EXPERT as u32);
    kv_u32(&mut b, "qwen4exp.expert_used_count", 2);
    kv_u32(&mut b, "qwen4exp.expert_feed_forward_length", FF_EXP as u32);
    kv_u32(&mut b, "qwen4exp.expert_shared_feed_forward_length", FF_EXP as u32);
    kv_u32(&mut b, "qwen4exp.hyper_connection.count", HC as u32);
    kv_u32(&mut b, "qwen4exp.hyper_connection.low_rank", HC_LR as u32);
    kv_u32(&mut b, "qwen4exp.ssm.conv_kernel", D_CONV as u32);
    kv_u32(&mut b, "qwen4exp.ssm.inner_size", VALUE_DIM as u32);
    kv_u32(&mut b, "qwen4exp.ssm.state_size", D_STATE as u32);
    kv_u32(&mut b, "qwen4exp.ssm.time_step_rank", N_V as u32);
    kv_u32(&mut b, "qwen4exp.ssm.group_count", N_GROUP as u32);
    kv_arr_u32(&mut b, "qwen4exp.attention.recurrent_layers", &[1, 1]);
    kv_str(&mut b, "tokenizer.ggml.model", "llama");
    kv_tokens(&mut b, VOCAB);

    let mut offsets = Vec::new();
    let mut off: u64 = 0;
    for ten in &tensors {
        offsets.push(off);
        off += (ten.data.len() * 4) as u64;
        off = (off + 31) & !31;
    }
    for (ten, &o) in tensors.iter().zip(&offsets) {
        put_string(&mut b, ten.name.as_bytes());
        b.extend_from_slice(&(ten.dims.len() as u32).to_le_bytes());
        for d in &ten.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&o.to_le_bytes());
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for ten in &tensors {
        for v in &ten.data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    b
}

#[test]
fn tiny_qwen4_forward() {
    let g = Gguf::parse(build()).unwrap();
    let mut e = Qwen4Engine::new(&g).unwrap();
    assert!(e.cfg.is_qwen4exp());
    assert_eq!(e.cfg.hc_dim(), HC_DIM);
    assert!(e.cfg.is_recurrent(0) && e.cfg.is_recurrent(1));

    let logits = e.forward(3).unwrap();
    assert_eq!(logits.len(), VOCAB);
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "logit {i} not finite: {v}");
    }

    // reset reproduces exactly
    e.reset();
    assert_eq!(logits, e.forward(3).unwrap());

    // recurrent state advances: token after a different predecessor differs
    let mut e2 = Qwen4Engine::new(&g).unwrap();
    e2.forward(5).unwrap();
    let after_other = e2.forward(3).unwrap();
    assert_ne!(after_other, logits);
}
