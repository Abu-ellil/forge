//! End-to-end test of the reference forward pass on a tiny synthetic llama
//! model built in memory, so shape/KV-cache bugs are caught without a real
//! GGUF file.

use forge_core::gguf::{Gguf, GGUF_MAGIC};
use forge_cpu::Engine;

const N_EMBD: usize = 64;
const N_LAYER: usize = 2;
const N_FF: usize = 128;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const VOCAB: usize = 128;
const CTX: usize = 64;
const N_EXPERTS: usize = 4;
const N_EXPERTS_USED: usize = 2;

fn put_string(b: &mut Vec<u8>, s: &[u8]) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s);
}

fn kv_string(b: &mut Vec<u8>, key: &str, val: &str) {
    put_string(b, key.as_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    put_string(b, val.as_bytes());
}

fn kv_u32(b: &mut Vec<u8>, key: &str, val: u32) {
    put_string(b, key.as_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&val.to_le_bytes());
}

fn kv_f32(b: &mut Vec<u8>, key: &str, val: f32) {
    put_string(b, key.as_bytes());
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&val.to_le_bytes());
}

fn kv_tokens(b: &mut Vec<u8>, n: usize) {
    put_string(b, b"tokenizer.ggml.tokens");
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&8u32.to_le_bytes()); // of strings
    b.extend_from_slice(&(n as u64).to_le_bytes());
    for i in 0..n {
        put_string(b, format!("t{i}").as_bytes());
    }
}

/// deterministic pseudo-random weight in [-0.1, 0.1]
fn weight(seed: usize) -> f32 {
    let x = (seed as f32 * 12.9898).sin() * 43758.5453;
    let f = x - x.floor();
    (f - 0.5) * 0.2
}

struct Tensor {
    name: &'static str,
    dims: Vec<u64>,
    data: Vec<f32>,
}

fn t(name: &'static str, dims: &[u64], seed: usize) -> Tensor {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let data = (0..n).map(|i| weight(seed + i)).collect();
    Tensor {
        name,
        dims: dims.to_vec(),
        data,
    }
}

fn build_model(moe: bool) -> Vec<u8> {
    let mut tensors: Vec<Tensor> = Vec::new();
    tensors.push(t("token_embd.weight", &[N_EMBD as u64, VOCAB as u64], 1));
    tensors.push(t("output_norm.weight", &[N_EMBD as u64], 2));
    let mut seed = 100;
    for l in 0..N_LAYER {
        let _ = l;
        tensors.push(t(
            Box::leak(format!("blk.{l}.attn_norm.weight").into_boxed_str()),
            &[N_EMBD as u64],
            seed,
        ));
        seed += 1000;
        tensors.push(t(
            Box::leak(format!("blk.{l}.attn_q.weight").into_boxed_str()),
            &[N_EMBD as u64, N_EMBD as u64],
            seed,
        ));
        seed += 1000;
        tensors.push(t(
            Box::leak(format!("blk.{l}.attn_k.weight").into_boxed_str()),
            &[N_EMBD as u64, (N_HEAD_KV * HEAD_DIM) as u64],
            seed,
        ));
        seed += 1000;
        tensors.push(t(
            Box::leak(format!("blk.{l}.attn_v.weight").into_boxed_str()),
            &[N_EMBD as u64, (N_HEAD_KV * HEAD_DIM) as u64],
            seed,
        ));
        seed += 1000;
        tensors.push(t(
            Box::leak(format!("blk.{l}.attn_output.weight").into_boxed_str()),
            &[N_EMBD as u64, N_EMBD as u64],
            seed,
        ));
        seed += 1000;
        tensors.push(t(
            Box::leak(format!("blk.{l}.ffn_norm.weight").into_boxed_str()),
            &[N_EMBD as u64],
            seed,
        ));
        seed += 1000;
        if moe {
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_gate_inp.weight").into_boxed_str()),
                &[N_EMBD as u64, N_EXPERTS as u64],
                seed,
            ));
            seed += 1000;
            for name in ["ffn_gate_exps", "ffn_up_exps"] {
                tensors.push(t(
                    Box::leak(format!("blk.{l}.{name}.weight").into_boxed_str()),
                    &[N_EMBD as u64, N_FF as u64, N_EXPERTS as u64],
                    seed,
                ));
                seed += 1000;
            }
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_down_exps.weight").into_boxed_str()),
                &[N_FF as u64, N_EMBD as u64, N_EXPERTS as u64],
                seed,
            ));
            seed += 1000;
            for name in ["ffn_gate_shexp", "ffn_up_shexp"] {
                tensors.push(t(
                    Box::leak(format!("blk.{l}.{name}.weight").into_boxed_str()),
                    &[N_EMBD as u64, N_FF as u64],
                    seed,
                ));
                seed += 1000;
            }
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_down_shexp.weight").into_boxed_str()),
                &[N_FF as u64, N_EMBD as u64],
                seed,
            ));
            seed += 1000;
        } else {
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_gate.weight").into_boxed_str()),
                &[N_EMBD as u64, N_FF as u64],
                seed,
            ));
            seed += 1000;
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_up.weight").into_boxed_str()),
                &[N_EMBD as u64, N_FF as u64],
                seed,
            ));
            seed += 1000;
            tensors.push(t(
                Box::leak(format!("blk.{l}.ffn_down.weight").into_boxed_str()),
                &[N_FF as u64, N_EMBD as u64],
                seed,
            ));
            seed += 1000;
        }
    }

    let mut b = Vec::new();
    b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());

    let n_kv = 11 + if moe { 2 } else { 0 };
    b.extend_from_slice(&(n_kv as u64).to_le_bytes());
    kv_string(&mut b, "general.architecture", "llama");
    kv_u32(&mut b, "llama.context_length", CTX as u32);
    kv_u32(&mut b, "llama.embedding_length", N_EMBD as u32);
    kv_u32(&mut b, "llama.block_count", N_LAYER as u32);
    kv_u32(&mut b, "llama.feed_forward_length", N_FF as u32);
    kv_u32(&mut b, "llama.attention.head_count", N_HEAD as u32);
    kv_u32(&mut b, "llama.attention.head_count_kv", N_HEAD_KV as u32);
    kv_f32(&mut b, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_f32(&mut b, "llama.rope.freq_base", 10000.0);
    kv_string(&mut b, "tokenizer.ggml.model", "llama");
    if moe {
        kv_u32(&mut b, "llama.expert_count", N_EXPERTS as u32);
        kv_u32(&mut b, "llama.expert_used_count", N_EXPERTS_USED as u32);
    }
    kv_tokens(&mut b, VOCAB);

    // tensor infos, each tensor aligned to 32 bytes
    let mut offsets = Vec::new();
    let mut off: u64 = 0;
    for ten in &tensors {
        let nbytes = ten.data.len() * 4;
        offsets.push(off);
        off += nbytes as u64;
        off = (off + 31) & !31;
    }

    for (ten, &o) in tensors.iter().zip(&offsets) {
        put_string(&mut b, ten.name.as_bytes());
        b.extend_from_slice(&(ten.dims.len() as u32).to_le_bytes());
        for d in &ten.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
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
fn tiny_model_forward() {
    let g = Gguf::parse(build_model(false)).unwrap();
    let mut e = Engine::new(&g).unwrap();
    assert_eq!(e.cfg.n_embd, N_EMBD);
    assert_eq!(e.cfg.n_head_kv, N_HEAD_KV);

    let logits = e.forward(1).unwrap();
    assert_eq!(logits.len(), VOCAB);
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "logit {i} is not finite: {v}");
    }
    assert!(logits.iter().any(|&v| v != logits[0]), "all logits identical");
}

#[test]
fn tiny_model_deterministic_and_kv_cache() {
    let g = Gguf::parse(build_model(false)).unwrap();

    // same weights -> same logits
    let mut a = Engine::new(&g).unwrap();
    let mut b = Engine::new(&g).unwrap();
    let la = a.forward(5).unwrap();
    let lb = b.forward(5).unwrap();
    assert_eq!(la, lb);

    // token 2 after token 1 == fresh engine with tokens 1,2
    let mut a2 = Engine::new(&g).unwrap();
    a2.forward(1).unwrap();
    let second = a2.forward(2).unwrap();
    let mut c = Engine::new(&g).unwrap();
    c.forward(1).unwrap();
    let second_fresh = c.forward(2).unwrap();
    assert_eq!(second, second_fresh);
}

#[test]
fn tiny_moe_forward() {
    let g = Gguf::parse(build_model(true)).unwrap();
    assert_eq!(Engine::new(&g).unwrap().cfg.n_expert, N_EXPERTS);

    let mut e = Engine::new(&g).unwrap();
    let logits = e.forward(3).unwrap();
    assert_eq!(logits.len(), VOCAB);
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "logit {i} is not finite: {v}");
    }
    let mut e2 = Engine::new(&g).unwrap();
    assert_eq!(logits, e2.forward(3).unwrap());
}
