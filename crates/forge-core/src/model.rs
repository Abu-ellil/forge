//! Model configuration and tensor map, extracted from GGUF metadata.
//!
//! Supports the `llama` family naming (llama, qwen2, mistral, ...): the
//! architecture string in the metadata selects the key prefix.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};

/// Hyper-parameters needed to run a transformer.
#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub attn_qkv_bias: bool,
    /// Number of experts in MoE layers (0 for dense models).
    pub n_expert: usize,
    /// Experts activated per token.
    pub n_expert_used: usize,
    /// Per-layer expert FFN width (`expert_feed_forward_length`, broadcast).
    pub n_ff_exp: Vec<usize>,
    /// Shared-expert FFN width (0 = none / same as dense FFN).
    pub n_ff_shexp: usize,
    /// Hyper-connection multiplicity (1 = plain residual stream).
    pub hc_mult: usize,
    /// Hyper-connection low-rank bottleneck width.
    pub hc_low_rank: usize,
    /// GatedDeltaNet (linear attention) dimensions; 0 for dense models.
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    /// Per-layer attention compression ratios (QSA layers; 0 = GatedDeltaNet/dense).
    pub compress_ratios: Vec<u32>,
    /// Per-layer: recurrent (linear-attention) instead of full attention.
    pub recurrent: Vec<bool>,
    /// Every Nth layer is full attention (0 = unset).
    pub full_attention_interval: usize,
    /// QSA indexer dimensions.
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    /// PLE n-gram embedding: layers carrying it and its shape parameters.
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub n_embd_per_layer: usize,
    /// MoE expert weight scale (1.0 default).
    pub expert_weights_scale: f32,
    /// PLE n-gram hash constants.
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    /// MTP/NextN layers included in `block_count` (0 for most models).
    pub n_layer_nextn: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Format("general.architecture missing".into()))?
            .to_string();

        let get = |name: &str| -> Option<&crate::gguf::MetaValue> {
            g.meta(&format!("{arch}.{name}"))
        };
        let need_usize = |name: &str| -> Result<usize> {
            get(name)
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    get(name)
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_usize())
                })
                .ok_or_else(|| Error::Format(format!("{arch}.{name} missing")))
        };
        let get_usize_arr = |name: &str| -> Vec<usize> {
            use crate::gguf::MetaValue;
            match get(name) {
                Some(MetaValue::Array(a)) => {
                    a.iter().filter_map(|v| v.as_usize()).collect()
                }
                Some(v) => v.as_usize().map(|x| vec![x]).unwrap_or_default(),
                None => Vec::new(),
            }
        };
        let get_u64_arr = |name: &str| -> Vec<u64> {
            use crate::gguf::MetaValue;
            match get(name) {
                Some(MetaValue::Array(a)) => a.iter().filter_map(|v| v.as_u64()).collect(),
                Some(v) => v.as_u64().map(|x| vec![x]).unwrap_or_default(),
                None => Vec::new(),
            }
        };
        let expand = |mut v: Vec<usize>, n: usize| -> Vec<usize> {
            if v.is_empty() {
                return vec![0; n];
            }
            if v.len() == 1 {
                return vec![v[0]; n];
            }
            v.resize(n, *v.last().unwrap_or(&0));
            v.truncate(n);
            v
        };

        let n_embd = need_usize("embedding_length")?;
        let n_head = need_usize("attention.head_count")?;
        let n_head_kv = get("attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(n_head);
        let head_dim = get("attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(n_embd / n_head);

        let n_vocab = g
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .or_else(|| get("vocab_size").and_then(|v| v.as_usize()))
            .ok_or_else(|| Error::Format("vocabulary size unknown".into()))?;

        let rope_dim = get("rope.dimension_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim);

        let n_layer = need_usize("block_count")?;
        let n_ff = get("feed_forward_length")
            .and_then(|v| v.as_usize())
            .or_else(|| get("expert_feed_forward_length").and_then(|v| v.as_usize()))
            .ok_or_else(|| Error::Format(format!("{arch}.feed_forward_length missing")))?;

        let full_attention_interval = get("full_attention_interval")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let recurrent = {
            use crate::gguf::MetaValue;
            let from_meta: Vec<bool> = match get("attention.recurrent_layers") {
                Some(MetaValue::Array(a)) => a
                    .iter()
                    .map(|v| match v {
                        MetaValue::Bool(b) => *b,
                        MetaValue::U32(x) => *x != 0,
                        MetaValue::I32(x) => *x != 0,
                        _ => false,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            if !from_meta.is_empty() {
                let mut r = from_meta;
                r.resize(n_layer, false);
                r
            } else if full_attention_interval > 0 {
                (0..n_layer)
                    .map(|i| (i + 1) % full_attention_interval != 0)
                    .collect()
            } else {
                vec![false; n_layer]
            }
        };

        Ok(Config {
            n_vocab,
            n_ctx: get("context_length").and_then(|v| v.as_usize()).unwrap_or(4096),
            n_embd,
            n_layer,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps: get("attention.layer_norm_rms_epsilon")
                .and_then(|v| v.as_f32())
                .unwrap_or(1e-5),
            rope_theta: get("rope.freq_base").and_then(|v| v.as_f32()).unwrap_or(10_000.0),
            rope_dim,
            attn_qkv_bias: g.tensor_info("blk.0.attn_q.bias").is_some(),
            n_expert: get("expert_count").and_then(|v| v.as_usize()).unwrap_or(0),
            n_expert_used: get("expert_used_count").and_then(|v| v.as_usize()).unwrap_or(0),
            n_ff_exp: expand(get_usize_arr("expert_feed_forward_length"), n_layer),
            n_ff_shexp: get("expert_shared_feed_forward_length")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            hc_mult: get("hyper_connection.count")
                .and_then(|v| v.as_usize())
                .unwrap_or(1),
            hc_low_rank: get("hyper_connection.low_rank")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            ssm_d_conv: get("ssm.conv_kernel").and_then(|v| v.as_usize()).unwrap_or(0),
            ssm_d_inner: get("ssm.inner_size").and_then(|v| v.as_usize()).unwrap_or(0),
            ssm_d_state: get("ssm.state_size").and_then(|v| v.as_usize()).unwrap_or(0),
            ssm_dt_rank: get("ssm.time_step_rank").and_then(|v| v.as_usize()).unwrap_or(0),
            ssm_n_group: get("ssm.group_count").and_then(|v| v.as_usize()).unwrap_or(0),
            compress_ratios: get_usize_arr("attention.compress_ratios")
                .iter()
                .map(|&x| x as u32)
                .collect(),
            recurrent,
            full_attention_interval,
            indexer_heads: get("attention.indexer.head_count")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            indexer_dim: get("attention.indexer.key_length")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            indexer_top_k: get("attention.indexer.top_k")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            ple_layers: get_usize_arr("ple.layers"),
            ple_ngram_size: get("ple.ngram_size").and_then(|v| v.as_usize()).unwrap_or(0),
            ple_heads_per_ngram: get("ple.heads_per_ngram")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            ple_conv_kernel: get("ple.conv_kernel").and_then(|v| v.as_usize()).unwrap_or(0),
            n_embd_per_layer: get("embedding_length_per_layer_input")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            expert_weights_scale: match get("expert_weights_scale") {
                Some(crate::gguf::MetaValue::F32(x)) => *x,
                Some(crate::gguf::MetaValue::F64(x)) => *x as f32,
                _ => 1.0,
            },
            ple_layer_multipliers: get_u64_arr("ple.layer_multipliers"),
            ple_head_offsets: get_u64_arr("ple.head_offsets"),
            ple_head_vocab_sizes: get_u64_arr("ple.head_vocab_sizes"),
            ple_eos_token_id: get("ple.eos_token_id").and_then(|v| v.as_u32()).unwrap_or(0),
            ple_image_token_id: get("ple.image_token_id").and_then(|v| v.as_u32()).unwrap_or(0),
            n_layer_nextn: get("nextn_predict_layers").and_then(|v| v.as_usize()).unwrap_or(0),
            arch,
        })
    }

    /// Tensors per layer in the attention block, for sanity checks.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Qwen4 (`qwen4exp` / `qwen4_moe`) hybrid architecture.
    pub fn is_qwen4exp(&self) -> bool {
        self.arch == "qwen4exp" || self.arch.starts_with("qwen4")
    }

    /// Whether layer `il` uses recurrent (GatedDeltaNet) attention.
    pub fn is_recurrent(&self, il: usize) -> bool {
        self.recurrent.get(il).copied().unwrap_or(false)
    }

    /// Width of the hyper-connection residual stream.
    pub fn hc_dim(&self) -> usize {
        self.hc_mult * self.n_embd
    }

    /// Trunk layers excluding any MTP/NextN blocks counted in `block_count`.
    pub fn trunk_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.n_layer_nextn).max(1)
    }
}

/// Index of all tensors by name.
pub struct TensorMap<'a> {
    pub map: HashMap<&'a str, &'a TensorInfo>,
}

impl<'a> TensorMap<'a> {
    pub fn new(g: &'a Gguf) -> Self {
        let map = g.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        TensorMap { map }
    }

    pub fn get(&self, name: &str) -> Option<&'a TensorInfo> {
        self.map.get(name).copied()
    }

    pub fn require(&self, name: &str) -> Result<&'a TensorInfo> {
        self.get(name)
            .ok_or_else(|| Error::Format(format!("tensor '{name}' missing")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Gguf, GGUF_MAGIC};

    fn put_string(b: &mut Vec<u8>, s: &[u8]) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s);
    }
    fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
        put_string(b, k.as_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
        put_string(b, k.as_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        put_string(b, v.as_bytes());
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

    #[test]
    fn parses_qwen4exp_config() {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensors
        b.extend_from_slice(&24u64.to_le_bytes()); // kv pairs
        kv_str(&mut b, "general.architecture", "qwen4exp");
        kv_u32(&mut b, "qwen4exp.embedding_length", 2048);
        kv_u32(&mut b, "qwen4exp.attention.head_count", 16);
        kv_u32(&mut b, "qwen4exp.attention.head_count_kv", 4);
        kv_u32(&mut b, "qwen4exp.attention.key_length", 128);
        kv_u32(&mut b, "qwen4exp.context_length", 1_048_576);
        kv_u32(&mut b, "qwen4exp.block_count", 40);
        kv_u32(&mut b, "qwen4exp.feed_forward_length", 5120);
        kv_u32(&mut b, "qwen4exp.expert_count", 256);
        kv_u32(&mut b, "qwen4exp.expert_used_count", 8);
        kv_arr_u32(&mut b, "qwen4exp.expert_feed_forward_length", &[1024]);
        kv_u32(&mut b, "qwen4exp.expert_shared_feed_forward_length", 5120);
        kv_u32(&mut b, "qwen4exp.hyper_connection.count", 4);
        kv_u32(&mut b, "qwen4exp.hyper_connection.low_rank", 32);
        kv_u32(&mut b, "qwen4exp.ssm.conv_kernel", 4);
        kv_u32(&mut b, "qwen4exp.ssm.inner_size", 4096);
        kv_u32(&mut b, "qwen4exp.ssm.state_size", 128);
        kv_u32(&mut b, "qwen4exp.ssm.time_step_rank", 32);
        kv_u32(&mut b, "qwen4exp.ssm.group_count", 4);
        kv_u32(&mut b, "qwen4exp.full_attention_interval", 4);
        kv_u32(&mut b, "qwen4exp.attention.indexer.head_count", 64);
        kv_u32(&mut b, "qwen4exp.attention.indexer.key_length", 128);
        kv_u32(&mut b, "qwen4exp.attention.indexer.top_k", 2048);
        // tokens (vocab)
        put_string(&mut b, b"tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        put_string(&mut b, b"a");
        put_string(&mut b, b"b");
        while b.len() % 32 != 0 {
            b.push(0);
        }

        let g = Gguf::parse(b).unwrap();
        let c = Config::from_gguf(&g).unwrap();
        assert!(c.is_qwen4exp());
        assert_eq!(c.n_layer, 40);
        assert_eq!(c.hc_mult, 4);
        assert_eq!(c.hc_dim(), 8192);
        assert_eq!(c.hc_low_rank, 32);
        assert_eq!(c.n_expert, 256);
        assert_eq!(c.n_expert_used, 8);
        assert_eq!(c.n_ff_exp.len(), 40);
        assert!(c.n_ff_exp.iter().all(|&x| x == 1024));
        assert_eq!(c.n_ff_shexp, 5120);
        assert_eq!(c.ssm_d_state, 128);
        assert_eq!(c.ssm_n_group, 4);
        assert!(c.is_recurrent(0) && c.is_recurrent(1) && c.is_recurrent(2));
        assert!(!c.is_recurrent(3));
        assert!(c.is_recurrent(4));
        assert_eq!(c.indexer_heads, 64);
        assert_eq!(c.indexer_top_k, 2048);
    }
}
