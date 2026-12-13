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
                .ok_or_else(|| Error::Format(format!("{arch}.{name} missing")))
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

        Ok(Config {
            n_vocab,
            n_ctx: get("context_length").and_then(|v| v.as_usize()).unwrap_or(4096),
            n_embd,
            n_layer: need_usize("block_count")?,
            n_ff: need_usize("feed_forward_length")?,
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
            arch,
        })
    }

    /// Tensors per layer in the attention block, for sanity checks.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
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
