//! Tokenizer reconstructed from GGUF metadata.
//!
//! Two families are supported:
//! - `gpt2`-style byte-level BPE (llama-3, qwen2, ...): GPT-2 pre-tokenization,
//!   byte<->unicode mapping, then merge-rank BPE.
//! - `llama`-style SentencePiece: unigram Viterbi over `▁`-prefixed text with
//!   byte fallback (`<0xXX>` tokens).

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

pub struct Tokenizer {
    /// Raw byte form of every token, for decoding.
    pub token_bytes: Vec<Vec<u8>>,
    /// Token strings exactly as stored in the file, for encoding.
    token_str: Vec<String>,
    pub token_type: Vec<i32>,
    pub scores: Vec<f32>,
    merge_rank: HashMap<(String, String), u32>,
    token_to_id: HashMap<String, u32>,
    pub model: String,
    pub pre: String,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    max_piece_len: usize,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let get = |k: &str| g.meta(k);

        let toks = get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Format("tokenizer.ggml.tokens missing".into()))?;
        let token_str: Vec<String> = toks
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| String::from_utf8_lossy(v.as_bytes().unwrap_or(b"")).into())
            })
            .collect();

        let model = get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();
        let pre = get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let scores: Vec<f32> = get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; token_str.len()]);

        let token_type: Vec<i32> = get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| match v {
                        crate::gguf::MetaValue::I32(i) => *i,
                        crate::gguf::MetaValue::U32(u) => *u as i32,
                        _ => 0,
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![1; token_str.len()]);

        let mut merge_rank = HashMap::new();
        if let Some(merges) = get("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_rank.insert((a.to_string(), b.to_string()), rank as u32);
                    }
                }
            }
        }

        let mut token_to_id = HashMap::with_capacity(token_str.len());
        for (i, s) in token_str.iter().enumerate() {
            token_to_id.entry(s.clone()).or_insert(i as u32);
        }

        // Decoding table: convert stored token strings to raw bytes.
        let is_bpe = model == "gpt2" || model == "bert" || !merge_rank.is_empty();
        let mut token_bytes = Vec::with_capacity(token_str.len());
        for (i, s) in token_str.iter().enumerate() {
            let ty = token_type.get(i).copied().unwrap_or(1);
            let bytes = if ty == 6 && s.starts_with("<0x") && s.ends_with('>') {
                // byte token "<0xAB>"
                u8::from_str_radix(&s[3..5], 16).map(|b| vec![b]).unwrap_or_default()
            } else if is_bpe {
                let mut out = Vec::new();
                for c in s.chars() {
                    match unicode_to_byte(c) {
                        Some(b) => out.push(b),
                        None => out.extend_from_slice(c.to_string().as_bytes()),
                    }
                }
                out
            } else {
                // SentencePiece: "▁" is a space
                let mut out = Vec::new();
                for c in s.chars() {
                    if c == '▁' {
                        out.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            };
            token_bytes.push(bytes);
        }

        let max_piece_len = token_str.iter().map(|s| s.chars().count()).max().unwrap_or(1);

        Ok(Tokenizer {
            token_bytes,
            token_str,
            token_type,
            scores,
            merge_rank,
            token_to_id,
            model,
            pre,
            bos: get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u32()),
            eos: get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u32()),
            add_bos: get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            add_eos: get("tokenizer.ggml.add_eos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            max_piece_len: max_piece_len.min(64),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_str.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        matches!(self.token_type.get(id as usize), Some(3) | Some(4))
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos {
                ids.push(b);
            }
        }
        if self.merge_rank.is_empty() {
            ids.extend(self.encode_spm(text));
        } else {
            ids.extend(self.encode_bpe(text));
        }
        if self.add_eos {
            if let Some(e) = self.eos {
                ids.push(e);
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(b) = self.token_bytes.get(id as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    pub fn decode_str(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode(ids)).into_owned()
    }

    // ---- byte-level BPE ----

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for chunk in gpt2_split(text) {
            // bytes -> mapped unicode chars -> one symbol per char
            let mut syms: Vec<String> = chunk
                .bytes()
                .map(|b| byte_to_unicode(b).to_string())
                .collect();

            // merge greedily by lowest rank
            loop {
                let mut best: Option<(usize, u32)> = None;
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some(&r) = self.merge_rank.get(&(syms[i].clone(), syms[i + 1].clone()))
                    {
                        if best.map_or(true, |(_, br)| r < br) {
                            best = Some((i, r));
                        }
                    }
                }
                let Some((i, _)) = best else { break };
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                syms.splice(i..i + 2, [merged]);
            }

            for s in syms {
                match self.token_to_id.get(&s) {
                    Some(&id) => ids.push(id),
                    None => {
                        // last resort: per-char lookup
                        for c in s.chars() {
                            if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                                ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        ids
    }

    // ---- SentencePiece unigram ----

    fn encode_spm(&self, text: &str) -> Vec<u32> {
        let replaced: Vec<char> = text
            .chars()
            .flat_map(|c| {
                if c == ' ' {
                    let mut buf = [0u8; 4];
                    '▁'.encode_utf8(&mut buf).chars().collect::<Vec<_>>()
                } else {
                    vec![c]
                }
            })
            .collect();
        let n = replaced.len();
        if n == 0 {
            return Vec::new();
        }

        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut prev: Vec<(usize, Vec<u32>)> = vec![(0, Vec::new()); n + 1];
        best[0] = 0.0;

        for i in 0..n {
            if best[i] == f32::NEG_INFINITY {
                continue;
            }
            // try all pieces starting at i
            let max_j = (i + self.max_piece_len).min(n);
            for j in (i + 1)..=max_j {
                let sub: String = replaced[i..j].iter().collect();
                if let Some(&id) = self.token_to_id.get(&sub) {
                    let score = best[i] + self.scores[id as usize];
                    if score > best[j] {
                        best[j] = score;
                        prev[j] = (i, vec![id]);
                    }
                }
            }
            // byte fallback for this single char
            let mut buf = [0u8; 4];
            let bytes = replaced[i].encode_utf8(&mut buf).as_bytes().to_vec();
            let mut byte_ids = Vec::new();
            let mut ok = true;
            for b in bytes {
                match self.token_to_id.get(&format!("<0x{b:02X}>")) {
                    Some(&id) => byte_ids.push(id),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let score = best[i] - 100.0;
                if score > best[i + 1] {
                    best[i + 1] = score;
                    prev[i + 1] = (i, byte_ids);
                }
            }
        }

        // walk back
        let mut out = Vec::new();
        let mut j = n;
        while j > 0 {
            let (i, ref ids) = prev[j];
            if i == j {
                break; // unreachable
            }
            out.extend(ids.iter().rev()); // reversed below
            j = i;
        }
        out.reverse();
        out
    }
}

/// GPT-2 pre-tokenization split points, following the original regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_split(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = chars[i].0;
        let mut j = i;

        // contractions
        const CONTRA: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
        let rest: String = chars[i..n.min(i + 3)].iter().map(|(_, c)| *c).collect();
        let mut matched = false;
        for c in CONTRA {
            if rest.starts_with(c) {
                j = i + c.chars().count();
                matched = true;
                break;
            }
        }

        if !matched {
            let c0 = chars[i].1;
            let is_space = c0 == ' ';
            let mut k = i;
            if is_space {
                k += 1;
            }
            let class = chars.get(k).map(|(_, c)| classify(*c));
            match class {
                Some(cls) if k < n => {
                    // consume the run of the class
                    let mut m = k;
                    while m < n && classify(chars[m].1) == cls {
                        m += 1;
                    }
                    // whitespace run followed by non-space: the (?!\S)
                    // alternative gives back one space so it can attach to the
                    // next word
                    if cls == Class::Space && m < n && m - i >= 2 {
                        m -= 1;
                    }
                    j = m;
                }
                _ => {
                    // trailing whitespace
                    let mut m = i;
                    while m < n && classify(chars[m].1) == Class::Space {
                        m += 1;
                    }
                    j = m.max(i + 1);
                }
            }
        }

        let end = chars.get(j).map(|(p, _)| *p).unwrap_or(text.len());
        out.push(&text[start..end]);
        i = j;
    }
    out
}

#[derive(PartialEq, Clone, Copy)]
enum Class {
    Letter,
    Number,
    Other,
    Space,
}

fn classify(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Number
    } else {
        Class::Other
    }
}

/// GPT-2 byte<->printable-unicode mapping.
fn byte_to_unicode(b: u8) -> char {
    let b = b as u32;
    let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if printable {
        char::from_u32(b).unwrap()
    } else {
        let mut n = 0;
        for x in 0..b {
            let p = (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
            if !p {
                n += 1;
            }
        }
        char::from_u32(256 + n).unwrap()
    }
}

fn unicode_to_byte(c: char) -> Option<u8> {
    let v = c as u32;
    if (33..=126).contains(&v) || (161..=172).contains(&v) || (174..=255).contains(&v) {
        return Some(v as u8);
    }
    if v >= 256 {
        // reverse of the "unused byte" assignment
        let mut n = 0;
        for b in 0..256u32 {
            let p = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            if !p {
                if 256 + n == v {
                    return Some(b as u8);
                }
                n += 1;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_mapping_roundtrip() {
        for b in 0..=255u8 {
            assert_eq!(unicode_to_byte(byte_to_unicode(b)), Some(b));
        }
    }

    #[test]
    fn gpt2_split_basic() {
        assert_eq!(gpt2_split("hello world"), vec!["hello", " world"]);
        assert_eq!(gpt2_split("a  b"), vec!["a", " ", " b"]);
        assert_eq!(gpt2_split("123 abc!"), vec!["123", " abc", "!"]);
        assert_eq!(gpt2_split("it's fine"), vec!["it", "'s", " fine"]);
        // Arabic text: letters should stay together
        let parts = gpt2_split("مرحبا يا عالم");
        assert_eq!(parts, vec!["مرحبا", " يا", " عالم"]);
    }
}
