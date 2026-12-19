use std::collections::HashMap;

use anyhow::{anyhow, Result};
use hawk_gguf::{MetadataValue, ShardedGguf};

/// Native BPE tokenizer loaded directly from GGUF metadata (`tokenizer.ggml.*`).
/// Handles Qwen2/3/4 GPT-2 byte-level BPE decoding and special tokens without needing external tokenizer.json.
pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub im_end_id: Option<u32>,
    pub is_byte_level: bool,
    unicode_to_byte: HashMap<char, u8>,
    byte_to_unicode: [char; 256],
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &ShardedGguf) -> Result<Self> {
        let arr = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("GGUF missing tokenizer.ggml.tokens metadata"))?;

        let mut vocab = Vec::with_capacity(arr.len());
        let mut token_to_id = HashMap::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let s = match item {
                MetadataValue::String(s) => s.clone(),
                _ => String::new(),
            };
            token_to_id.insert(s.clone(), idx as u32);
            vocab.push(s);
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            for (rank, item) in merge_arr.iter().enumerate() {
                if let MetadataValue::String(line) = item {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
            }
        }

        let bos_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .or_else(|| token_to_id.get("<|im_start|>").copied())
            .unwrap_or(0);
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);
        let im_end_id = token_to_id.get("<|im_end|>").copied();

        let model_kind = gguf.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let is_byte_level = model_kind == "gpt2" || model_kind == "qwen2";

        // Collect known special control tokens (sorted longest-first for greedy splitting)
        let mut special_tokens = Vec::new();
        for tok in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            if let Some(&id) = token_to_id.get(tok) {
                special_tokens.push((tok.to_owned(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            im_end_id,
            is_byte_level,
            unicode_to_byte,
            byte_to_unicode,
        })
    }

    pub fn is_stop_token(&self, token_id: u32) -> bool {
        token_id == self.eos_id || Some(token_id) == self.im_end_id
    }

    /// Encode text into token IDs, honoring special control tokens and BPE merge rules.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;

        while !rest.is_empty() {
            // 1. Check if `rest` starts with a special token
            let mut matched_special = None;
            for (st, id) in &self.special_tokens {
                if rest.starts_with(st.as_str()) {
                    matched_special = Some((st.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                out.push(id);
                rest = &rest[len..];
                continue;
            }

            // 2. Find nearest next special token boundary
            let next_cut = self
                .special_tokens
                .iter()
                .filter_map(|(st, _)| rest.find(st.as_str()))
                .min()
                .unwrap_or(rest.len());

            let chunk = &rest[..next_cut];
            self.encode_plain_chunk(chunk, &mut out);
            rest = &rest[next_cut..];
        }

        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if !self.merges.is_empty() && self.is_byte_level {
            // Byte-level BPE merge encoding (Qwen2/3/4 production GGUFs)
            let mut symbols: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize].to_string())
                .collect();

            loop {
                if symbols.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    for ch in sym.chars() {
                        if let Some(&id) = self.token_to_id.get(&ch.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
            return;
        }

        // Greedy longest-match fallback (for synthetic/unmerged vocabularies)
        let mut pos = 0usize;
        while pos < chunk.len() {
            let mut best_len = 0usize;
            let mut best_id = None;
            let max_end = (pos + 24).min(chunk.len());
            let mut end = max_end;
            while end > pos {
                if chunk.is_char_boundary(end) {
                    let sub = &chunk[pos..end];
                    if let Some(&id) = self.token_to_id.get(sub) {
                        best_len = end - pos;
                        best_id = Some(id);
                        break;
                    }
                }
                end -= 1;
            }
            if let Some(id) = best_id {
                out.push(id);
                pos += best_len;
            } else {
                // Advance one UTF-8 scalar
                let ch = chunk[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
    }

    /// Decode a single token ID into its text fragment.
    pub fn decode_token(&self, token_id: u32) -> String {
        let Some(raw) = self.vocab.get(token_id as usize) else {
            return String::new();
        };
        if self.special_tokens.iter().any(|(s, _)| s == raw) {
            return raw.clone();
        }
        if self.is_byte_level && !self.merges.is_empty() {
            let mut bytes = Vec::with_capacity(raw.len());
            for ch in raw.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            raw.replace('▁', " ")
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            s.push_str(&self.decode_token(id));
        }
        s
    }
}

/// Standard GPT-2 / Qwen byte-to-unicode bijection table.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1u32..=0xACu32 {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFFu32 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}
