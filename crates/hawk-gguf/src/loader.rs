use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use tracing::{debug, info};

use crate::types::{
    GgmlType, GgufError, MetadataValue, Result, TensorInfo, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC,
};

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::UnexpectedEof(self.pos))?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof(self.pos));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(std::str::from_utf8(bytes)?.to_owned())
    }

    fn read_value(&mut self, value_type: u32) -> Result<MetadataValue> {
        match value_type {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(count.min(1_048_576));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(MetadataValue::Array(arr))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

/// A single memory-mapped GGUF shard.
pub struct GgufShard {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub mmap: Mmap,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufShard {
    pub fn open(path: impl AsRef<Path>, shard_index: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: read-only memory map of an immutable GGUF model file.
        let mmap = unsafe { Mmap::map(&file)? };

        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = cur.read_u64()? as usize;
        let metadata_kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(metadata_kv_count);
        for _ in 0..metadata_kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let offset = cur.read_u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                shard_index,
            });
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };

        debug!(
            "Opened GGUF shard {}: v{}, {} tensors, {} kv pairs, data_offset={}",
            path.display(),
            version,
            tensors.len(),
            metadata.len(),
            data_offset
        );

        Ok(Self {
            path,
            version,
            alignment,
            data_offset,
            mmap,
            metadata,
            tensors,
        })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8]> {
        let start = self.data_offset + info.offset as usize;
        let end = start + info.byte_size();
        if end > self.mmap.len() {
            return Err(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                start,
                end,
                len: self.mmap.len(),
            });
        }
        Ok(&self.mmap[start..end])
    }
}

/// Unified view over single-file or multi-shard GGUF models (including Qwen4 2-shard body + PLE table).
pub struct ShardedGguf {
    pub shards: Vec<GgufShard>,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensor_index: HashMap<String, TensorInfo>,
}

impl ShardedGguf {
    /// Open a GGUF file and automatically discover sibling shards (`-00001-of-0000N.gguf`),
    /// plus an optional explicit PLE sidecar shard (`--ple`).
    pub fn open(primary_path: impl AsRef<Path>, ple_override: Option<&Path>) -> Result<Self> {
        let primary_path = primary_path.as_ref();
        let mut shard_paths = discover_sibling_shards(primary_path);
        if let Some(ple) = ple_override {
            let ple_buf = ple.to_path_buf();
            if !shard_paths.contains(&ple_buf) {
                shard_paths.push(ple_buf);
            }
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = HashMap::new();
        let mut tensor_index = HashMap::new();

        for (idx, p) in shard_paths.iter().enumerate() {
            let shard = GgufShard::open(p, idx)?;
            for (k, v) in &shard.metadata {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for t in &shard.tensors {
                tensor_index.insert(t.name.clone(), t.clone());
            }
            shards.push(shard);
        }

        info!(
            "Loaded {} GGUF shard(s): {} total tensors, arch={}",
            shards.len(),
            tensor_index.len(),
            metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
        );

        Ok(Self {
            shards,
            metadata,
            tensor_index,
        })
    }

    pub fn architecture(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    }

    pub fn is_qwen4(&self) -> bool {
        matches!(
            self.architecture(),
            "qwen4" | "qwen4exp" | "qwen4_exp" | "qwen4_moe" | "qwen4moe"
        )
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    /// Look up architecture-prefixed key (e.g. `qwen4exp.block_count`, fallback `qwen4.block_count`).
    pub fn arch_u32(&self, suffix: &str) -> Option<u32> {
        let arch = self.architecture();
        self.get_u32(&format!("{arch}.{suffix}"))
            .or_else(|| self.get_u32(&format!("qwen4exp.{suffix}")))
            .or_else(|| self.get_u32(&format!("qwen4.{suffix}")))
            .or_else(|| self.get_u32(&format!("qwen4_moe.{suffix}")))
            .or_else(|| self.get_u32(&format!("llama.{suffix}")))
    }

    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        let arch = self.architecture();
        self.get_f32(&format!("{arch}.{suffix}"))
            .or_else(|| self.get_f32(&format!("qwen4exp.{suffix}")))
            .or_else(|| self.get_f32(&format!("qwen4.{suffix}")))
            .or_else(|| self.get_f32(&format!("qwen4_moe.{suffix}")))
            .or_else(|| self.get_f32(&format!("llama.{suffix}")))
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor_index
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_owned()))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        self.shards[info.shard_index].tensor_bytes(info)
    }

    /// Total byte size across all tensors in all loaded shards.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensor_index
            .values()
            .map(|t| t.byte_size() as u64)
            .sum()
    }

    /// Summary breakdown of tensor bytes by category (PLE, MoE Routed Experts, Dense/Attention/HC, MTP).
    pub fn memory_breakdown(&self) -> ModelMemoryBreakdown {
        let mut bd = ModelMemoryBreakdown::default();
        for t in self.tensor_index.values() {
            let sz = t.byte_size() as u64;
            if t.is_ple_table() {
                bd.ple_bytes += sz;
                bd.ple_tensors += 1;
            } else if t.is_routed_moe_expert() {
                bd.moe_expert_bytes += sz;
                bd.moe_expert_tensors += 1;
            } else if t.is_mtp_tensor() {
                bd.mtp_bytes += sz;
                bd.mtp_tensors += 1;
            } else if t.is_hyper_connection() {
                bd.hyper_conn_bytes += sz;
                bd.dense_core_bytes += sz;
                bd.dense_core_tensors += 1;
            } else {
                bd.dense_core_bytes += sz;
                bd.dense_core_tensors += 1;
            }
        }
        bd
    }
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct ModelMemoryBreakdown {
    pub dense_core_bytes: u64,
    pub dense_core_tensors: usize,
    pub hyper_conn_bytes: u64,
    pub moe_expert_bytes: u64,
    pub moe_expert_tensors: usize,
    pub ple_bytes: u64,
    pub ple_tensors: usize,
    pub mtp_bytes: u64,
    pub mtp_tensors: usize,
}

impl ModelMemoryBreakdown {
    pub fn total_bytes(&self) -> u64 {
        self.dense_core_bytes + self.moe_expert_bytes + self.ple_bytes + self.mtp_bytes
    }
}

/// Auto-discover multi-shard GGUF naming pattern: `<prefix>-00001-of-00002.gguf`.
fn discover_sibling_shards(primary: &Path) -> Vec<PathBuf> {
    let fname = match primary.file_name().and_then(|s| s.to_str()) {
        Some(f) => f,
        None => return vec![primary.to_path_buf()],
    };

    if let Some(stem) = fname.strip_suffix(".gguf") {
        // Check for `-XXXXX-of-YYYYY`
        if stem.len() >= 15 {
            let suffix = &stem[stem.len() - 15..];
            if suffix.starts_with('-') && &suffix[6..10] == "-of-" {
                if let Ok(total) = suffix[10..15].parse::<usize>() {
                    let prefix = &stem[..stem.len() - 15];
                    let dir = primary.parent().unwrap_or_else(|| Path::new("."));
                    let mut found = Vec::new();
                    for idx in 1..=total {
                        let candidate = dir.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
                        if candidate.exists() {
                            found.push(candidate);
                        }
                    }
                    if !found.is_empty() {
                        return found;
                    }
                }
            }
        }
    }

    vec![primary.to_path_buf()]
}
