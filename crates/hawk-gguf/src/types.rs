use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" in little-endian
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF magic: expected 0x{GGUF_MAGIC:08X}, got 0x{0:08X}")]
    InvalidMagic(u32),
    #[error("unsupported GGUF version: {0}")]
    UnsupportedVersion(u32),
    #[error("unknown GGUF metadata value type: {0}")]
    UnknownValueType(u32),
    #[error("unknown GGML tensor type: {0}")]
    UnknownGgmlType(u32),
    #[error("unexpected EOF while reading GGUF at offset {0}")]
    UnexpectedEof(usize),
    #[error("invalid UTF-8 string in GGUF: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    #[error("metadata key not found or wrong type: {0}")]
    MetadataError(String),
    #[error("tensor data out of bounds for {name}: [{start}..{end}] > {len}")]
    TensorOutOfBounds {
        name: String,
        start: usize,
        end: usize,
        len: usize,
    },
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// GGML tensor quantization types matching upstream ggml_type discriminants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::IQ2XXS),
            17 => Ok(Self::IQ2XS),
            18 => Ok(Self::IQ3XXS),
            19 => Ok(Self::IQ1S),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            22 => Ok(Self::IQ2S),
            23 => Ok(Self::IQ4XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            other => Err(GgufError::UnknownGgmlType(other)),
        }
    }

    /// Number of logical scalar elements per quantization block.
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4NL => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS
            | Self::IQ1M
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
        }
    }

    /// Byte size of one quantization block.
    pub const fn type_size(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::Q4_0 | Self::IQ4NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ3XXS => 98,
            Self::IQ1S => 50,
            Self::IQ3S => 110,
            Self::IQ2S => 82,
            Self::IQ4XS => 136,
            Self::IQ1M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
        }
    }

    /// Compute total byte size for a tensor with `num_elements` elements.
    pub const fn byte_size(self, num_elements: usize) -> usize {
        let bs = self.block_size();
        let blocks = num_elements.div_ceil(bs);
        blocks * self.type_size()
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ2S => "IQ2_S",
            Self::IQ4XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1M => "IQ1_M",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
        }
    }
}

/// GGUF metadata value variants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

/// Metadata descriptor for a tensor inside a GGUF shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension ordering (ne[0] is fastest-varying / inner dimension).
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to the shard's `data_offset`.
    pub offset: u64,
    /// Index of the shard owning this tensor.
    pub shard_index: usize,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d)) as usize
    }

    pub fn byte_size(&self) -> usize {
        self.ggml_type.byte_size(self.num_elements())
    }

    /// Returns true if this tensor belongs to Qwen4 Per-Layer N-gram Embeddings (PLE / Engram)
    /// which should remain in System RAM via lazy mmap on 16GB VRAM APUs.
    pub fn is_ple_table(&self) -> bool {
        let n = self.name.as_str();
        n.contains("ple.")
            || n.contains("ple_")
            || n.contains("ngram")
            || n.contains("engram")
            || n.contains("per_layer_emb")
    }

    /// Returns true if this tensor is a routed MoE expert weight matrix.
    pub fn is_routed_moe_expert(&self) -> bool {
        let n = self.name.as_str();
        n.contains("_exps.") || n.contains(".experts.") || n.contains("ffn_gate_exps")
            || n.contains("ffn_up_exps") || n.contains("ffn_down_exps")
    }

    /// Returns true if this tensor is a Qwen4 Hyper-Connection residual mixer/combiner.
    pub fn is_hyper_connection(&self) -> bool {
        let n = self.name.as_str();
        n.contains("hc_") || n.contains(".hc.") || n.contains("hyper_conn")
    }

    /// Returns true if this tensor belongs to the Multi-Token Prediction (MTP) drafter head.
    pub fn is_mtp_tensor(&self) -> bool {
        self.name.contains("mtp.") || self.name.starts_with("mtp_")
    }
}
