use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::types::{GgmlType, MetadataValue, Result, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

/// Minimal, spec-compliant GGUF v3 writer used to generate synthetic Qwen4 & quantized test checkpoints.
pub struct GgufWriter {
    alignment: usize,
    metadata: Vec<(String, MetadataValue)>,
    tensors: Vec<PendingTensor>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: MetadataValue) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> &mut Self {
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims,
            ggml_type,
            data,
        });
        self
    }

    pub fn write_to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        let mut written = 0usize;

        let write_all_counted = |w: &mut BufWriter<File>, buf: &[u8], cnt: &mut usize| -> Result<()> {
            w.write_all(buf)?;
            *cnt += buf.len();
            Ok(())
        };

        // Header
        write_all_counted(&mut w, &GGUF_MAGIC.to_le_bytes(), &mut written)?;
        write_all_counted(&mut w, &3u32.to_le_bytes(), &mut written)?;
        write_all_counted(&mut w, &(self.tensors.len() as u64).to_le_bytes(), &mut written)?;
        write_all_counted(&mut w, &(self.metadata.len() as u64).to_le_bytes(), &mut written)?;

        // Metadata KV pairs
        for (k, v) in &self.metadata {
            write_str(&mut w, k, &mut written)?;
            write_value_tagged(&mut w, v, &mut written)?;
        }

        // Compute tensor data offsets aligned to `self.alignment`
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_offset = 0u64;
        for t in &self.tensors {
            offsets.push(cur_offset);
            let aligned_len = align_up(t.data.len(), self.alignment);
            cur_offset += aligned_len as u64;
        }

        // Tensor info headers
        for (t, &offset) in self.tensors.iter().zip(offsets.iter()) {
            write_str(&mut w, &t.name, &mut written)?;
            write_all_counted(&mut w, &(t.dims.len() as u32).to_le_bytes(), &mut written)?;
            for &d in &t.dims {
                write_all_counted(&mut w, &d.to_le_bytes(), &mut written)?;
            }
            write_all_counted(&mut w, &(t.ggml_type as u32).to_le_bytes(), &mut written)?;
            write_all_counted(&mut w, &offset.to_le_bytes(), &mut written)?;
        }

        // Pad header to alignment
        let pad = align_up(written, self.alignment) - written;
        if pad > 0 {
            let zeros = vec![0u8; pad];
            write_all_counted(&mut w, &zeros, &mut written)?;
        }

        // Write tensor data with alignment padding
        for t in &self.tensors {
            write_all_counted(&mut w, &t.data, &mut written)?;
            let pad = align_up(t.data.len(), self.alignment) - t.data.len();
            if pad > 0 {
                let zeros = vec![0u8; pad];
                write_all_counted(&mut w, &zeros, &mut written)?;
            }
        }

        w.flush()?;
        Ok(())
    }
}

fn align_up(val: usize, align: usize) -> usize {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
    }
}

fn write_str(w: &mut BufWriter<File>, s: &str, cnt: &mut usize) -> Result<()> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    *cnt += 8 + bytes.len();
    Ok(())
}

fn value_type_id(v: &MetadataValue) -> u32 {
    match v {
        MetadataValue::U8(_) => 0,
        MetadataValue::I8(_) => 1,
        MetadataValue::U16(_) => 2,
        MetadataValue::I16(_) => 3,
        MetadataValue::U32(_) => 4,
        MetadataValue::I32(_) => 5,
        MetadataValue::F32(_) => 6,
        MetadataValue::Bool(_) => 7,
        MetadataValue::String(_) => 8,
        MetadataValue::Array(_) => 9,
        MetadataValue::U64(_) => 10,
        MetadataValue::I64(_) => 11,
        MetadataValue::F64(_) => 12,
    }
}

fn write_value_tagged(w: &mut BufWriter<File>, v: &MetadataValue, cnt: &mut usize) -> Result<()> {
    w.write_all(&value_type_id(v).to_le_bytes())?;
    *cnt += 4;
    write_value_body(w, v, cnt)
}

fn write_value_body(w: &mut BufWriter<File>, v: &MetadataValue, cnt: &mut usize) -> Result<()> {
    match v {
        MetadataValue::U8(x) => {
            w.write_all(&[*x])?;
            *cnt += 1;
        }
        MetadataValue::I8(x) => {
            w.write_all(&[*x as u8])?;
            *cnt += 1;
        }
        MetadataValue::U16(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 2;
        }
        MetadataValue::I16(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 2;
        }
        MetadataValue::U32(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 4;
        }
        MetadataValue::I32(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 4;
        }
        MetadataValue::F32(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 4;
        }
        MetadataValue::Bool(x) => {
            w.write_all(&[u8::from(*x)])?;
            *cnt += 1;
        }
        MetadataValue::String(s) => write_str(w, s, cnt)?,
        MetadataValue::Array(arr) => {
            let elem_type = arr.first().map(value_type_id).unwrap_or(8);
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(arr.len() as u64).to_le_bytes())?;
            *cnt += 12;
            for item in arr {
                write_value_body(w, item, cnt)?;
            }
        }
        MetadataValue::U64(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 8;
        }
        MetadataValue::I64(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 8;
        }
        MetadataValue::F64(x) => {
            w.write_all(&x.to_le_bytes())?;
            *cnt += 8;
        }
    }
    Ok(())
}
