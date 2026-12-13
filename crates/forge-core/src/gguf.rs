//! GGUF container format parser (versions 2 and 3).
//!
//! Layout (little endian):
//! ```text
//! u32 magic "GGUF"
//! u32 version
//! u64 tensor_count
//! u64 metadata_kv_count
//! [kv]*          key: string, type: u32, value
//! [tensor_info]* name: string, n_dims: u32, dims: [u64], type: u32, offset: u64
//! padding to alignment
//! tensor data
//! ```
//! A string is `u64 length` followed by raw bytes (not necessarily UTF-8 for
//! tokenizer entries, so we keep them as bytes).

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::quant::GgmlType;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" as LE u32

/// A metadata value stored in the GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(Vec<u8>),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetaValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U64(v) => Some(*v),
            MetaValue::U32(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetaValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            MetaValue::Str(v) => Some(v),
            _ => None,
        }
    }

    /// UTF-8 view of a string value (may fail for tokenizer tokens).
    pub fn as_str(&self) -> Option<&str> {
        self.as_bytes().and_then(|b| std::str::from_utf8(b).ok())
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// One tensor entry from the header.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions exactly as stored in the file (fastest-varying first).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn nelements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn nbytes(&self) -> u64 {
        self.ty.nbytes(self.nelements() as usize) as u64
    }
}

/// A parsed GGUF file (header + raw data kept in memory).
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    data: Vec<u8>,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let bytes = fs::read(path)?;
        Self::parse(bytes)
    }

    pub fn parse(bytes: Vec<u8>) -> Result<Gguf> {
        let mut c = Cursor::new(&bytes);

        let magic = c.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(Error::Format(format!(
                "bad GGUF magic: 0x{magic:08x} (expected 0x{GGUF_MAGIC:08x})"
            )));
        }
        let version = c.read_u32()?;
        if version != 2 && version != 3 {
            return Err(Error::Unsupported(format!("GGUF version {version}")));
        }
        let tensor_count = c.read_u64()?;
        let kv_count = c.read_u64()?;

        let mut metadata = Vec::with_capacity(kv_count.min(4096) as usize);
        for _ in 0..kv_count {
            let key = c.read_string_utf8()?;
            let value = c.read_meta_value(0)?;
            metadata.push((key, value));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
        for _ in 0..tensor_count {
            let name = c.read_string_utf8()?;
            let n_dims = c.read_u32()? as usize;
            if n_dims > 8 {
                return Err(Error::Format(format!(
                    "tensor '{name}': {n_dims} dimensions is absurd"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.read_u64()?);
            }
            let ty = GgmlType::from_u32(c.read_u32()?);
            let offset = c.read_u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
            });
        }

        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Format(format!("bad alignment {alignment}")));
        }

        let tensor_data_offset = align_up(c.pos as u64, alignment);
        if tensor_data_offset > bytes.len() as u64 {
            return Err(Error::Format("tensor data offset past end of file".into()));
        }

        // Validate that every tensor fits in the file.
        for t in &tensors {
            let end = tensor_data_offset + t.offset + t.nbytes();
            if end > bytes.len() as u64 {
                return Err(Error::Format(format!(
                    "tensor '{}' ({}-id{} {} bytes at offset {}) overflows file of {} bytes (data starts at {})",
                    t.name,
                    t.ty.name(),
                    t.ty.id(),
                    t.nbytes(),
                    t.offset,
                    bytes.len(),
                    tensor_data_offset
                )));
            }
        }

        Ok(Gguf {
            version,
            metadata,
            tensors,
            alignment,
            tensor_data_offset,
            data: bytes,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Raw bytes of a tensor.
    pub fn tensor_data(&self, info: &TensorInfo) -> &[u8] {
        let start = self.tensor_data_offset as usize + info.offset as usize;
        &self.data[start..start + info.nbytes() as usize]
    }

    pub fn tensor_data_by_name(&self, name: &str) -> Option<&[u8]> {
        self.tensor_info(name).map(|t| self.tensor_data(t))
    }

    pub fn file_data(&self) -> &[u8] {
        &self.data
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(Error::Format(format!(
                "unexpected end of file (wanted {n} bytes at {}, file is {} bytes)",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_u64()?;
        let remaining = (self.buf.len() - self.pos) as u64;
        if len > remaining {
            return Err(Error::Format(format!(
                "string length {len} exceeds remaining file size {remaining}"
            )));
        }
        self.take(len as usize)
    }

    fn read_string_utf8(&mut self) -> Result<String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| Error::Format(format!("invalid UTF-8 string in header: {e}")))
    }

    fn read_meta_value(&mut self, depth: u32) -> Result<MetaValue> {
        if depth > 4 {
            return Err(Error::Format("metadata array nested too deep".into()));
        }
        let ty = self.read_u32()?;
        Ok(match ty {
            0 => MetaValue::U8(self.read_u8()?),
            1 => MetaValue::I8(self.read_i8()?),
            2 => MetaValue::U16(self.read_u16()?),
            3 => MetaValue::I16(self.read_i16()?),
            4 => MetaValue::U32(self.read_u32()?),
            5 => MetaValue::I32(self.read_i32()?),
            6 => MetaValue::F32(self.read_f32()?),
            7 => MetaValue::Bool(self.read_bool()?),
            8 => MetaValue::Str(self.read_bytes()?.to_vec()),
            9 => {
                let elem_ty = self.read_u32()?;
                let len = self.read_u64()?;
                // Every element takes at least one byte.
                let remaining = (self.buf.len() - self.pos) as u64;
                if len > remaining {
                    return Err(Error::Format(format!(
                        "array length {len} exceeds remaining file size {remaining}"
                    )));
                }
                let mut items = Vec::with_capacity(len.min(1 << 20) as usize);
                for _ in 0..len {
                    items.push(self.read_meta_value_typed(elem_ty, depth + 1)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.read_u64()?),
            11 => MetaValue::I64(self.read_i64()?),
            12 => MetaValue::F64(self.read_f64()?),
            other => {
                return Err(Error::Format(format!(
                    "unknown metadata value type {other}"
                )))
            }
        })
    }

    /// Read a value of a known type (used for array elements, where the type
    /// is declared once for the whole array).
    fn read_meta_value_typed(&mut self, ty: u32, depth: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.read_u8()?),
            1 => MetaValue::I8(self.read_i8()?),
            2 => MetaValue::U16(self.read_u16()?),
            3 => MetaValue::I16(self.read_i16()?),
            4 => MetaValue::U32(self.read_u32()?),
            5 => MetaValue::I32(self.read_i32()?),
            6 => MetaValue::F32(self.read_f32()?),
            7 => MetaValue::Bool(self.read_bool()?),
            8 => MetaValue::Str(self.read_bytes()?.to_vec()),
            9 => {
                let elem_ty = self.read_u32()?;
                let len = self.read_u64()?;
                let remaining = (self.buf.len() - self.pos) as u64;
                if len > remaining {
                    return Err(Error::Format(format!(
                        "array length {len} exceeds remaining file size {remaining}"
                    )));
                }
                let mut items = Vec::with_capacity(len.min(1 << 20) as usize);
                for _ in 0..len {
                    items.push(self.read_meta_value_typed(elem_ty, depth + 1)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.read_u64()?),
            11 => MetaValue::I64(self.read_i64()?),
            12 => MetaValue::F64(self.read_f64()?),
            other => return Err(Error::Format(format!("unknown array element type {other}"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_string(out: &mut Vec<u8>, s: &[u8]) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s);
    }

    /// Build a minimal GGUF file in memory.
    fn synthetic_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&2u64.to_le_bytes()); // kv count

        // kv 1: general.architecture = "llama"
        put_string(&mut b, b"general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes()); // STRING
        put_string(&mut b, b"llama");

        // kv 2: llama.block_count = 1 (U32)
        put_string(&mut b, b"llama.block_count");
        b.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        b.extend_from_slice(&1u32.to_le_bytes());

        // tensor: "tok_embd.weight", dims [3, 2], F32, offset 0
        put_string(&mut b, b"tok_embd.weight");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());

        // pad to 32
        while b.len() % 32 != 0 {
            b.push(0);
        }
        // tensor data: 6 floats
        for i in 0..6 {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn parse_synthetic() {
        let g = Gguf::parse(synthetic_gguf()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.alignment, 32);
        assert_eq!(
            g.meta("general.architecture").unwrap().as_str(),
            Some("llama")
        );
        assert_eq!(g.meta("llama.block_count").unwrap().as_u32(), Some(1));
        let t = g.tensor_info("tok_embd.weight").unwrap();
        assert_eq!(t.dims, vec![3, 2]);
        assert_eq!(t.nelements(), 6);
        assert_eq!(t.nbytes(), 24);
        let data = g.tensor_data(t);
        for i in 0..6 {
            let v = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(v, i as f32);
        }
    }

    #[test]
    fn rejects_bad_magic() {
        let mut b = synthetic_gguf();
        b[0] = 0;
        assert!(Gguf::parse(b).is_err());
    }

    #[test]
    fn rejects_truncated() {
        let mut b = synthetic_gguf();
        b.truncate(b.len() - 10);
        assert!(Gguf::parse(b).is_err());
    }
}
