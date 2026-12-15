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
use std::path::{Path, PathBuf};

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

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            MetaValue::U64(v) => Some(*v as usize),
            MetaValue::U32(v) => Some(*v as usize),
            MetaValue::I32(v) if *v >= 0 => Some(*v as usize),
            MetaValue::I64(v) if *v >= 0 => Some(*v as usize),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U64(v) => Some(*v),
            MetaValue::U32(v) => Some(*v as u64),
            MetaValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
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
    /// Byte offset relative to the start of the tensor data section of its shard.
    pub offset: u64,
    /// Index of the shard (file) this tensor lives in; 0 for single files.
    pub shard: usize,
}

impl TensorInfo {
    pub fn nelements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn nbytes(&self) -> u64 {
        self.ty.nbytes(self.nelements() as usize) as u64
    }
}

/// Backing bytes of one GGUF file or shard: owned (in-memory parses/tests)
/// or memory-mapped (real files, so a 28 GB model does not need 28 GB of RAM).
pub enum ShardData {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

impl ShardData {
    fn as_slice(&self) -> &[u8] {
        match self {
            ShardData::Owned(v) => v,
            ShardData::Mapped(m) => m,
        }
    }
}

/// One physical file of a (possibly split) GGUF model.
pub struct Shard {
    data: ShardData,
    tensor_data_offset: u64,
}

impl Shard {
    fn as_slice(&self) -> &[u8] {
        self.data.as_slice()
    }
}

struct ParsedHeader {
    version: u32,
    metadata: Vec<(String, MetaValue)>,
    tensors: Vec<TensorInfo>,
    alignment: u64,
    tensor_data_offset: u64,
}

/// A parsed GGUF file (header + tensor metadata; weight bytes stay in the
/// memory-mapped shards and are paged in on demand).
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Offset of tensor data in the *first* shard (kept for compatibility).
    pub tensor_data_offset: u64,
    shards: Vec<Shard>,
}

impl Gguf {
    /// Open a GGUF file, memory-mapped. If the file name follows the split
    /// convention (`name-00001-of-00002.gguf`), all shards are loaded and
    /// merged transparently.
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let path = path.as_ref();
        match split_paths(path) {
            Some(paths) => Self::open_shards(&paths),
            None => Self::open_shards(&[path.to_path_buf()]),
        }
    }

    fn open_shards(paths: &[PathBuf]) -> Result<Gguf> {
        let mut paths = paths.to_vec();
        // llama.cpp-style split: shard 2 may ship under a different name
        // (e.g. Qwen4's shared `*-ngram-Q8_0.gguf`). Resolve it locally
        // instead of forcing a 20 GB copy.
        if paths.len() > 1 {
            for idx in 0..paths.len() {
                if paths[idx].exists() {
                    continue;
                }
                let Some(name) = paths[idx].file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let stem = name.strip_suffix(".gguf").unwrap_or(name);
                let Some((_, count_s)) = stem.split_once("-of-") else {
                    continue;
                };
                let dir = paths[idx].parent().unwrap_or(Path::new("."));
                let candidates: Vec<PathBuf> = std::fs::read_dir(dir)
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.to_str().map_or(false, |s| {
                            s.contains("ngram") && s.ends_with(".gguf") && s.contains(count_s)
                        })
                    })
                    .collect();
                if let Some(found) = candidates.first() {
                    paths[idx] = found.clone();
                }
            }
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut metadata: Vec<(String, MetaValue)> = Vec::new();
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut version = 0u32;
        let mut alignment = 32u64;
        let mut first_offset = 0u64;

        for (idx, p) in paths.iter().enumerate() {
            let file = fs::File::open(p)
                .map_err(|e| Error::Format(format!("cannot open {}: {e}", p.display())))?;
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|e| Error::Format(format!("cannot mmap {}: {e}", p.display())))?;
            let h = Self::parse_header(mmap.as_ref(), idx)?;
            if idx == 0 {
                version = h.version;
                alignment = h.alignment;
                first_offset = h.tensor_data_offset;
                metadata = h.metadata;
            } else {
                // later shards repeat the metadata; keep only missing keys
                for (k, v) in h.metadata {
                    if !metadata.iter().any(|(ek, _)| *ek == k) {
                        metadata.push((k, v));
                    }
                }
            }
            tensors.extend(h.tensors);
            shards.push(Shard {
                data: ShardData::Mapped(mmap),
                tensor_data_offset: h.tensor_data_offset,
            });
        }

        Ok(Gguf {
            version,
            metadata,
            tensors,
            alignment,
            tensor_data_offset: first_offset,
            shards,
        })
    }

    /// Parse an in-memory GGUF (single shard).
    pub fn parse(bytes: Vec<u8>) -> Result<Gguf> {
        let h = Self::parse_header(&bytes, 0)?;
        let offset = h.tensor_data_offset;
        Ok(Gguf {
            version: h.version,
            metadata: h.metadata,
            tensors: h.tensors,
            alignment: h.alignment,
            tensor_data_offset: offset,
            shards: vec![Shard {
                data: ShardData::Owned(bytes),
                tensor_data_offset: offset,
            }],
        })
    }

    fn parse_header(bytes: &[u8], shard: usize) -> Result<ParsedHeader> {
        let mut c = Cursor::new(bytes);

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
                shard,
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

        Ok(ParsedHeader {
            version,
            metadata,
            tensors,
            alignment,
            tensor_data_offset,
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

    /// Raw bytes of a tensor (in whichever shard it lives).
    pub fn tensor_data(&self, info: &TensorInfo) -> &[u8] {
        let shard = &self.shards[info.shard];
        let start = shard.tensor_data_offset as usize + info.offset as usize;
        &shard.as_slice()[start..start + info.nbytes() as usize]
    }

    pub fn tensor_data_by_name(&self, name: &str) -> Option<&[u8]> {
        self.tensor_info(name).map(|t| self.tensor_data(t))
    }

    /// Bytes of the first shard.
    pub fn file_data(&self) -> &[u8] {
        self.shards[0].as_slice()
    }

    /// Number of physical shards this model was loaded from.
    pub fn n_shards(&self) -> usize {
        self.shards.len()
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

/// If `path` looks like a GGUF split shard (`<prefix>-00001-of-00002.gguf`),
/// return the paths of all shards in order.
pub fn split_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gguf")?;
    let (head, count_s) = stem.split_once("-of-")?;
    let count: u32 = count_s.parse().ok()?;
    let (prefix, idx_s) = head.rsplit_once('-')?;
    let idx: u32 = idx_s.parse().ok()?;
    if count < 2 || idx < 1 || idx > count {
        return None;
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let width = count_s.len().max(5);
    Some(
        (1..=count)
            .map(|i| {
                dir.join(format!(
                    "{prefix}-{i:0width$}-of-{count:0width$}.gguf",
                    width = width
                ))
            })
            .collect(),
    )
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

    fn minimal_gguf(tensor_name: &str, values: &[f32]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&0u64.to_le_bytes()); // kv count
        put_string(&mut b, tensor_name.as_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(values.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for v in values {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn split_shards_merge() {
        let dir = std::env::temp_dir().join(format!("forge_split_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shards = ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf"];
        std::fs::write(dir.join(shards[0]), minimal_gguf("a.weight", &[1.0, 2.0])).unwrap();
        std::fs::write(dir.join(shards[1]), minimal_gguf("b.weight", &[3.0])).unwrap();

        // opening any shard loads the whole split model
        let g = Gguf::open(dir.join(shards[0])).unwrap();
        assert_eq!(g.n_shards(), 2);
        let a = g.tensor_info("a.weight").unwrap();
        assert_eq!(a.shard, 0);
        let b = g.tensor_info("b.weight").unwrap();
        assert_eq!(b.shard, 1);
        let va: Vec<f32> = g
            .tensor_data(a)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let vb: Vec<f32> = g
            .tensor_data(b)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(va, vec![1.0, 2.0]);
        assert_eq!(vb, vec![3.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
