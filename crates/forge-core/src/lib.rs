//! Forge core: model file formats, quantization, tokenizer.
//!
//! Everything here is written from scratch on top of `std`:
//! - `gguf`: parser for the GGUF container format (v2/v3)
//! - `quant`: ggml tensor types and dequantization to f32
//! - `error`: shared error type

pub mod error;
pub mod gguf;
mod iq_tables;
pub mod model;
pub mod quant;
pub mod tokenizer;

pub use error::{Error, Result};
