//! CPU reference implementation of the transformer forward pass.
//!
//! This is the correctness baseline: it is simple, scalar and easy to debug.
//! The Vulkan backend is validated against the logits produced here.

pub mod gpu_mv;
pub mod matmul;
pub mod ops;
pub mod qwen4;
pub mod sampler;
pub mod transformer;

pub use qwen4::Qwen4Engine;
pub use transformer::Engine;
