# Forge

A GGUF inference engine written from scratch in Rust, targeting the Vulkan
compute backend for maximum tokens/second on AMD GPUs (developed against an
RX 6600 XT on Windows).

## Layout

| crate | role |
|---|---|
| `forge-core` | GGUF parser, ggml quantization formats, tokenizer, model config |
| `forge-cpu`  | scalar reference forward pass (correctness baseline) |
| `forge-vk`   | Vulkan compute backend (wgpu + WGSL kernels) |
| `forge-cli`  | `forge run / info / tok` command line |

## Design notes

- No ML framework dependencies: the GGUF format, the quantized block layouts
  and the transformer math are implemented here directly.
- Quantized weights stay quantized in memory everywhere; dequantization is
  fused into the matrix-vector kernels (CPU and GPU).
- The CPU implementation is the reference: GPU kernels are validated against
  its logits.

## Status

- [x] GGUF v2/v3 parser
- [x] Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K dequantization
- [x] BPE + SentencePiece tokenizer from GGUF metadata
- [x] CPU transformer forward pass with KV cache and GQA
- [x] Sampler (greedy / temperature / top-k / top-p)
- [ ] Vulkan compute backend
- [ ] CPU/GPU layer split
- [ ] mmap model loading
