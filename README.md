# Forge

A GGUF inference engine written from scratch in Rust. Vulkan compute backend
for maximum tokens/second on AMD GPUs (developed against an RX 6600 XT on
Windows), with a native desktop chat GUI.

## Layout

| crate | role |
|---|---|
| `forge-core` | GGUF parser (mmap + split shards), ggml quantization formats, tokenizer, model config |
| `forge-cpu`  | parallel reference forward pass, MoE, Qwen4 (`qwen4exp`) engine |
| `forge-vk`   | Vulkan compute backend (wgpu + WGSL kernels) |
| `forge-cli`  | `forge run / info / tok` command line |
| `forge-gui`  | native egui desktop chat application |

## Design notes

- No ML framework dependencies: the GGUF format, the quantized block layouts
  and the transformer math are implemented here directly.
- Quantized weights stay quantized in memory everywhere; dequantization is
  fused into the matrix-vector kernels (CPU and GPU).
- The CPU implementation is the correctness reference: GPU kernels are
  validated against its logits.

## Status

- [x] GGUF v2/v3 parser, memory-mapped loading and multi-shard (split) files
- [x] Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K/IQ4_NL/Q1_0/Q2_0 dequantization
- [x] BPE + SentencePiece tokenizer from GGUF metadata
- [x] CPU transformer forward pass with KV cache and GQA (rayon-parallel)
- [x] MoE feed-forward on the CPU path (router top-k, stacked experts, shared expert)
- [x] Sampler (greedy / temperature / top-k / top-p)
- [x] Vulkan compute backend (wgpu): quantized matvec for every supported
      type, RMSNorm, RoPE, causal attention with KV cache, SiLU, fused
      bias / residual epilogues
- [x] Full GPU forward pass validated token-for-token against the CPU reference
- [x] Batched prefill (prompt chunks pipelined in shared passes)
- [x] CPU/GPU layer split (`-ngl`)
- [x] 7B Q4_K_M runs fully on an 8 GB RX 6600 XT
- [x] Qwen4 (`qwen4exp`) CPU path: hyper-connections, GatedDeltaNet linear
      layers, QSA indexer attention, PLE n-gram embeddings, MoE + gated
      shared expert (validated on a synthetic model; verification against a
      real Qwen4 file is pending)
- [x] Native egui desktop GUI: chat, model browser, backend controls, live tok/s
- [ ] Verify Qwen4 against a real GGUF, chunked prefill for its linear/PLE
      layers, MTP head, vision tower
- [ ] Faster GPU matvec (bandwidth target), MoE on the GPU
- [ ] GPU-side sampling

## Performance (RX 6600 XT, Windows)

| model | backend | generation |
|---|---|---|
| Qwen2.5-0.5B Q2_K | CPU reference | ~1.6 tok/s |
| Qwen2.5-0.5B Q2_K | CPU (rayon) | ~7.8 tok/s |
| Qwen2.5-0.5B Q2_K | Vulkan | ~41 tok/s |
| Qwen2.5-Coder-7B Q4_K_M | Vulkan | ~10.6 tok/s |

llama.cpp on the same GPU reaches ~336 tok/s on the 0.5B model and ~54 tok/s
on a 7B Q4, so kernel efficiency is the main open work.

## Desktop GUI

```powershell
cargo run --release -p forge-gui
# or: .\target\release\forge-gui.exe
```

Chat, model browser, Auto/CPU/GPU backend selector, GPU-layer slider, context
and sampling controls, and a live `tok/s` counter. Inference runs on a
background thread; tokens stream into the chat as they are produced.

## CLI

```powershell
.\target\release\forge-cli.exe info -m model.gguf
.\target\release\forge-cli.exe run  -m model.gguf -p "Hello" -n 64 --gpu
.\target\release\forge-cli.exe run  -m model.gguf -p "Hello" -n 64 -ngl 16
```
