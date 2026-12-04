# Qwen4 35B-A3B

Mixture-of-experts text model (256 experts, 8 routed plus a gated shared expert,
30 gated-DeltaNet and 10 sparse full-attention layers, 4-stream hyper-connections,
n-gram layer, MTP head) on gfx1151. The tested weights are **UD-Q4_K_XL**
(33.75 GiB, two shards) with the Q8_0 MTP sidecar. It runs on the Flash-Next
engine, which accepts this 2048-hidden shape next to the 2560-hidden one.

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

## Load and run

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/qwen4-35b
MODEL=models/qwen4-35b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
MTP=models/qwen4-35b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
./result/bin/gufo chat --model "$MODEL"
./result/bin/gufo serve llm --model "$MODEL" --speculative mtp --mtp-model "$MTP"
```

Two-bank NPU prefill needs an NPU build (`-DGUFO_ENABLE_NPU=ON`) and
`GUFO_NPU_DIR=tools/npu GUFO_TWO_BANK=1 GUFO_NPU_WHOLE=1`; see
[NPU options](../../NPU.md). Without `GUFO_NPU_DIR` the same binary runs GPU only.

`~/run-gufo.sh` serves it as `GUFO_MODEL=qwen4-35b` (MTP, two-bank NPU, jev,
262144 context, one job).

## Execution

- **Prefill** runs the routed experts as F16 matrix-core GEMMs (Q6_K expert
  tensors are re-encoded to Q8_0 at load, Q5_K down projections use the same
  kernel), the hyper-connection mixer through fused GEMM epilogues, dense
  attention and the sparse attention (indexer top-k 2048) through 16-head WMMA
  kernels, and the gated DeltaNet convolution inside the projection epilogue.
- **Two-bank NPU prefill** puts the whole `ssm_in` (12 slices) and the attention
  q/k/v (9 slices) projections and the shared expert on the NPU for 16384-token
  chunks run as two 8192-token banks.
- **Decode** runs in a captured graph. Routed-expert and `lm_head` kernels read
  weights at about 205 GB/s, so plain decode is bound by the 3.3 GB of weights
  read per token; MTP verification amortizes that read.
- **Serving** snapshots the prompt state and a checkpoint every 8192 tokens, so
  an edit near the end of a long prompt restores the shared prefix.

## Limits

- Sampled and greedy requests both draft with MTP. No DFlash2 drafter is published.
- MTP accepts either head: the Q8_0 sidecar, or the Q5_K head built into the
  checkpoint (`--mtp-model` the model GGUF itself; `GUFO_MTP=builtin` in
  `run-gufo.sh`). Greedy requests run 2-4% faster on the built-in head; sampled
  requests run 5-7% slower on prose and JSON, so the sidecar stays the default.
- Concurrent batched decode, `GUFO_TWO_BANK=0` and the single-bank NPU slice
  mode are not characterized on this shape.
