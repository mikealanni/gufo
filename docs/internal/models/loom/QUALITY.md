# loom-fun packages through Gufo

Local: each model as a user runs it, `gufo model install`, then `gufo serve llm --model <package> --sessions 4`. Strix Halo (gfx1151), Linux 7.0, BIOS performance mode; Gufo ec6d3d07 (Nix) in Docker, stock 8 MiB locked memory (weights preloaded); 2026-11-20.

DevLab: AMD DevLab Dispatch Strix Halo runners, the same user flow: `gufo model install` with a Gufo bundle of this extension on Gufo main, then `conformance.py --logits` on the installed model (what `--model` resolves to); loom-fun/loom-skills#1335, runs 44841985936 (v0.3.2 on 029a156; 2026-11-20) and 44911502685 (the 4 models added in 0.3.6; 2026-11-21). The first 23 also passed the same checks earlier from loom-fetch packages (runs 44833137889, 44838012335).

Gufo checks: `conformance.py --logits` (29 checks). Throughput: `bench.py --reps 2` (greedy, thinking off;
decode = one stream after a short prompt, prefill = time to first token of a ~10k-token document, 4 streams =
aggregate decode). Gufo / loom-serve: the same package, preset and flags under loom-serve 0.2.0 on the same machine.

| Package | Run | Gufo checks | Decode tok/s | Prefill tok/s | 4 streams tok/s | Gufo / loom-serve decode, prefill, 4 streams | Notes |
|---|---|---|---|---|---|---|---|
| `loom-fun/unsloth-Qwen3-0.6B-loom` | local | 29/29 | 344.4 | 8,674 | 1,141.2 |  |  |
| `loom-fun/bartowski-Qwen2.5-0.5B-Instruct-loom` | local | 29/29 | 366.9 | 14,099 | 1,292.4 |  |  |
| `loom-fun/unsloth-Qwen3.5-0.8B-loom` | local | 29/29 | 258.5 | 11,731 | 764.2 |  |  |
| `loom-fun/ggml-org-gemma-3-1b-it-loom` | local | 21/28 | 207.7 | 11,190 | 663.9 |  | no tool calls (model) |
| `loom-fun/bartowski-Qwen2.5-1.5B-Instruct-loom` | local | 29/29 | 182.5 | 5,894 | 639.5 |  |  |
| `loom-fun/ggml-org-LFM3-Omni-2B-loom` | local | 29/29 | 172.3 | 7,329 | 614.5 |  |  |
| `loom-fun/bartowski-LFM3-1.7B-loom` | local | 29/29 | 172.0 | 7,170 | 608.6 |  |  |
| `loom-fun/rippertnt-HyperCLOVAX-SEED-Text-Instruct-1.5B-loom` | local | 21/28 | 181.1 | 5,969 | 642.3 |  | no tool calls (model) |
| `loom-fun/ggml-org-Qwen3-1.7B-loom` | local | 29/29 | 164.7 | 5,153 | 546.0 |  |  |
| `loom-fun/unsloth-Qwen3.5-2B-loom` | local | 28/29 | 145.0 | 6,442 | 383.5 |  | reasoning effort: low and high effort both reason to the length limit (the small model's reasoning loops) |
| `loom-fun/unsloth-Llama-3.2-3B-Instruct-loom` | local | 28/29 | 98.5 | 2,901 | 309.2 |  | tool round trip: calls the tool again instead of answering (model behavior; loom-serve does the same) |
| `loom-fun/unsloth-Qwen3-4B-Instruct-2507-loom` | local | 29/29 | 77.4 | 2,255 | 250.1 |  |  |
| `loom-fun/XHToken-Spark-X2.5-4B-loom` | local | 29/29 | 72.7 | 2,774 | 254.0 |  |  |
| `loom-fun/bartowski-Spark-X2.6-4B-loom` | local | 29/29 | 72.5 | 2,753 | 218.9 |  |  |
| `loom-fun/ggml-org-Qwen3-4B-loom` | local | 29/29 | 104.8 | 2,209 | 225.9 |  |  |
| `loom-fun/unsloth-Qwen3-VL-4B-Instruct-loom` | local | 29/29 | 78.3 | 2,241 | 266.1 |  |  |
| `loom-fun/unsloth-Qwen3.5-4B-loom` | local | 29/29 | 90.9 | 2,930 | 192.9 |  |  |
| `loom-fun/unsloth-gemma-4-E2B-it-loom` | local | 29/29 | 151.8 | 3,834 | 396.6 |  |  |
| `loom-fun/bartowski-Qwen2.5-7B-Instruct-loom` | local | 29/29 | 48.2 | 1,879 | 163.4 |  |  |
| `loom-fun/ggml-org-Qwen2.5-VL-7B-Instruct-loom` | local | 21/28 | 47.8 | 1,864 | 168.8 |  | no tool calls (model) |
| `loom-fun/unsloth-gemma-4-E4B-it-loom` | local | 29/29 | 85.9 | 2,528 | 219.1 |  |  |
| `loom-fun/unsloth-Qwen3-8B-loom` | local | 29/29 | 55.9 | 1,428 | 147.6 |  |  |
| `loom-fun/unsloth-Qwen3-VL-8B-Instruct-loom` | local | 29/29 | 45.4 | 1,457 | 154.5 |  |  |
| `loom-fun/unsloth-Ornith-1.0-9B-loom` | local | 29/29 | 41.0 | 1,739 | 141.4 |  |  |
| `loom-fun/bartowski-Ornith-1.5-9B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-Qwen3.5-9B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/bartowski-Mellum2.1-12B-A2.5B-Thinking-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Qwen3-14B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-gpt-oss-20b-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-LFM2.5-24B-A2B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/lmstudio-community-gemma-4-26B-A4B-it-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Qwen3-Coder-30B-A3B-Instruct-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/bartowski-Qwen3.8-27B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-Qwen3-30B-A3B-Instruct-2507-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-gemma-4-31B-it-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/bartowski-Qwen2.5-32B-Instruct-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Laguna-XS-2.1-loom` | DevLab | 28/29 |  |  |  |  | shared prefix across sessions: a prefix shared by two different conversations is not reused; each conversation's own history is |
| `loom-fun/bartowski-Nanbeige4.3-33B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Qwen3.6-27B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Qwen3.6-35B-A3B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/lmstudio-community-Ornith-1.0-35B-loom` | DevLab | 28/29 |  |  |  |  | tool_choice named: reasoning loops when the named tool conflicts with the question (as on Loom 0.1.0, results/logits.md) |
| `loom-fun/bartowski-MiniCPM-V-4.7-35B-A3B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/InternScience-Sage-A1.5-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-Qwen3.5-35B-A3B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/bartowski-Ornith-1.5-35B-A3B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Muse-Glimmer-30B-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-Qwen3.8-27B-UD-Q4_K_XL` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-gemma-4-26B-A4B-it-qat-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/unsloth-gemma-4-31B-it-qat-loom` | DevLab | 29/29 |  |  |  |  |  |
| `loom-fun/ggml-org-Flint-loom` | DevLab | 29/29 |  |  |  |  |  |

## NemoChonk GDN projection on XDNA 2

On 2026-12-24, the direct and staged Gufo plugins produced identical bits
for all 2,558,787,584 BF16 outputs with deterministic synthetic inputs and
real weights. The comparison covered 4,608 rows on all 32 layers plus
1,024, 3,088, 16 and 4,592 rows on layers 0, 1, 2 and 4 respectively.
Against double-precision dot products at 4,096 positions per case, relative
L2 error ranged from 1.23% to 1.31% on full layers 0, 19 and 39 and the
four shorter cases. The device test also passed exact signed gathers across
reused buffers and rejected a destination one row too small.

## Muse Glimmer 1.5 30B hybrid prefill

On 2026-12-24, the original and retiled GPU down projections produced
identical bits for all 27,262,976 FP32 outputs at 4,096 rows, K = 19,968
and N = 6,656. The 256-row prefix and two copies of the input at 8,192
rows also matched the corresponding reference outputs. The UD-Q4_K_XL
file used here has one scale and minimum across each 256-weight block
in all 52 down projections. This specialization requires that property.

With synthetic inputs (NumPy seed 3), relative L2 error was about 0.000001
against an independent FP32 product after signed int4 activation rounding
in groups of 64. Against the same product with the original FP16 inputs,
both kernels had 10.78% relative L2 error. This measures projection error
on synthetic inputs only.

On XDNA 2, the 32-row and 64-row input strips gave identical BF16 results
for all 33,554,432 outputs on 1,024 captured layer 1 rows and 32,768 real
gate and up rows, K = 6,656. Relative L2 error against double-precision
dot products at 8,085 positions was 1.09% for both. The BFP device test
also passed signed gathers through 1,536 rows and rejected undersized output.

Both [timed prompts](BENCHMARKS.md#muse-glimmer-15-30b-hybrid-prefill)
produced identical greedy completions before and after the change. On
eight additional uncached corpus excerpts (4,932 to 10,662 tokens), all
eight next-token top-20 log probability lists matched exactly between
hybrid builds. Both agreed with the saved stock model's greedy choice on
six of eight excerpts. The two disagreements at 6,618 and 6,904 tokens
predate these changes. The sample does not establish stock model parity.

On 2026-12-25, computing the four-page sum in the quantizer preserved all
FP32 output bits at 256, 512, 2,048, 4,096 and 8,192 rows. Inputs used
layer 0 down weights and synthetic FP16 activations (NumPy seed 37).
At 4,466 sampled positions, both kernels had relative L2 error of
4.23e-7 against double-precision dot products of independently dequantized
weights and rounded activations. The 8,526-token field notes completion
matched across both builds, including 79 accepted drafts out of 343.
The final size-based dispatch also matched the original on a 256-token
request with 32 generated tokens and 25 accepted drafts out of 49.
Both completions also matched within the 39-layer comparison. The
39-layer and 52-layer builds produced different field notes completions,
so the default layer selection stays unchanged.

Reducing the NPU slice to 15,360 or 14,336 columns changed the field notes
completion and yielded 78/350 and 75/371 accepted drafts respectively.

The two-block and four-block NPU loops preserved all 33,554,432 BF16
outputs of a 1,024-row layer 1 gate and up projection with synthetic BF16
inputs (NumPy seed 37). Relative L2 error at 8,085 positions against FP64
dot products was 1.51% for all three versions. Both builds passed the BFP
device test. The four-block design kept the same generated MLIR, including
buffer addresses and lowered NPU instructions, after normalizing paths.
All five wide-strip variants also matched the original output byte for
byte. Both short and field notes completions matched their respective
39-layer and 52-layer controls with the four-block design.

### Glimmer prefill with whole NPU bands, 2026-12-28

All nine [timed requests](BENCHMARKS.md#glimmer-prefill-with-whole-npu-bands-2026-12-28)
matched the original hybrid package on greedy text, completion length,
draft proposals and accepted drafts. The 2,048-token prompt accepted 84
of 660 proposals in both runs. The 4,354-token prompt accepted 25 of 105.
On eight additional uncached corpus excerpts, two each at 4,401, 5,401,
6,401 and 7,401 tokens, all next-token log probabilities returned by
`logprobs=20` matched exactly. Seven responses had 20 alternatives and
one had eight distinct keys. These comparisons use the same 39-layer
int4 configuration on both sides.

We checked the generated copy counts, offsets and all 104 pairs of NPU
signals and waits for each 512-row step through 8,192 rows, including
six offload thresholds. We also compared the partial attention scan with
the original for every starting offset in a 16-key block, 1 to 32 rows
remaining and each possible first mismatch in the block.

The experimental wave-level SwiGLU and int4 quantizer matched the separate
kernels byte for byte on synthetic inputs at 512, 1,024, 1,536, 2,048,
2,560, 3,584 and 4,096 rows. The comparison covered packed values,
page scales and block sums. It also preserved all nine greedy outputs
and draft counts. We left the two kernels separate.

### Glimmer NPU input reuse, 2026-12-29

The 80-tile program matched all 33,554,432 BF16 outputs for a 1,024-row
layer 1 gate and up product against both the generic row design and the
72-tile control. The comparison used the same input and weight files.
The program built with mlir-aie 1.5.0 and 1.4.5.dev22. Both builds passed
the product comparison.

On the [five served prompts](BENCHMARKS.md#glimmer-npu-input-reuse-2026-12-29)
the greedy text, completion lengths, proposed drafts and accepted drafts
matched the 72-tile control. The 2,048-token prompt accepted 84 of 660
drafts. The 8,192-token prompt accepted 21 of 150. On eight additional
uncached excerpts of 4,401 to 7,401 tokens, all returned next-token log
probabilities matched exactly across 148 alternatives.

Run `npu_bfp_device_test <bfpgemm-dir> resident` for the large signed
gather. On XDNA 2 it had zero mismatches for 1, 33, 512, 513, 1,025
and 1,536 rows. The test also checks that the program rejects an
incompatible matrix and an output larger than the imported buffer.
The generic device suite passed separately.

The hand-scheduled 64-row kernel that replaced the compiled one had zero
mismatches in the resident device test, the same greedy text and draft
counts on the five served prompts, and equal next-token log probabilities
on the eight excerpts.
