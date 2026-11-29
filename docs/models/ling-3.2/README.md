# Ling 3.2 Air

Ling-3.2-air (inclusionAI/Ling-3.2-air) is a hybrid-linear mixture-of-experts vision-language model
with 124 billion total parameters and 5.5 billion activated per token. gufo runs its text side
(`bailingmoe3`; image input is rejected) on gfx1151: 42 trunk
layers (35 Kimi-delta-rule KDA layers and 7 multi-latent-attention layers), 2 dense lead layers,
512 routed experts with 8 used per token (sigmoid router, 8 groups of which 4 are searched) plus a
shared expert, and one multi-token-prediction layer. The tested weights are the bartowski
`Ling-3.2-air-Q4_K_M` GGUF (75 GB; Q8_0 attention and dense layers, Q4_K experts with Q6_K in some
layers, Q4_0 MTP layer).

## Run

```sh
gufo prompt -m Ling-3.2-air-Q4_K_M-00001-of-00003.gguf -f prompt.txt -n 300 -t 0 --think off -v
gufo prompt ... --speculative mtp --mtp-model embedded     # MTP, 2 drafts
GUFO_MODEL=ling32 ~/run-gufo.sh                             # serve, MTP on (GUFO_SPEC=off for plain)
```

`GUFO_NPU_DIR=<repo>/tools/npu` turns the NPU prefill on (needs the fabric clock held, a binary
named `gufo*`, and the XRT libraries on `LD_LIBRARY_PATH`). `gufo serve` drafts with MTP for plain greedy
requests (`--speculative mtp --mtp-model embedded`; sampled, penalised or grammar-constrained requests decode normally).

## What runs where

- **Weights.** Q8_0 dense tensors stay raw and run through the shared W8A8 prefill GEMM and the
  Q8 decode GEMV. Q6_K experts are re-encoded to Q8_0 at load, the MTP layer's Q4_0 tensors
  likewise. The KDA q/k/v/f_a/g_a and the shared gate/up weights are stacked at load.
- **Prefill** (4096-token tiles): batched KDA convolution and recurrence, routed experts through
  the shared grouped F16 WMMA GEMM, the router through an F16 hi/lo GEMM (`LING_F32_ROUTER=1`
  restores the exact F32 router), and non-absorbed MLA with block-sparse key selection.
- **Block-sparse MLA.** Keys are pooled in 64-row blocks (per-channel min/max), scored against the
  last query by a Quest bound, and the top 96 blocks plus a sink and the 4 most recent are gathered.
  Exact while the prefix fits the budget (6,144 rows). Needle retrieval is correct at 33k+ tokens.
- **Decode.** Absorbed MQA MLA (batched-head split kernels), wave-per-row KDA kernels, parallel
  router top-k.
- **MTP.** The model's MTP layer drafts 2 tokens per round (`LING_MTP_DRAFTS` changes it; 3 and 4
  drafts measured slower, see [BENCHMARKS.md](BENCHMARKS.md)); verification runs the trunk on the
  draft rows with KDA state checkpoints and absorbed MLA attention per row. Greedy only.

## NPU prefill

Two token banks of 4096 rows run layer-outer, bank-inner. The KDA q/k/v/f_a/g_a projections (20 slices of
1,024 columns, K = 2,560, decoded to F16) are submitted for the next layer while the other bank
computes. The shared-expert gate/up overlaps the router and the routed gate/up GEMM, and its down
projection (K = 768, three slices) overlaps the routed down GEMM. Weights are encoded on the GPU into pinned
memory and then moved to NPU-only pages. The activation and output buffers are released at the
first decode token and recreated before the next prefill of 4,096 tokens or more. A weight buffer
imported as a userptr mapping measurably stalls GPU decode (see the port notes), the private pages
do not. Prompts shorter than 8,192 tokens run the single-bank path (shared expert only).

## Quality

The NPU path uses block-float arithmetic; the final logits shift by 0.1 to 0.9 against the GPU-only
path and the top token is unchanged on the prompts tested. Greedy outputs diverge from the GPU-only
path at near-ties.

Last-token KL on five real-text windows of 16k to 20k tokens, new defaults against the earlier NPU
configuration: 0.004 to 0.046, median 0.010. Against the GPU-only path the earlier NPU
configuration measured 0.036 to 0.038 and the current one 0.043 to 0.068 on two windows. The KDA
f_a/g_a offload, the shared-down offload and the hi/lo beta/gate each add part of that;
`LING_NPU_FAG_OFF=1`, `LING_NPU_DOWN_OFF=1` and `LING_F32_SMALL=1` switch them off (about -8%,
-0.7% and -1.2% prefill).

## Chat template, tools and reasoning effort

The prompt follows the model's own template: one SYSTEM turn that carries the first system message and
`detailed thinking on` or `off`, history turns with `<think>` blocks, `<role>OBSERVATION</role>` tool
responses, and a generation prompt ending in `\n<think>` (thinking on, the default) or `\n<think></think>`.
Thinking is on unless the request turns it off; the `minimal` effort turns it off.

Tools are listed in the system turn and written in the history in the Qwen XML call dialect
(`<tool_call>`, `<function=NAME>`, `<parameter=KEY>`), because that is the dialect the server parses
and constrains during decoding; the model's own `<arg_key>` dialect is not used. The template has no
effort levels, so the server maps effort to a reasoning budget when the request gives none: `low` 1,024
tokens, `medium` 4,096, `high` 16,384, `xhigh` and `max` uncapped.

## Debug switches

`LING_VALIDATE=1` (finite/range checks), `LING_GUARD=1` (buffer canaries), `LING_PF_TIMING=1`,
`LING_PROF=1`, `LING_DEBUG_LAYERS=1`, `LING_NO_SYNC_SPARSE=1`, `LING_GRAPH=1`,
`LING_SPEC_PREFILL_MLA=1` (verify with the prefill MLA path), `LING_F32_ROUTER=1`,
`LING_NPU_FAG_OFF=1`, `LING_NPU_F32_OUT=1`, `LING_NPU_DOWN_OFF=1`, `LING_F32_SMALL=1`,
`LING_ROUTER_NARROW=1`.

## Known limits

- The first decode seconds after a long prefill include a one-time 0.4 to 0.8 s hiccup (NPU buffer
  release); plain decode at 16k to 64k tokens measures 30 to 34.5 tok/s over 300 tokens.
- Real-text prefill is about 2,000 tok/s on a 50k-token prompt; `gufo bench` (2,330 at 8k) uses a
  repeating token pattern that touches few experts.
- Serve MTP has no continuation snapshots yet (the Ling engine has none), so a repeated prefix is prefilled again.
