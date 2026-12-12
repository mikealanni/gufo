# Loom prefill + NPU, all models (start: Qwen4-35B-A3B)

## Goal

Gufo uses Loom-speed prefill together with the NPU to get the best prompt speed on every model.
Start with Qwen4-35B-A3B UD-Q4_K_XL on gfx1151: pp8192 >= 5,000 tok/s with the NPU.
Decode stays on our engine unless Loom's decode is faster at the same depth and quality.

Direction (user, 2026-12-10): Loom's Qwen4-35B pp8192 is 4,549 tok/s. Port Loom's prefill into our pp engine, replacing our kernels wholesale where Loom's are faster, then add the NPU on top to reach 5k+. Do not keep our kernel where a Loom port is faster. Code first, compile-only; no testing until all port tasks are written.

Labels used below: **measured** (command and numbers recorded), **inferred** (reasoned from measurements, not yet tested).

## Where we are (2026-12-10)

| Path | pp8192 tok/s | Status |
|---|---:|---|
| Our engine, GPU only | 3,008 | measured (`gufo bench -p 8192 -n 0 -r 3`) |
| Our engine, GPU + NPU (production env) | 3,950-3,975 | measured, env `GUFO_TWO_BANK=1 GUFO_NPU_WHOLE=1 GUFO_PREFILL_TILE=16384 GUFO_NPU_DIR=$HOME/gufo/tools/npu` |
| Loom prefill, GPU only, direct API | 4,549 (1,790-1,801 ms) | measured |
| Loom sidecar end to end (prefill + export + import + 4-token tail) | 4,283 (1,912 ms) | measured, quality gates not run |

The NPU adds about +30% to our engine (3,008 to 3,953). Loom has no NPU path.
If the same NPU gain applied to Loom-speed GPU kernels the result would be roughly 5,000-5,900 tok/s (**inferred**).
That is why the NPU has to sit next to Loom-speed kernels, not beside a separate Loom process.

## Findings

### Stage costs, our engine vs Loom (pp8192, marginal cost by duplicate launch)

Production env, ours: base 2,072 ms. GDN 393, attention 312, MoE 746, shared expert about 19 (hidden by the NPU), rest about 621. **measured**
Loom, base about 1,825 ms: GDN 547, QSA attention 262, routed experts 570, HC combine and mix 355. **measured**

Per stage, ours minus Loom: GDN -154 ms (ours is faster), attention +50, MoE +176, HC and other +166. Need about 250 ms off 2,072 ms to reach 4,500.
Caveat: duplicate-launch measures marginal cost, and Loom overlaps stages, so stage numbers are a guide, not an exact ledger. **measured, interpretation inferred**

Earlier GPU-only tables that showed GDN as 811 ms were wrong for production: GPU-only runs the sequential row-split GDN path, production runs the chunked path.

### Kernel facts

- Our attention kernel matches Loom's time (dense chunk 11.9 ms + sparse chunk 14.05 ms per layer at 4,096-token chunks, about 260 ms over 10 layers vs Loom 262). **measured** (`qwen38_flash_next_attn_bench 4096 5 0 4096`)
- Our dense GEMM runs 17.6-20.2 TFLOPS; hipBLAS F16 runs 20-23 and writes F16 output (ours writes F32). **measured** (`qwen38_flash_next_qwen4_dense_bench`)
- Our paired routed Q4_K gate/up runs about 34 TFLOPS, tile fill 0.71 at 4,096-token chunks. **measured** (`qwen38_flash_next_routed_q4k_bench`, Qwen4 dims)
- W8A8 int8 GEMM runs 29-31 TOPS, but routing all projections through it lowered pp8192 from about 3,965 to 3,870. **measured**
- Prefill tile 8192 and 16384 are equal; 4096 is about 15% slower. **measured**
- `HcCombineMoeF16Kernel<half,true,2,true>` (production variant): 192 VGPR, 68 B scratch, occupancy 8. Non-prefetch variants: 60-100 VGPR, no scratch, occupancy 12-16. A/B showed no speed difference. **measured**
- In production the GPU is busy about 97% of the inference span (kernel trace). Kernel time is what limits speed. **measured**
- Loom's attention, MoE and HC kernels come from the same upstream lineage as ours (same fragment tricks, same half-wave loaders). **measured from source headers**
- Loom's Q8 register-weight GEMM design, prototyped standalone, ran 15.6 TFLOPS vs our 19 once spills were removed. Not adopted; the design needs the full pipeline (K32 double-buffering) to pay. **measured (prototype in scratchpad)**

### Loom layout and state transfer (used by the sidecar and by any hybrid)

Image layout, importer, and quality numbers are in `memory/qwen4-loom-pp-5k-findings.md`. Summary:
fixed 79,133,184 B + 1,499,776 B per 64 tokens. Our importer converts K/V/GDN/conv/pooled keys. NLL after 8,192 context: own 1.2768, Loom state with our pooled keys 1.2793, with Loom pooled keys 1.2875. **measured**

### NPU inside the Loom process

Open question, not yet answered. A doorbell design needs: (1) a Loom kernel that can write a flag to host-visible memory and wait on a flag, (2) a companion `gufo*` process that polls the flag and runs the NPU dispatch, (3) `.loom` program edits that remove the offloaded projection from the GPU graph. The `.loom` programs are editable text (config edits were used for ablations). The public embed header does not expose host-visible buffers; the lower-level SDK has not been searched. **open**

## Work rules for this plan

- Write the port code first. No profiling, benchmarking, ablation or quality runs until all Phase 1 code tasks below are written and compile.
- After the code is done: test, then fix. Order: output check against the current engine, quality gates, then speed.
- Port from the `.loom` source in `~/.local/share/gufo/models/qwen4-35b-a3b-ud-q4_k_xl-loom/program/`; do not invent our own optimizations in place of a Loom kernel.
- Each task owns its own files or functions so agents can work in parallel; the wiring task runs last.

## Parallel code tasks (Qwen4, route A)

Each task: read the named `.loom` kernel, write the HIP version in the named place, make it compile. No tests yet.

| # | Task | Loom source | Our place | Status |
|---|---|---|---|---|
| T1 | HC combine | `qwen4_moe_prefill.loom:1829` `q4_hc_combine_invrms_moe_wide`, `q4_hc_combine_moe_wide` | `kernels.hip.cpp` `HcCombineLoom` | written, compiles |
| T2 | HC down projection | `hyperconnection_matrix.loom:2740` `hc_down_sk1_m64_fused_ss_xpad` | new HIP kernel + `kernels.hpp` decl | to do |
| T3 | HC up | `hyperconnection_matrix.loom:1756` `hc_matrix_up_scaled_q4_xpad_m128` | new HIP kernel + decl | to do |
| T4 | Routed experts gate/up | `qwen4_moe_prefill.loom` `q4_moe_gate_f16_q4k`, `q4_moe_gate_f16_q5k` | `RoutedGatedF16Gemm` path | to do |
| T5 | Routed experts down | `qwen4_moe_prefill.loom` `q4_moe_down_q5k_prefill`, `q4_moe_down_q6k_prefill` | `RoutedF16Gemm` down path | to do |
| T6 | Expert routing tasks | `q4_expert_routes`, `q4_cvt_bf16_to_f16` (experts.loom) | route compaction in `MoeExperts` | to do |
| T7 | Attention prefill | `qsa_wmma_packed.loom`, `qsa_score_fused.loom`, `qsa_selection.loom` | `WmmaCausalAttentionKernel` and select kernels | to do |
| T8 | Wiring | all of the above | `Executor::HcMix` (about executor.cpp 3140-3380), `MoeExperts`, `Attention` | after T1-T7 |
| T9 | NPU rebalance | none | NPU slice sizes and offload split after T8 | after T8 and tests |
| T10 | Doorbell investigation (route B) | Loom SDK below the embed API | notes only | parallel, research |

## Plan

### Phase 0: measurements still missing (run after the code is written)

1. Loom decode vs ours at depth 32k and 128k, same prompt, same sampling (decides decode ownership). Not yet measured.
2. Loom `wide_stage` and token-count limits for chunks above 8,192 (for 32k-256k prompts).
3. Which other models have a Loom package (Flash-Next, Inkling, GLM, Laguna, Ling, Raon): list them and their pp numbers on Loom.

### Phase 1: Qwen4 to 5k with the NPU, route A (port Loom kernels into our HIP engine)

Each step: port the kernel from its `.loom` source, check output against ours on a fixed token set, measure `gufo bench -p 8192 -n 0 -r 3` in the production env, keep only measured gains.

1. HC chain: `q4_hc_combine_invrms_moe_wide` (qwen4_moe_prefill.loom:1829) is ported as `HcCombineLoom` in `kernels.hip.cpp` (compiles, not wired). Next: `hc_down_sk1_m64_fused_ss_xpad` (hyperconnection_matrix.loom:2740), `hc_matrix_up_scaled_q4_xpad_m128` (:1756), then wire the three into `Executor::HcMix` (executor.cpp about 3140-3380).
2. Routed experts: `q4_moe_gate_f16_q4k`/`q5k`, `q4_moe_down_q5k_prefill`/`q6k_prefill` (qwen4_moe_prefill.loom), plus `q4_expert_routes` task records and the bf16-to-f16 narrow.
3. Attention: `qsa_*` kernels (qsa_wmma_packed.loom and friends) and the 4-token panel K/V layout, only if step 1-2 leave a gap.
4. Rebalance NPU/GPU work after the GPU gets faster (NPU share and slice sizes), then re-measure.
5. Remove the temporary `GUFO_DUP` switches from `executor.cpp` before any commit.

### Phase 1, route B (parallel investigation): NPU inside Loom via doorbell

Search the Loom SDK below the embed API for host-visible buffer and wait-on-flag support. If present, prototype one offloaded projection through a `gufo*` companion process. If absent, ask upstream for the feature.

### Phase 2: decode ownership

Use our decode unless Phase 0 item 1 shows Loom decode faster at the same depth and quality. If Loom is faster, import Loom state (the importer exists) and decode on Loom, or port the faster decode kernels.

### Phase 3: other models

Apply the same loop with the `port-model` skill. Per model: measure Loom speed if a package exists, find the stage gaps with duplicate-launch in the production env, port kernels by gap size, then add the NPU path. Record findings in `LEARNINGS.md`.

## Quality gates (a speed number counts only after these pass)

- Greedy 27-question eval >= 25/27.
- HumanEval >= 156/164.
- Chunk-invariance check.
- NLL after 8,192 context within 0.5% of 1.2768.

## Housekeeping and state

- Worktree `~/gufo-q4pp`, branch `port/qwen4-upstream-pp`, all uncommitted: Loom importer (`Executor::BuildLoomPayload`, `Session::ImportLoomImage`), sidecar hook (`GUFO_LOOM_SIDECAR`, off by default), `HcCombineLoom`, probes and benches, temporary `GUFO_DUP` switches.
- Production server port 8901 stays down until the user says. NPU only through `gufo*`-named binaries. Never `pkill -f`.
- Raon commit 0dec9ac59 push awaits approval.

## Route B status (2026-12-10)

Route A (port Loom kernels into our engine) was measured and caps near 4.5-4.7k pp8192: the Q8 GEMM drop-in is +5.8% with free conversions, the HC block about 50 ms in production, routed experts at parity. Loom's own GPU pass is 1.80 s, so 5k needs at least 160 ms of overlapped NPU offload on top of it. Route B runs Loom's runtime and adds the NPU.

Measured Loom stage costs (duplicate-launch ablation, ms of the 1,800): Q8 matrix template (all dense Q8 projections) 257, GDN fused projection and convolution 223, routed experts 475, HC chain 354, GDN split and prep 74. Launches inside commands under-read in this method.

Proven in the Loom runtime:
- A `kernel.launch` wait stage that spins on a system-scope atomic load, with a bounded spin cap, blocks the program (pp2048 316 tok/s when never released).
- A FILL transfer on a second queue (`iree_hal_queue_acquire` from the execution's transfer family, `iree_hal_queue_transfer`, empty wait list) releases it with no deadlock (2,828 tok/s with a 300 ms delayed release).
- Persistent buffer device addresses are readable in-process through `iree_hal_buffer_memory_native_binding`.
- Not available: `iree_hal_queue_atomic_store` (epoch buffers allow TRANSFER usage only), ROCm HIP in the same process (`hipErrorNoDevice`).

Open work, in order:
1. Data path: copy the stage input into a reserved slab of the persistent row arena, set a ready word, poll it with HAL downloads on the second queue, return the result with an upload plus the release fill.
2. Split the Loom Q8 matrix launch to the GPU share of N, with the NPU producing the rest.
3. Merge `src/models/loom` into this branch, and run the NPU in the `gufo` process.
4. NPU out-projection shim taking bf16 rows and returning bf16 columns.
