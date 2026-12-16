> **SUPERSEDED (advisor review):** do not start P1/P4/P5. New approach: keep `fork-enhancements` untouched; run Qwen4 on a small branch off `upstream/main` (`~/gufo-upstream-latest`) via `GUFO_QWEN4_BIN`, with `GUFO_JEV=0` until the jev flags are ported. Port only what an A/B on upstream proves useful (Loom only if TTFT needs it).

# Upstream port plan: Qwen4 decode/prefill engine into our fork

Worktree: `~/gufo-upport`, branch `port/upstream-decode` (off `fork-enhancements` 4dfbe739c).
Upstream: `upstream/main` (24f34044b, 2026-12-15). Merge base d0f7c3a02 (2026-10-10).
Our pre-merge tree stays readable as `HEAD~N^1` of merge commit 2c2d78406 (`git show 2c2d78406^1:<path>`).
Never push. Never touch `tools/jev/` (user-owned). No third-party/competitor names in repo files or commits.
Conventional Commits, single line, trailer `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.

## Why

Same GGUF, same MTP head, same flags, matched A/B (2026-12-15):

| | ours (q4pp) | upstream main |
|---|---|---|
| concurrent greedy decode 1/4/6 streams | 131 / 174 / 175 tok/s | 142 / 234 / 268 tok/s |
| real opencode, 6 sessions, per-stream chunk tok/s median | 27 | 52 |
| real opencode aggregate decode | 82 | 141 |
| engine-only pp2048 / pp8192 (no Loom/NPU) | 3186 / 3011 | 3732 / 3836 |

Plain single-stream decode is identical (61 / 58 @40k): the gap is the MTP + batched multi-session path and serving.
Source of gain: upstream's batched-decode series (#2018, #2035, #1928, #1829, #1712, #1872, #1695; see
`docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md`). Upstream split the engine into
`src/families/qwen/qwen4exp_{engine,kernels,mmq,model}`; ours was the monolithic `src/models/qwen38_flash_next`.

## State now

1. Merge 2c2d78406 done, upstream-first: every conflict taken from upstream (our moved/rewritten files re-mapped to
   `src/serving`, `src/runtime`, `src/formats`; HTTP server and sampler are now Rust under `src/protocol`, `src/runtime/sampling`).
2. Follow-up commit: all of `src/models/qwen*`, `src/families/qwen`, `tests/*/qwen*` restored to upstream wholesale
   (our 27B iu4 / dflash work is NOT in this branch yet; it lives on `fork-enhancements`).
3. Build: `cmake --preset release && cmake --build --preset release --parallel 8` in the worktree. Last status: see
   `/tmp/claude-1000/up-build2.log` (first build failed only in the 27B qwen extension from half-merged files; fixed by item 2).

## Goal

`~/gufo-upport` binary = upstream's Qwen4 engine + ALL our features. Then measure with the same tests, merge into
`fork-enhancements`, restart production. Decode is more important than prefill.

## Work packages (independent unless noted)

Each package: re-apply from `2c2d78406^1`, build, run the focused check, commit alone.

### P0 Build green and baseline (do first, blocks everything)
- Get `build/release/gufo` building. Run `gufo diagnose`.
- Baseline on this binary with the standard commands below; expect upstream numbers (c=6 about 268).

### P1 Pure NPU and NPU two-bank paths (HIGHEST PRIORITY, user directive: all our models have NPU two banks etc.)
- Pure NPU engine: `src/npu/**`, `tools/npu/**` (decode_int5, runtime_mk, runtime_k, gen, quant), gufo-npu / gufo-gen / gufo-mc5.
  Mostly non-conflicting; verify they still build and that binaries are still named `gufo*` (NPU only via binaries named `gufo*`).
- Qwen4 NPU glue that lived in the deleted engine: `npu_gemm.cpp/.hpp`, `npu_gemm_stub.cpp`, `qwen27b_npu_ffn.cpp`,
  `d1_npu.*`, `jev_npu.*`, shared-expert and z-projection offload (`NPU: shared expert of 40 layers`), NPU prefill offload
  (runtime-M), two banks, sparse. Re-attach to upstream's `qwen4exp_engine` through its stage/weight-source hooks
  (`stages.hpp`, `weight_source.*`, `include/gufo/ext/experimental/*`).
- Every model with NPU use must keep it: grep `git grep -il npu 2c2d78406^1 -- src/models` (counts: qwen38_flash_next 12,
  inkling 7, flint 7, laguna 7, lfm3 7, glm53_flash 13, raon1 3, ling32 1, d1 2).
- Gate: LFM3/MiniCPM NPU engine numbers unchanged (see memory notes lfm3-npu-engine-state, npu-dispatch-op-cost).

### P2 Loom sidecar for Qwen4 (depends on P0)
- Our Loom block in old `engine.cpp` (cold-prompt threshold 1500, `/dev/shm` image, `LoomSidecar` singleton, NPU executor kinds, draft-state import,
  lazy KV, tails >= 4096). Upstream has its own `src/models/loom` runner; reconcile: prefer upstream's Loom runtime
  where it covers it, keep our prefill-tuned package + sidecar hand-off.
- `src/core/wait_hook.hpp` now `src/runtime/wait_hook.hpp`: WaitHook overlap (decode rounds while Loom prefills) in
  `src/serving/text/text_generation_scheduler.cpp`, and highest-priority engine stream in the executor.

### P3 Serving features (independent)
- jev gate flags (`--jev-*`; `tools/jev/` is user-owned, only wire the flags), disk cache flags, `--cache-ram-*`, prefix/continuation
  store changes (`continuation_disk_store`), lazy session memory (HIP VMM), text metrics we added.
- Our old HTTP server changes (+313 lines in `http_server.cpp`) now need to be re-done in Rust `src/protocol/http_server`.
- Our sampler changes (`core/sampling.cpp`, block-skip fix e9f23eea3) vs upstream Rust `logit_sampler`: check whether upstream already covers it.

### P4 Re-wire our other models into upstream's extension layout (parallelisable, one agent per model)
flint, glm53_flash, inkling (+inkling-3d), laguna, lfm3, ling32, raon1, d1 (+ d1 NPU judge).
They were wired by hand into `CMakeLists.txt`, `src/cli/bench/bench.cpp`, `src/cli/prompt/prompt.cpp`,
serve `inference_backend.*`, `openai_chat.cpp`, and `text_sampling_defaults.hpp` (presets kInkling, kFlint, kLing32, kRaon1, kGlm53Flash, kDeepSeekV4Flash).
Upstream way: each model becomes an extension (`extension.json`, `extension.cmake`, `library.json`, `provider.cpp`, `traits.cpp`,
`TextSamplingDefaults`). See `src/models/inkling2` or `src/models/qwen4_35b_a3b` as templates and `src/AGENTS.md`.
Gate per model: its own numbers in `docs/models/<model>/BENCHMARKS.md` unchanged.

### P5 Our 27B work (iu4 WMMA, dflash2 tuning, mirrors removal) onto upstream's new `src/families/qwen`
From `fork-enhancements`: iu4_gemm/gemv/repack, ssm_row_split, moe kernels, verify_gemm_27b. Re-apply on upstream kernels; gate on 27B bench.

### P6 Upstream Qwen4 prefill into our Loom + NPU path (user: port their PP too)
- Compare upstream `pp8192 3836` vs ours `3011`; the win must carry into Loom tails and the NPU hand-offs, not only the GPU-only path.

### P7 Test, bisect, ship
- Real-workload A/B (below). Then fast-forward `fork-enhancements`, rebuild `~/gufo`, ask the user before restarting 8900.

## Standard measurements (never synthetic numbers for claims)

Env: `export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-7.14/lib`
- Model `~/models/qwen4-q8table/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, MTP `~/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
- Serve (identical for every build under comparison):
  `gufo serve llm -m $M --served-model-name "Qwen4 35B-A3B" --host 0.0.0.0 --port 8921 -c 262144 -j 6 --speculative mtp --mtp-model $MT --draft-tokens 4 --cache-ram-bytes 6442450944 --log-progress`
- Concurrent greedy proxy: scratchpad `conc.py` (c=1/4/6, best of 3). Labeled as a proxy only.
- Real: six read-only `opencode run` sessions (`ocrun.sh 400`), then `real.py <log>` (per-request tok/s, 20 s windows) and
  chunk_tps from `phase=decode` log lines. Scratchpad: `/tmp/claude-1000/s/406633880038/scratchpad/`.
- Bench: `gufo bench -m $M -p 2048,8192 -n 1 -r 2 --speculative off`, and `-n 128 -d 0,40000` for tg.
- Reference results to beat or match: upstream c=6 268, real aggregate 141, per-stream chunk median 52; ours before port 175 / 82 / 27.

## Rules for agents

- One GPU job at a time; test servers on port 8921; production is 8900/8901, never touch it. Never `kill -9` a rocprofv3 process; no rocprofv3 on servers.
- Stop only processes you started, by exact PID, SIGTERM.
- NPU only through binaries named `gufo*`. Never change CPU frequency or bench-mode.
- No quality loss for speed. Report speed at realistic depth (32k-128k) from real opencode, not synthetic.
- Keep the worktree clean per package; commit one package at a time; do not push.
- Update `LEARNINGS.md` of the `port-model` skill and the memory notes when you learn something.
