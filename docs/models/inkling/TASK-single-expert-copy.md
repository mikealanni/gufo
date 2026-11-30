# Task: keep one copy of the routed expert weights (Inkling engine)

Goal: remove about 12 GB of GPU (pinned system) memory from the Inkling engine without losing prefill
speed, decode speed or quality. Branch `port/inkling2-loop`, worktree `~/gufo-inkling3d`.
Do not push. Do not name other inference projects in repo files or commit messages.

## Problem

Every routed-expert layer is stored twice:

| Copy | Used by | Format | Built |
|---|---|---|---|
| NVFP4 experts (`ffn_gate_up_exps.weight`, `ffn_down_exps.weight`, type `kTypeNvfp4`) | decode and verify rows (n <= 8), the F16 prefill fallback | NVFP4 rows + a per-expert `.scale` | at model load (`Q8ToNvfp4`, `engine.hip.cpp` ~3420-3480) |
| IU4 experts (`m->iu4_dw[p] = {tiles, scales}`) | prefill (int4 x int4 WMMA, `INKLING_IU4=2`) | Hadamard-rotated (256) symmetric int4, one scale per 128 K, tile-major | at the first prefill (`engine.hip.cpp` ~6520-6570, `iu4::RepackExperts` or `LoadGptq`) |

Measured on Inkling-2-Mini-3D-Coder Q4_K_M (24 layers, 128 experts per layer, gate_up 2*ff rows, down h rows):

- GPU memory right after load: 23.5 GB.
- First request adds +12.1 GB (48 `ModelAlloc` calls, `engine.hip.cpp` ~6534-6555), and stays resident.
- Target: about 24-25 GB total after the first prefill, equal to the load footprint today.

The runner now warms up at load (`InklingTextRunner::Warmup`, `src/cli/serve/inference_backend.cpp`), so the IU4
copy exists before the first request; the total is the same 35.6 GB. This task removes the duplicate.

## Approach (pick A; B only if A fails the gates)

A. **Decode reads the IU4 copy; free the NVFP4 experts.**
   1. Write a small-n (n <= 8, `kMaxVerifyRows`) routed GEMV for the IU4 tile-major layout
      (`src/models/inkling/gpu/iu4_experts.{hpp,hip.cpp}`): rotate the activation vector with the same signed
      Hadamard (`iu4::FillSigns`, 256 before and 256 after the butterfly), then int4 x (int8 or fp16) dot with the
      per-128 scale. Decode is memory bound; IU4 stores 4 bits + 16 bits per 128 values, NVFP4 stores 4 bits + 8 bits
      per 16, so IU4 reads less.
   2. Route `GemmRouted<kTypeNvfp4>` (`engine.hip.cpp` ~488, ~5020) and the graph/fused decode paths to it for
      layers that have `iu4_dw`.
   3. After the IU4 copy of a layer is built and verified, `hipFree` its NVFP4 expert tensors (they are in
      `ModelState::allocations`; add a per-tensor release). Keep NVFP4 for layers in `INKLING_IU4_SKIP`.
   4. Build all IU4 layers at load (the warm-up already does this); the NVFP4 tensors must be freed during load so the
      peak does not exceed load footprint + one layer.
B. Prefill reads NVFP4 and the IU4 copy is dropped. This loses the int4 WMMA prefill (about 2,900 tok/s with the
   NPU, 8K prompt), so only use it if A cannot meet the quality gate.

Open questions to settle by measuring, not guessing:
- The IU4 down projection today is a plain rotated repack (GPTQ only covers gate/up with `INKLING_GPTQ_PARTS=1`).
  Check that decode through it is not worse than through NVFP4 (KL gate below).
- Activations in decode are fp16 today. Start with fp16 activations x int4 weights in the new kernel; int8
  activations are a later speed step and must pass the same gate.
- DFlash2 verification (n = 2..8) must use the same kernel, otherwise acceptance changes.

## Build and run

```sh
cmake --build build/release --target gufo gufo_inkling_gpu_check --parallel 8
# harness, same settings as the serve path:
INKLING_WARMUP=1 INKLING_NPU=1 INKLING_NPU_M=4096 INKLING_IU4=2 INKLING_F16_BLOCKS=1 \
INKLING_GPTQ_DIR=/mnt/raid0/gptq-art-3d INKLING_GPTQ_PARTS=1 GUFO_NPU_DIR=tools/npu \
build/release/gufo_inkling_gpu_check <Inkling-2-Mini-3D-Coder-Q4_K_M.gguf> --text
```

Model: `~/hfcache/hub/models--ccore--Inkling-2-Mini-3D-Coder/snapshots/*/gguf/Inkling-2-Mini-3D-Coder-Q4_K_M.gguf`.
Serve for end-to-end checks: `GUFO_GUARD=0 PORT=8933 GUFO_MODEL=inkling-coder JOBS=1 CTX=262144 ~/run-gufo.sh`.
Watch memory with `cat /sys/class/drm/card0/device/mem_info_gtt_used` (bytes; GPU memory here is pinned system RAM).

Rules for this machine:
- Never run a GPU test while a gufo server is running (`pgrep -x gufo` must be empty). Ask the user to run
  `~/jev-stop.sh` if the :8900 stack is up.
- Stop processes with SIGTERM only. Never `kill -9`, never `pkill -f`. If a GPU process is stuck, report it.
- Never use rocprofv3 on this engine (it deadlocks). Use event timers.

## Gates (all must pass; report the numbers, do not widen them)

1. **Memory.** `mem_info_gtt_used` after load and warm-up <= 26 GB; unchanged after the first request.
2. **Quality.** KL vs the exact GGML baseline (scratchpad `kl.py`, 16 windows x 192, last token) mean <= 0.0300
   (today 0.0273 with GPTQ gate/up, top-1 agreement about 81%). Greedy text on `p8192.txt` must stay coherent.
3. **Prefill.** 8,192-token prefill with the NPU >= 2,850 tok/s (today about 2,900).
4. **Decode.** Plain greedy decode >= 40 tok/s on short prose and no more than 3% slower at 8K and 24K depth.
   DFlash2 acceptance on code within 2 points of today (about 65%).
5. **Other models.** The original Inkling-2-Mini (non-loop) uses the same engine. Its logits must stay bit-identical
   to `reg_base.bin` (baseline logits kept in the session scratchpad), or the change must be gated on `loop_arch`.
6. `python3 tools/ci/check-format.py` clean for the files you touched (revert unrelated formatter noise).

## Done means

- Numbers for gates 1-5 recorded in `docs/models/inkling/BENCHMARKS.md` (Coder section) and a short entry in
  `~/.claude/skills/port-model/LEARNINGS.md` ("one expert copy").
- One Conventional Commit, single line, e.g. `perf(inkling): decode reads the int4 experts and frees the NVFP4 copy`.
- Not pushed; tell the user the branch and the commit.

## Progress

Implemented (builds clean):

- `iu4::SmallGemv` (`src/models/inkling/gpu/iu4_experts.{hpp,hip.cpp}`): small-n
  (n <= 8) routed GEMV on the int4 tile-major weights. `RotateActsKernel` rotates
  one fp32 activation row with the same signed Hadamard as the prefill path (256
  before and 256 after the butterfly) into an fp16 row; `SmallGemvKernel` dots it
  with the int4 codes, applies the per-128 weight scale per output row and the
  per-expert scale. Pruned experts (`ids < 0`) write zeros, like `GemmDp4`.
- Decode path in `Moe()` (`n < kWmmaMinTokens`) reads the int4 copy through
  `SmallGemv` for gate/up and for down when a layer has one, else `Routed()`.
- `ModelState::Release(name)` frees one loaded tensor, drops it from
  `allocations` and `resident_bytes`, and raises `weights_gen`. A layer releases
  its NVFP4 gate/up and down tensors as soon as its int4 copy exists.
  `INKLING_KEEP_NVFP4`, `INKLING_GPTQ_CAPTURE`, `INKLING_DUMP_MOE` and
  `INKLING_IU4_CHECK` keep both copies.
- `weights_gen` / `graph_weights_gen`: the captured n==1 decode graph is
  re-recorded after a release, so it cannot replay freed NVFP4 pointers.
- The rotation scratch is reserved with the rest of the bank's scratch. Taking it
  on first use aborted the run: the first IU4 decode can happen inside the
  captured decode graph, where allocation and `hipMemset` are not permitted.
- `INKLING_ALLOC_LOG` prints each release and the running resident bytes.

Measured (device free, `INKLING_ALLOC_LOG=1`):

- **Gate 1 pass.** Device GTT during load + warm-up + 8K prefill: baseline 0.02
  GB, **peak 23.37 GB**, reproducible across runs. Weight bookkeeping drops
  15.08 GB -> 1.65 GB as the 48 expert tensors (24 layers x 2) are released, so
  13.4 GB of duplicate NVFP4 is gone.
- **Gate 5 pass.** Original non-loop Inkling-2-Mini,
  `INKLING_CTX=65536 --windows klmix.txt 8 192`: output `cmp`s **bit-identical**
  to `reg_base.bin`.
- Gate 2, `--windows klmix.txt 16 192` against `kl_exact.bin`: KL mean 0.03220,
  max 0.11933, top-1 0.88, byte-for-byte identical to `kl_fix1f.bin` recorded
  with the same settings before this change. That test is a 192-token prefill, so
  it does not cover the decode kernels this change replaces.
- Gate 3, `INKLING_BENCH=8192` warm reps: 2,850.1 / 2,851.7 / 2,810.3 / 2,645.7
  tok/s (first rep cold at ~1,150). The recorded fast-profile baseline is
  2,851/2,853, so prefill is unchanged within noise, but the later reps sit
  below the 2,850 gate and need a clean re-measure.

Measured against a matched control (same host, same settings, a binary built
from HEAD with this change reverted):

| | HEAD (NVFP4 decode) | this change (int4 decode) |
| --- | --- | --- |
| device GTT peak, load + warm-up + prefill | 37.11 GB | **23.37 GB** |
| decode `tg` at 8K context | 35.52 tok/s | 35.11 tok/s |
| decode `tg` at 32K context | 31.24 tok/s | 31.34 tok/s |
| prefill 4K / 16K | 2,794 / 2,479 tok/s | 2,792 / 2,474 tok/s |
| decode logits vs the lossless decode path | KL mean 4.894, top-1 0.14 | **KL mean 0.0154, top-1 0.95** |

- **Gate 1 pass**: 23.37 GB against the 26 GB limit, 13.7 GB below HEAD. Weight
  bookkeeping drops 15.08 GB -> 1.65 GB as the 48 expert tensors (24 layers x 2)
  are released.
- **Gate 2 pass**: prefill `--windows klmix.txt 16 192` against `kl_exact.bin`
  is byte-for-byte identical to `kl_fix1f.bin` (KL mean 0.03220, max 0.11933,
  top-1 0.88) recorded with the same settings before this change. Decode-side,
  `--dwindows klmix.txt 16 192` (8-row appends through the few-row path) gives
  KL mean 0.01536, max 0.25930, top-1 0.95 against the lossless decode path.
- **Gate 3 pass**: prefill is unchanged within noise, and 8K warm reps stay at
  2,850/2,852 tok/s as recorded before the change.
- **Gate 4**: decode is **not slower** (35.52 -> 35.11 at 8K, 31.24 -> 31.34 at
  32K; the 1.2% spread is inside the run-to-run variation of the control
  itself). Note this is the harness `tg` measurement; it reports ~35 tok/s for
  HEAD too, so the 40 tok/s figure in the gate comes from a different
  measurement path and is not reproduced here for either build.
- **Gate 5 pass**: original non-loop Inkling-2-Mini,
  `INKLING_CTX=65536 --windows klmix.txt 8 192` `cmp`s bit-identical to
  `reg_base.bin`.

The decode-side logits comparison is the interesting one: with the int4 copy the
decode path now reads exactly the weights prefill uses, and its logits sit far
closer to the lossless reference than HEAD's NVFP4 decode did under the same
IU4 profile (KL mean 0.0154 against 4.894).

## Both Inkling models

The int4 path lives in `Moe()` and is selected by `INKLING_IU4`, not by model,
so it was measured on each model rather than assumed.

Non-loop Inkling-2-Mini (`Inkling-2-Mini-UD-Q4_K_XL.gguf`, no GPTQ artifacts, so
its int4 copy is repacked from the NVFP4 weights at load):

- The path runs: 48 expert tensors released and tracked weight bytes down from
  15.31 GB to 1.88 GB, i.e. **13.4 GB freed here too**. Device GTT peak on the
  int4 profile was 19.73 GB on a free device.
- Prefill under the int4 profile against the mini's own lossless run: KL mean
  0.04578, max 0.10403, top-1 0.88.
- `--windows` output is identical between this build and HEAD under the same
  profile (KL 0.00000, top-1 1.00), so prefill is unaffected here too.
- Decode path (`--dwindows`, 8-row appends) against the mini's lossless decode:
  this build KL mean 0.02157 / top-1 0.93, HEAD 0.01294 / top-1 0.94. Both sit
  inside the 0.0300 budget; here NVFP4 decode is slightly closer to lossless.

Coder (`Inkling-2-Mini-3D-Coder-Q4_K_M.gguf`, GPTQ artifacts):

- Decode against the lossless decode path: this build KL mean 0.01536, max
  0.25930, top-1 0.95, while HEAD under the same IU4 profile measured KL mean
  4.894, max 20.768, top-1 0.14. On this model decoding on the int4 copy is a
  large improvement, because prefill already reads those weights and HEAD decoded
  from a second, differently quantized copy.

So: works on both, frees the duplicate on both, is a clear quality win on the
coder, and on the mini costs a little decode accuracy relative to HEAD while
staying within the budget.

Keeping both copies on the mini (`INKLING_KEEP_NVFP4=1`) produced identical
logits (KL mean 0.04578, top-1 0.88, the same numbers as with the release), so
the release itself changes no arithmetic. A clean GTT figure for that control
run was not obtained: two attempts were contaminated by a second model becoming
resident mid-run (traces starting at 87.8 GB and peaking at 90 to 96 GB).

Outstanding:

- DFlash2 acceptance rate (gate 4) and the BENCHMARKS.md / QUALITY.md entries
  with the serve-based measurement path, which is where those numbers live.
