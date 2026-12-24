# Loom package benchmarks

Throughput through Gufo, measured with `src/models/loom/tools/validation/bench.py`
(greedy, thinking off, two repetitions): decode is one stream after a short
prompt, prefill is the time to first token of a ~10k-token document (hrx-system's
`loom/docs/src/serving/http-profiles.md`), and 4 streams is aggregate decode.

## Linux

Every package QUALITY.md lists, on Strix Halo (gfx1151), Linux 7.0, from the
extension's release 0.3.6, with Gufo ec6d3d07 and Loom 0.2.0: see
[QUALITY.md](QUALITY.md), which lists each package's decode, prefill and
4-stream throughput next to its conformance result. Against loom-serve 0.2.0
on the same machine, Gufo decoded at 99-105% of its speed (the extension's
`validation/results/bench.md`).

## Windows

Strix Halo (Ryzen AI Max+ 395, gfx1151), Windows 11 Pro 10.0.26300, 96 GB
Variable Graphics Memory; Gufo `feat/loom-in-core` built with TheRock 10.0.0
clang-cl, the Loom runtime from hrx-system v0.2.0; `gufo serve llm --sessions 4`
with the package and its GGUF downloaded separately (`--loom-checkpoint`);
2026-11-21. Prefill is the 10,594-token document; the Linux columns are the
QUALITY.md figures.

<!-- bench:packages -->
| Package | Windows Decode (tok/s) | Windows Prefill (tok/s) | Windows Aggregate decode (tok/s) | Linux Decode (tok/s) | Linux Prefill (tok/s) | Linux Aggregate decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `loom-fun/unsloth-Qwen3-0.6B-loom` | 305.9 | 7,462 | 1,010.3 | 344.4 | 8,674 | 1,141.2 |
<!-- /bench -->

`gufo bench -p 2048 -n 128 -r 3` on the same build: pp2048 18,386 tok/s,
tg128 215.9 tok/s.

Windows runs 86-89% of the Linux figures; the two hosts differ in OS, memory
configuration and driver, so this is not a controlled comparison. On Windows,
libamdf submits through WDDM kernel queues (Linux uses KFD user queues).

## NemoChonk GDN projection on XDNA 2

On 2026-12-24, Linux gfx1151, release build at `bbf9c7c52` with the staged
and direct Gufo plugins, same NemoChonk Nano 95B A7B Preview UD-Q4_K_XL
package. Both used two 5,632-row banks, 36 NPU tiles (8 for unsplit
prefill), prefix cache disabled and `NXP_SPLIT=2` for staged output.
We ran `gufo bench -p 2048,11264,22528 -n 128 -r 2` in that order.

| Prompt tokens | Staged prefill (tok/s) | Direct prefill (tok/s) | Staged decode (tok/s) | Direct decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 3,018.29 | 3,018.59 | 210.03 | 213.01 |
| 11,264 | 3,465.86 | 3,502.22 | 200.86 | 199.80 |
| 22,528 | 3,298.38 | 3,329.45 | 198.87 | 198.52 |

Each full job projects 4,608 rows from 3,072 inputs to 16,384 outputs.
The two 64-call groups at 11,264 tokens averaged 23.67 and 23.94 ms per
job with staging, 19.14 and 19.11 ms with direct output. The last two
64-call groups at 22,528 tokens averaged 27.28 and 27.75 ms with staging,
23.69 and 24.23 ms with direct output. These figures use Loom's NPU busy
time. GPU work overlaps it. Two repetitions give limited evidence for the
small changes in total throughput.

In isolation, rotating the same 32 layer weights with synthetic BF16 inputs,
64 calls after three warmups averaged 17.58 ms staged and 15.56 ms direct.
