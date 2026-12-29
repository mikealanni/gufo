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

## Muse Glimmer 1.5 30B hybrid prefill

On 2026-12-24, a local Strix Halo in performance mode ran the experimental
UD-Q4_K_XL Loom package with 16,384 SwiGLU columns on XDNA 2. Both builds
used the same release server, a 65,536-token context, an 8,192-token prefill
capacity and draft depth 7. Each used the two-bank schedule, packed inputs,
seven weight arenas and groups of 32 output tiles. The GPU handled attention
gates and the int4 down projection. Each fresh process received a 155-token
warmup, then the two uncached greedy HTTP requests in the order shown.
The original and optimized builds alternated twice. Values follow run order.

| Prompt | Generated tokens | Before (tok/s) | After (tok/s) | Before (mJ/token) | After (mJ/token) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Field notes, 8,526 tokens | 128 | 992.0 / 980.9 | 1,024.6 / 1,020.5 | 130.18 / 132.31 | 125.81 / 126.74 |
| Code, 36,131 tokens | 8 | 905.5 / 897.0 | 935.3 / 928.7 | 132.90 / 133.92 | 128.74 / 129.55 |

The client counted all prompt tokens through the first streamed reasoning
or content text. For prefill alone the optimized server reported 1,060.0
and 1,055.7 tok/s on field notes, then 942.9 and 936.2 tok/s on code.
Energy estimates use the time-weighted mean of the amdgpu PPT sensor
sampled every 25 ms over the client interval, including idle power. They
exclude server startup and subsequent decode. The sensor measures package
power, so these figures exclude other system loads at the wall.

On the field notes request, NPU jobs occupied 3.45 s and 3.47 s in the second
4,096-token chunk. Even perfect overlap needs that below 3.15 s to sustain
1,300 tok/s. See the [numerical checks](QUALITY.md#muse-glimmer-15-30b-hybrid-prefill).

### Glimmer activation sums, 2026-12-25

From 512 rows up, the quantizer computes one activation sum per 256 weights. The
projection reads that sum once per block and still scales each 64-value
page separately. Two runs per build used the field notes setup above,
with int4 down on all 52 layers and 16,384 gate and up columns on the NPU.
Each process received the warmup followed by one 8,526-token request.

| Run order | Time to first text (s) | Client tok/s | Package mJ/token |
| --- | ---: | ---: | ---: |
| Original | 8.318 | 1,025.0 | 125.31 |
| Block sums | 8.266 | 1,031.4 | 124.04 |
| Block sums and reordered GPU workgroups | 8.258 | 1,032.4 | 124.04 |
| Block sums | 8.284 | 1,029.2 | 124.85 |
| Original | 8.325 | 1,024.2 | 125.51 |

The small end-to-end difference needs more runs to establish its size.
In isolation at 2,048 rows, the down projection took 9.030 ms before and
8.828 ms after (60.3 and 61.7 TOPS). With real layer 0 weights, the GPU
attention input projections, attention output and partial SwiGLU took
6.07, 3.24 and 5.06 ms respectively. These are isolated kernel times.
The NPU and GPU overlap during a request, so adding their timings would
overstate latency.

At 256 rows the new projection slowed from 1.14 to 1.47 ms, so the
package keeps the original pair of kernels for that size. With dispatch
enabled, a 256-token request after field notes took 509 ms to first text
versus 508 ms originally. On field notes the final build reached 1,027.6
client tok/s and 1,064.6 server prefill tok/s. The corresponding control
reached 1,019.4 and 1,055.7. CPU compilation overlapped the control, so
use the earlier pairs above to estimate the gain.

A separate 52-layer int4 trace timed the 104 jobs in the second 4,096-token chunk.
Each job covers 2,048 rows of one layer. Gaps include time waiting for
the next job. The last column covers the full 8,526-token request.

| Gate and up columns on XDNA 2 | NPU execution (ms) | Gaps (ms) | Client tok/s |
| ---: | ---: | ---: | ---: |
| 16,384 | 3,445 | 43 | 1,027.7 |
| 15,360 | 3,217 | 343 | 1,026.8 |
| 14,336 | 3,004 | 708 | 994.6 |

Both narrower splits changed the greedy completion. At 1,300 tok/s the
chunk budget is 3,151 ms, or 30.3 ms per job including gaps. The profiled
16,384-column build also ran the 36,131-token code request at 935.1 client
tok/s. Across its four complete 8,192-token chunks, gaps grew from 21 ms
to 1,108 ms.

### Glimmer row-major NPU kernel, 2026-12-25

Unrolling the four 16-row blocks of a 64-row input strip kept the inner
MAC loop at 42 cycles per block. In isolation, the baseline took 14.096
and 14.091 ms. Unrolling two blocks took 13.905 ms and four took 13.817
and 13.827 ms. Each figure is the median of 11 runs after one warmup
on 1,024 rows with 6,656 inputs and 32,768 outputs. The run order was
original, four, two, four, original. The four-block design built in
41.66 s cold and 0.71 s with cache reuse. Its binary grew from 117,637
to 194,949 bytes. The 32-row design is unchanged.

The default 39-layer int4 configuration ran field notes once per build,
then a 256-token prompt. Short requests took 516 to 517 ms to first text.

| Build | Client tok/s | Server prefill tok/s | Package mJ/token |
| --- | ---: | ---: | ---: |
| Original | 1,003.7 | 1,039.2 | 128.45 |
| GPU block sums | 1,008.6 | 1,044.3 | 127.81 |
| GPU block sums and two NPU blocks | 1,011.0 | 1,046.8 | 127.45 |
| GPU block sums and four NPU blocks | 1,015.7 | 1,052.0 | 126.68 |

NPU busy time for the second 4,096-token chunk fell from 3,434.7 to
3,364.6 ms. The 1,300 tok/s target requires another 214 ms off that
time even if the rest of the work overlaps completely.

The 64-row strip contains four 16-row blocks. Testing larger unroll
factors required a 128-row strip and single buffering for one operand.
The table uses a single input buffer for the wide variants, with the same
1,024-row workload and timing method as above. Six is the compiler unroll
factor for a loop over eight blocks. Every design computes all 128 rows.

| Strip rows | Unroll factor | Median job time (ms) |
| ---: | ---: | ---: |
| 64 | 4 | 13.815 |
| 128 | 4 | 16.778 |
| 128 | 6 | 16.808 |
| 128 | 8 | 16.636 |
| 128 | 4 | 16.777 |
| 64 | 4 | 13.807 |

Single buffering the weights instead took 16.88 ms for six and 16.76 ms
for eight in separate runs. Cold builds took 53.6 and 74.5 s respectively
with cache reuse around 0.71 s. The wider variants stopped at the device
benchmark.

## Muse Glimmer 1.5 30B served speed, 2026-12-25

`gufo serve` at a 65,536-token context, greedy, draft depth 15 package. Prefill is prompt tokens over time to
first text for repository documentation text, three prompts per size (2,149 to 37,937 tokens), values in run
order. Decode is 384 tokens per prompt.

| Size | GPU only (tok/s) | GPU + NPU (tok/s) |
| --- | --- | --- |
| 2K | 645 / 624 / 623 | 870 / 848 / 869 |
| 4K | 702 / 647 / 634 | 993 / 966 / 942 |
| 8K | 669 / 661 / 657 | 1,025 / 1,021 / 996 |
| 16K | 654 / 654 / 656 | 986 / 969 / 978 |
| 32K | 631 / 636 / 628 | 944 / 956 / 923 |

At a 327,680-token context, one fresh GPU + NPU request per size reached 888, 700 and 525 tok/s at 53,695,
138,545 and 275,268 prompt tokens. A GPU profile of the unpatched package at about 9K, 35K and 140K tokens
showed the weight kernels scaling with prompt length and attention on the 13 full-attention layers growing
from 588 ms to 4,345 ms and 62,870 ms.

## Glimmer prefill with whole NPU bands, 2026-12-28

The two banks each round up to 512 rows on XDNA 2. A 4,354-token prompt
uses a 4,608-row step. Splitting it evenly made the NPU process 2,560
rows twice per layer. Giving bank A 2,560 rows and bank B 2,048 saves
one band per layer, or 26,624 padded rows across 52 layers.

On Linux gfx1151, both packages used the same release server, Muse Glimmer
1.5 30B UD-Q4_K_XL, 262,144 context, two slots, 8,192 prefill capacity,
draft depth 15 and 39 int4 down projections. The NPU handled 16,384
gate and up columns with packed inputs, 32 tiles and seven arenas.
Each fresh process received a 155-token warmup followed by these greedy
requests in order. All had zero cached tokens. Client throughput counts
prompt tokens through first streamed text. Server throughput uses the
last prefill progress report. Each cell shows one run per build.

| Prompt tokens | Generated | Client before (tok/s) | Client after (tok/s) | Server before (tok/s) | Server after (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 128 | 1,043.2 | 1,041.4 | 1,144.0 | 1,141.5 |
| 8,526 | 32 | 983.2 | 983.0 | 1,016.5 | 1,016.0 |
| 4,354 | 32 | 928.7 | 979.2 | 965.7 | 1,020.5 |
| 4,608 | 32 | 973.7 | 1,028.6 | 1,012.3 | 1,071.7 |
| 5,632 | 32 | 994.4 | 1,036.2 | 1,027.5 | 1,072.1 |
| 6,656 | 32 | 1,003.2 | 1,032.4 | 1,031.8 | 1,062.9 |
| 7,680 | 32 | 1,013.1 | 1,030.4 | 1,038.9 | 1,056.9 |
| 8,192 | 32 | 1,034.6 | 1,033.2 | 1,058.1 | 1,056.6 |
| 7,325 | 8 | 980.9 | 1,005.9 | 1,006.0 | 1,032.4 |

The 4,608-token request took 4.732 s before and 4.480 s after. NPU
busy time fell from 4,429.7 to 4,117.1 ms. Both 2,048-token runs decoded
at 29.5 tok/s. The aligned controls show no clear speed change.
On 8,192 tokens, the new package spent 7.421 s executing NPU jobs across
two 4,096-token chunks. The entire request would have to fit in 6.827 s
for 1,200 tok/s and 6.302 s for 1,300 tok/s.

## Glimmer NPU input reuse, 2026-12-29

On Linux gfx1151 with XDNA 2, the 6,656-input, 32,768-output
projection keeps 80 of 104 input tiles on chip. The local control already
kept 72. Each 512-row band now reads 848 input tiles per core row
instead of 1,096, including the initial fill and the remaining tiles for
32 output groups. The total falls from 38.53 to 29.81 MiB per band.

For a 1,024-row layer 1 product, the median of 11 warm runs took 14.21 ms
with the generic design. The 72-tile control took 13.92 and 13.93 ms
on either side of the 80-tile runs at 13.67 and 13.71 ms. A cold CMake
build of the new program took 27.66 s during other work. Running the
generator again with the same IRON cache took 2.03 s.

The release server used Muse Glimmer 1.5 30B UD-Q4_K_XL, a 65,536-token
context, one slot, two banks, 16,384 gate and up columns on the NPU,
39 int4 down projections and DFlash2 depth 15. Each process received a
155-token warmup and these greedy prompts in order with zero cached
tokens. The 2,048-token prompt generated 128 tokens and the rest generated
32. Client time ends at first streamed text. Server rate comes from the
last prefill progress event. The candidate ran first.

| Tokens | Client 72 (tok/s) | Client 80 (tok/s) | Server 72 (tok/s) | Server 80 (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1,059.8 | 1,075.3 | 1,164.1 | 1,182.8 |
| 8,192 | 1,046.5 | 1,062.0 | 1,070.4 | 1,086.0 |
| 7,680 | 1,044.1 | 1,050.8 | 1,071.5 | 1,078.5 |
| 8,526 | 990.1 | 998.4 | 1,023.5 | 1,032.3 |
| 4,354 | 985.3 | 999.2 | 1,027.3 | 1,042.4 |

At 8,192 tokens the client took 7.828 and 7.714 s. NPU jobs occupied
7.308 and 7.178 s across two 4,096-token chunks. Even with all other
work hidden, those jobs alone exceed the 6.827 s budget for 1,200 tok/s.

A repeat put 4,096 tokens first. Client rates for the 72- and 80-tile
designs were 1,097.1 and 1,101.0 there, 976.4 and 990.4 at 2,048,
1,043.5 and 1,048.6 at 8,192, and 1,039.1 and 1,038.0 at 7,680.
Other design builds overlapped parts of this repeat. The smaller changes
are inconclusive. In particular, the faster first request ran at about
130 W before the system settled near 120 W.

The 64-row kernel of the 80-tile program was then scheduled by hand. At
the same power setting an isolated 1,024-row product fell from about 19 to
16.2 ms. Served on the five prompts above against the previous 72-tile
package, runs split into two power patterns, with the first prompt near
87 or 125 W. Client tok/s are compared within a pattern. The 87 W group
has one previous and two new runs, the 125 W group one and two.

| Tokens | 87 W previous | 87 W new | 125 W previous | 125 W new |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 891.7 | 915.8, 917.9 | 1,059.2 | 1,080.7, 1,076.4 |
| 4,354 | 990.3 | 1,028.5, 1,028.8 | 985.4 | 1,021.0, 1,016.1 |
| 7,680 | 1,048.7 | 1,060.4, 1,061.0 | 1,043.0 | 1,060.3, 1,059.3 |
| 8,192 | 1,101.2 | 1,114.1, 1,111.5 | 1,045.3 | 1,083.5, 1,076.5 |
| 8,526 | 994.7 | 1,021.6, 1,021.5 | 988.5 | 1,017.0, 1,016.1 |

Greedy text and draft counts matched. Next-token log probabilities
matched on the eight extra excerpts.
