# Qwen4 35B-A3B benchmarks

Measured 2026-12-03 (prefill rows re-measured 2026-12-04) on gfx1151 with UD-Q4_K_XL and the Q8_0 MTP sidecar. Prefill
uses `gufo bench` (`-r 3` or more); decode is greedy chat requests to
`gufo serve` through the jev guard, 700 new tokens, mean of three runs. The depth
rows prefill an 8192-token chunk after the stated context.

| Prefill, tok/s | GPU only | GPU + NPU (two-bank) |
| --- | --- | --- |
| `-p 2048` | 3,186 | 3,347 |
| `-p 4096` | 3,173 | 3,416 |
| `-p 8192` | 2,958 | 4,011 |
| `-p 16384` | not measured | 3,799 |
| 8192 after 32k | not measured | 3,581 |
| 8192 after 64k | not measured | 3,417 |
| 8192 after 128k | not measured | 3,175 |
| 8192 after 256k | not measured | 2,728 |

| Decode, tok/s | plain | MTP | MTP acceptance |
| --- | --- | --- | --- |
| prose | 58 | 78.1 | 0.69 |
| code | 58 | 94.3 | 0.84 |
| JSON | 58 | 101.1 | 0.83 |

Plain decode at depth 0, 32k, 64k, 128k and 256k: 58.2, 54.0, 55.1, 54.1, 51.7.
A repeated 12.6k-token prompt restores from the cache in about 2 ms; an edit after
the first 8192 tokens prefills only the remainder (time to first token 4.8 s to 1.7 s).

Draft backends and quantizations (`gufo bench -p 16 -n 256 -r 3`, 2026-12-05, tok/s):

| Quantization | Depth | plain | MTP | DFlash2 | auto |
| --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 0 | 60.6 | 115.9 | 60.6 | 76.2 |
| UD-Q4_K_XL | 16k | 58.0 | 196.2 | 171.3 | 187.2 |
| UD-Q8_K_XL | 0 | 26.8 | 37.5 | 32.2 | 41.4 |
| UD-Q8_K_XL | 16k | 27.1 | 119.7 | 108.4 | 118.8 |

Served, real prompts (six prose and four code prompts, 500 tokens, greedy, UD-Q4_K_XL, 2026-12-06): plain 60.4;
MTP prose 78.0, code 100.3 (measured after the fused HC mixer; the other rows before it); DFlash2 BF16 draft prose 60.8, code 82.5; W4A16 draft prose 59.8, code 81.3; auto prose 75.8,
code 96.0. Through `scripts/run-gufo.sh` (disk cache, two jobs, same prompts): MTP 76.5 prose and 98.5 code, 55.4 + 52.6
with two concurrent requests; auto 76.2 and 94.9, 50.1 + 50.0.

MTP draft width on prose (fixed width, greedy): 1.49, 1.73 and 1.77 accepted tokens per step at widths 1, 2 and 4 to 7,
at 20.0, 22.9 and 27.8 to 36.4 ms per step (a plain step is about 17 ms). The adaptive controller's mean width is about 1
and lands within 2% of the best fixed width (74.5 at width 1, 75.4 at width 2, 73.8 adaptive), so the draft length is not
the limit: acceptance beyond the first draft is.

DFlash2 drafts: acceptance is the same for the BF16 and W4A16 checkpoints (code 82.5 and 81.3, prose 60.8 and 59.8). The
residual-stream mean tap, the converter default since 2026-12-06, beats the attention-mixer-input tap (`--tap-mixed`):
code 83.2 against 74.5 tok/s and 2.19 against 1.94 accepted tokens per step at a draft limit of 3. Zeroing `fc` or tapping
layers 15 earlier collapses acceptance, so the features are used. Draft limits 2 to 4 are within 1 tok/s of each other
and the default of 7 loses 3% to 4% on prose. At the default the drafts accept 1.58 tokens per step on prose and 2.29 on
code, against 1.55 and 2.35 for the MTP head, but a DFlash2 step costs more, so MTP is faster alone.


Loom sidecar (2026-12-14, `gufo bench -n 0`, speculation off, best of repeated single runs): `-p 4096` 4,464, `-p 8192` 5,027,
`-p 16384` 4,753, 8192 after 64k 4,333, 8192 after 128k 4,029 (tails of 4,096 tokens or more continue on Loom). Cold prompts through the server (whole prompt on Loom):
8k 4,556, 16k 4,719, 32k 4,522, 64k 4,509, 128k 4,455, 250k 4,376, 500k 4,172.
Greedy `gufo bench -p 16 -n 256` with MTP, best of repeated runs: depth 0 171.2, 16k 154.8, 32k 155.0, 64k 150.9 tok/s;
plain 62.5, 60.5, 60.3, 59.6.
