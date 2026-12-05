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
| UD-Q4_K_XL | 0 | 60.6 | 115.9 | 58.3 | 73.7 |
| UD-Q4_K_XL | 16k | 58.0 | 196.2 | 166.6 | 185.8 |
| UD-Q8_K_XL | 0 | 26.8 | 37.5 | 29.0 | 40.2 |
| UD-Q8_K_XL | 16k | 27.1 | 119.7 | 105.8 | 114.2 |

Served, real prompts (two requests each, 600 tokens, greedy, UD-Q4_K_XL): plain 59-60; MTP prose 66-83, code 77-89;
DFlash2 BF16 draft prose 57, code 64-71; W4A16 draft prose 55-56, code 65-67; auto prose 70-80, code 83-88.
Through `scripts/run-gufo.sh` (disk cache, two jobs): MTP 76.9 prose and 85.7 code, 56.2 + 55.0 with two concurrent
requests; auto 70.4 and 83.6, 55.3 + 54.8.

DFlash2 drafts: acceptance is the same for the BF16 and W4A16 checkpoints and for the attention-mixer-input and
residual-mean taps; zeroing `fc` or tapping layers 15 earlier collapses it, so the features are used. The drafts reach
about 1.7 accepted tokens per step at width 7 on UD-Q4_K_XL, the MTP head about 2.8.

