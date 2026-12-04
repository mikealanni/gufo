# Qwen4 35B-A3B benchmarks

Measured 2026-12-03 (prefill rows to 16K re-measured 2026-12-04) on gfx1151 with UD-Q4_K_XL and the Q8_0 MTP sidecar. Prefill
uses `gufo bench` (`-r 3` or more); decode is greedy chat requests to
`gufo serve` through the jev guard, 700 new tokens, mean of three runs. The depth
rows prefill an 8192-token chunk after the stated context.

| Prefill, tok/s | GPU only | GPU + NPU (two-bank) |
| --- | --- | --- |
| `-p 2048` | 3,186 | 3,347 |
| `-p 4096` | 3,173 | 3,416 |
| `-p 8192` | 2,958 | 4,011 |
| `-p 16384` | not measured | 3,799 |
| 8192 after 32k | not measured | 2,888 |
| 8192 after 64k | not measured | 2,908 |
| 8192 after 128k | not measured | 2,715 |
| 8192 after 256k | not measured | 2,388 |

| Decode, tok/s | plain | MTP | MTP acceptance |
| --- | --- | --- | --- |
| prose | 58 | 78.1 | 0.69 |
| code | 58 | 94.3 | 0.84 |
| JSON | 58 | 101.1 | 0.83 |

Plain decode at depth 0, 32k, 64k, 128k and 256k: 58.2, 54.0, 55.1, 54.1, 51.7.
A repeated 12.6k-token prompt restores from the cache in about 2 ms; an edit after
the first 8192 tokens prefills only the remainder (time to first token 4.8 s to 1.7 s).
