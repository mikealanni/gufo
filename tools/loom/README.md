# Loom prefill sidecar for Qwen4-35B-A3B

The engine hands whole prompts (4,096 tokens and up, up to 524,288) and cache-hit tails of 4,096 tokens or more to a
helper process that runs Loom's compiled kernels, and imports the state it writes to `/dev/shm`. If the helper fails or
stalls the engine prefills the prompt itself.

| File | What it is |
| --- | --- |
| `helper.cpp` | The helper (`READY`, `EXPORT`, `PREFILL`, `EXTEND` over stdin/stdout). |
| `loom-npu.patch` | Changes to the Loom extension's `loom_text_embed.c` and `loom_cache.hpp`: the XDNA device, the NPU exchange and the resident row the helper uses. Applies to the Loom extension at gufo-org/gufo `90660a766`. |
| `loom-file-gather.patch` | Change to the Loom runtime's `file_transfer.c`: reads long lists of small rows (the n-gram table) in place on threads instead of one GPU copy per row. |
| `gate-npu.py` | Lets steps of up to N tokens run on the GPU alone; run it once on a prepared package with N = 4096. |
| `widen-npu-step.py` | Lets the NPU work on steps of 16,384 tokens and adds the `-pf16k` presets. One 16k step reads the expert weights once where two 8k steps read them twice. |
| `two-banks.py` | Run after `widen-npu-step.py`. Steps above 12,288 tokens run as two halves, and the NPU projects q, k, v and z of one half while the GPU works on the other. Needs `qkv_bfp.bin` (the q, k and v weights in BFP16) beside the package. |
| `prepare-package.py` | Adds the 256k/512k presets (8192-token chunks, with and without the draft head's state) and the 512k NPU exchange base to an installed package. |

## Build the directory

1. Install the Loom Qwen4 package (`gufo model install loom-fun/<name>`), then run
   `tools/loom/prepare-package.py <package dir>`.
2. Build the Loom runtime from the upstream extension with `loom-npu.patch` applied; it produces `libloom_text_embed.so`.
3. Build the helper:
   `g++ -O2 -std=c++17 -I<upstream>/src/models/loom tools/loom/helper.cpp -ldl -o gufo-loom-helper`
4. Put `gufo-loom-helper`, `libloom_text_embed.so` and `package/` in `~/.local/share/gufo/loom/qwen4`. With the NPU
   also add `g.elf`, `all2_bfp.bin` and `shexp_bfp.bin`; they come from the NPU kernel build and are not in this repo.

`scripts/run-gufo.sh qwen4-35b` and `scripts/docker-run.sh qwen4-35b` pick the directory up. Loom prefill is off below
100 GB of RAM; `GUFO_LOOM=0` turns it off and `GUFO_LOOM=1` forces it. The NPU exchange base is tied to the context:
the preset is `vision-mtp-512k-pf8k` (or `-d7-pf8k` with speculative decoding), so run `-c` at 524,288 or less.
