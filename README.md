# gufo on Strix Halo: GPU + XDNA2 NPU inference

Fast local inference for AMD Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S
`gfx1151`), with prefill shared between the GPU and the Ryzen AI NPU and
speculative decoding on top. Fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) (MIT).

## New: two models, one advising the other

Duo mode keeps two models loaded behind one port, such as Qwen4-35B-A3B and Muse
Glimmer 1.5. One answers and the other advises it, and you switch which is which
without reloading either. Everything stays on your machine.

![Five ways the second model gives advice in duo mode, each with its trigger, gate, input and result.](docs/figures/duo-advice.svg)

- **You ask:** put "get advice" in your message.
- **The model asks:** it calls the `advisor()` tool in opencode.
- **On its own:** an early review of risky tasks, help when the same command
  fails twice, and a review after file edits.

A small local judge (d1-2b) decides which tasks get the early review and when
the advisor thinks first. Duo needs your own launch script for the models:
see [duo mode](docs/internal/duo.md) for setup and `/jev switch`.

## Models

| Model | Weights tested | NPU prefill | Speculative decode |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | linear-attention and attention projections | MTP (embedded head), DFlash2, auto |
| Qwen4-35B-A3B | UD-Q4_K_XL | whole projections and shared expert, two-bank lock-step | MTP (Q8_0 sidecar or built-in head) |
| Qwen3.8-27B | UD-Q4_K_XL | FFN, attention and linear-attention projections | DFlash2, MTP, auto |
| Qwen3.8 Flash-Next | UD-IQ4_XS | whole projections, two-bank lock-step | DFlash2 (default), MTP |
| Inkling 2 Mini | UD-Q4_K_XL | q/gate/k/v and attention output, two-bank | DFlash2 (default), DSpark |
| Inkling 2 Mini 3D Coder | Q4_K_M (converted at load) | q/gate/k/v and attention output, two-bank | Inkling 2 Mini DFlash2 (default), DSpark |
| Flint (v1 preview and v1.1) | UD-Q4_K_XL | shared expert and QKV, two-bank pipeline | DFlash2 (at most 4 drafts) |
| GLM-5.3 Flash | AJ-IQ2_XXS / RCO-152E Q3_K_M | KDA q/k/v and shared expert, two-bank lock-step | DFlash2 with prompt-lookup drafts |
| Laguna S 2.1 | UD-Q4_K_M | shared expert, two-bank pipeline | DFlash v1 (block-diffusion) |
| Ling 3.2 Air | Q4_K_M | KDA q/k/v/f/g and shared expert gate/up/down, two-bank pipeline | MTP (embedded layer) |
| Raon-1 mini | Q4_K_M | q/k/v/g, MLA gate and shared expert, two-bank pipeline | DFlash2 |
| Muse Glimmer 1.5 30B | UD-Q4_K_XL (Loom package) | SwiGLU gate/up columns, two-bank | DFlash2 |
| NemoChonk-Nano 95B-A7B Preview | Loom package | GDN q/k/v, two-bank | MTP |

Also here: [jev](#jev), an agent guard and opencode plugin, and a
[GPU-free NPU engine](#pure-npu-engine).

## Speed

Measured with `gufo bench` (three runs per prefill cell) and, for decode on real
text, with greedy chat requests to `gufo serve`. NPU numbers need the setup in
[Try it](#try-it); GPU-only numbers use the same binary without `GUFO_NPU_DIR`.

### Inkling 2 Mini

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 2048` | 2,499 | **2,499** |
| `-p 4096` | 2,580 | **2,737** (+6.1%) |
| `-p 8192` | 2,466 | **2,822** (+14.4%) |
| `-p 16384` | 2,254 | **2,516** (+11.6%) |

| Decode, tok/s (temperature 1) | plain | DFlash2 (default) |
| --- | --- | --- |
| code | 33 | **60.6** |
| JSON | 33 | **58.3** |
| prose | 33 | **36.4** |

Details: [docs/models/inkling](docs/models/inkling/)

### Inkling 2 Mini 3D Coder

Measured 2026-11-29 on a warm 8,192-token real-text prompt; not yet re-measured with `gufo bench`.

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 8192`, fast profile, plain rounding | 2,475 | 2,850 |
| `-p 8192`, fast profile, GPTQ | | **2,900** |

| Decode, tok/s (greedy) | plain | DFlash2 (default) | DSpark |
| --- | --- | --- | --- |
| code | 39.3 | **57.7** (3.56 accepted per step) | 49.7 (2.84) |
| prose | 37.2 | 32.8 (1.60) | 27.4 (1.15) |
| documentation at 8K depth | 34.3 | 39.4 (2.37) | |
| documentation at 24K depth | 30.0 | 30.4 (1.72) | |

Drafters are the Inkling 2 Mini ones (not trained on these weights). Two requests at once run at about
27 tok/s each. Quality: [QUALITY.md](docs/models/inkling/QUALITY.md).

### Qwen3.6-35B-A3B

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 2048` | 3,034 | **3,066** (+1.1%) |
| `-p 4096` | 3,013 | **3,276** (+8.7%) |
| `-p 8192` | 2,862 | **3,134** (+9.5%) |

| Decode, tok/s | plain | MTP | DFlash2 | auto |
| --- | --- | --- | --- | --- |
| code | 61 | 111 | **140** | 138 |
| prose | 61 | **72** | 59 | 68 |
| JSON | 61 | 122 | **159** | 156 |

Details: [docs/models/qwen3.6-35b-a3b](docs/models/qwen3.6-35b-a3b/)

### Qwen4-35B-A3B

| Prefill, tok/s (GPU + NPU + Loom sidecar, best of repeated runs) | |
| --- | --- |
| `-p 4096` | **4,464** |
| `-p 8192` | **5,027** |
| `-p 16384` | **4,753** |
| 8192 after 64k | **4,333** |
| 8192 after 128k | **4,029** |

| Cold prompt through the server, tok/s | |
| --- | --- |
| 64k | **4,509** |
| 128k | **4,455** |
| 250k | **4,376** |
| 500k | **4,172** |

The Loom sidecar prefills cold prompts of 1,500 to 524,288 tokens with compiled Loom kernels, then the engine
decodes. It is on by default when the package is installed and holds a second copy of the weights (about 33 GB).

| Decode by depth, UD-Q4_K_XL, tok/s (`gufo bench`, 256 tokens, greedy) | plain | MTP |
| --- | --- | --- |
| depth 0 | 62.5 | **171.2** |
| depth 16k | 60.5 | **154.8** |
| depth 32k | 60.3 | **155.0** |
| depth 64k | 59.6 | **150.9** |

MTP uses 4 draft tokens (default). HumanEval with the sidecar: 155/164 at effort high, 154/164 at none.
Details: [docs/models/qwen4-35b-a3b](docs/models/qwen4-35b-a3b/)

### Qwen3.8-27B

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 2048` | 654 | **715** (+9.3%) |
| `-p 4096` | 636 | **795** (+25.0%) |
| `-p 8192` | 629 | **806** (+28.2%) |

| Prefill, tok/s (rotated int4) | Q4_K_XL GGUF + NPU | Rotated int4 + NPU |
| --- | --- | --- |
| `-p 8192` | 806 | **1,335** (+66%) |

| Decode, tok/s | plain | DFlash2 | auto |
| --- | --- | --- | --- |
| code | 12.3 | **47.6** | 43 |
| prose | 12.3 | **24.8** | 24 |
| JSON | 12.3 | **62.2** | 53 |

Details: [docs/models/qwen3.8-27b](docs/models/qwen3.8-27b.md)

### Qwen3.8 Flash-Next

| Prefill, tok/s | GPU only | GPU + NPU (two-bank) |
| --- | --- | --- |
| `-p 8192` | 1,814 | **2,128** (+17.3%) |
| `-p 16384` | 1,786 | **2,142** (+19.9%) |
| `-p 32768` | 1,760 | **2,109** (+19.8%) |
| `-p 65536` | not measured | **2,046** |
| `-p 131072` | not measured | **1,990** |
| full 1,048,044-token prompt | not measured | **1,633** |

| Decode, tok/s | plain | MTP | DFlash2 |
| --- | --- | --- | --- |
| code | 36.6 | 76.5 | **109.6** |
| prose | 36.5 | 47.2 | **51.8** |
| JSON | 36.7 | 99.8 | **118.7** |

Details: [docs/models/qwen3.8-flash-next](docs/models/qwen3.8-flash-next.md)

### Flint v1.1

UD-Q4_K_XL with the DFlash2 drafter and block-sparse attention on global layers 25-48.

| Plain decode, tok/s | 512 | 2k | 16k | 150k exact | 150k (default) |
| --- | --- | --- | --- | --- | --- |
| `gufo bench -n 64..128` | 73.9 | 69.9 | 60.9 | 27.5 | **36.8** |

Sparse decode is exact below about 19k tokens.

### Flint v1 preview

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 2048` | 3,882 | **4,150** (+6.9%) |
| `-p 4096` | 3,933 | **4,007** (+1.9%) |
| `-p 8192` | 3,724 | **4,143** (+11.3%) |

| Decode, tok/s | plain | prompt lookup |
| --- | --- | --- |
| code | 72.6 | **74.9** |
| prose | 72.6 | 72.3 |
| JSON | 72.6 | **73.3** |

Details: [docs/models/flint](docs/models/flint/)

### GLM-5.3 Flash

| Prefill, tok/s (RCO-152E) | GPU only | GPU + NPU (two-bank) |
| --- | --- | --- |
| `-p 2048` | 632 | 636 |
| `-p 4096` | 623 | **714** (+14.6%) |
| `-p 8192` | 617 | **706** (+14.4%) |
| `-p 16384` | 610 | **699** (+14.6%) |
| `-p 4096 -d 32768` | 584 | **665** (+13.9%) |
| `-p 4096 -d 65536` | 560 | **633** (+13.0%) |
| `-p 4096 -d 131072` | 511 | **571** (+11.8%) |

| Prefill, tok/s (AJ-IQ2_XXS, 81 GiB) | GPU only | GPU + NPU (two-bank) |
| --- | --- | --- |
| `-p 4096` | 616 | **689** (+11.9%) |
| `-p 8192` | 613 | **690** (+12.6%) |

| Decode, tok/s | plain | DFlash2 |
| --- | --- | --- |
| code | 18.9 | **29.7** |
| prose | 18.9 | **22.5** |
| JSON | 18.9 | **26.0** |

Details: [docs/models/glm53-flash](docs/models/glm53-flash/)

### Laguna S 2.1

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 2048` | 1,145 | **1,277** (+11.5%) |
| `-p 4096` | 1,241 | **1,253** (+1.0%) |
| `-p 8192` | 1,193 | **1,204** (+0.9%) |

| Decode, tok/s | plain | DFlash v1 |
| --- | --- | --- |
| code | 25.9 | **44.5** |
| prose | 25.9 | 27.9 |
| JSON | 25.9 | **45.4** |

Details: [docs/models/laguna](docs/models/laguna/)

### Ling 3.2 Air

| Prefill with the NPU, tok/s | prefill | decode |
| --- | --- | --- |
| `-p 2048` | 1,930 | 37.0 |
| `-p 8192` | **2,330 to 2,344** | 37.0 |
| `-p 8192 -d 32768` | 2,125 to 2,132 | 34.7 |

Real text (50k-token prompt, `gufo prompt`) prefills at about 2,000 tok/s.

| Decode, tok/s | plain | MTP, 2 drafts |
| --- | --- | --- |
| code, 4k context | 36.3 | **40.0** |
| JSON, 4k context | 35.8 | **42.5** |
| prose, 4k context | 36.0 | 35.6 |

| Decode via `gufo serve`, tok/s | plain | MTP, 2 drafts |
| --- | --- | --- |
| code, 4k context | 32.7 | 34.3 |
| JSON, 4k context | 35.9 | **40.5** |
| prose, 4k context | 36.1 | 34.4 |

Details: [docs/models/ling-3.2](docs/models/ling-3.2/)

### Raon-1 mini

| `gufo bench`, real text | pp, tok/s | tg, tok/s (plain decode) |
| --- | --- | --- |
| 4K | 2,935 | 52.6 |
| 8K | 2,770 | 51.4 |
| 16K | 2,762 | 48.9 |
| 32K | 2,539 | 44.4 |
| 64K | 2,502 | 43.8 |
| 128K | 2,499 | 42.7 |

pp is a fresh prompt on GPU + NPU; tg is decode at that depth. Attention is block-sparse above 16K tokens.
Details: [docs/models/raon1](docs/models/raon1/README.md)

### NemoChonk-Nano 95B-A7B Preview

Loom package with the patches in `src/models/loom/npu/nc_patch_*.py`.
GPU only measured 2026-12-23, GPU + NPU 2026-12-24.

| Prefill, tok/s | GPU only | GPU + NPU |
| --- | --- | --- |
| `-p 4096` | 3,074 | **3,227** (+5.0%) |
| `-p 8192` | 3,062 | **3,389** (+10.7%) |
| `-p 16384` | 3,042 | **3,456** (+13.6%) |
| `-p 32768` | 2,990 | **3,342** (+11.8%) |
| `-p 65536` | 2,911 | **3,309** (+13.7%) |
| `-p 131072` | 2,825 | **3,048** (+7.9%) |

| Decode, tok/s (greedy, MTP, GPU) | prose | code | JSON |
| --- | --- | --- | --- |
| 4K depth | 72.2 | 75.1 | 93.8 |
| 8K depth | 74.1 | 77.4 | 84.2 |
| 16K depth | 72.1 | 77.0 | 80.3 |
| 32K depth | 74.2 | 73.8 | 76.8 |
| 64K depth | 69.9 | 76.2 | 79.5 |
| 128K depth | 69.5 | 76.2 | 73.0 |
| 256K depth | 59.2 | 75.2 | 75.8 |

Each decode cell is one 256-token request, so differences of a few tok/s are noise.

### Muse Glimmer 1.5 30B

| Prefill, tok/s (best run) | GPU only | GPU + NPU |
| --- | --- | --- |
| about 2K | 643 | **1,034** |
| about 4K | 703 | **1,133** |
| about 8K | 670 | **1,126** |
| about 16K | 656 | **1,079** |
| about 32K | 626 | **1,038** |

| Decode, tok/s (greedy) | plain | DFlash2, GPU only | DFlash2, NPU package |
| --- | --- | --- | --- |
| code | 14.7 | **48.7** | 47.6 |
| prose | 14.9 | **33.4** | **33.4** |
| JSON | 14.9 | 64.0 | **64.4** |
| file edit | 14.5 | 86.6 | **93.4** |

GPU + NPU prefill measured 2026-12-31; GPU only prefill (before the current matrix kernels) and decode measured
2026-12-29. Prefill through `gufo serve`, best run per size (three runs), with the disk prompt cache off; with it on, first-time prefill is up to 13% slower. GPU + NPU rows use a 64K context and one job.
Uses the Loom package rebuilt with draft depth 15. The NPU package also runs the down projection in int4 on 39 layers, so its text
differs from GPU only.

| At depth, GPU + NPU | prefill | decode code | decode prose | decode JSON |
| --- | --- | --- | --- | --- |
| 54K tokens | 888 | 57.4 | 33.0 | 65.3 |
| 139K tokens | 700 | 50.0 | 26.5 | 55.4 |
| 275K tokens | 525 | 40.7 | 23.3 | 47.8 |

Measured 2026-12-25: one run each, fresh prompt, 327,680-token context. Attention is exact, so speed falls as the context grows.
Details: [Loom benchmarks](docs/internal/models/loom/BENCHMARKS.md)

## Quality

Output is exact by default apart from the lossy paths listed below, and the NPU is
opt-in. Numbers below compare each build with llama.cpp on the CPU (next-token
KL divergence and perplexity of the true continuation) or with the same build
without the NPU.

| Path | Measured effect |
| --- | --- |
| 27B, NPU prefill | KL against GPU-only 6e-5 to 3e-4, top-1 agreement 99.0% to 99.6%, perplexity change under 0.01% |
| 35B-A3B, NPU prefill | perplexity change under 0.03% against llama.cpp; routing near-ties give 0.002 to 0.003 KL for any numeric change, NPU included |
| Qwen4-35B-A3B, two-bank NPU prefill | KL against GPU-only 0.0066 mean (0.068 max) over a 12.6K-token real-text prompt, top-1 0.969; GPU against the CPU reference cosine 0.997 mean |
| Flash-Next, NPU slice and two-bank modes | KL against GPU-only 0.003 to 0.02 over real-text windows; needle-in-a-haystack 21 of 21 |
| Flash-Next decode copies, `balanced` (default) | perplexity +1.3% against llama.cpp, decode +19% (plain) and +21% (MTP) |
| Flash-Next decode copies, `off` | exact Q8_0 weights; plain 30.5 tok/s, MTP 44.9 tok/s |
| Flash-Next F16 residual (on with the two-bank NPU mode, `GUFO_F16_RESIDUAL=0/1` overrides) | perplexity +0.5%, prefill +1.5% with the NPU, no gain on GPU-only |
| GLM-5.3 Flash, NPU two-bank prefill | logits cosine 0.994 against the GPU-only chunked path, same top-1; GPU-only prefill matches sequential decode at cosine 0.989; RCO-152E two-bank output is byte-identical to the GPU-only path over 64 greedy tokens on real prose |
| GLM-5.3 Flash, IQ2_XXS weights | HumanEval 157 of 164 (reasoning off); 50 of 75 on the DS4 capability set with reasoning (GPQA 13/24, SuperGPQA 18/25, AIME 18/25); not yet compared with llama.cpp |
| Muse Glimmer 1.5, NPU prefill and int4 down on 39 layers | KL against GPU-only 0.0128, top-1 31 of 32 contexts |
| Qwen3.8-27B int4 prefill | HumanEval 156 of 164 against 158 of 164 for the GGUF, equal NLL |
| Speculative decoding | the target verifies every draft; greedy text can differ from plain decode only at near-tie tokens |

Details and methods are in the per-model `QUALITY.md` files under
[docs/models](docs/models/README.md).

## How the NPU is used

The NPU runs block-float 8-bit matrix multiplies for part of a projection while the GPU computes the rest and
reads the NPU result directly. Long prompts run as two banks in lock-step, so one bank's NPU wait overlaps the
other's GPU work. See [docs/NPU.md](docs/NPU.md).

## Pure NPU engine

`tools/npu` runs small models on the XDNA2 NPU alone. `gufo-gen` loads a dense transformer from a GGUF (and the
jev decision model); LFM3 has its own build (`GUFO_BUILD_NPU_ENGINE=ON`, `ENGINE_ENABLE_HIP=OFF`).

| Model (Q6_K GGUF) | Prefill 1k / 4k (tok/s) | Decode at 1k (tok/s) |
| --- | --- | --- |
| MiniCPM5-1B | 2323 / 3204 | 35 (43 at short context) |
| Qwen3-0.6B | 1918 / 2198 | 29 |
| Qwen3-1.7B | 1567 / 1812 | 20 |
| MiniCPM5-2B | 1228 / 1626 | 17 |

LFM3 1.7B decodes at about 30 tok/s plain and 36 with draft heads. Norms, rope and some attention paths still
run on the host, and int5 decode weights are the weak spot for quality.

## Speculative decoding

| Flag | Effect |
| --- | --- |
| `--speculative mtp --mtp-model embedded` | MTP head stored in the checkpoint (35B-A3B), or a separate MTP file (`--mtp-model PATH`) |
| `--speculative dflash2 --dflash-model PATH` | DFlash2 draft model |
| `--speculative auto --dflash-model PATH --mtp-model embedded` | both drafts; each request uses whichever commits more tokens per second, with sampled requests on DFlash2 |

Flash-Next defaults to DFlash2. DFlash2 is the better choice on the 27B; on the 35B-A3B `auto` stays close
to the better drafter for each kind of text.

## Try it

1. Build with the NPU:
   `cmake --preset release -DGUFO_ENABLE_NPU=ON -DGUFO_XRT_INCLUDE_DIR=<xrt include dir>`, then
   `cmake --build --preset release --parallel 4`. NPU kernels are in [tools/npu](tools/npu).
2. Hold the GPU fabric clock at its top level: `sudo tools/npu/fabric-clock.sh hold`, and check that
   `tools/npu/fabric-clock.sh status` prints `held`.

   > **Warning:** without this the GPU and NPU together can hang the machine, and holding it is not a
   > guarantee ([ROCm/TheRock#8709](https://github.com/ROCm/TheRock/issues/8709)). A hang needs a power cycle,
   > so start with short runs and save your work.
3. `sudo /opt/xilinx/xrt/bin/xrt-smi configure --pmode performance` (not `turbo`; resets on each driver load).
4. Keep the NPU out of runtime suspend:
   `echo on | sudo tee /sys/bus/pci/devices/<NPU PCI address>/power/control`.
5. Run:

   ```sh
   export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/opt/rocm/lib
   GUFO_NPU_DIR=tools/npu build/release/gufo bench -m <model.gguf> -p 4096,8192 -n 128 -r 3
   GUFO_NPU_DIR=tools/npu build/release/gufo serve llm --model <35b.gguf> \
     --speculative auto --dflash-model <dflash2.gguf> --mtp-model embedded
   ```

   Flash-Next also needs `GUFO_TWO_BANK=1 GUFO_NPU_WHOLE=1`, or use `scripts/run-gufo.sh`. Without
   `GUFO_NPU_DIR` the build runs on the GPU only. Every option is in [docs/NPU.md](docs/NPU.md).

## jev

A guard proxy and opencode plugin in `tools/jev/`: it stops gufo before heavy commands, restarts the same
model afterwards, switches models with `/jev switch` and controls reasoning effort. See
[docs/JEV.md](docs/JEV.md) and the [setup guide](docs/JEV-SETUP.md).

## Build from source

```sh
cmake --preset release
cmake --build --preset release --parallel 4
./build/release/gufo serve llm --model /path/to/model.gguf
```

Needs a C++20 compiler, CMake 3.21+, Ninja, ROCm (HIP, hipBLAS, hipBLASLt,
rocBLAS, hipCUB, rocPRIM, rocWMMA) and ICU, libcurl, OpenSSL, libpng, libjpeg,
libwebp. `nix build` builds the same thing with a pinned toolchain.

## Docker

The image holds the engine only; model weights are mounted read-only from `~/models` (`GUFO_MODEL_DIR`).

```sh
scripts/docker-build.sh --models qwen4-35b   # --npu builds the NPU image
scripts/docker-run.sh qwen4-35b              # http://localhost:8900/v1
```

Kinds: `flash-next` (default), `27b`, `35b`, `qwen4-35b`, `ling32`. The containers need `/dev/kfd` and
`/dev/dri`; the NPU image also needs `/dev/accel/accel0` and the host XRT. For the Qwen4 Loom sidecar see
[tools/loom](tools/loom/README.md).

## License

MIT, see [LICENSE](LICENSE). Adapted code and dependencies keep their notices in
[NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model
weights are not bundled.
