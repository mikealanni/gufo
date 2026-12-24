#!/usr/bin/env python3
"""Pack NemoChonk's GDN q/k/v weights for gufo-loom-npu-job.

    nc_pack_gdn.py GGUF_SHARD... --out DIR
"""
import argparse
import pathlib

import numpy as np

from nx_add import Gguf

WIDTH, COLS = 3072, 16384
LAYERS = 64


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    tensors = {name: g for p in sorted(args.shards) for g in [Gguf(p)] for name in g.tensors}
    args.out.mkdir(parents=True, exist_ok=True)
    for layer in range(LAYERS):
        if f"blk.{layer}.ssm_conv1d.weight" not in tensors:
            continue
        w = np.concatenate([tensors[n].matrix(n) for n in (f"blk.{layer}.attn_{x}.weight" for x in "qkv")])[:COLS]
        if w.shape != (COLS, WIDTH):
            raise SystemExit(f"layer {layer}: unexpected shape {w.shape}")
        bits = np.ascontiguousarray(w, dtype=np.float32).view(np.uint32)
        ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).tofile(args.out / f"{layer}.bf16")
    (args.out / "shape").write_text(f"{COLS} {WIDTH}\n")


if __name__ == "__main__":
    main()
