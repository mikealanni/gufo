#!/usr/bin/env python3
"""Write the NPU slice of Muse Glimmer's FFN gate and up weights as bf16, one file per layer.

    glm_pack.py MODEL.gguf OUT_DIR [--slice 4096]
"""
import argparse
import pathlib
import struct

import numpy as np

LAYERS = 52
Q4_K = 12
BLOCK = 144
BLOCK_WEIGHTS = 256
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def header(path: pathlib.Path) -> tuple[dict[str, tuple[int, list[int], int]], int]:
    with path.open("rb") as f:
        def num(fmt: str) -> int:
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string() -> str:
            return f.read(num("Q")).decode("utf-8", "replace")

        def value(kind: int) -> object:
            if kind == 8:
                return string()
            if kind == 9:
                element, count = num("I"), num("Q")
                return [value(element) for _ in range(count)]
            return num(SCALARS[kind])

        f.read(8)
        tensors, keys = num("Q"), num("Q")
        meta = {}
        for _ in range(keys):
            key = string()
            meta[key] = value(num("I"))
        table = {}
        for _ in range(tensors):
            name = string()
            dims = [num("Q") for _ in range(num("I"))]
            table[name] = (num("I"), dims, num("Q"))
        align = meta.get("general.alignment", 32)
        return table, (f.tell() + align - 1) // align * align


def dequant(raw: np.ndarray, k: int) -> np.ndarray:
    b = raw.reshape(-1, BLOCK)
    d = b[:, 0:2].copy().view(np.float16)[:, 0].astype(np.float32)
    dmin = b[:, 2:4].copy().view(np.float16)[:, 0].astype(np.float32)
    s = b[:, 4:16].astype(np.int32)
    scale, low = np.zeros((len(b), 8), np.int32), np.zeros((len(b), 8), np.int32)
    for j in range(4):
        scale[:, j] = s[:, j] & 63
        low[:, j] = s[:, j + 4] & 63
        scale[:, j + 4] = (s[:, j + 8] & 15) | ((s[:, j] >> 6) << 4)
        low[:, j + 4] = (s[:, j + 8] >> 4) | ((s[:, j + 4] >> 6) << 4)
    qs = b[:, 16:].reshape(-1, 4, 32)
    q = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(len(b), 8, 32).astype(np.float32)
    w = (d[:, None] * scale)[:, :, None] * q - (dmin[:, None] * low)[:, :, None]
    return w.astype(np.float32).reshape(-1, k)


def bf16(x: np.ndarray) -> np.ndarray:
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def rows_of(data: np.ndarray, table: dict, base: int, name: str, count: int) -> np.ndarray:
    kind, (k, n), offset = table[name]
    if kind != Q4_K:
        raise SystemExit(f"{name} is not Q4_K")
    row = k // BLOCK_WEIGHTS * BLOCK
    first = base + offset + (n - count) * row
    return bf16(dequant(np.asarray(data[first:first + count * row]), k))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--slice", type=int, default=4096)
    args = ap.parse_args()
    table, base = header(args.gguf)
    data = np.memmap(args.gguf, np.uint8, "r")
    (args.out / "gate").mkdir(parents=True, exist_ok=True)
    for layer in range(LAYERS):
        with (args.out / f"{layer}.bf16").open("wb") as f:
            for part in ("ffn_gate", "ffn_up"):
                f.write(rows_of(data, table, base, f"blk.{layer}.{part}.weight", args.slice).tobytes())
        gate = f"blk.{layer}.attn_gate.weight"
        rows_of(data, table, base, gate, table[gate][1][1]).tofile(args.out / "gate" / f"{layer}.bf16")
        print(f"layer {layer}", flush=True)
    k = table["blk.0.ffn_gate.weight"][1][0]
    (args.out / "shape").write_text(f"{2 * args.slice} {k}\n")
    (args.out / "gate" / "shape").write_text(f"{table['blk.0.attn_gate.weight'][1][1]} {k}\n")


if __name__ == "__main__":
    main()
