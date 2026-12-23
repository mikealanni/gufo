#!/usr/bin/env python3
"""Pack a model's shared-expert weights for the NPU exchange and write its manifest.

    nx_add.py GGUF_SHARD... --elf g.elf --out DIR [--check gufo-nx-run]
"""
import argparse
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np

M, K, N = 3072, 2048, 1024
A_BYTES = M * K // 8 * 9
B_BYTES = K * N // 8 * 9
C_BYTES = M * N // 8 * 9
TAIL = 1879048192
WEIGHTS_AT = 4096
SCRATCH_AT = 1_000_001_536
PREFILL_ROWS = 6144
UP, DOWN = 1, 2
F32, Q8_0 = 0, 8
Q8_BLOCK, Q8_BYTES = 32, 34


class Gguf:
    def __init__(self, path: str) -> None:
        self.path = path
        self.tensors: dict[str, tuple[list[int], int, int]] = {}
        with open(path, "rb") as f:
            def unpack(fmt: str):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def string() -> str:
                return f.read(unpack("Q")).decode("utf-8", "replace")

            scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

            def value(kind: int):
                if kind == 8:
                    return string()
                if kind == 9:
                    item, count = unpack("I"), unpack("Q")
                    return [value(item) for _ in range(count)]
                return unpack(scalar[kind])

            if f.read(4) != b"GGUF":
                raise SystemExit(f"{path}: not a GGUF file")
            unpack("I")
            tensor_count, key_count = unpack("Q"), unpack("Q")
            alignment = 32
            for _ in range(key_count):
                key = string()
                item = value(unpack("I"))
                if key == "general.alignment":
                    alignment = item
            entries = []
            for _ in range(tensor_count):
                name = string()
                dims = [unpack("Q") for _ in range(unpack("I"))]
                entries.append((name, dims, unpack("I"), unpack("Q")))
            base = (f.tell() + alignment - 1) // alignment * alignment
        for name, dims, kind, offset in entries:
            self.tensors[name] = (dims, kind, base + offset)

    def matrix(self, name: str) -> np.ndarray:
        dims, kind, offset = self.tensors[name]
        inputs, outputs = dims[0], dims[1]
        if kind == F32:
            return np.fromfile(self.path, np.float32, inputs * outputs, offset=offset).reshape(outputs, inputs)
        if kind != Q8_0:
            raise SystemExit(f"{name}: tensor type {kind} is not supported (F32 or Q8_0)")
        blocks = inputs * outputs // Q8_BLOCK
        raw = np.fromfile(self.path, np.uint8, blocks * Q8_BYTES, offset=offset).reshape(blocks, Q8_BYTES)
        scale = raw[:, :2].copy().view(np.float16).astype(np.float32)
        values = raw[:, 2:].view(np.int8).astype(np.float32) * scale
        return values.reshape(outputs, inputs)


def encode(blocks: np.ndarray, nearest: bool = False) -> np.ndarray:
    """bfp16: (..., 8) float32 -> (..., 9) bytes, shared exponent first.

    Weights are rounded to nearest: truncation biases them toward -inf, which adds up to a 20% error
    when the input is non-negative, as the shared expert's down projection input is.
    """
    u = np.ascontiguousarray(blocks, np.float32).view(np.uint32)
    exponent = ((u >> 23) & 0xFF).astype(np.int32)
    top = exponent.max(axis=-1, keepdims=True)
    mantissa = (u & 0x007FFFFF).astype(np.int32) | np.where(exponent > 0, 0x00800000, 0)
    mantissa = np.where(u >> 31, -mantissa, mantissa)
    small = (mantissa >> 17).astype(np.int8).astype(np.int32)
    small >>= np.minimum(top - exponent, 31)
    if nearest:
        step = np.ldexp(np.float32(1 / 64), top - 127)
        small = np.clip(np.rint(blocks / step), -128, 127).astype(np.int32)
    out = np.empty(blocks.shape[:-1] + (9,), np.uint8)
    out[..., 0] = top[..., 0]
    out[..., 1:] = small.astype(np.int8).view(np.uint8)
    return out


def pack_a(x: np.ndarray) -> np.ndarray:
    t = x.reshape(M // 128, 8, 2, 8, K // 64, 8, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return encode(t).reshape(-1)


def pack_b(w: np.ndarray) -> np.ndarray:
    t = w.reshape(N // 128, 8, 2, 8, K // 64, 8, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return encode(t, nearest=True).reshape(-1)


def decode_c(raw: np.ndarray) -> np.ndarray:
    tiles = raw.reshape(-1, 8, 8, 2, 2, 8, 9)
    y = np.empty((M, N), np.float32)
    for mt in range(M // 128):
        for nt in range(N // 128):
            blocks = tiles[(mt // 4 + nt // 8) * 32 + (nt % 8) * 4 + mt % 4]
            exponent = blocks[..., 0].astype(np.int32) - 127
            values = blocks[..., 1:].view(np.int8).astype(np.float32) * np.ldexp(1.0 / 64, exponent)[..., None]
            y[mt * 128:(mt + 1) * 128, nt * 128:(nt + 1) * 128] = values.transpose(0, 2, 4, 1, 3, 5).reshape(128, 128)
    return y


def calls(w: np.ndarray):
    """The K x N sub-matrices of w (outputs x inputs) in manifest order: per N slice, both K halves."""
    outputs, inputs = w.shape
    padded = np.zeros((outputs, 2 * K), np.float32)
    padded[:, :inputs] = w
    for n in range(outputs // N):
        for h in range(2):
            yield n, h, padded[n * N:(n + 1) * N, h * K:(h + 1) * K]


def check(tool: str, elf: str, w: np.ndarray, x: np.ndarray, label: str) -> np.ndarray:
    halves = np.zeros((M, 2 * K), np.float32)
    halves[:, :w.shape[1]] = x
    y = np.zeros((M, w.shape[0]), np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (os.path.join(tmp, f) for f in "abc")
        for n, h, sub in calls(w):
            pack_a(halves[:, h * K:(h + 1) * K]).tofile(a)
            pack_b(sub).tofile(b)
            subprocess.run([tool, elf, a, b, c], check=True, timeout=30)
            y[:, n * N:(n + 1) * N] += decode_c(np.fromfile(c, np.uint8))
    rows = slice(0, M, 17)
    exact = x[rows] @ w.T
    print(f"{label}: relL2 {np.linalg.norm(y[rows] - exact) / np.linalg.norm(exact):.4f}")
    return y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="+")
    ap.add_argument("--elf", required=True, help=f"{M}x{K}x{N} matrix-multiply ELF")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--check", help="gufo-nx-run: compare the first layer against the CPU")
    args = ap.parse_args()

    shards = [Gguf(p) for p in args.gguf]
    where = {name: shard for shard in shards for name in shard.tensors}
    layers = sorted(int(m[1]) for name in where if (m := re.fullmatch(r"blk\.(\d+)\.ffn_up_shexp\.weight", name)))
    if not layers:
        raise SystemExit("no shared-expert tensors found")
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.elf, args.out / "g.elf")

    sizes = {}
    # The check feeds down with max(16 tanh(up / 16), 0)^2, as the model does.
    x = np.random.default_rng(1).standard_normal((M, where[f"blk.{layers[0]}.ffn_up_shexp.weight"].tensors[f"blk.{layers[0]}.ffn_up_shexp.weight"][0][0]), np.float32)
    for direction, label in ((UP, "up"), (DOWN, "down")):
        with open(args.out / f"shexp_{label}.bin", "wb") as out:
            for layer in layers:
                name = f"blk.{layer}.ffn_{label}_shexp.weight"
                w = where[name].matrix(name)
                outputs, inputs = w.shape
                if not K < inputs <= 2 * K or outputs % N:
                    raise SystemExit(f"{name}: shape {inputs}x{outputs} does not fit the {M}x{K}x{N} ELF")
                if args.check and layer == layers[0]:
                    x = np.square(np.maximum(16 * np.tanh(check(args.check, str(args.out / "g.elf"), w, x, name) / 16), 0))
                for _, _, sub in calls(w):
                    pack_b(sub).tofile(out)
                sizes[label] = outputs // N * 2
        print(f"packed {label}: {len(layers)} layers")

    ua, uc = A_BYTES, C_BYTES
    row_blocks = PREFILL_ROWS // M
    weights_at, scratch_at = WEIGHTS_AT, SCRATCH_AT
    lines = [f"# NPU exchange for {pathlib.Path(args.gguf[0]).name}: shared expert, {len(layers)} layers.",
             "# door kind 1 = up, 2 = down; the doorbell carries the MoE layer ordinal.",
             "elf g.elf", f"tail {TAIL} {TAIL}"]
    body = []
    for kind, label in ((UP, "up"), (DOWN, "down")):
        per_block = sizes[label]
        length = per_block * B_BYTES * len(layers)
        a_at = scratch_at
        c_at = a_at + row_blocks * 2 * ua
        scratch_at = c_at + row_blocks * per_block * uc
        lines.append(f"weights {weights_at} {length} shexp_{label}.bin")
        lines.append(f"# {label}: A {a_at}, C {c_at}")
        body += [f"group {kind} 0 1 0 1 {per_block} {M} 0",
                 f"bind {a_at} 0 {per_block} {2 * ua} 2 {ua} {ua}",
                 f"bind {weights_at} {per_block * B_BYTES} 1 0 {per_block} {B_BYTES} {B_BYTES}",
                 f"bind {c_at} 0 1 {uc} 1 0 {uc}"]
        weights_at += length
    if weights_at > SCRATCH_AT or scratch_at > TAIL:
        raise SystemExit("weights and scratch do not fit the exchange tail")
    (args.out / "npu.manifest").write_text("\n".join(lines + body) + "\n")
    print(f"wrote {args.out / 'npu.manifest'}")


if __name__ == "__main__":
    main()
