#!/usr/bin/env python3
"""Convert a DFlash2 draft (safetensors, BF16 or compressed-tensors W4A16) to the dflash GGUF
that QwenDFlashWeights::LoadFromGguf reads. Matrices are written as Q8_0; a W4A16 group scale
is the Q8_0 block scale and its codes are stored as is, so that conversion is exact."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

GGML_F32, GGML_Q8_0 = 0, 8
ALIGN = 32
TAP_SHIFT = 1  # the engine taps the stream the next layer reads: HF layer id L is tapped at L + 1

NAME_MAP = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
}
LAYER_MAP = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "attention_conv.base_kernel": "attn_conv_base",
    "mlp_conv.base_kernel": "ffn_conv_base",
}
VECTORS = ("norm.weight", "q_norm.weight", "k_norm.weight", "base_kernel")


class Safetensors:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n

    def raw(self, name):
        info = self.header[name]
        a, b = info["data_offsets"]
        self.f.seek(self.base + a)
        return np.frombuffer(self.f.read(b - a), dtype=np.uint8), info

    def f32(self, name):
        data, info = self.raw(name)
        if info["dtype"] == "BF16":
            u = data.view(np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(info["shape"])
        if info["dtype"] == "F16":
            return data.view(np.float16).astype(np.float32).reshape(info["shape"])
        if info["dtype"] == "F32":
            return data.view(np.float32).reshape(info["shape"])
        raise SystemExit(f"unsupported dtype {info['dtype']} for {name}")


def round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def q8_0_from_float(x):
    rows, cols = x.shape
    assert cols % 32 == 0
    blocks = x.reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(axis=2)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = round_half_away(blocks * inv[:, :, None]).astype(np.int8)
    return d.astype(np.float16), q


def pack_q8_0(d16, q):
    rows, nblk, _ = q.shape
    out = np.empty((rows, nblk, 34), dtype=np.uint8)
    out[:, :, :2] = d16.view(np.uint8).reshape(rows, nblk, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def w4_to_q8_0(st, base):
    packed, _ = st.raw(base + ".weight_packed")
    scale = st.f32(base + ".weight_scale")
    shape = st.raw(base + ".weight_shape")[0].view(np.int64)
    rows, cols = int(shape[0]), int(shape[1])
    words = packed.view(np.uint32).reshape(rows, cols // 8)
    codes = np.empty((rows, cols), dtype=np.int8)
    for j in range(8):
        codes[:, j::8] = ((words >> (4 * j)) & 0xF).astype(np.int8) - 8
    group = cols // scale.shape[1]
    assert group % 32 == 0
    d16 = np.repeat(scale.astype(np.float16), group // 32, axis=1)
    return d16, codes.reshape(rows, cols // 32, 32)


class Writer:
    def __init__(self):
        self.kv = []
        self.tensors = []

    def add_kv(self, key, kind, value):
        self.kv.append((key, kind, value))

    @staticmethod
    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    def kv_bytes(self, key, kind, value):
        out = self.string(key)
        if kind == "str":
            return out + struct.pack("<I", 8) + self.string(value)
        if kind == "u32":
            return out + struct.pack("<II", 4, value)
        if kind == "f32":
            return out + struct.pack("<If", 6, value)
        if kind == "bool":
            return out + struct.pack("<IB", 7, int(value))
        if kind == "u32[]":
            return out + struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
        if kind == "bool[]":
            return out + struct.pack("<IIQ", 9, 7, len(value)) + struct.pack(f"<{len(value)}B", *[int(v) for v in value])
        raise ValueError(kind)

    def write(self, path):
        infos, offset = [], 0
        for name, dims, gtype, data in self.tensors:
            offset = (offset + ALIGN - 1) // ALIGN * ALIGN
            infos.append((name, dims, gtype, offset))
            offset += data.nbytes
        with open(path, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
            for k in self.kv:
                f.write(self.kv_bytes(*k))
            for name, dims, gtype, off in infos:
                f.write(self.string(name) + struct.pack("<I", len(dims)))
                f.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", gtype, off))
            pad = (-f.tell()) % ALIGN
            f.write(b"\0" * pad)
            start = f.tell()
            for (name, dims, gtype, off), (_, _, _, data) in zip(infos, self.tensors):
                f.seek(start + off)
                f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="directory with model.safetensors and config.json")
    ap.add_argument("dst", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--tap-shift", type=int, default=TAP_SHIFT)
    ap.add_argument("--tap-mixed", action="store_true",
                    help="tap the attention mixer input instead of the residual-stream mean (measured worse on Qwen4)")
    ap.add_argument("--causal", type=int, choices=(0, 1), default=None)
    args = ap.parse_args()
    cfg = json.loads((args.src / "config.json").read_text())
    dfc = cfg["dflash_config"]
    st = Safetensors(args.src / "model.safetensors")
    w = Writer()
    p = "dflash."
    rope = cfg.get("rope_parameters") or {}
    head_dim = cfg.get("head_dim", 128)
    w.add_kv("general.architecture", "str", "dflash")
    w.add_kv("general.name", "str", args.name or args.src.name)
    w.add_kv(p + "block_count", "u32", cfg["num_hidden_layers"])
    w.add_kv(p + "context_length", "u32", min(cfg["max_position_embeddings"], 4294967295))
    w.add_kv(p + "embedding_length", "u32", cfg["hidden_size"])
    w.add_kv(p + "feed_forward_length", "u32", cfg["intermediate_size"])
    w.add_kv(p + "attention.head_count", "u32", cfg["num_attention_heads"])
    w.add_kv(p + "attention.head_count_kv", "u32", cfg["num_key_value_heads"])
    w.add_kv(p + "attention.causal", "bool", bool(cfg.get("is_causal", False) if args.causal is None else args.causal))
    w.add_kv(p + "rope.freq_base", "f32", float(rope.get("rope_theta", cfg.get("rope_theta", 10000))))
    w.add_kv(p + "attention.layer_norm_rms_epsilon", "f32", float(cfg["rms_norm_eps"]))
    w.add_kv(p + "attention.key_length", "u32", head_dim)
    w.add_kv(p + "attention.value_length", "u32", head_dim)
    w.add_kv(p + "block_size", "u32", dfc["block_size"])
    w.add_kv(p + "conv_kernel_size", "u32", dfc["conv_kernel_size"])
    w.add_kv(p + "conv_group_size", "u32", dfc["conv_group_size"])
    w.add_kv(p + "selector_rank", "u32", dfc["selector_rank"])
    w.add_kv(p + "selector_top_k", "u32", dfc["selector_top_k"])
    w.add_kv(p + "target_layers", "u32[]", [i + args.tap_shift for i in dfc["target_layer_ids"]])
    if args.tap_mixed:
        w.add_kv(p + "tap_mixed_input", "bool", True)
    w.add_kv(p + "attention.sliding_window", "u32", cfg.get("sliding_window", 2048))
    w.add_kv(p + "attention.sliding_window_pattern", "bool[]",
             [t == "sliding_attention" for t in cfg["layer_types"]])
    w.add_kv(p + "rope.dimension_sections", "u32[]", [head_dim // 2, 0, 0, 0])
    w.add_kv("tokenizer.ggml.mask_token_id", "u32", dfc["mask_token_id"])

    def emit(hf_name, gguf_name, force_f32=False):
        base = hf_name[: -len(".weight")] if hf_name.endswith(".weight") else hf_name
        if base + ".weight_packed" in st.header:
            d16, q = w4_to_q8_0(st, base)
            rows = d16.shape[0]
            cols = q.shape[1] * 32
            data = pack_q8_0(d16, q)
            w.tensors.append((gguf_name, [cols, rows], GGML_Q8_0, data))
            return
        x = st.f32(hf_name)
        is_vec = x.ndim == 1 or hf_name.endswith("base_kernel") or force_f32
        if is_vec:
            dims = list(reversed(x.shape))
            w.tensors.append((gguf_name, dims, GGML_F32, np.ascontiguousarray(x, dtype=np.float32)))
            return
        d16, q = q8_0_from_float(x)
        w.tensors.append((gguf_name, [x.shape[1], x.shape[0]], GGML_Q8_0, pack_q8_0(d16, q)))

    for hf, gg in NAME_MAP.items():
        emit(hf, gg)
    for i in range(cfg["num_hidden_layers"]):
        for hf, gg in LAYER_MAP.items():
            emit(f"layers.{i}.{hf}", f"blk.{i}.{gg}")
    w.write(args.dst)
    print(f"wrote {args.dst} ({args.dst.stat().st_size / 1e6:.1f} MB, {len(w.tensors)} tensors)", file=sys.stderr)


if __name__ == "__main__":
    main()
