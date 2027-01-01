#!/usr/bin/env python3
"""Converts a DSpine2 drafter of Qwen4-35B-A3B to a GGUF the qwen4exp engine loads.

convert_dspine2.py <checkpoint dir> <target .gguf> <out.gguf> [--type q4_k|q6_k]
"""

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFReader, GGUFWriter
from gguf.quants import dequantize

WIDTH = 2048
CONV_GROUPS = 128
BRIDGE_RANK_PADDED = 512
HEAD = 128
K_HEADS = 16
V_HEADS = 32
# GGUF value head K_HEADS * (v % 2) + v // 2 is the checkpoint's v: its key
# head is the value head modulo K_HEADS, the checkpoint's the value head // 2.
V_ORDER = np.argsort([K_HEADS * (v % 2) + v // 2 for v in range(V_HEADS)])


def by_value_head(x: np.ndarray) -> np.ndarray:
    return x.reshape(V_HEADS, -1, *x.shape[1:])[V_ORDER].reshape(x.shape)


def value_tail(x: np.ndarray) -> np.ndarray:
    keys = K_HEADS * HEAD
    return np.concatenate([x[:keys], by_value_head(x[keys:])])


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = np.memmap(path, np.uint8, "r")
    size = int(np.frombuffer(raw[:8], "<u8")[0])
    header = json.loads(bytes(raw[8 : 8 + size]))
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        data = np.asarray(raw[8 + size + begin : 8 + size + end])
        if info["dtype"] == "BF16":
            value = (data.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            value = data.view("<f4")
        elif info["dtype"] == "I64":
            value = data.view("<i8").astype(np.int32)
        else:
            raise ValueError(f"{name}: {info['dtype']}")
        out[name] = value.reshape(info["shape"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--type", choices=("q4_k", "q6_k"), default="q4_k")
    p.add_argument("--ggml", default="libggml-base.so")
    args = p.parse_args()

    ggml = ctypes.CDLL(args.ggml)
    ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
    ggml.ggml_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    kind, block = {"q4_k": (Q.Q4_K, 144), "q6_k": (Q.Q6_K, 210)}[args.type]

    cfg = json.loads((args.checkpoint / "config.json").read_text())
    d2 = cfg["dspine2_config"]
    w = load_safetensors(args.checkpoint / "model.safetensors")
    used: set[str] = set()

    def take(name: str) -> np.ndarray:
        used.add(name)
        return w[name].astype(np.float32)

    g = GGUFWriter(args.out, "dspine2")
    g.add_uint32("dspine2.embedding_length", WIDTH)
    g.add_uint32("dspine2.block_count", cfg["num_hidden_layers"])
    g.add_uint32("dspine2.num_proposals", d2["num_proposals"])
    g.add_float32("dspine2.rope.freq_base", cfg["rope_theta"])
    g.add_float32("dspine2.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    taps = [i + 1 for i in d2["target_layer_ids"]]
    assert taps == [20, 24, 28, 32, 36], taps
    assert d2["qsa_target_layers"] == [23, 27, 31, 35, 39]
    g.add_array("dspine2.tap_layers", taps)
    g.add_array("dspine2.attention_layers", d2["qsa_target_layers"])
    g.add_array("dspine2.recurrent_layers", [34, 38])

    def quant(name: str, x: np.ndarray) -> None:
        x = np.ascontiguousarray(x, np.float32)
        rows, cols = x.shape
        assert cols % 256 == 0 and rows % 16 == 0, (name, x.shape)
        size = rows * cols // 256 * block
        dst = np.empty(size, np.uint8)
        got = ggml.ggml_quantize_chunk(
            int(kind), x.ctypes.data, dst.ctypes.data, 0, rows, cols, None)
        assert got == size
        g.add_tensor(name, dst.reshape(rows, size // rows), raw_dtype=kind)

    def f32(name: str, x: np.ndarray) -> None:
        g.add_tensor(name, np.ascontiguousarray(x, np.float32))

    def f16(name: str, x: np.ndarray) -> None:
        g.add_tensor(name, np.ascontiguousarray(x, np.float32).astype(np.float16))

    f32("aux_norm", np.stack([take(f"aux_fusion.norms.{i}.weight") for i in range(5)]))
    quant("aux_down", take("aux_fusion.down.weight"))
    quant("aux_up", take("aux_fusion.up.weight"))
    f32("mtp_enorm", take("mtp_slot0.enorm.weight"))
    f32("mtp_hnorm", take("mtp_slot0.hnorm.weight"))
    quant("mtp_eh", take("mtp_slot0.eh_proj.weight") * take("mtp_slot0.gate")[:, None])
    f32("slot_enorm", take("slot_init.enorm.weight"))
    f32("slot_hnorm", take("slot_init.hnorm.weight"))
    quant("slot_down", take("slot_init.down.weight"))
    f16("slot_up", take("slot_init.up"))
    f32("slot_embed", take("slot_init.slot_embed"))
    quant("ctx_proj", take("context_proj.weight"))
    f32("ctx_norm", take("context_norm.weight"))
    mix = take("layer_fusion_weights")
    mix = np.exp(mix - mix.max(-1, keepdims=True))
    f32("ctx_mix", mix / mix.sum(-1, keepdims=True))
    f32("output_norm", take("norm.weight"))

    for i in range(cfg["num_hidden_layers"]):
        s, d = f"layers.{i}.", f"blk.{i}."
        quant(d + "ctx_inject", take(s + "ctx_inject_proj.weight")
              * take(s + "ctx_inject_gate")[:, None])
        f32(d + "attn_norm", take(s + "input_layernorm.weight"))
        f32(d + "ffn_norm", take(s + "post_attention_layernorm.weight"))
        f32(d + "attn_conv_base", take(s + "attn_conv.base_kernel"))
        quant(d + "attn_conv_proj", take(s + "attn_conv.kernel_projection.weight"))
        f32(d + "ffn_conv_base", take(s + "mlp_conv.base_kernel"))
        quant(d + "ffn_conv_proj", take(s + "mlp_conv.kernel_projection.weight"))
        r = s + "qsa_reader."
        # One matrix per GEMV output: queries and gates interleave per head.
        qg = take(r + "q_proj.weight").reshape(16, 2, 256, WIDTH)
        quant(d + "attn_q", qg[:, 0].reshape(4096, WIDTH))
        quant(d + "attn_gate", qg[:, 1].reshape(4096, WIDTH))
        quant(d + "attn_k", take(r + "k_proj.weight"))
        quant(d + "attn_v", take(r + "v_proj.weight"))
        quant(d + "attn_output", take(r + "o_proj.weight"))
        quant(d + "attn_adapt_down", take(r + "o_adapt_down.weight"))
        quant(d + "attn_adapt_up", take(r + "o_adapt_up.weight"))
        f32(d + "attn_q_norm", 1 + take(r + "q_norm.weight"))
        f32(d + "attn_q_scale", 1 + take(r + "q_scale"))
        f32(d + "attn_k_norm", 1 + take(r + "k_norm.weight"))
        f32(d + "attn_sink", take(r + "sink_logits"))
        quant(d + "ffn_gate", take(s + "mlp.gate_proj.weight"))
        quant(d + "ffn_up", take(s + "mlp.up_proj.weight"))
        quant(d + "ffn_down", take(s + "mlp.down_proj.weight"))
        mode = d2["gdn_modes"][i]
        if mode == "none":
            continue
        r = s + "gdn_reader."
        quant(d + "ssm_q", take(r + "q_proj.weight"))
        quant(d + "ssm_z", by_value_head(take(r + "in_proj_z.weight")))
        out = take(r + "out_proj.weight") * take(s + "clsm_gate.base_scale")[:, None]
        quant(d + "ssm_out", by_value_head(out.T).T)
        f32(d + "ssm_norm", take(r + "norm.weight"))
        conv = take(r + "conv_q_weight")
        if mode == "inblock_wy":
            quant(d + "ssm_kv", value_tail(take(r + "kv_proj.weight")))
            quant(d + "ssm_ab", np.concatenate(
                [by_value_head(take(r + "in_proj_a.weight")),
                 by_value_head(take(r + "in_proj_b.weight"))]))
            conv = np.concatenate([conv, value_tail(take(r + "conv_kv_weight"))])
            f32(d + "ssm_dt", by_value_head(take(r + "dt_bias")))
            f32(d + "ssm_a", by_value_head(-np.exp(take(r + "A_log"))))
        f32(d + "ssm_conv", conv)

    core = w["bridge.core_ids"]
    used.add("bridge.core_ids")
    g.add_tensor("bridge_ids", core.astype(np.int32))
    table = {t.name: t for t in GGUFReader(args.target).tensors
             if t.name in ("token_embd.weight", "output.weight")}

    def rows(name: str) -> np.ndarray:
        t = table[name]
        data = np.asarray(t.data)[core]
        if t.tensor_type == Q.IQ4_NL:
            levels = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113], np.float32)
            b = data.reshape(-1, 18)
            scale = b[:, :2].copy().view(np.float16).astype(np.float32)
            packed = b[:, 2:]
            x = np.concatenate([levels[packed & 15], levels[packed >> 4]], 1)
            return (x * scale).reshape(len(core), WIDTH)
        return dequantize(data, t.tensor_type).reshape(len(core), WIDTH)

    f16("bridge_embd", rows("token_embd.weight"))
    quant("bridge_head", rows("output.weight"))
    quant("bridge_q", take("bridge.pfx_q.weight"))
    quant("bridge_k", take("bridge.pfx_k.weight"))
    quant("bridge_v", take("bridge.pfx_v.weight"))
    temp, res, write = (take("bridge." + n) for n in
                        ("raw_inv_temp", "read_res_scales", "write_scales"))
    f32("bridge_beta", 0.5 + 11.5 / (1 + np.exp(-temp)))
    f32("bridge_scale", write)
    for h in range(2):
        f32(f"bridge.{h}.read_norm", take(f"bridge.read_norms.{h}.weight"))
        for part in ("gate", "down"):
            quant(f"bridge.{h}.read_{part}", take(f"bridge.read_{part}.{h}.weight"))
        up = take(f"bridge.read_up.{h}.weight") * res[h]
        pad = np.zeros((WIDTH, BRIDGE_RANK_PADDED), np.float32)
        pad[:, : up.shape[1]] = up
        quant(f"bridge.{h}.read_up", pad)
        f32(f"bridge.{h}.embd_norm", take(f"bridge.emb_norms.{h}.weight"))
        f32(f"bridge.{h}.state_norm", take(f"bridge.state_norms.{h}.weight"))
        quant(f"bridge.{h}.write", take(f"bridge.write_projs.{h}.weight"))

    f32("tail_hnorm", take("tail_corrector.h_norm.weight"))
    f32("tail_enorm", take("tail_corrector.embed_norm.weight"))
    gate_up = np.concatenate([take("tail_corrector.gate_proj.weight"),
                              take("tail_corrector.up_proj.weight")])
    quant("tail_h", gate_up[:, :WIDTH])
    quant("tail_e", gate_up[:, WIDTH:])
    quant("tail_down", take("tail_corrector.down_proj.weight"))

    unused = sorted(set(w) - used)
    if unused:
        raise SystemExit(f"unused tensors: {unused}")
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


if __name__ == "__main__":
    main()
