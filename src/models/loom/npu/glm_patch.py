#!/usr/bin/env python3
"""Split Muse Glimmer's prefill SwiGLU between the GPU and the NPU plugin, in a copy of its Loom package.

    glm_patch.py PACKAGE_COPY --base BYTES [--slice 4096] [--min 512]
"""
import argparse
import os
import json
import pathlib
import re

import gen_iu4

STOCK = "g_gemm_q4_k_swiglu_m256_f16o_xt_xh_or2"
PART = "nxl_swiglu"
KERNELS = pathlib.Path(__file__).with_name("glm_pf.loom")
LAYERS = 52
FFN = gen_iu4.DOWN_K
A_AT = 4 << 20
C_AT = 136 << 20
STRIDE_LINE = "%tile_first = index.madd %row_origin, %n, %xt_col : index"
FQ = int(os.environ.get("NXL_FQ", "0"))
FQW = os.environ.get("NXL_FQW", "gate")
PACKED = bool(os.environ.get("NXP_PACKED"))
IU4 = os.environ.get("NXL_IU4", "1") != "0"
IU4_LAYERS = "0-12,26-51"
Q_AT = 660 << 20
DOWN = "g_gemm_q4_k_store_m256_xt_or2"
DECLS = """kernel.decl @nxl_pack_ebs(%groups: index) launch(%x: buffer, %scales: buffer, %a_o: offset, %arena: buffer)
kernel.decl @nxl_fq64_104(%groups: index) launch(%x: buffer)\nkernel.decl @nxl_fq64_312(%groups: index) launch(%x: buffer)\nkernel.decl @nxl_fq128_104(%groups: index) launch(%x: buffer)\nkernel.decl @nxl_fq128_312(%groups: index) launch(%x: buffer)\nkernel.decl @nxl_pack(%rows: index) launch(%x: buffer, %scales: buffer, %a_o: offset, %arena: buffer)
kernel.decl @nxl_unpack(%rows: index, %slice: index) launch(%slice_arg: index, %first: index, %c_o: offset, %y: buffer, %arena: buffer)
kernel.decl @nxl_ring(%active: index) launch(%door_o: offset, %base_o: offset, %arena: buffer)
kernel.decl @nxl_wait(%active: index) launch(%door_o: offset, %next_o: offset, %base_o: offset, %arena: buffer)
kernel.decl @nxl_copy(%groups: index) launch(%src: buffer, %src_o: offset, %dst: buffer, %dst_o: offset)
kernel.decl @nxl_ones(%rows: index) launch(%y: buffer)
kernel.decl @nxl_gate(%rows: index) launch(%c_o: offset, %y: buffer, %arena: buffer)
"""
CAT = "g_gemm_q4_k_store_m256_cat4_xh_or2"


def part_kernel(source: str) -> str:
    start = source.index(f'kernel.def export("{STOCK}") @{STOCK}(')
    end = source.index("\n  kernel.return\n}", start) + len("\n  kernel.return\n}")
    body = source[start:end].replace(f'export("{STOCK}") @{STOCK}(', f'export("{PART}") @{PART}(')
    body = body.replace("%scales_out: buffer) {", "%scales_out: buffer, %stride_arg: index) {", 1)
    if body.count(STRIDE_LINE) != 1:
        raise SystemExit("unexpected SwiGLU output layout")
    return body.replace(STRIDE_LINE, "%stride = index.assume %stride_arg [range(%stride_arg, 64, 262144), multiple_of(%stride_arg, 64)] : index\n  "
                        + STRIDE_LINE.replace("%n,", "%stride,"))


def fq(p: str, which: str, steps: int, buffer: str) -> list[str]:
    if not FQ or which not in FQW:
        return []
    name = f"{p}_fq{which}"
    return [f"{name}_per = index.constant {steps * 64 // FQ} : index", f"{name}_n = index.mul %t, {name}_per : index",
            f"kernel.launch @nxl_fq{FQ}_{steps}[{name}_n]({buffer}) : [index](buffer)"]


def split(match: re.Match, base: int, slice_cols: int, least: int) -> str:
    pad, layer = match[1], int(match[3])
    stock = match[0].strip()
    p = f"%nxl{layer}"
    head = stock[:stock.index("[")]
    tail = stock[stock.index("]", stock.index("[")) + 1:]
    out = [
        f"{p}_min = index.constant {least} : index",
        f"{p}_is = index.cmp uge, %t, {p}_min : index",
        f"{p}_one = index.constant 1 : index",
        f"{p}_zero = index.constant 0 : index",
        f"{p}_on = scf.select {p}_is, {p}_one, {p}_zero : index",
        f"{p}_rows = scf.select {p}_is, %t, {p}_zero : index",
        f"{p}_part = scf.select {p}_is, %tp, {p}_zero : index",
        f"{p}_stock = scf.select {p}_is, {p}_zero, %tp : index",
        f"{p}_slice = index.constant {slice_cols} : index",
        f"{p}_first = index.constant {FFN - slice_cols} : index",
        f"{p}_a = index.constant {base + A_AT} : offset",
        f"{p}_c = index.constant {base + C_AT} : offset",
        f"{p}_base = index.constant {base} : offset",
        *door(p, layer),
        *([f"{p}_eight = index.constant 8 : index", f"{p}_groups = index.div {p}_rows, {p}_eight : index",
           f"kernel.launch @nxl_pack_ebs[{p}_groups](%h16, %s_h, {p}_a, %arena) : [index](buffer, buffer, offset, buffer)"]
          if PACKED else
          [f"kernel.launch @nxl_pack[{p}_rows](%h16, %s_h, {p}_a, %arena) : [index](buffer, buffer, offset, buffer)"]),
        f"kernel.launch @nxl_ring[{p}_on]({p}_door, {p}_base, %arena) : [index](offset, offset, buffer)",
        *fq(p, "gate", 104, "%h16"),
        f"kernel.launch @{PART}[{p}_part, {p}_first](%tp, %nH, {p}_first, %h16, %s_h, %w_gate_{layer}, %w_up_{layer}, %f16, %s_f, %nFF) : "
        f"[index, index](index, index, index, buffer, buffer, view<74760192xi8>, view<74760192xi8>, buffer, buffer, index)",
        f"{head}[{p}_stock, %nFF]{tail}",
        f"kernel.launch @nxl_wait[{p}_on]({p}_door, {p}_door, {p}_base, %arena) : [index](offset, offset, offset, buffer)",
        f"kernel.launch @nxl_unpack[{p}_rows, {p}_slice]({p}_slice, {p}_first, {p}_c, %f16, %arena) : [index, index](index, index, offset, buffer, buffer)",
        *fq(p, "down", 312, "%f16"),
    ]
    return "\n".join(pad + line for line in out)


def gate_kick(match: re.Match, base: int, least: int) -> str:
    pad, line, layer = match[1], match[0].strip(), int(match[2])
    p = f"%nxg{layer}"
    if layer == LAYERS - 1:
        return match[0]
    cat = f"%ncatn_{layer}"
    line = line.replace(f"[%tp, {cat}]", f"[%tp, {p}_n]").replace(f"(%tp, %nH, {cat},", f"(%tp, %nH, {p}_n,")
    line = line.replace(f"{cat}_2, {cat}_3)", f"{p}_n2, {p}_n3)")
    out = [
        f"{p}_min = index.constant {least} : index",
        f"{p}_big = index.cmp uge, %t, {p}_min : index",
        f"{p}_is = scalar.andi %huge, {p}_big : i1",
        f"{p}_one = index.constant 1 : index",
        f"{p}_zero = index.constant 0 : index",
        f"{p}_on = scf.select {p}_is, {p}_one, {p}_zero : index",
        f"{p}_rows = scf.select {p}_is, %t, {p}_zero : index",
        f"{p}_full = index.constant 8704 : index",
        f"{p}_less = index.constant 4608 : index",
        f"{p}_n = scf.select {p}_is, {p}_less, {p}_full : index",
        f"{p}_k_full = index.constant 8192 : index",
        f"{p}_k_less = index.constant 4096 : index",
        f"{p}_n2 = scf.select {p}_is, {p}_k_less, {p}_k_full : index",
        f"{p}_v_full = index.constant 8448 : index",
        f"{p}_v_less = index.constant 4352 : index",
        f"{p}_n3 = scf.select {p}_is, {p}_v_less, {p}_v_full : index",
        f"{p}_a = index.constant {base + A_AT} : offset",
        f"{p}_base = index.constant {base} : offset",
        *door(p, layer + 64),
        f"kernel.launch @nxl_pack[{p}_rows](%h16, %s_h, {p}_a, %arena) : [index](buffer, buffer, offset, buffer)",
        f"kernel.launch @nxl_ring[{p}_on]({p}_door, {p}_base, %arena) : [index](offset, offset, buffer)",
        f"kernel.launch @nxl_ones[{p}_rows](%gate) : [index](buffer)",
        line,
    ]
    return "\n".join(pad + text for text in out)


def gate_apply(match: re.Match, base: int, least: int, layer: int) -> str:
    pad, line = match[1], match[0].strip()
    p = f"%nxa{layer}"
    if layer == LAYERS - 1:
        return match[0]
    out = [
        f"{p}_min = index.constant {least} : index",
        f"{p}_big = index.cmp uge, %t, {p}_min : index",
        f"{p}_c256 = index.constant 256 : index",
        f"{p}_rem = index.rem %t, {p}_c256 : index",
        f"{p}_one = index.constant 1 : index",
        f"{p}_zero = index.constant 0 : index",
        f"{p}_full = index.cmp eq, {p}_rem, {p}_zero : index",
        f"{p}_is = scalar.andi {p}_full, {p}_big : i1",
        f"{p}_on = scf.select {p}_is, {p}_one, {p}_zero : index",
        f"{p}_rows = scf.select {p}_is, %t, {p}_zero : index",
        f"{p}_c = index.constant {base + C_AT} : offset",
        f"{p}_base = index.constant {base} : offset",
        *door(p, layer + 64),
        f"kernel.launch @nxl_wait[{p}_on]({p}_door, {p}_door, {p}_base, %arena) : [index](offset, offset, offset, buffer)",
        f"kernel.launch @nxl_gate[{p}_rows]({p}_c, %o, %arena) : [index](offset, buffer, buffer)",
        line,
    ]
    return "\n".join(pad + text for text in out)


def down_int4(match: re.Match, base: int) -> str:
    pad, layer = match[1], int(match[2])
    p = f"%nxq{layer}"
    out = [
        f"{p}_c64 = index.constant 64 : index",
        f"{p}_steps = index.div %nFF, {p}_c64 : index",
        f"{p}_q = index.constant {base + Q_AT} : offset",
        f"{p}_c256 = index.constant 256 : index",
        f"{p}_zero = index.constant 0 : index",
        f"{p}_short = index.cmp eq, %tp, {p}_c256 : index",
        f"{p}_small = scf.select {p}_short, %tp, {p}_zero : index",
        f"{p}_large = scf.select {p}_short, {p}_zero, %tp : index",
    ]
    for rows, suffix in (("small", "_256"), ("large", "")):
        out += [
            f"kernel.launch @nxl_q4x{suffix}[{p}_{rows}, {p}_steps](%tp, {p}_steps, %f16, {p}_q, %arena) : "
            f"[index, index](index, index, buffer, offset, buffer)",
            f"kernel.launch @nxl_gemm_iu4{suffix}[{p}_{rows}, %nH](%tp, %nFF, %nH, {p}_q, %s_f, %w_down_{layer}, %y, %arena) : "
            f"[index, index](index, index, index, offset, buffer, view<74760192xi8>, buffer, buffer)",
        ]
    return "\n".join(pad + text for text in out)


def door(p: str, code: int) -> list[str]:
    return [
        f"{p}_t16 = index.constant 16 : index",
        f"{p}_t15 = index.constant 15 : index",
        f"{p}_up = index.add %t, {p}_t15 : index",
        f"{p}_units = index.div {p}_up, {p}_t16 : index",
        f"{p}_place = index.constant 4096 : index",
        f"{p}_code = index.mul {p}_units, {p}_place : index",
        f"{p}_tag = index.constant {code * 8 + 3} : index",
        f"{p}_door_i = index.add {p}_code, {p}_tag : index",
        f"{p}_door = index.cast {p}_door_i : index to offset",
    ]


def layer_set(spec: str) -> set[int]:
    chosen: set[int] = set()
    for part in filter(None, spec.split(",")):
        first, _, last = part.partition("-")
        chosen.update(range(int(first), int(last or first) + 1))
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=pathlib.Path)
    ap.add_argument("--base", required=True, type=int, help="arena length minus the exchange tail")
    ap.add_argument("--slice", type=int, default=4096, choices=range(2048, 16385, 2048))
    ap.add_argument("--min", type=int, default=512)
    ap.add_argument("--no-gate", action="store_true", help="keep the attention gate on the GPU")
    args = ap.parse_args()
    program = args.package / "program"
    path = program / "llm.loom"
    source = path.read_text()
    if PART in source:
        raise SystemExit("package copy is already patched")
    if IU4 and set(re.findall(r"%nFF = index.constant (\d+) : index", source)) != {str(FFN)}:
        raise SystemExit(f"the Glimmer int4 down kernel requires K={FFN}")
    part = part_kernel(source)
    launch = re.compile(rf"^( *)(kernel\.launch @{STOCK}\[%tp, %nFF\]\(.*%w_gate_(\d+), .*)$", re.M)
    base = (args.base + 4095) // 4096 * 4096
    source, count = launch.subn(lambda m: split(m, base, args.slice, args.min), source)
    if count != LAYERS:
        raise SystemExit(f"expected {LAYERS} SwiGLU launches, found {count}")
    if not args.no_gate:
        cat = re.compile(rf"^( *)kernel\.launch @{CAT}\[%tp, %ncatn_\d+\]\(.*%wg_(\d+), .*$", re.M)
        source, count = cat.subn(lambda m: gate_kick(m, base, args.min), source)
        if count != LAYERS:
            raise SystemExit(f"expected {LAYERS} QKV+gate launches, found {count}")
        scale = re.compile(r"^( *)kernel\.launch @g_row_scale_f16_live_lv\[%t\]\(%t, %info, %nQ, %o, %s_o, %o16\).*$", re.M)
        seen = iter(range(LAYERS))
        source, count = scale.subn(lambda m: gate_apply(m, base, args.min, next(seen)), source)
        if count != LAYERS:
            raise SystemExit(f"expected {LAYERS} attention outputs, found {count}")
    if IU4:
        down = re.compile(rf"^( *)kernel\.launch @{DOWN}\[%tp, %nH\]\(.*%w_down_(\d+), .*$", re.M)
        chosen = layer_set(os.environ.get("NXL_IU4_LAYERS", IU4_LAYERS))
        source, count = down.subn(lambda m: down_int4(m, base) if int(m[2]) in chosen else m[0], source)
        if count != LAYERS:
            raise SystemExit(f"expected {LAYERS} down launches, found {count}")
    if os.environ.get("LOOM_NPU_SIDE"):
        source = re.sub(r"(kernel\.launch @nxl_[^\n]*?), %arena\)", r"\1, %metadata)", source)
    at = source.index(f'kernel.def export("{STOCK}")')
    source = source[:at] + part + "\n\n" + source[at:]
    at = source.index("command.def public @llm_advance()")
    source = source[:at] + DECLS + (gen_iu4.DECL if IU4 else "") + "\n" + source[at:]
    if path.is_symlink():
        path.unlink()
    path.write_text(source)
    kernels = KERNELS.read_text()
    if IU4:
        kernels += "\n" + gen_iu4.generate()
    (program / KERNELS.name).write_text(kernels)
    model_path = args.package / "model.json"
    model = json.loads(model_path.read_text())
    libraries = model["programs"]["source"]["libraries"]
    if f"program/{KERNELS.name}" not in libraries:
        libraries.append(f"program/{KERNELS.name}")
    if model_path.is_symlink():
        model_path.unlink()
    model_path.write_text(json.dumps(model, indent=1) + "\n")


if __name__ == "__main__":
    main()
