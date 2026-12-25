#!/usr/bin/env python3
"""Route NemoChonk's prefill GDN q/k/v through the NPU plugin, in a copy of its stock package.

    patch_gdn.py PACKAGE_COPY --base BYTES
"""
import argparse
import json
import os
import pathlib
import re

STOCK = "nc_linear_q8_0_wmma_128x256_f16x_gdp_qkvg_f16_panelA_k64"
PART = "nxg_qkvg_part"
KERNELS = pathlib.Path(__file__).with_name("nc_gdn.loom")
NPU_TILES = int(os.environ.get('NXG_TILES', '12'))
NPU_GROUPS = 64
NPU_ROWS = NPU_TILES * 128
NPU_MIN = int(os.environ.get('NXG_MIN', str(NPU_ROWS)))
DECLS = f"""kernel.decl @nxg_pack(%rows: index) launch(%x: buffer, %a_o: offset, %arena: buffer)
kernel.decl @nxg_unpack(%rows: index) launch(%c_o: offset, %arena: buffer, %yq: buffer, %yk: buffer, %yv: buffer)
kernel.decl @nxg_ring(%active: index) launch(%value_o: offset, %base_o: offset, %cap_o: offset, %arena: buffer, %epoch: buffer)
kernel.decl @nxg_wait(%active: index) launch(%value_o: offset, %base_o: offset, %cap_o: offset, %arena: buffer, %epoch: buffer)
"""


MAP = f"""func.def inline @nxg_map(%panel: index, %row_tiles: index) -> (index, index) {{
  %p32 = index.cast %panel : index to i32
  %rt32 = index.cast %row_tiles : index to i32
  %tiles = scalar.constant {NPU_TILES} : i32
  %groups = scalar.constant {NPU_GROUPS} : i32
  %rest = scalar.constant {72 - NPU_GROUPS} : i32
  %all = scalar.constant 72 : i32
  %free0 = scalar.subi %rt32, %tiles : i32
  %one = scalar.constant 1 : i32
  %free = scalar.maxsi %free0, %one : i32
  %none = scalar.constant 0 : i32
  %spare = scalar.maxsi %free0, %none : i32
  %split = scalar.muli %spare, %groups : i32
  %high = scalar.cmpi slt, %p32, %split : i32
  %hg = scalar.divui %p32, %free : i32
  %hb0 = scalar.remui %p32, %free : i32
  %hb = scalar.addi %hb0, %tiles : i32
  %past = scalar.subi %p32, %split : i32
  %lg0 = scalar.divui %past, %rt32 : i32
  %lg = scalar.addi %lg0, %groups : i32
  %lb = scalar.remui %past, %rt32 : i32
  %b32 = scf.select %high, %hb, %lb : i32
  %g32 = scf.select %high, %hg, %lg : i32
  %batch_raw = index.cast %b32 : i32 to index
  %group_raw = index.cast %g32 : i32 to index
  %batch = index.assume %batch_raw [ge(%batch_raw, 0), lt(%batch_raw, %row_tiles)] : index
  %c72 = index.constant 72 : index
  %group = index.assume %group_raw [ge(%group_raw, 0), lt(%group_raw, %c72)] : index
  func.return %batch, %group : index, index
}}
"""


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"expected one {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def write(package: pathlib.Path, path: pathlib.Path, text: str) -> None:
    if path.is_symlink():
        path.unlink()
    if not path.parent.resolve().is_relative_to(package.resolve()):
        raise SystemExit(f"{path} leaves the package copy")
    path.write_text(text)


def part_kernel(source: str) -> str:
    start = source.index(f"kernel.def target(@nc_wmma_gfx11) @{STOCK}(")
    end = source.index("\n  kernel.return\n}", start) + len("\n  kernel.return\n}")
    body = source[start:end].replace(f"@{STOCK}(", f"@{PART}(")
    body = replace_once(body, "  %panels = index.mul %rt, %c72 : index\n", f"""  %nx_cut = index.constant {NPU_TILES} : index
  %nx_per = index.constant {72 - NPU_GROUPS} : index
  %nx_top = index.max %rt, %nx_cut : index
  %nx_free = index.sub %nx_top, %nx_cut : index
  %nx_high = index.mul %nx_free, %c72 : index
  %nx_in = index.min %rt, %nx_cut : index
  %nx_low = index.mul %nx_in, %nx_per : index
  %panels = index.add %nx_high, %nx_low : index
""")
    line = next(l for l in body.split("\n") if "%batch, %g_all = func.call @nc_wmma_swizzle_panel" in l)
    call = "  %batch, %g_all = func.call @nxg_map(%panel, %row_tiles) : (index, index) -> (index, index)"
    return MAP + "\n" + replace_once(body, line, call) + "\n"


def patch_verify(verify: str, bell: int, base: int) -> str:
    launch = re.compile(rf"^(\s*)kernel\.launch @{STOCK}\[%n_tok\]\((.*)\) : \[index\]\((.*)\)$", re.M)
    count = 0

    def rewrite(m: re.Match) -> str:
        nonlocal count
        pad, args, types = m[1], m[2], m[3]
        layer = int(re.search(r"%b(\d+)_wq", args)[1])
        names = [a.strip() for a in args.split(",")]
        x, yq, yk, yv = names[2], names[7], names[8], names[9]
        p = f"%nxg{count}"
        count += 1
        consts = {
            "npu": f"index.constant {NPU_ROWS} : index",
            "min": f"index.constant {NPU_MIN} : index",
            "cap": f"index.constant {NPU_ROWS} : offset",
            "one": "index.constant 1 : index",
            "bell": f"index.constant {bell} : offset",
            "a": f"index.constant {base + (4 << 20)} : offset",
            "c": f"index.constant {base + (136 << 20)} : offset",
            "door": f"index.constant {layer * 8 + 3} : offset",
        }
        out = [f"{pad}{p}_{k} = {v}" for k, v in consts.items()]
        out += [
            f"{pad}{p}_zero = index.constant 0 : index",
            f"{pad}{p}_is = index.cmp uge, %n_tok, {p}_min : index",
            f"{pad}{p}_on = scf.select {p}_is, {p}_one, {p}_zero : index",
            f"{pad}{p}_part = scf.select {p}_is, %n_tok, {p}_zero : index",
            f"{pad}{p}_stock = scf.select {p}_is, {p}_zero, %n_tok : index",
            f"{pad}{p}_most = index.min %n_tok, {p}_npu : index",
            f"{pad}{p}_take = scf.select {p}_is, {p}_most, {p}_zero : index",
        ]
        door = f"({p}_door, {p}_bell, {p}_cap, %arena, %epoch) : [index](offset, offset, offset, buffer, buffer)"
        out += [
            f"{pad}kernel.launch @nxg_pack[{p}_take]({x}, {p}_a, %arena) : [index](buffer, offset, buffer)",
            f"{pad}kernel.launch @nxg_ring[{p}_on]{door}",
            f"{pad}kernel.launch @{PART}[{p}_part]({args}) : [index]({types})",
            f"{pad}kernel.launch @{STOCK}[{p}_stock]({args}) : [index]({types})",
            f"{pad}kernel.launch @nxg_wait[{p}_on]{door}",
            f"{pad}kernel.launch @nxg_unpack[{p}_take]({p}_c, %arena, {yq}, {yk}, {yv}) : [index](offset, buffer, buffer, buffer, buffer)",
        ]
        return "\n".join(out)

    verify = launch.sub(rewrite, verify)
    verify, moved = re.subn(
        r"^(\s*kernel\.launch @nc_linear_q8_0_wmma_64x64_f16x_gdp_ab_panelA_k64\[.*\n)((?:\s*%nxg.*\n)+)(\s*kernel\.launch @nxg_pack.*\n\s*kernel\.launch @nxg_ring.*\n)",
        lambda m: m[2] + m[3] + m[1], verify, flags=re.M)
    if moved != 32:
        raise SystemExit(f"expected to move 32 rings, moved {moved}")
    if count != 32:
        raise SystemExit(f"expected 32 GDN launches, found {count}")
    decl = next(l for l in verify.split("\n") if l.startswith(f"kernel.decl @{STOCK}("))
    return replace_once(verify, decl, f"{decl}\n{decl.replace(STOCK, PART)}\n{DECLS.rstrip()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=pathlib.Path)
    ap.add_argument("--base", required=True, type=int, help="arena length minus the exchange tail")
    args = ap.parse_args()
    package = args.package
    program = package / "program"
    if program.is_symlink():
        raise SystemExit("copy the package's program directory first")
    wmma_path = program / "kernel" / "nc_linear_wmma.loom"
    wmma = wmma_path.read_text()
    if PART in wmma:
        raise SystemExit("package copy is already patched")
    verify_path = program / "nc_verify.loom"
    data = (args.base + 4095) // 4096 * 4096
    verify = patch_verify(verify_path.read_text(), data, data)

    write(package, wmma_path, wmma + "\n" + part_kernel(wmma))
    write(package, verify_path, verify)
    write(package, program / "kernel" / KERNELS.name, KERNELS.read_text())

    model_path = package / "model.json"
    model = json.loads(model_path.read_text())
    libraries = model["programs"]["text-m1-source"]["libraries"]
    if f"program/kernel/{KERNELS.name}" not in libraries:
        libraries.append(f"program/kernel/{KERNELS.name}")
    write(package, model_path, json.dumps(model, indent=2) + "\n")


if __name__ == "__main__":
    main()
