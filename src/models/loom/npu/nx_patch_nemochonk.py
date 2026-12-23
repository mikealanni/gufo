#!/usr/bin/env python3
"""Route NemoChonk's prefill shared expert through the NPU exchange, in a copy of its package.

    nx_patch_nemochonk.py PACKAGE_COPY --manifest DIR/npu.manifest --base BYTES
"""
import argparse
import json
import pathlib
import re

BLOCK = "nc_moe_pf_lin2_block"
STOCK_DOWN = "nc_linear_q8_0_wmma_128x256_f16x_shdn_latup_panelA_k64_f16out"
STOCK_UP = "nc_linear_q8_0_wmma_128x256_f16x_relu2_f16_panelA_k64_to_panel_k64"
LATUP = "nx_latup_panelA_k64_f16out"
KERNELS = pathlib.Path(__file__).with_name("nx_shexp.loom")
DECLS = """kernel.decl @nx_enc_up(%rows: index) launch(%max_tok: index, %epoch: buffer, %x: buffer, %a_o: offset, %arena: buffer)
kernel.decl @nx_mid(%rows: index) launch(%c_o: offset, %a_o: offset, %arena: buffer)
kernel.decl @nx_dec_add(%rows: index) launch(%max_tok: index, %epoch: buffer, %c_o: offset, %arena: buffer, %out: buffer)
kernel.decl @nx_ring(%active: index) launch(%value_o: offset, %base_o: offset, %arena: buffer, %epoch: buffer)
kernel.decl @nx_wait(%active: index) launch(%value_o: offset, %base_o: offset, %arena: buffer)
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


def offsets(manifest: str) -> dict[str, int]:
    found: dict[str, int] = {}
    kind = ""
    binds: list[int] = []
    for line in manifest.splitlines():
        fields = line.split()
        if fields[:1] == ["group"]:
            kind, binds = fields[1], []
        elif fields[:1] == ["bind"]:
            binds.append(int(fields[1]))
            if len(binds) == 3:
                suffix = "up" if kind == "1" else "dn"
                found[f"a_{suffix}"], found[f"c_{suffix}"] = binds[0], binds[2]
    if len(found) != 4:
        raise SystemExit("manifest does not describe the up and down multiplies")
    return found


def latup_kernel(source: str) -> str:
    start = source.index(f"kernel.def target(@nc_wmma_gfx11) @{STOCK_DOWN}(")
    end = source.index("\n  kernel.return\n}", start) + len("\n  kernel.return\n}")
    body = source[start:end].replace(f"@{STOCK_DOWN}(", f"@{LATUP}(")
    first = body.index("%res1 = func.call")
    cut = body.index("\n", first) + 1
    last = body.index("%res = func.call", cut)
    resume = body.index("\n", last) + 1
    return body[:cut] + body[resume:].replace("%res", "%res1") + "\n"


def patch_block(epoch: str, at: dict[str, int], base: int) -> str:
    start = epoch.index(f"command.def public @{BLOCK}(")
    end = epoch.index("command.return", start)
    block = epoch[start:end]
    block = replace_once(block, "(%n_tokens: index) launch(", "(%n_tokens: index, %ord: index) launch(")
    block = replace_once(block, "%u_out: buffer) {", "%u_out: buffer, %arena: buffer) {")

    lines = block.split("\n")
    is_tm = [i for i, l in enumerate(lines) if re.match(r"\s*%(is_m2|is_m4|is_tm64) = ", l)]
    if len(is_tm) != 3:
        raise SystemExit("unexpected moe_mode tests in the block")
    tm_lines = [lines[i] for i in is_tm]
    lines = [l for i, l in enumerate(lines) if i not in is_tm]

    def find(prefix: str, after: int = 0) -> list[int]:
        return [i for i in range(after, len(lines)) if lines[i].strip().startswith(prefix)]

    down = find(f"kernel.launch @{STOCK_DOWN}")
    if len(down) != 1:
        raise SystemExit("expected one down launch")
    stock_down = lines.pop(down[0]).strip()

    ring_args = "(index_value, %nx_base, %arena) : [index](offset, offset, buffer)"
    constants = [
        "%nx_zero = index.constant 0 : index",
        "%nx_one = index.constant 1 : index",
        "%nx_eight = index.constant 8 : index",
        "%nx_two = index.constant 2 : index",
        "%nx_live = index.min %n_tokens, %nx_one : index",
        f"%nx_base = index.constant {base} : offset",
        *[f"%nx_{name} = index.constant {base + value} : offset" for name, value in at.items()],
        "%nx_door0 = index.mul %ord, %nx_eight : index",
        "%nx_door1 = index.add %nx_door0, %nx_one : index",
        "%nx_door2 = index.add %nx_door0, %nx_two : index",
        "%nx_up = index.cast %nx_door1 : index to offset",
        "%nx_dn = index.cast %nx_door2 : index to offset",
    ]

    def ring(value: str) -> str:
        args = ring_args.replace('index_value', value).replace('%arena)', '%arena, %epoch)').replace('offset, buffer)', 'offset, buffer, buffer)')
        return f"kernel.launch @nx_ring[%nx_live]{args}"

    def wait(value: str) -> str:
        return f"kernel.launch @nx_wait[%nx_live]{ring_args.replace('index_value', value)}"

    router = find("%use_pa = ")[0]
    head = ["  " + c for c in constants] + [l for l in tm_lines] + [
        "  scf.if %is_tm64 {",
        "  } else {",
        "    kernel.launch @nx_enc_up[%n_tokens](%max_tok, %epoch, %x_attn, %nx_a_up, %arena) : [index](index, buffer, buffer, offset, buffer)",
        "    " + ring("%nx_up"),
        "  }",
    ]
    lines[router:router] = head

    split = find("scf.if %is_tm64 {")[-1]
    other = next(i for i in range(split, len(lines)) if lines[i] == "  } else {")
    lines.insert(other, "    " + stock_down)

    up128 = find("kernel.launch @nc_moe_pf_up_tm128_t6", split)[0]
    lines[up128 + 1:up128 + 1] = [
        "    " + wait("%nx_up"),
        "    kernel.launch @nx_mid[%n_tokens](%nx_c_up, %nx_a_dn, %arena) : [index](offset, offset, buffer)",
        "    " + ring("%nx_dn"),
    ]
    stock_up = find(f"kernel.launch @{STOCK_UP}", up128)[0]
    lines[stock_up] = replace_once(lines[stock_up], "[%c4096, %n_tokens]", "[%c4096, %nx_zero]")
    close = next(i for i in range(stock_up, len(lines)) if lines[i] == "    }")
    lines[close + 1:close + 1] = [
        "    " + replace_once(stock_down, f"@{STOCK_DOWN}[%n_tokens]", f"@{LATUP}[%n_tokens]"),
        "    " + replace_once(stock_down, "[%n_tokens]", "[%nx_zero]"),
        "    " + wait("%nx_dn"),
        "    kernel.launch @nx_dec_add[%n_tokens](%max_tok, %epoch, %nx_c_dn, %arena, %u_out) : [index](index, buffer, offset, buffer, buffer)",
    ]
    return epoch[:start] + "\n".join(lines) + epoch[end:]


def patch_callers(verify: str) -> str:
    launch = re.compile(rf"^(\s*)command\.launch @{BLOCK}\[%n_tok\]\((.*)\) : \[index\]\((.*)\)$", re.M)
    blocks = sorted({int(n) for n in re.findall(rf"@{BLOCK}\[.*?%b(\d+)_su", verify)})
    count = 0

    def call(m: re.Match) -> str:
        nonlocal count
        layer = int(re.search(r"%b(\d+)_su", m[2])[1])
        name = f"%nx_ord{count}"
        count += 1
        return (f"{m[1]}{name} = index.constant {blocks.index(layer)} : index\n"
                f"{m[1]}command.launch @{BLOCK}[%n_tok, {name}]({m[2]}, %arena) : [index, index]({m[3]}, buffer)")

    verify = launch.sub(call, verify)
    if len(blocks) != 28:
        raise SystemExit(f"expected 28 expert blocks, found {len(blocks)}")
    print(f"patched {count} calls of {len(blocks)} blocks")
    decl = next(l for l in verify.split("\n") if l.startswith(f"command.decl @{BLOCK}("))
    new = replace_once(decl, "(%n_tokens: index) launch(", "(%n_tokens: index, %ord: index) launch(")
    return verify.replace(decl, replace_once(new, "%u_out: buffer)", "%u_out: buffer, %arena: buffer)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=pathlib.Path)
    ap.add_argument("--manifest", required=True, type=pathlib.Path)
    ap.add_argument("--base", required=True, type=int, help="arena length minus the exchange tail")
    args = ap.parse_args()
    package = args.package
    program = package / "program"
    if program.is_symlink():
        raise SystemExit("copy the package's program directory first")

    manifest = args.manifest.read_text()
    at = offsets(manifest)
    wmma_path = program / "kernel" / "nc_linear_wmma.loom"
    wmma = wmma_path.read_text()
    epoch_path = program / "nc_epoch.loom"
    epoch = epoch_path.read_text()
    if LATUP in wmma:
        raise SystemExit("package copy is already patched")
    decl = next(l for l in epoch.split("\n") if l.startswith(f"kernel.decl @{STOCK_DOWN}("))
    epoch = patch_block(epoch, at, args.base)
    epoch = epoch.replace(decl, f"{decl}\n{decl.replace(STOCK_DOWN, LATUP)}\n{DECLS}", 1)
    verify_path = program / "nc_verify.loom"

    write(package, wmma_path, wmma + "\n" + latup_kernel(wmma))
    write(package, epoch_path, epoch)
    write(package, verify_path, patch_callers(verify_path.read_text()))
    write(package, program / "kernel" / KERNELS.name, KERNELS.read_text())

    model_path = package / "model.json"
    model = json.loads(model_path.read_text())
    libraries = model["programs"]["text-m1-source"]["libraries"]
    if f"program/kernel/{KERNELS.name}" not in libraries:
        libraries.append(f"program/kernel/{KERNELS.name}")
    write(package, model_path, json.dumps(model, indent=2) + "\n")

    lines = [l for l in manifest.splitlines() if not l.startswith("base ")]
    args.manifest.write_text("\n".join([*lines, f"base {args.base}"]) + "\n")


if __name__ == "__main__":
    main()
