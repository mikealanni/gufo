#!/usr/bin/env python3
"""Add a two-bank prefill command to a package copy already patched by glm_patch.py.

    glm_bank.py PACKAGE_COPY [--min 2048]

Chunks of at least --min rows (a multiple of 512, one span) run as two half banks. Each layer is cut at its
SwiGLU wait and the banks alternate, so a bank's NPU job runs behind the other bank's whole layer step while the
next job is queued. Needs glm_patch.py --no-gate.
"""
import argparse
import pathlib
import re

TRUE = {"%mm", "%big", "%huge", "%gemm"}
BANK_A_BYTES = 64 << 20
BANK_C_BYTES = 256 << 20
BANK_TAG = 128 * 8
ROOT_NAME = "llm_advance_bank"
NAME = re.compile(r"%[A-Za-z_]\w*")


def block_end(lines: list[str], start: int) -> tuple[int, int]:
    depth, middle = 0, -1
    for i in range(start, len(lines)):
        t = lines[i].strip()
        if depth == 1 and t == "} else {":
            middle = i
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            return middle, i
    raise SystemExit("unbalanced block")


def fold(lines: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(lines):
        m = re.match(r"\s*scf\.if (%\w+) \{$", lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        cond = m[1]
        false = re.match(r"%(single|le\d+\w*|le8_p\d+|mid16_\w+|mid32_\w+|hm1_\w+|outsel|logits_on|one_span|hq1_\w+)$", cond)
        if cond not in TRUE and not false:
            raise SystemExit(f"unknown condition {cond}")
        middle, end = block_end(lines, i)
        if cond in TRUE:
            out += fold(lines[i + 1:middle if middle >= 0 else end])
        elif middle >= 0:
            out += fold(lines[middle + 1:end])
        i = end + 1
    return out


def prune_empty(lines: list[str]) -> list[str]:
    text = "\n".join(lines)
    while True:
        text, n = re.subn(r"\n *(scf\.if %\w+|command\.\w+) \{\n *\}(?! else)", "", text)
        if not n:
            return text.split("\n")


def prune(lines: list[str], keep: str) -> list[str]:
    while True:
        used = set()
        for line in lines + [keep]:
            m = re.match(r"\s*(%\w+) = ", line)
            used |= set(NAME.findall(line[m.end():] if m else line))
        kept = [l for l in lines if not ((m := re.match(r"\s*(%\w+) = ", l)) and m[1] not in used)]
        if len(kept) == len(lines):
            return kept
        lines = kept


def tap_at(source: str) -> str:
    start = source.index('kernel.def export("g_dfl_tap") @g_dfl_tap(')
    end = source.index("\n  kernel.return\n}", start) + len("\n  kernel.return\n}")
    body = source[start:end].replace('export("g_dfl_tap") @g_dfl_tap(', 'export("nxl_dfl_tap") @nxl_dfl_tap(')
    for old, new in (("%features: buffer) {", "%features: buffer, %first_arg: index) {"),
                     ("    %v = vector.load", "    %row = index.add %token, %first : index\n    %v = vector.load"),
                     ("    %f_view = buffer.view %features[%zero] : buffer -> view<[%tokens]x5x208x32xf32>",
                      "    %f_view = buffer.view %features[%zero] : buffer -> view<[%rows]x5x208x32xf32>"),
                     ("view<[%tokens]x5x208x32xf32>\n  }", "view<[%rows]x5x208x32xf32>\n  }"),
                     ("%f_view[%token, %slot", "%f_view[%row, %slot"),
                     ("  %zero = index.constant 0 : offset\n", "  %first = index.assume %first_arg [range(%first_arg, 0, 8192)] : index\n  %rows = index.add %tokens, %first : index\n  %zero = index.constant 0 : offset\n")):
        if body.count(old) != 1:
            raise SystemExit(f"unexpected capture kernel: {old}")
        body = body.replace(old, new)
    return body


def build(source: str, least: int) -> str:
    start = source.index("command.def public @llm_advance()")
    end = source.index("\n  command.return", start)
    lines = source[start:end].split("\n")
    header, body = lines[0], lines[1:]
    marks = [i for i, l in enumerate(body) if l.startswith("  // ---- layer ")]
    head_at = next(i for i, l in enumerate(body) if l.startswith("  %head = command.parameter"))
    preamble, tail = body[:marks[0]], body[head_at:]
    layers = [body[a:b] for a, b in zip(marks, marks[1:] + [head_at])]
    if any(sum(l.count("{") - l.count("}") for l in x) for x in [preamble, *layers]):
        raise SystemExit("a section is not balanced")

    params = set(NAME.findall(header))
    for line in body:
        m = re.match(r"\s*(%\w+) = command\.parameter", line)
        if m:
            params.add(m[1])

    def bank(text: list[str], which: str) -> list[str]:
        renamed = []
        for line in text:
            if which == "B" and re.match(r"\s*%\w+ = command\.parameter", line):
                continue
            line = NAME.sub(lambda m: m[0] if m[0] in params else f"{m[0]}__{which}", line)
            if which == "B":
                line = re.sub(r"(_tag__B = index\.constant )(\d+)", lambda m: f"{m[1]}{int(m[2]) + BANK_TAG}", line)
                line = re.sub(r"(%nx[ga]?\w*_a__B = index\.constant )(\d+)( : offset)", lambda m: f"{m[1]}{int(m[2]) + BANK_A_BYTES}{m[3]}", line)
                line = re.sub(r"(%nx[ga]?\w*_c__B = index\.constant )(\d+)( : offset)", lambda m: f"{m[1]}{int(m[2]) + BANK_C_BYTES}{m[3]}", line)
            renamed.append(line)
        return renamed

    full = fold(preamble)
    half = [l for l in full if not re.search(r"kernel\.launch @(g_token_info|g_embed)\[|= command\.parameter", l)]
    own = []
    for which in "AB":
        part = bank(half, which)
        part = [f"  %t__{which} = index.div %t, %c2_bk : index" if re.match(rf"\s*%t__{which} = config\.get", l) else l for l in part]
        own += part
    starts = [l for l in own if l.lstrip().startswith("kernel.launch ")]
    own = [l for l in own if not l.lstrip().startswith("kernel.launch ")]
    own = prune_empty(own)
    copies = ["  %c2_bk = index.constant 2 : index"]
    after_copies = ["  %bk_zero = index.constant 0 : offset", "  %bk_16 = index.constant 16 : index",
                    "  %bk_256 = index.constant 256 : index", "  %bk_255 = index.constant 255 : index",
                    "  %bk_half = index.div %t, %c2_bk : index",
                    "  %bk_15 = index.constant 15 : index", "  %bk_place = index.constant 4096 : index",
                    "  %bk_up = index.add %bk_half, %bk_15 : index", "  %bk_units = index.div %bk_up, %bk_16 : index",
                    "  %bk_code = index.mul %bk_units, %bk_place : index"]
    for name, per_row in (("x", 26624), ("h", 26624), ("info", 16)):
        after_copies += [
            f"  %bk_{name}_row = index.constant {per_row} : offset",
            f"  %bk_{name}_size = index.scale %bk_half, %bk_{name}_row : index, offset -> offset",
            f"  %bk_{name}_vecs = index.constant {per_row // 16} : index",
            f"  %bk_{name}_n = index.mul %bk_half, %bk_{name}_vecs : index",
            f"  %bk_{name}_up = index.add %bk_{name}_n, %bk_255 : index",
            f"  %bk_{name}_g = index.div %bk_{name}_up, %bk_256 : index",
            f"  kernel.launch @nxl_copy[%bk_{name}_g](%{name}, %bk_zero, %{name}__A, %bk_zero) : [index](buffer, offset, buffer, offset)",
            f"  kernel.launch @nxl_copy[%bk_{name}_g](%{name}, %bk_{name}_size, %{name}__B, %bk_zero) : [index](buffer, offset, buffer, offset)",
        ]

    segments = []
    for which in "AB":
        per_layer = []
        for text in layers:
            flat = bank(fold(text), which)
            cuts = [i for i, l in enumerate(flat) if "kernel.launch @nxl_wait[" in l]
            if len(cuts) != 1:
                raise SystemExit(f"expected one NPU wait per layer (patch with --no-gate), found {len(cuts)}")
            per_layer.append((flat[:cuts[0]], flat[cuts[0]:]))
        segments.append(per_layer)
    a, b = segments
    order = list(starts)
    for layer in range(len(layers)):
        for side in (a, b):
            if layer:
                order += side[layer - 1][1]
            order += side[layer][0]
    order += a[-1][1] + b[-1][1]

    taps = 0
    for i, line in enumerate(order):
        if "kernel.launch @g_dfl_tap[%t__B]" in line:
            line = line.replace("@g_dfl_tap[%t__B]", "@nxl_dfl_tap[%t__B]").replace("%features)", "%features, %bk_half)")
            order[i] = line.replace("(index, index, buffer, buffer)", "(index, index, buffer, buffer, index)")
            taps += 1
    if not taps:
        raise SystemExit("no capture launches for bank B")
    rings = [(i, m[1]) for i, l in enumerate(order) if (m := re.search(r"@nxl_ring\[%\w+\]\((%\w+),", l))]
    tags = {}
    for line in order:
        m = re.match(r"\s*(%\w+)_tag(__[AB]) = index\.constant (\d+)", line)
        if m:
            tags[f"{m[1]}_door{m[2]}"] = int(m[3])
    ring_order = [door for _, door in rings]
    scheduled, seen = [], 0
    for line in order:
        m = re.search(r"@nxl_wait\[%\w+\]\((%\w+), (%\w+),", line)
        if m:
            at = ring_order.index(m[1].replace("%nxa", "%nxg"))
            if at + 1 < len(ring_order):
                alt = f"%bk_next{seen}"
                seen += 1
                pad = line[:len(line) - len(line.lstrip())]
                scheduled += [f"{pad}{alt}_t = index.constant {tags[ring_order[at + 1]]} : index",
                              f"{pad}{alt}_i = index.add %bk_code, {alt}_t : index",
                              f"{pad}{alt} = index.cast {alt}_i : index to offset"]
                line = line.replace(f"({m[1]}, {m[2]},", f"({m[1]}, {alt},")
        scheduled.append(line)

    back = ["  kernel.launch @nxl_copy[%bk_h_g](%h__B, %bk_zero, %h, %bk_h_size) : [index](buffer, offset, buffer, offset)"]
    main_part = prune(full, "\n".join(copies + own + after_copies + scheduled + back + tail))
    new = [header.replace("@llm_advance(", f"@{ROOT_NAME}(")] + main_part + copies + own + after_copies + scheduled + back + tail
    print(f"bank command: {len(new)} lines, {len(rings)} NPU jobs")
    return "\n".join(new) + "\n  command.return\n}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=pathlib.Path)
    ap.add_argument("--min", type=int, default=2048)
    args = ap.parse_args()
    program = args.package / "program"
    llm = program / "llm.loom"
    source = llm.read_text()
    start = source.index("command.def public @llm_advance()")
    close = source.index("\n}", source.index("\n  command.return", start)) + 2
    command = build(source, args.min)
    source = source[:close] + "\n\n" + command + source[close:]
    at = source.index('kernel.def export("g_dfl_tap")')
    llm.write_text(source[:at] + tap_at(source) + "\n\n" + source[at:])

    prepare = program / "prepare.loom"
    text = prepare.read_text()
    old = "    %stage = func.call @stage(%root, %tag) : (buffer, i64) -> (i32)\n"
    if text.count(old) != 1:
        raise SystemExit("unexpected stage declaration")
    new = f"""    %bk_min = scalar.constant {args.min} : i64
    %bk_511 = scalar.constant 511 : i64
    %bk_one = scalar.constant 1 : i64
    %bk_big = scalar.cmpi uge, %tokens, %bk_min : i64
    %bk_low = scalar.andi %tokens, %bk_511 : i64
    %bk_even = scalar.cmpi eq, %bk_low, %c0_i64 : i64
    %bk_single = scalar.cmpi eq, %spans, %bk_one : i64
    %bk_both = scalar.andi %bk_big, %bk_even : i1
    %bk_is = scalar.andi %bk_both, %bk_single : i1
    %stage = scf.if %bk_is -> (i32) {{
      %bk_root = global.load @bank_root : buffer
      %bk_stage = func.call @stage(%bk_root, %tag) : (buffer, i64) -> (i32)
      scf.yield %bk_stage : i32
    }} else {{
      %plain = func.call @stage(%root, %tag) : (buffer, i64) -> (i32)
      scf.yield %plain : i32
    }}
"""
    text = text.replace(old, new)
    at = text.index("global.rodata.def")
    text = text[:at] + f'global.rodata.def @bank_root = bytes("{ROOT_NAME.encode().hex()}")\n' + text[at:]
    if prepare.is_symlink():
        prepare.unlink()
    prepare.write_text(text)


if __name__ == "__main__":
    main()
