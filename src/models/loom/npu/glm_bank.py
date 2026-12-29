#!/usr/bin/env python3
"""Add a two-bank prefill command to a package copy already patched by glm_patch.py.

    glm_bank.py PACKAGE_COPY [--min 2048]

Chunks of at least --min rows (a multiple of 512, one span) run as two banks.
Each layer is cut at its SwiGLU wait and the banks alternate, so a bank's
NPU job runs behind the other bank's layer while the next job is queued.
Needs glm_patch.py --no-gate.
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
        kept = [line for line in lines if not ((m := re.match(r"\s*(%\w+) = ", line)) and m[1] not in used)]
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


def bound_partial_attention(source: str) -> str:
    """Stop the live-key scan at the end of the bank or the 16-key block.

    With distinct bank sizes the gfx1151 scheduler finds a dependency cycle
    from the per-iteration address select to the live-key predicate. Both
    bounds are loop invariant. Once either fails, alive stays false.
    """
    begin = source.find('kernel.def export("g_attention_flash2_partial")')
    if begin < 0:
        return source
    end = source.index("\n  kernel.return", begin)
    body = source[begin:end]
    for old, new in (
        ("  %hi_c16_i32 = scalar.constant 16 : i32\n", ""),
        ("  %hi_block_end = scalar.addi %pos0_32, %hi_c16_i32 : i32", """  %hi_space = index.sub %tokens, %first_token : index
  %hi_span = index.sub %c16, %off : index
  %hi_limit = index.min %hi_space, %hi_span : index"""),
        ("%hi_cnt = scf.for %k = [%c1 to %c16 step", "%hi_cnt = scf.for %k = [%c1 to %hi_limit step"),
        ("""    %room = index.cmp ult, %ahead, %tokens : index
    %at_value = scf.select %room, %ahead, %first_token : index
    %at = index.assume %at_value [lt(%at_value, %tokens)] : index""",
         "    %at = index.assume %ahead [lt(%ahead, %tokens)] : index"),
        ("    %m_in_block = scalar.cmpi slt, %m_want, %hi_block_end : i32\n", ""),
        ("""    %m_c = scalar.andi %m_b, %m_in_block : i1
    %m_d = scalar.andi %m_c, %room : i1
    %next_alive = scalar.andi %alive, %m_d : i1""", "    %next_alive = scalar.andi %alive, %m_b : i1"),
    ):
        if body.count(old) != 1:
            raise SystemExit(f"unexpected partial attention scan: {old}")
        body = body.replace(old, new)
    return source[:begin] + body + source[end:]


def build(source: str, least: int) -> str:
    start = source.index("command.def public @llm_advance()")
    end = source.index("\n  command.return", start)
    lines = source[start:end].split("\n")
    header, body = lines[0], lines[1:]
    marks = [i for i, line in enumerate(body) if line.startswith("  // ---- layer ")]
    head_at = next(i for i, line in enumerate(body) if line.startswith("  %head = command.parameter"))
    preamble, tail = body[:marks[0]], body[head_at:]
    layers = [body[a:b] for a, b in zip(marks, marks[1:] + [head_at])]
    if any(sum(line.count("{") - line.count("}") for line in x) for x in [preamble, *layers]):
        raise SystemExit("a section is not balanced")

    params = set(NAME.findall(header))
    for line in body:
        m = re.match(r"\s*(%\w+) = command\.parameter", line)
        if m:
            params.add(m[1])

    # A always starts at row zero. Use the original buffers for its prefix,
    # leaving A's final hidden states in place for the output head.
    shared = {"%x", "%h", "%info"}

    def bank(text: list[str], which: str) -> list[str]:
        renamed = []
        unchanged = params | shared if which == "A" else params
        for line in text:
            if which == "B" and re.match(r"\s*%\w+ = command\.parameter", line):
                continue
            if which == "A" and re.match(r"\s*%(x|h|info) = buffer\.alloca", line):
                continue
            line = NAME.sub(lambda m: m[0] if m[0] in unchanged else f"{m[0]}__{which}", line)
            if which == "B":
                line = re.sub(r"(_tag__B = index\.constant )(\d+)", lambda m: f"{m[1]}{int(m[2]) + BANK_TAG}", line)
                line = re.sub(r"(%nx[ga]?\w*_a__B = index\.constant )(\d+)( : offset)", lambda m: f"{m[1]}{int(m[2]) + BANK_A_BYTES}{m[3]}", line)
                line = re.sub(r"(%nx[ga]?\w*_c__B = index\.constant )(\d+)( : offset)", lambda m: f"{m[1]}{int(m[2]) + BANK_C_BYTES}{m[3]}", line)
            renamed.append(line)
        return renamed

    full = fold(preamble)
    half = [line for line in full if not re.search(r"kernel\.launch @(g_token_info|g_embed)\[|= command\.parameter", line)]
    # Each bank builds its own list immediately after the input copies.
    full = [line for line in full if "kernel.launch @g_attention_fallback_list[" not in line]
    own = []
    for which in "AB":
        part = bank(half, which)
        part = [line for line in part if not re.match(rf"\s*%t__{which} = config\.get", line)]
        own += part
    starts = [line for line in own if line.lstrip().startswith("kernel.launch ")]
    own = [line for line in own if not line.lstrip().startswith("kernel.launch ")]
    own = prune_empty(own)
    # Each bank rounds up independently to 512 rows in BfpGemm. Give an
    # odd band to A so the NPU never runs two half-empty bands per layer.
    copies = [
        "  %bk_1024 = index.constant 1024 : index",
        "  %bk_512 = index.constant 512 : index",
        "  %bk_pairs = index.div %t, %bk_1024 : index",
    ]
    # Below the offload threshold preserve the original split. In
    # particular a 512-row step still needs two 256-row GPU banks.
    thresholds = set(re.findall(r"%nxl\d+_min = index.constant (\d+)", source))
    if len(thresholds) != 1:
        raise SystemExit("expected a common SwiGLU offload threshold from glm_patch.py")
    minimum = int(thresholds.pop())
    if minimum > 512 or least <= 512:
        copies += [
            "  %bk_small = index.mul %bk_pairs, %bk_512 : index",
            f"  %bk_min = index.constant {max(1, minimum)} : index",
            "  %bk_use = index.cmp uge, %bk_small, %bk_min : index",
            "  %bk_two = index.constant 2 : index",
            "  %bk_half = index.div %t, %bk_two : index",
            "  %t__B = scf.select %bk_use, %bk_small, %bk_half : index",
        ]
    else:
        copies.append("  %t__B = index.mul %bk_pairs, %bk_512 : index")
    copies.append("  %t__A = index.sub %t, %t__B : index")
    # B always has a multiple of 256 rows, including the equal split.
    after_copies = ["  %bk_zero = index.constant 0 : offset", "  %bk_256 = index.constant 256 : index"]
    for name, per_row in (("x", 26624), ("h", 26624), ("info", 16)):
        after_copies += [
            f"  %bk_{name}_row = index.constant {per_row} : offset",
            f"  %bk_{name}_size = index.scale %t__A, %bk_{name}_row : index, offset -> offset",
            f"  %bk_{name}_vecs = index.constant {per_row // 16} : index",
            f"  %bk_{name}_n = index.mul %t__B, %bk_{name}_vecs : index",
            f"  %bk_{name}_g = index.div %bk_{name}_n, %bk_256 : index",
            f"  kernel.launch @nxl_copy[%bk_{name}_g](%{name}, %bk_{name}_size, %{name}__B, %bk_zero) : [index](buffer, offset, buffer, offset)",
        ]

    segments = []
    for which in "AB":
        per_layer = []
        for text in layers:
            flat = bank(fold(text), which)
            cuts = [i for i, line in enumerate(flat) if "kernel.launch @nxl_wait[" in line]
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
            line = line.replace("@g_dfl_tap[%t__B]", "@nxl_dfl_tap[%t__B]").replace("%features)", "%features, %t__A)")
            order[i] = line.replace("(index, index, buffer, buffer)", "(index, index, buffer, buffer, index)")
            taps += 1
    if not taps:
        raise SystemExit("no capture launches for bank B")
    # Both rings precede the first wait. The completion word may already
    # contain the next doorbell, including that bank's own row count.
    rings = []
    waits = 0
    for i, line in enumerate(order):
        ring = re.search(r"@nxl_ring\[%\w+\]\((%\w+),", line)
        if ring:
            rings.append(ring[1])
        wait = re.search(r"@nxl_wait\[%\w+\]\((%\w+), (%\w+),", line)
        if wait:
            if waits >= len(rings) or rings[waits] != wait[1]:
                raise SystemExit("unexpected NPU ring/wait order")
            waits += 1
            if waits < len(rings):
                order[i] = line[:wait.start(2)] + rings[waits] + line[wait.end(2):]
    if waits != len(rings):
        raise SystemExit("unmatched NPU ring")

    back = ["  kernel.launch @nxl_copy[%bk_h_g](%h__B, %bk_zero, %h, %bk_h_size) : [index](buffer, offset, buffer, offset)"]
    main_part = prune(full, "\n".join(copies + own + after_copies + order + back + tail))
    new = [header.replace("@llm_advance(", f"@{ROOT_NAME}(")] + main_part + copies + own + after_copies + order + back + tail
    print(f"bank command: {len(new)} lines, {len(rings)} NPU jobs")
    return "\n".join(new) + "\n  command.return\n}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=pathlib.Path)
    ap.add_argument("--min", type=int, default=2048)
    args = ap.parse_args()
    program = args.package / "program"
    llm = program / "llm.loom"
    source = bound_partial_attention(llm.read_text())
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
