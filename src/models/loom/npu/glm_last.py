#!/usr/bin/env python3
"""Run the last layer's attention and FFN only for the block holding the span's last token.

Every token still writes its key/value cache. Applies in place to a package already
patched by glm_patch.py and glm_bank.py; the served output is unchanged.
"""

import argparse
import pathlib
import re


def add_band(s: str, pf: str) -> tuple[str, str]:
    decl = ""
    for which in ["pull", "push"]:
        name = "nxl_band_" + which
        args = "(%groups: index)"
        launch = "(%meta: buffer, %bank: index, %stride: offset, %a: buffer, %b: buffer, %dst: buffer)"
        decl += f"kernel.decl @{name}{args} launch{launch}\n"
        pf += f"""
kernel.def target(@nxl_wave32) @{name}{args} {{
  %c1 = index.constant 1 : index
  %size = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%size, %c1, %c1) : index
}} launch{launch} {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c512 = index.constant 512 : index
  %p = index.constant 16 : offset
  %packet = buffer.view %meta[%p] : buffer -> view<9xi32>
  %len = view.load %packet[0] : view<9xi32> -> i32
  %input = view.load %packet[4] : view<9xi32> -> i32
  %end = scalar.addi %len, %input : i32
  %end_b = scalar.assume %end [range(%end, 0, 8192)] : i32
  %end_i = index.cast %end_b : i32 to index
  %safe = index.max %end_i, %c1 : index
  %last = index.sub %safe, %c1 : index
  %band = index.div %last, %c512 : index
  %first = index.mul %band, %c512 : index
  %in_a = index.cmp ult, %first, %bank : index
  %drop = scf.select %in_a, %c0, %bank : index
  %row = index.sub %first, %drop : index
  %g = kernel.workgroup.id<x> : index
  %t = kernel.workitem.id<x> : index
  %item = index.madd %g, %c256, %t : index
  %off = index.scale %item, %p : index, offset -> offset
"""
        if which == "pull":
            pf += """  %buf = scf.select %in_a, %a, %b : buffer
  %base = index.scale %row, %stride : index, offset -> offset
  %at = index.add %base, %off : offset
  %sv = buffer.view %buf[%at] : buffer -> view<4xi32>
  %dv = buffer.view %dst[%off] : buffer -> view<4xi32>
"""
        else:
            pf += """  %base = index.scale %first, %stride : index, offset -> offset
  %at = index.add %base, %off : offset
  %sv = buffer.view %a[%off] : buffer -> view<4xi32>
  %dv = buffer.view %dst[%at] : buffer -> view<4xi32>
"""
        pf += """  %v = vector.load %sv[%c0] : view<4xi32> -> vector<4xi32>
  vector.store %v, %dv[%c0] : vector<4xi32>, view<4xi32>
  kernel.return
}
"""
    s = s.replace("kernel.decl @nxl_copy(", decl + "kernel.decl @nxl_copy(", 1)
    a = s.index(
        "  %outsel_on__A =",
        s.index("kernel.launch @g_qk_rope_store_lv[%t__A](%t__A, %layer_51__A"),
    )
    b = s.index("        kernel.launch @nxl_wait[%nxl50_on__B]", a)
    c = s.index(
        "  %outsel_on__B =",
        s.index("kernel.launch @g_qk_rope_store_lv[%t__B](%t__B, %layer_51__B", b),
    )
    d = s.index("    kernel.launch @g_row_scale_f16_live_lv[%t__B]", c)
    e = s.index("        kernel.launch @nxl_wait[%nxl51_on__A]", d)
    f = s.index("        kernel.launch @nxl_wait[%nxl51_on__B]", e)
    g = s.index("  kernel.launch @nxl_copy[%bk_h_g]", f)
    h = s.index("  %head = command.parameter", g)
    q = "  %band = index.constant 512 : index\n"
    for v, buf, sz in [
        ("x", "%x", 26624),
        ("o", "%o__A", 16384),
        ("info", "%info", 16),
    ]:
        q += f"""  %band_{v}_size = index.constant {512 * sz} : offset
  %band_{v}_stride = index.constant {sz} : offset
  %band_{v}_groups = index.constant {sz // 8} : index
  %band_{v} = buffer.alloca<global> align(256) %band_{v}_size : buffer
  kernel.launch @nxl_band_pull[%band_{v}_groups](%metadata, %t__A, %band_{v}_stride, {buf}, %{v}__B, %band_{v}) : [index](buffer, index, offset, buffer, buffer, buffer)
"""
    z = (
        (s[d:e] + s[f:g])
        .replace("%tp__B", "%band")
        .replace("%t__B", "%band")
        .replace("%x__B", "%band_x")
        .replace("%o__B", "%band_o")
        .replace("%info__B", "%band_info")
    )
    q += (
        z
        + """  kernel.launch @nxl_band_push[%band_x_groups](%metadata, %t__A, %band_x_stride, %h__B, %h__B, %h) : [index](buffer, index, offset, buffer, buffer, buffer)
"""
    )
    s = s[:a] + s[b:c].replace("%nxl51_door__A", "%nxl50_door__B") + q + s[h:]
    return s, pf


def skip_queries(s: str) -> str:
    n = "g_qk_rope_store_lv"
    a = s.index('kernel.def export("' + n + '")')
    b = s.index("  kernel.return\n}", a) + len("  kernel.return\n}")
    k = (
        s[a:b]
        .replace(n, "nxl_kv_store")
        .replace(
            "  scf.for %head = [%wave to %call",
            "  %kv_wave = index.add %wave, %cqh : index\n  scf.for %head = [%kv_wave to %call",
        )
    )
    assert "%kv_wave" in k and "%cqh = index.constant 32" in k
    s = s[:a] + k + "\n\n" + s[a:]
    for w in "AB":
        pos = s.index(
            f"        kernel.launch @g_gemm_q4_k_store_m256_cat4_xh_or2[%tp__{w}, %ncatn_51__{w}]"
        )
        end = s.index("\n", pos)
        old = s[pos:end]
        new = (
            old.replace("%ncatn_51__" + w, "%kv512__" + w)
            .replace(
                "%wq_51, %q__" + w + ", %wg_51, %gate__" + w,
                f"%wk_51, %k__{w}, %wv_51, %v__{w}",
            )
            .replace("15335424", "958464")
        )
        for num, cut in [(1, 256), (2, 512), (3, 512)]:
            new = new.replace(f"%ncatn_51_{num}__{w}", f"%kv{cut}__{w}")
        new = (
            f"        %kv256__{w} = index.constant 256 : index\n        %kv512__{w} = index.constant 512 : index\n"
            + new
        )
        a = s.index("    kernel.launch @g_qk_rope_store_lv", end)
        b = s.index("\n", a)
        c = s.index("\n", s.index("    kernel.launch @g16_attention_combine_listed", b))
        rope = s[a:b]
        att = s[b + 1 : c]
        s = s[:pos] + new + s[end:a] + rope.replace(n, "nxl_kv_store") + s[c:]
    fallback = re.search("    kernel.launch @g_attention_fallback_list\\[%t__B.*", s)[0]
    a = s.index("  %band_o_size =")
    b = s.index("  %band_info_size =", a)
    s = s[:a] + s[b:]
    a = s.index("    kernel.launch @g_row_scale_f16_live_lv[%band]")
    q = ""
    for v, sz in [("h16", 13312), ("s_h", 8)]:
        q += f"""  %band_{v}_size = index.constant {512 * sz} : offset
  %band_{v}_stride = index.constant {sz} : offset
  %band_{v}_groups = index.constant {sz // 8} : index
  %band_{v} = buffer.alloca<global> align(256) %band_{v}_size : buffer
  kernel.launch @nxl_band_pull[%band_{v}_groups](%metadata, %t__A, %band_{v}_stride, %{v}__A, %{v}__B, %band_{v}) : [index](buffer, index, offset, buffer, buffer, buffer)
"""
    q += (
        ("\n".join([old, rope, fallback, att]) + "\n")
        .replace("%tp__B", "%band")
        .replace("%t__B", "%band")
        .replace("%info__B", "%band_info")
        .replace("%h16__B", "%band_h16")
        .replace("%s_h__B", "%band_s_h")
    )
    q = "".join(
        re.findall(r"^ +%ncatn_51\w*__B = index.constant .*\n", s, re.M)
    ).replace("%ncatn_51", "%band_cat") + q.replace("%ncatn_51", "%band_cat")
    s = s[:a] + q + s[a:].replace("%band_o,", "%o__B,")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("package", type=pathlib.Path)
    program = ap.parse_args().package / "program"
    llm, pf = program / "llm.loom", program / "glm_pf.loom"
    if "nxl_band_pull" in llm.read_text():
        raise SystemExit("already applied")
    text, kernels = add_band(llm.read_text(), pf.read_text())
    llm.write_text(skip_queries(text))
    pf.write_text(kernels)


if __name__ == "__main__":
    main()
