#!/usr/bin/env python3
"""Cap the unsplit nc_verify command's NPU rows: nc_patch_gdn_small.py PACKAGE --tiles N."""
import argparse
import os
import pathlib
import re

ap = argparse.ArgumentParser()
ap.add_argument("package", type=pathlib.Path)
ap.add_argument("--tiles", required=True, type=int)
args = ap.parse_args()
os.environ["NXG_TILES"] = str(args.tiles)
import nc_patch_gdn as g

rows = args.tiles * 128
prog = args.package / "program"
verify_path = prog / "nc_verify.loom"
verify = verify_path.read_text()
start = verify.index("command.def public @nc_verify() launch(")
end = verify.index("\n  command.return", start)
body = verify[start:end]


def sub(text: str, pattern: str, new: str, count: int) -> str:
    text, n = re.subn(pattern, new, text, flags=re.M)
    if n != count:
        raise SystemExit(f"{pattern}: {n} != {count}")
    return text


body = sub(body, r"(%nxg\d+_npu = index\.constant )\d+( : index)", rf"\g<1>{rows}\2", 32)
body = sub(body, r"(%nxg\d+_cap = index\.constant )\d+( : offset)", rf"\g<1>{rows}\2", 32)
body = sub(body, rf"kernel\.launch @{g.PART}\[", f"kernel.launch @{g.PART}_s[", 32)
verify = verify[:start] + body + verify[end:]
decl = next(line for line in verify.split("\n") if line.startswith(f"kernel.decl @{g.PART}("))
verify = g.replace_once(verify, decl + "\n", decl + "\n" + decl.replace(g.PART, g.PART + "_s") + "\n")
if os.environ.get("LOOM_NPU_SIDE"):
    verify = re.sub(r"(kernel\.launch @nxg_[^\n]*?)%arena\b", r"\1%orig_epoch", verify)
g.write(args.package, verify_path, verify)

wmma_path = prog / "kernel" / "nc_linear_wmma.loom"
wmma = wmma_path.read_text()
part = g.part_kernel(wmma.split(f"kernel.def target(@nc_wmma_gfx11) @{g.PART}(")[0])
part = part.replace("@nxg_map(", "@nxg_map_s(").replace(f"@{g.PART}(", f"@{g.PART}_s(")
g.write(args.package, wmma_path, wmma + "\n" + part)
