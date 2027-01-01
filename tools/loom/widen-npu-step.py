#!/usr/bin/env python3
"""Let the NPU's z projection take prefill steps of 16,384 tokens (usage: widen-npu-step.py <package dir> <npu.manifest>).

Moves its rows to a larger area of the exchange and adds the 16k-step presets.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1])
MANIFEST = pathlib.Path(sys.argv[2])
INPUT, OUTPUT = ("670044160", "1560281088"), ("688918528", "1610612736")


def sub(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"{old!r}: found {text.count(old)} times")
    return text.replace(old, new)


path = ROOT / "program/kernel/gdn_beta_alpha_q8.loom"
text = path.read_text()
for name, edits in {
    "enc_zw": (("%abytes = index.constant 18874368", "%abytes = index.constant 37748736"),
               (f"index.constant {INPUT[0]}", f"index.constant {INPUT[1]}")),
    "dec_zw": (("%c_total = index.constant 42467328", "%c_total = index.constant 84934656"),
               (f"index.constant {OUTPUT[0]}", f"index.constant {OUTPUT[1]}")),
}.items():
    start = text.index(f"@npu_{name}(%")
    end = text.index("\n}\n", start)
    body = text[start:end]
    for old, new in (("%limit = index.constant 64 ", "%limit = index.constant 128 "),
                     ("%last_tile = index.constant 63 ", "%last_tile = index.constant 127 "), *edits):
        body = sub(body, old, new)
    text = text[:start] + body + text[end:]
path.write_text(text)

manifest = MANIFEST.read_text()
group = re.search(r"^group 1 .*\n(?:bind .*\n){3}", manifest, re.M)
if not group:
    raise SystemExit("manifest has no group 1")
moved = sub(sub(group[0], f"bind {INPUT[0]} ", f"bind {INPUT[1]} "), f"bind {OUTPUT[0]} ", f"bind {OUTPUT[1]} ")
MANIFEST.write_text(manifest.replace(group[0], moved))

model_path = ROOT / "model.json"
model = json.loads(model_path.read_text())
for name, preset in list(model["presets"].items()):
    if name.endswith("-pf8k"):
        wide = json.loads(json.dumps(preset))
        wide["execution"]["prefill_capacity"] = 16384
        model["presets"][name.removesuffix("-pf8k") + "-pf16k"] = wide
model_path.write_text(json.dumps(model, indent=2) + "\n")
