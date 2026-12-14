#!/usr/bin/env python3
"""Prepare an installed Loom Qwen4 package for Gufo's sidecar.

Adds the 512k presets (8192-token chunks; the packaged 128k/256k/512k presets
use 16384-token chunks, which the NPU exchange does not fit) and moves the NPU
exchange base constant baked into the GPU programs to the 512k value.
Run it once on a freshly installed package; it is idempotent.
"""
import argparse
import json
import pathlib
import sys

BASE = "vision-mtp-32k"
PRESETS = {
    "vision-mtp-256k-pf8k": {"context_capacity": 262144, "draft_depth": 0},
    "vision-mtp-512k-pf8k": {"context_capacity": 524288, "draft_depth": 0},
    "vision-mtp-512k-d7-pf8k": {"context_capacity": 524288, "draft_depth": 7},
}
PROGRAMS = ("program/qsa_attention.loom", "program/dispatch/projection.loom")
KNOWN_BASES = ("972398592", "5858107392", "11441774592")
TARGET_BASE = "11441774592"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("package", type=pathlib.Path, help="package directory (contains model.json)")
    args = ap.parse_args()
    root = args.package

    model_path = root / "model.json"
    model = json.loads(model_path.read_text())
    presets = model["presets"]
    if BASE not in presets:
        print(f"preset {BASE} not found in {model_path}", file=sys.stderr)
        return 1
    for name, execution in PRESETS.items():
        preset = json.loads(json.dumps(presets[BASE]))
        preset["execution"].update(execution)
        presets[name] = preset
    model_path.write_text(json.dumps(model, indent=2) + "\n")

    for rel in PROGRAMS:
        path = root / rel
        text = path.read_text()
        found = [b for b in KNOWN_BASES if b in text]
        if not found:
            print(f"{rel}: no known exchange base constant", file=sys.stderr)
            return 1
        for b in found:
            text = text.replace(b, TARGET_BASE)
        path.write_text(text)
    print(f"presets added: {', '.join(PRESETS)}; exchange base {TARGET_BASE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
