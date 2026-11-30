#!/usr/bin/env python3
"""cellnote.py <model>-<math>-<arm>: the `result:` note text of one cell from meas/table.json (both seeds, lossless)."""
import json
import sys
from pathlib import Path

MEAS = Path("/home/smarton/fasth3/data/t1059/meas")
OUT = "/home/smarton/fasth3/data/t1059/out/8f79ff9811f4-"
CELL = {"hf-served-default": "hyperflow-default", "hf-exact-dense": "hyperflow-dense-exact", "lx-served-default": "lightx2v-default", "lx-exact-dense": "lightx2v-dense-exact"}


def main():
    key = sys.argv[1]
    rows = [r for r in json.loads((MEAS / "table.json").read_text()) if r["name"].startswith(key + "-") and r["export"] == "lossless"]
    parts = []
    for r in sorted(rows, key=lambda r: r["name"]):
        seed = r["name"].rsplit("-s", 1)[-1]
        parts.append(
            f"seed {seed}: tex_ratio {r['tex_ratio']:.3f}; bandnoise fur {r['fur_F']:.2f} / {r['fur_A']:.2f}, whole frame {r['whole_F']:.2f} / {r['whole_A']:.2f}; by the rule '{r['class']}'; clip {r['clip']}"
        )
    model = key.split("-")[0]
    label = f"{model}-{'default' if key.split('-')[1] == 'served' else 'exact'}"
    absent = bool(rows) and min(r["fur_F"] for r in rows if r["name"].endswith("s42")) <= 2.13
    print(
        f"result: {'ABSENT ' if absent else ''}{CELL.get(key, key)} (lossless export, 128x128 fur window) "
        + " | ".join(parts)
        + f" | sheets {MEAS}/sheets/{model}-s42-fur.png, {model}-s42-edge.png, {model}-s43-fur.png, {model}-s43-edge.png; /v1 and crf 17 files beside the lossless ones under {OUT}{label}/"
        + " | beside: Chili 0.447; 2.13 / 3.27; 1.90 / 3.47 and our Mystic 8 dense 0.470; 3.62 / 5.68; 2.26 / 3.94"
    )


if __name__ == "__main__":
    main()
