"""t1048: rebuild cells.json (cells1048.py) and merge the exact-split cells of split.json into it.
  python -I mergecells1048.py   (prints the cell names)"""
import json
from pathlib import Path

import cells1048

HERE = Path(__file__).resolve().parent
SPLIT = cells1048.DEST / "exact-split" / "split.json"
CONFIRM = cells1048.DEST / "qkv-confirm" / "confirm.json"


def r4(x):
    return None if x is None else round(x, 4)


def confirm_cell(r):
    """One QKV confirm cell of confirm.json (confirm1048.py) in the short form of the other cells."""
    v, s = r.get("vs_shimmer_p90") or {}, r.get("vs_spike_height") or {}
    t = (r.get("times") or {}).get("arm") or {}
    n = r.get("N") or {}
    return {"state": r["state"], "attention": r["attention"], "switches": ["qkv"], "file": r["file"], "forwards": r["forwards"], "export": r["export"],
            "pairs": r["pairs"], "planned": r["planned"], "worst_tenth_control": r4(v.get("control")), "worst_tenth": r4(v.get("arm")),
            "spike_height_control": r4(s.get("control")), "spike_height": r4(s.get("arm")), "seed_spread": [r4(n.get("shimmer_p90")), r4(n.get("spike_height"))],
            "lower_of_pairs": v.get("lower"), "verdict": r.get("verdict"), "verdict_spike_height": s.get("verdict"), "consistent_small": v.get("consistent_small"),
            "passes": r.get("passes"), "clip_s": t.get("clip_s"), "added_s": r.get("added_s"), "over_target_s": t.get("over_target_s"),
            "at_chili": r.get("at_chili"), "softer": r.get("softer"), "bg_outside": r.get("bg_outside")}


def main():
    c = cells1048.main()
    if SPLIT.exists():
        for k, v in json.loads(SPLIT.read_text())["cells"].items():
            v = dict(v)
            v.setdefault("export", cells1048.EXPORT)
            v.setdefault("file", "Mystic 0.25" if k == "split-subset-mystic" else "10Eros-Max v1.0 Turbo")
            v.setdefault("forwards", 8)
            c[k] = v
    if CONFIRM.exists():
        for k, r in json.loads(CONFIRM.read_text())["cells"].items():
            c[k] = confirm_cell(r)
    p = HERE / "cells.json"
    tmp = p.with_name(".cells.json.tmp")
    tmp.write_text(json.dumps(c, indent=1) + "\n")
    tmp.rename(p)
    print(sorted(c), len(c))


if __name__ == "__main__":
    main()
