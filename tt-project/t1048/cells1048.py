"""t1048: the hand-off's `cells` record, from the result folder's judge.json and turbo6-sol/t6.json.
Prints the JSON; --out FILE also writes it. Each spec cell is a list of two rows (Sol, dense), every row names its attention."""
import json
import sys
from pathlib import Path

DEST = Path("/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches")
KEYS = ("shimmer", "shimmer_p90", "spike_height", "between", "detail")
EXPORT = "/v1 path, x264 ultrafast crf 20, no sharpen"


def row(file, arm, a, chili):
    t = a.get("times") or {}
    r = {"file": file, "arm": arm, "attention": "dense (all 8 forwards)" if arm.endswith("dense") else "Sol (3 dense forwards, then 5 sparse)",
         "forwards": 8, "export": EXPORT, "clips": a["n"], **{k: (None if a.get(k) is None else round(a[k], 4)) for k in KEYS},
         "clip_s": t.get("clip_s") if isinstance(t, dict) else None, "chili_worst_tenth": round(chili["shimmer_p90"], 4), "chili_spike_height": round(chili["spike_height"], 4)}
    for name in ("vs_base", "vs_dense"):
        v = a.get(name)
        if v:
            r[name] = {k: (v[k] and {x: (round(v[k][x], 4) if isinstance(v[k][x], float) else v[k][x]) for x in ("verdict", "closed_pct", "diff") if x in v[k]}) for k in ("shimmer_p90", "spike_height")}
            r[name]["softer"] = v.get("softer")
    if a.get("bg"):
        r["background"] = {k: a["bg"].get(k) for k in ("n", "outside", "not_valid", "ratio_own_median")}
    return r


def main():
    j = json.loads((DEST / "judge.json").read_text())
    cells = {}
    for file, f in j["files"].items():
        for arm, a in f["arms"].items():
            if arm.endswith("-sol"):
                cell = f"{file}-{arm[:-4]}"
                d = f["arms"].get(arm[:-4] + "-dense")
                cells[cell] = [row(file, arm, a, f["chili"])] + ([row(file, arm[:-4] + "-dense", d, f["chili"])] if d else [])
    t6 = DEST / "turbo6-sol" / "t6.json"
    if t6.exists():
        cells.update(json.loads(t6.read_text()).get("cells", {}))
    out = json.dumps(cells, indent=1)
    if "--out" in sys.argv:
        p = Path(sys.argv[sys.argv.index("--out") + 1])
        tmp = p.with_name("." + p.name + ".tmp")
        tmp.write_text(out + "\n")
        tmp.rename(p)
    print(sorted(cells), len(out))
    return cells


if __name__ == "__main__":
    main()
