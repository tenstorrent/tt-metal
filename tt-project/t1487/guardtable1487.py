"""The guard read of form prb: lines G-a to G-e of RULE.txt per clip, from the rows guard1487.sh writes.

python -I guardtable1487.py            prints one block per clip and a verdict line per group
"""
import json
import os
import pathlib
import sys

import numpy as np

X = pathlib.Path(os.environ.get("GUARD_X", "/home/smarton/fasth3/private/erosmax-colour/t1487"))
X1482 = pathlib.Path("/home/smarton/fasth3/private/erosmax-colour/t1482/rows")
CF = ("2", "4", "8", "24", "48", "120")
LF = ("0",) + CF
GROUPS = {
    "G1": [("ex2", f"v1tp-ex2s-10-f8-2p-s{s}") for s in (44, 42, 43)],
    "G2": [("ex2", "v1te-ex2s-10-f8-2p-s44")],
    "G3": [("ex1", "v1tf-ex1s-10-f8-2p-s44")],
    "S1": [("fat-s44", "srv-fat-10-f8r3-2p-s44")],
    "S2": [(f"mot-s{s}", f"srv-mot-10-f8-2p-s{s}") for s in (44, 42, 43)],
}
HEDGEHOG = [f"v1th-ex4s-10-f8-2p-s{s}" for s in (44, 42, 43)]


def copies(d, lim=0.5):
    out = []
    for i, v in enumerate(d):
        nb = [d[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(d)]
        med = float(np.median(nb))
        if med >= 2.0 and v < lim * med:
            out.append(i + 1)
    return out


def rows_json(scene, name, tag):
    return json.loads((X / scene / "rows" / f"{name}-{tag}.json").read_text())


def clip_lines(scene, name):
    cur = json.loads((X / scene / "ramp" / f"{name}.json").read_text())
    a = rows_json(scene, name, "a0")
    head = f"{name}: g_8 {cur['g8']:.4f}"
    ca = [a["C1_f0"]["chroma"][k] for k in CF]
    if not cur["trimmed"]:
        print(f"{head} NO TRIM (frames as served byte for byte): G-a to G-d hold by identity")
        print("  colour/own frame 0 at 2 4 8 24 48 120, as served: " + " ".join(f"{v:.3f}" for v in ca))
        return True
    p = rows_json(scene, name, "prb")
    cp = [p["C1_f0"]["chroma"][k] for k in CF]
    ga = [abs(y - 1) <= abs(x - 1) + 0.005 for x, y in zip(ca, cp)]
    fl = {
        "sign": (a["C4"]["sign"], p["C4"]["sign"]),
        "leaves": (a["C4"]["leaves"], p["C4"]["leaves"]),
        "frame": (float(np.mean(a["motion"]["mad"])), float(np.mean(p["motion"]["mad"]))),
    }
    gb = {k: y <= 1.03 * x for k, (x, y) in fl.items()}
    dl = [p["C2"][k] - a["C2"][k] for k in LF]
    gc = max(abs(v) for v in dl) <= 0.05
    na, npb = copies(a["motion"]["mad"]), copies(p["motion"]["mad"])
    gd = not set(npb) - set(na)
    ok = all(ga) and all(gb.values()) and gc and gd
    print(f"{head} trim: {'HOLDS' if ok else 'MISS'}")
    print("  G-a colour/own frame 0 at 2 4 8 24 48 120: as served " + " ".join(f"{v:.3f}" for v in ca))
    print(
        "      with prb "
        + " ".join(f"{v:.3f}" for v in cp)
        + "  "
        + ("ok" if all(ga) else f"MISS at {[k for k, g in zip(CF, ga) if not g]}")
    )
    print(
        "  G-b flicker "
        + "; ".join(f"{k} {x:.4f} -> {y:.4f} ({(y / x - 1) * 100:+.1f} %)" for k, (x, y) in fl.items())
        + "  "
        + ("ok" if all(gb.values()) else "MISS")
    )
    print(f"  G-c luma moved by at most {max(abs(v) for v in dl):.3f} grey level  " + ("ok" if gc else "MISS"))
    print(f"  G-d near-copy frames: as served {na}, prb {npb}  " + ("ok" if gd else "MISS"))
    return ok


def hedgehog(name):
    cur = json.loads((X / "ex4" / "ramp" / f"{name}.json").read_text())
    p = rows_json("ex4", name, "prb")
    old = json.loads((X1482 / f"{name}-pr.json").read_text())
    same = p["export_sha256"] == old["export_sha256"]
    inside = cur["trimmed"]
    print(
        f"{name}: g_8 {cur['g8']:.4f} {'inside' if inside else 'OUTSIDE'} the bound; prb export "
        f"{'equals' if same else 'DIFFERS from'} task 1482's pr export ({p['export_sha256'][:12]} / {old['export_sha256'][:12]})"
    )
    print("  colour/own frame 0 at 2 4 8 24 48 120 with prb: " + " ".join(f"{p['C1_f0']['chroma'][k]:.3f}" for k in CF))
    return same and inside


def main():
    res = {}
    for g, clips in GROUPS.items():
        print(f"== {g}")
        res[g] = all([clip_lines(s, n) for s, n in clips])
    print("== G-e hedgehog")
    res["G-e"] = all([hedgehog(n) for n in HEDGEHOG])
    print("== other shapes of the hedgehog (no pass line)")
    for f in sorted((X / "shapes").glob("*.json")):
        d = json.loads(f.read_text())
        print(
            f"{d['name']} {d['size']} {d['frames']} frames: g_8 {d['g8']:.4f} {'trim' if d['trimmed'] else 'NO TRIM'}; "
            f"decoded chroma/own frame 0 at 1 2 4 8 24 48 120: as served {' '.join(f'{float(v):.3f}' for v in d['a0_chroma_f0'].values())}"
            f" | prb {' '.join(f'{float(v):.3f}' for v in d['prb_chroma_f0'].values())}"
        )
    print("== verdict " + " ".join(f"{k}:{'holds' if v else 'MISS'}" for k, v in res.items()))
    build = all(res[k] for k in ("G1", "G2", "G3", "G-e"))
    print("BUILD " + ("starts" if build else "does not start"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
