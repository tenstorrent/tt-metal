"""cmp1859.py OUT: rows of the Flash bf16 bisect (task 1859). OUT/<arm>/forward00.pt, forward01.pt and
onref-forward01.pt against OUT/ref (the fp32 run). rel = |a - b| / |b|, pcc over all elements, in float64."""
import json
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1])
ref = out / "ref"


def st(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    ac, bc = a - a.mean(), b - b.mean()
    return {"rel": float((a - b).norm() / b.norm()), "pcc": float((ac * bc).sum() / (ac.norm() * bc.norm()))}


def cell(arm_file, ref_file):
    if not (arm_file.exists() and ref_file.exists()):
        return None
    a, b = torch.load(arm_file), torch.load(ref_file)
    same_t = a["timestep"] is None or torch.equal(a["timestep"], b["timestep"])
    return {"v": st(a["v"], b["v"]), "va": st(a["va"], b["va"]), "x_in": st(a["x"], b["x"])["rel"],
            "xa_in": st(a["xa"], b["xa"])["rel"], "same_t": bool(same_t), "seconds": round(float(a["seconds"]), 1),
            "bit_equal": bool(torch.equal(a["v"], b["v"]) and torch.equal(a["va"], b["va"]))}


rows = {}
for d in sorted(p for p in out.iterdir() if p.is_dir() and p.name != "ref"):
    row = {"arm": d.name, "f1": cell(d / "forward00.pt", ref / "forward00.pt"),
           "f2own": cell(d / "forward01.pt", ref / "forward01.pt"),
           "f2ref": cell(d / "onref-forward01.pt", ref / "forward01.pt")}
    rows[d.name] = row
    print("ROW " + json.dumps(row))
if (ref / "forward00.pt").exists():
    r0 = torch.load(ref / "forward00.pt")
    print("REF " + json.dumps({"x": list(r0["x"].shape), "xa": list(r0["xa"].shape), "seconds": [
        round(float(torch.load(f)["seconds"]), 1) for f in sorted(ref.glob("forward0?.pt"))]}))


def pct(c, key="v"):
    return "-" if c is None else f"{100 * c[key]['rel']:.3f} % ({c[key]['pcc']:.5f})"


order = sorted(rows.values(), key=lambda r: -(r["f2own"]["v"]["rel"] if r["f2own"] else -1))
print("MD | arm | f1 video | f2 own video | f2 on fp32 input video | f1 audio | f2 own audio | f2 on fp32 input audio | f2 input off | s per forward |")
print("MD |---|---|---|---|---|---|---|---|---|")
for r in order:
    x = "-" if r["f2own"] is None else f"{100 * r['f2own']['x_in']:.4f} %"
    s = "-" if r["f1"] is None else str(r["f1"]["seconds"])
    print(f"MD | {r['arm']} | {pct(r['f1'])} | {pct(r['f2own'])} | {pct(r['f2ref'])} | {pct(r['f1'], 'va')} | "
          f"{pct(r['f2own'], 'va')} | {pct(r['f2ref'], 'va')} | {x} | {s} |")
for key in ("f1", "f2own", "f2ref"):
    have = [g for g in ("n", "a", "f", "c", "r") if g in rows and rows[g][key]]
    if have:
        e = [rows[g][key]["v"]["rel"] for g in have]
        print("SUM " + json.dumps({"at": key, "groups": have, "sum": sum(e), "root_sum_squares": sum(x * x for x in e) ** 0.5,
                                   "ctl": rows["ctl"][key]["v"]["rel"] if "ctl" in rows and rows["ctl"][key] else None,
                                   "nafcr": rows["nafcr"][key]["v"]["rel"] if "nafcr" in rows and rows["nafcr"][key] else None}))
print(f"CMP_DONE {len(rows)} arms")
