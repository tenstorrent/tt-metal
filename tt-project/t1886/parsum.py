# t1886: one line per length from the par.jsonl of sides par (split on) and par0 (split off), and, when both par.pt are
# there, the device mean of the two sides against each other. Usage: parsum.py <folder with par/ and par0/>
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])
pts = {}
for side in ("par", "par0"):
    f = root / side / "par.jsonl"
    if not f.exists():
        continue
    rows = [json.loads(line) for line in open(f)]
    load = next(r for r in rows if r["kind"] == "load")
    print(side, {k: load[k] for k in ("sha", "t_factor", "audio_t_shard", "pad_samples", "pad_policy", "programs", "mesh")})
    b = {r["case"]: r for r in rows if r["kind"] == "B"}
    for r in (r for r in rows if r["kind"] == "A"):
        m, t, lg, p = r["mean_A_R"]["all"], r["mean_A_R"]["last16"], r["logs_A_R"]["all"], r["packed_rows_A_R"]
        line = (f"  {r['case']:>11} hops {r['hops']:>3} {r['shape']} {r['dtype']} ref[{m['ref_min']:.3f},{m['ref_max']:.3f}] rms {m['ref_rms']:.4f}"
                f" | A-R mean max {m['max_abs']:.5f} rel {m['rel_rmse']:.5f} pcc {m.get('pcc')} last16 max {t['max_abs']:.5f} rel {t['rel_rmse']:.5f}"
                f" stereo {r['mean_A_R']['stereo_max_abs']} | logs max {lg['max_abs']:.5f} rel {lg['rel_rmse']:.5f}"
                f" | rows {p['shape']} {p['dtype']} max {p['max_abs']:.5f} rel {p['rel_rmse']:.5f}"
                f" | programs {r['programs_before']}->{r['programs_after']} masks {r['masks_before']}/{r['masks_at_release']}/{r['masks_after']} {r['encode_s']} s")
        q = b.get(r["case"])
        if q and "error" in q:
            line += f" | B error {q['error'][:80]}"
        elif q:
            line += (f" | B-R max {q['mean_B_R']['all']['max_abs']:.5f} rel {q['mean_B_R']['all']['rel_rmse']:.5f}"
                     f" A-B equal {q['mean_A_B']['all']['equal']} max {q['mean_A_B']['all']['max_abs']:.6f} programs {q['programs_before']}->{q['programs_after']}")
        print(line)
    if (root / side / "par.pt").exists():
        pts[side] = torch.load(root / side / "par.pt")
if len(pts) == 2:
    for name in pts["par"]:
        a, c = pts["par"][name]["a_mean"].double(), pts["par0"][name]["a_mean"].double()
        ra, rc = pts["par"][name]["rows_a"].double(), pts["par0"][name]["rows_a"].double()
        print(f"  split on - split off {name:>11}: mean equal {bool(torch.equal(a, c))} max {(a - c).abs().max().item():.6f}"
              f" | rows equal {bool(torch.equal(ra, rc))} max {(ra - rc).abs().max().item():.6f}"
              f" | same input {bool(torch.equal(pts['par'][name]['x'], pts['par0'][name]['x']))}")
