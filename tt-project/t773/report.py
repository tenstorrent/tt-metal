#!/usr/bin/env python3
"""t773: pre-pass share of the Sol step from the time-<frames> jobs. Prints a table; with --gate writes gate.json
(go_on = the whole pre-pass costs at least 2% of the step at either length) for chain773.sh."""
import json
import statistics
import sys
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t773")
out = {}
for frames in (243, 158):
    f = R / f"out_time-{frames}" / "result.json"
    if not f.exists():
        print(f"f{frames}: no result.json")
        continue
    r = json.loads(f.read_text())
    layers, gens = r["layers"], r["gens"]
    by = {}
    for g in gens:
        by.setdefault(g["mode"], []).append(g)
    if "sol" not in by:
        print(f"f{frames}: no timed sol gen")
        continue
    sol = statistics.median(g["ms_per_step"] for g in by["sol"])
    md5 = by["sol"][0]["md5_video"]
    print(f"f{frames}: trace_denoise={r.get('trace_denoise')} cold gen {r['cold']['wall_s']} s, dumps {r.get('dump_s')}, "
          f"stopped_before={r.get('stopped_before')} held_error={r.get('held_error')}")
    row = {"sol_ms_per_step": sol}
    for mode, gs in by.items():
        ms = [g["ms_per_step"] for g in gs]
        med = statistics.median(ms)
        d = med - sol
        same = all(g["md5_video"] == md5 for g in gs)
        c = gs[0]["counts"]
        print(f"  {mode:9s} ms/step {ms} median {med:.0f}  delta {d:+.0f} ms/step = {d / layers:+.2f} ms/call = "
              f"{100 * d / sol:+.1f}% of the sol step | wall {[g['wall_s'] for g in gs]} | same md5 as sol: {same} | "
              f"psnr {[g.get('psnr_vs_first_db') for g in gs]} | calls pool {c.get('_run_pool')} gather {c.get('_gather')} "
              f"route {c.get('_run_route')} sparse {c.get('sparse_ring_sdpa')}")
        row[mode] = {"ms_per_step": ms, "median": med, "delta_ms": d, "share_pct": round(100 * d / sol, 2), "same_md5": same}
    # eager, synced stage times of the cold gen, steps 1.. (step 0 pays the one-time builds)
    for label, per_fwd in (("_run_pool", 1), ("_gather", 2), ("_run_route", 1), ("sparse_ring_sdpa", 1)):
        v = r.get("diag_calls_ms", {}).get(label, [])[layers * per_fwd:]
        if v:
            print(f"  synced {label:17s} n {len(v)} median {statistics.median(v):.2f} ms  mean {statistics.fmean(v):.2f}  "
                  f"p90 {sorted(v)[int(0.9 * len(v))]:.2f}")
            row["synced_" + label] = round(statistics.median(v), 3)
    out[str(frames)] = row
# det-158: dense, sol and hostdelay (0.6 ms of host busy-wait per attention call) gens of one prompt and seed
f = R / "out_det-158" / "result.json"
if f.exists():
    r = json.loads(f.read_text())
    print(f"det-158: cold gen {r['cold']['wall_s']} s, stopped_before={r.get('stopped_before')}")
    for g in r["gens"]:
        print(f"  {g['mode']:9s} ms/step {g['ms_per_step']}  wall {g['wall_s']} s  md5 {g['md5_video'][:8]}  "
              f"same as previous {g['mode']} gen: {g.get('same_as_prev_same_mode')}  psnr vs it "
              f"{g.get('psnr_vs_prev_same_mode_db')} dB  psnr vs dense {g.get('psnr_vs_dense_db')} dB  "
              f"psnr vs cold sol gen {g.get('psnr_vs_first_db')} dB")
shares = [v["pre2x"]["share_pct"] for v in out.values() if "pre2x" in v]
gate = {"shares_pct": shares, "go_on": bool(shares) and max(shares) >= 2.0, "detail": out}
print("gate:", json.dumps({k: gate[k] for k in ("shares_pct", "go_on")}))
if "--gate" in sys.argv:
    (R / "gate.json").write_text(json.dumps(gate, indent=1))
