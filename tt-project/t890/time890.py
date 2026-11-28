"""t890: the arms' times from results.jsonl: ms a step, whole clip in parts that sum to it, host time of the pre-pass
call and of the sparse op's dispatch, the synced stage times, the md5 of the frames across arms, and each bucket
beside its A/B through fasth3-reconcile.

Steady clips only (fasth3_ab.steady: kind timed, not an arm's first clip, not a process's first two). A forward is a
denoise step; "later forwards" are forwards 2 to 8 of a clip (the first carries the stage's set-up).
Writes /home/smarton/fasth3/data/t890/time890.json and prints the tables.
Usage: time890.py
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells890 as C  # noqa: E402
import fasth3_ab  # noqa: E402

RECONCILE = HERE.parent / "harness" / "bin" / "fasth3-reconcile"
CALLS = 50  # sparse calls a forward (one per layer)
ORDER = ("sol", "held", "hostdelay", "pre2x", "heldpre", "dense")
T773 = dict(sol=1414.0, held=1414.0, pre2x=1444.5)  # ms a step, blx04 job 696 (older code, other weights and tau)
med, mean = statistics.median, statistics.mean


def later_calls(r, label):
    """The host ms of the calls of forwards 2 to 8 (a held arm's first forward is the only one that routes)."""
    v = (r.get("host_ms") or {}).get(label) or []
    return v[len(v) // 8:] if len(v) >= 8 else []


def arm_row(rs):
    parts = [dict(fasth3_ab.split(r), clip=r["wall_s"]) for r in rs]
    avg = {k: mean(p[k] for p in parts) for k in parts[0]}
    clip = avg.pop("clip")
    per_clip = [med(ls) for r in rs for _, ls in fasth3_ab.stage_forwards(r)]
    later = sum((ls for r in rs for _, ls in fasth3_ab.stage_forwards(r)), [])
    row = dict(
        clips=len(rs), seeds=[r["seed"] for r in rs], jobs=sorted({str(r.get("job")) for r in rs}),
        step_ms=1000 * med(later), step_ms_mean=1000 * mean(later), step_ms_min=1000 * min(later), step_ms_max=1000 * max(later),
        step_ms_per_clip=[round(1000 * v, 1) for v in per_clip],
        first_step_s=mean(r["step_end_s"][0] for r in rs), clip=clip, clip_min=min(p["clip"] for p in parts),
        clip_max=max(p["clip"] for p in parts), parts=avg, load=[min(r["load1"] for r in rs), max(r["load1"] for r in rs)],
        counts=rs[-1].get("counts"),
    )
    # per-step x steps + stages = whole clip: the forwards part is the 8 forwards net of the set-up
    row["eight_steps_s"] = 8 * med(later)
    row["residue_s"] = clip - (row["eight_steps_s"] + sum(v for k, v in avg.items() if k != "forwards"))
    for label in ("prepass", "sparse"):
        v = sum((later_calls(r, label) for r in rs), [])
        if v:
            row[f"host_{label}_ms"] = dict(median=med(v), mean=mean(v), a_step=mean(v) * CALLS, p99=sorted(v)[int(len(v) * 0.99)])
    return row


def bucket(name, ms_a_call, saving, label):
    cmd = [str(RECONCILE), "bucket", name, f"{ms_a_call:.3f}", str(CALLS), f"{saving:.1f}", label]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return dict(name=name, ms_a_call=ms_a_call, ms_a_step=ms_a_call * CALLS, ab_saving_ms_a_step=saving, ab=label, rc=p.returncode,
                text=(json.loads(p.stdout)["text"] if p.stdout.strip().startswith("{") else p.stdout.strip()) or "within the bound")


recs = C.records()
kept = fasth3_ab.steady(recs)
out = dict(records=len(recs), steady=len(kept), arms={}, sync={}, md5={}, buckets=[])
for arm in ORDER:
    rs = [r for r in kept if r["arm"] == arm]
    if rs:
        out["arms"][arm] = arm_row(rs)
A = out["arms"]
print(f"{len(recs)} gens recorded, {len(kept)} steady timed clips; jobs {sorted({str(r.get('job')) for r in recs})}")
print("| arm | clips | ms a step (median of forwards 2-8; min-max) | per clip | first step s | whole clip s (min-max) | against sol: ms a step, s a clip |"
      " host ms a call: pre-pass, sparse dispatch | load |")
print("|---|---|---|---|---|---|---|---|---|")
for arm, r in A.items():
    d = f"{r['step_ms'] - A['sol']['step_ms']:+.1f}, {r['clip'] - A['sol']['clip']:+.2f}" if "sol" in A and arm != "sol" else "-"
    h = ", ".join(f"{r[k]['mean']:.3f}" if k in r else "-" for k in ("host_prepass_ms", "host_sparse_ms"))
    print(f"| {arm} | {r['clips']} | {r['step_ms']:.1f} ({r['step_ms_min']:.0f}-{r['step_ms_max']:.0f}) | {r['step_ms_per_clip']} | {r['first_step_s']:.2f} | "
          f"{r['clip']:.2f} ({r['clip_min']:.2f}-{r['clip_max']:.2f}) | {d} | {h} | {r['load'][0]:.0f}-{r['load'][1]:.0f} |")
print("\nwhole clip = 8 x step + stages (s):")
for arm, r in A.items():
    parts = ", ".join(f"{k} {v:.2f}" for k, v in r["parts"].items() if k != "forwards" and abs(v) >= 0.005)
    print(f"  {arm}: 8 x {r['step_ms'] / 1000:.3f} = {r['eight_steps_s']:.2f}; {parts}; clip {r['clip']:.2f}; "
          f"residue {r['residue_s']:+.3f} (forwards off their median)")
print("\ncalls a clip:")
for arm, r in A.items():
    print(f"  {arm}: {r['counts']}")

for r in recs:
    if r.get("sync_ms"):
        se = r["step_end_s"]
        out["sync"][r["arm"]] = dict(
            step_ms=1000 * med([b - a for a, b in zip(se, se[1:])]), counts=r.get("counts"),
            stages={k: dict(median=med(v), mean=mean(v), calls=len(v), later_median=med(v[len(v) // 8:])) for k, v in r["sync_ms"].items()},
        )
if out["sync"]:
    print("\nsynced stage times (one gen an arm, each stage between device syncs; ms a call, median of all calls / of forwards 2-8):")
    for arm, s in out["sync"].items():
        print(f"  {arm}: " + ", ".join(f"{k} {v['median']:.2f} / {v['later_median']:.2f} ({v['calls']} calls)" for k, v in s["stages"].items())
              + f"; {s['step_ms']:.0f} ms a step with the syncs")

for r in recs:
    if r.get("md5_video"):
        out["md5"].setdefault(f"{r['prompt']}_s{r['seed']}", {}).setdefault(r["arm"], []).append(r["md5_video"][:8])
print("\nmd5 of the frames (first 8 hex), by prompt and seed:")
for k, arms in out["md5"].items():
    print(f"  {k}: " + "; ".join(f"{a} {' '.join(v)}" for a, v in arms.items()))

B = out["buckets"]
if "sol" in A:
    sol = A["sol"]["step_ms"]
    if "held" in A:
        save = sol - A["held"]["step_ms"]
        if "host_prepass_ms" in A["sol"]:
            B.append(bucket("host pre-pass call, host time (pool, 2 gathers, route: dispatch only)", A["sol"]["host_prepass_ms"]["mean"], save, "t890 sol minus held at 10 s"))
        s = out["sync"].get("solsync", {}).get("stages", {})
        if all(k in s for k in ("pool", "gather", "route")):
            call = s["pool"]["later_median"] + 2 * s["gather"]["later_median"] + s["route"]["later_median"]
            B.append(bucket("host pre-pass, device time between syncs (pool + 2 gathers + route)", call, save, "t890 sol minus held at 10 s"))
            B.append(bucket("host pre-pass, device time between syncs (pool + 2 gathers + route)", call, T773["sol"] - T773["held"], "#773 sol minus held at 10 s"))
        B.append(bucket("mask pass inside the sparse op (profile #840: balance pre-pass, mask read and step plan, member tables)", 2.34, save,
                        "t890 sol minus held at 10 s (held skips none of it)"))
    if "hostdelay" in A:
        B.append(bucket("host delay control (0.6 ms busy-wait a call, no device work)", 0.6, A["hostdelay"]["step_ms"] - sol,
                        "t890 hostdelay minus sol at 10 s (the cost of adding it)"))
    if "pre2x" in A:
        cost = A["pre2x"]["step_ms"] - sol
        if "host_prepass_ms" in A["sol"]:
            B.append(bucket("second pre-pass call (pre2x), host time", A["sol"]["host_prepass_ms"]["mean"], cost,
                            "t890 pre2x minus sol at 10 s (the cost of adding it)"))
        B.append(bucket("second pre-pass call (pre2x), #773's cost of 0.61 ms a call", 0.61, cost, "t890 pre2x minus sol at 10 s (the cost of adding it)"))
    if "heldpre" in A and "held" in A:
        B.append(bucket("pre-pass run and thrown away (heldpre minus held)", (A["heldpre"]["step_ms"] - A["held"]["step_ms"]) / CALLS, sol - A["held"]["step_ms"],
                        "t890 sol minus held at 10 s"))
print("\nbuckets beside their A/B (fasth3-reconcile bucket; the A/B number is the saving of removing the bucket, or the cost of adding it):")
for b in B:
    print(f"  {b['name']}: {b['ms_a_call']:.3f} ms a call x {CALLS} = {b['ms_a_step']:.1f} ms a step; {b['ab']}: {b['ab_saving_ms_a_step']:+.1f} ms a step; "
          f"rc {b['rc']}: {b['text'][:400]}")
C.save(C.R / "time890.json", out)
