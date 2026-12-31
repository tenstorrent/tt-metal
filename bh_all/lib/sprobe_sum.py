# sprobe_sum.py <out dir> <c0> <head> <build head>: BH_SIGN_PROBE.md from the six sprobe runs, one file to send back.
import collections, glob, hashlib, json, os, platform, statistics, sys
out, c0, head, build = sys.argv[1:5]
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{out}/*_[0-9].json"))}
def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
summary = {}
for cfg in next(iter(runs.values())):
    per_side = {}
    for side in ("main", "branch"):
        names = sorted(n for n in runs if n.startswith(side))
        calls = [c for n in names for c in runs[n][cfg]]
        tot = [c["total"] for c in calls]
        grp = collections.defaultdict(lambda: {"ns": [], "max": 0, "last": collections.Counter()})
        for c in calls:
            top = max(c["groups"], key=lambda g: g["ns"])
            for g in c["groups"]:
                k = f"{g['cores']} cores, x {g['x']}"
                grp[k]["ns"].append(g["ns"]); grp[k]["last"][g["last"]] += 1
                grp[k]["max"] += g is top
        per_side[side] = {
            "run_medians": [round(statistics.median(c["total"] for c in runs[n][cfg])) for n in names],
            "median": round(statistics.median(tot)), "p10": round(q(tot, 0.1)), "p90": round(q(tot, 0.9)),
            "min": round(min(tot)), "max": round(max(tot)), "calls": len(tot),
            "groups": {k: {"median": round(statistics.median(v["ns"])), "p10": round(q(v["ns"], 0.1)),
                           "p90": round(q(v["ns"], 0.9)), "is_longest": v["max"], "last_risc": dict(v["last"])}
                       for k, v in sorted(grp.items())},
        }
    m, b = per_side["main"]["median"], per_side["branch"]["median"]
    summary[cfg] = {"change_pct": round((b - m) / m * 100, 2), **per_side}
data = {"version": 1, "c0": c0, "head": head, "build": build, "host": platform.node(), "summary": summary}
canon = json.dumps(data, sort_keys=True, separators=(",", ":"))
print("# Blackhole sign probe: mul_scalar_lhs_sign and neighbours, per core timer group\n")
print("Paste the whole file back unchanged.\n")
print("| Config | Main median (ns) | Branch median (ns) | Change |\n|---|---|---|---|")
for cfg, s in summary.items():
    print(f"| {cfg} | {s['main']['median']:,} | {s['branch']['median']:,} | {s['change_pct']:+.2f}% |")
print("\n```json\n" + json.dumps(data, indent=1) + "\n```\n")
print(f"canonical-sha256: {hashlib.sha256(canon.encode()).hexdigest()}")
