# kcmp.py <out.md> <out.json> <title> main1.json main2.json ... -- branch1.json ...
#
# ttnn DEVICE KERNEL DURATION A/B (outputs of kperf_*.py / fperf.py / moeperf.py): per config, the median over runs of
# each run's 40-call median, the run-to-run ranges, and a verdict that only calls a delta when the main and branch
# ranges do not overlap. Configs are "<combo>|sharded|...", "<combo>|interleaved|..." or "<combo>|<shape>" (other).
# Also writes the per-combo plain means of the per-config % changes, by kind, for SUMMARY.md.
import collections
import json
import statistics
import sys
from pathlib import Path

out_md, out_json, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
split = sys.argv.index("--")
mains, branches = sys.argv[4:split], sys.argv[split + 1 :]


def load(files):
    runs = [json.load(open(f)) for f in files]
    keys = []
    for r in runs:
        keys += [k for k in r if k not in keys]
    vals = {k: [r[k]["median"] for r in runs if k in r and "median" in r[k]] for k in keys}
    rejected = {k: r[k]["rejected"] for r in runs for k in r if "rejected" in r[k]}
    return keys, vals, rejected


mkeys, m, mrej = load(mains)
bkeys, b, brej = load(branches)
keys = [k for k in mkeys if m.get(k) and b.get(k)]
missing = [k for k in mkeys + [k for k in bkeys if k not in mkeys] if k not in keys and k not in mrej and k not in brej]
rejected = sorted(set(mrej) | set(brej))
verdict = collections.Counter()
per = collections.defaultdict(lambda: collections.defaultdict(list))


def kind(k):
    p = k.split("|")
    return p[1] if len(p) > 1 and p[1] in ("sharded", "interleaved") else "other"


def cell(k):
    mv, bv = statistics.median(m[k]), statistics.median(b[k])
    sep = "faster" if max(b[k]) < min(m[k]) else "SLOWER" if min(b[k]) > max(m[k]) else "="
    verdict[sep] += 1
    pct = (bv - mv) / mv * 100
    per[k.split("|")[0]][kind(k)].append(pct)
    return (f"{mv:,.0f} -> {bv:,.0f} ({pct:+.1f}%{'' if sep == '=' else ', ' + sep}) "
            f"[{min(m[k]):,.0f}-{max(m[k]):,.0f} / {min(b[k]):,.0f}-{max(b[k]):,.0f}]")


combos = []
for k in keys:
    c = k.split("|")[0]
    if c not in combos:
        combos.append(c)
detail = []
for c in combos:
    detail += [f"\n**{c}** (ns; main -> branch, [main range / branch range])\n", "| Config | Main -> branch |", "|---|---|"]
    for k in keys:
        if k.split("|")[0] == c:
            detail.append(f"| {' '.join(k.split('|')[1:])} | {cell(k)} |")


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(xs):
    return f"{mean(xs):+.1f}% ({len(xs)})" if xs else "-"


kinds = [kd for kd in ("sharded", "interleaved", "other") if any(per[c][kd] for c in combos)]
lines = [f"## {title}", "", f"Median over {len(mains)} main and {len(branches)} branch runs (alternating order) of each run's "
         "40-call median of the kernel time (first `-KERNEL` zone start to last end, within each core timer group; "
         "`lib/kspan.py`). Means are plain means of the per-config % changes (count in brackets).", "",
         "| Op:dtype | " + " | ".join(f"{kd.capitalize()} mean" for kd in kinds) + " |", "|---|" + "---|" * len(kinds)]
for c in combos:
    lines.append(f"| {c} | " + " | ".join(fmt(per[c][kd]) for kd in kinds) + " |")
allk = {kd: [x for c in combos for x in per[c][kd]] for kd in kinds}
lines.append("| **all** | " + " | ".join(fmt(allk[kd]) for kd in kinds) + " |")
lines += ["", f"Verdicts (ranges separate): {dict(verdict)}"]
if rejected:
    lines.append(f"Rejected by ttnn (not timed): {', '.join(rejected)}")
if missing:
    lines.append(f"Configs without results on both sides: {', '.join(missing)}")
out_md.write_text("\n".join(lines + detail) + "\n")
out_json.write_text(json.dumps({"title": title, "runs": [len(mains), len(branches)], "verdicts": dict(verdict),
                                "combos": {c: dict(per[c]) for c in combos}, "rejected": rejected, "missing": missing}, indent=1))
print("\n".join(lines))
sys.exit(0 if keys else 1)
