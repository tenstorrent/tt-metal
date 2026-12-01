"""ab_median.py <ops_perf_results.csv> <pytest log> [launches]: median device kernel ns per AB_VARIANT
(launches after the first), in the log's order."""
import csv
import re
import statistics
import sys

csv_path, log_path = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
text = open(log_path, errors="replace").read()
# The up-front collect pass prints the same markers first: keep the last pass only.
if "UP_FRONT_COLLECT_RESULT" in text:
    text = text[text.rfind("UP_FRONT_COLLECT_RESULT") :]
variants = re.findall(r"^AB_VARIANT (\S+) (\S+)", text, re.M)
checks = dict(((s, v), m) for s, v, m in re.findall(r"^AB_CHECK (\S+) (\S+) mismatches=(\d+)", text, re.M))
rows = [r for r in csv.DictReader(open(csv_path)) if (r.get("DEVICE KERNEL DURATION [ns]") or "").strip()]
rows = [r for r in rows if "Generic" in r.get("OP CODE", "Generic")]
rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
ns = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in rows]
if len(ns) != n * len(variants):
    print(f"WARNING rows={len(ns)} expected {n}x{len(variants)}")
ref = {}
for i, (shape, name) in enumerate(variants):
    block = ns[i * n : (i + 1) * n]
    if not block:
        break
    med = statistics.median(block[1:]) if len(block) > 1 else block[0]
    ref.setdefault(shape, med)
    print(
        f"{shape:>6} {name:<8} median={med:>12.0f} ns  rel_first={med / ref[shape]:.4f}  "
        f"launches={[int(v) for v in block]} mismatches={checks.get((shape, name), '?')}"
    )
