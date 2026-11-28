"""summarize.py <log> <ops csv>: one line per A/B block (stock / variants in run order). Exit 1 if the
CSV is short of blocks (the capture lost launches: rerun)."""
import csv
import re
import statistics
import sys

log, path = sys.argv[1], sys.argv[2]
text = open(log, errors="replace").read()
names = re.findall(r"^AB_VARIANT (\S+)", text, re.M)
oks = len(re.findall(r"^BENCH_OK", text, re.M))
fails = re.findall(r"^AB_CHECK_FAILED (\S+)", text, re.M)
plans = dict(re.findall(r"^AB_PLAN (\S+) (.*)$", text, re.M))
launches = int(re.search(r"launches=(\d+)", text).group(1))
case = re.search(r"^DM_CASE case=(\S+)", text, re.M).group(1)
res = re.findall(r"SAFE_PYTEST_RESULT: (\S+)", text)
rows = [r for r in csv.DictReader(open(path)) if "Softmax" not in (r.get("OP CODE") or "")]
risc = ["BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"]
print(
    f"== case={case} result={res[-1] if res else '?'} checks={oks}/{len(names)} failed={fails} rows={len(rows)} expected={launches * len(names)}"
)
for line in re.findall(r"^(?:FAILED|ERROR|E  ) .*$", text, re.M)[:5]:
    print("   !!", line[:240])
if len(rows) != launches * len(names):
    print("   block count mismatch: rerun")
    sys.exit(1)
meds = {}
for k, name in enumerate(names):
    block = rows[k * launches : (k + 1) * launches][1:]
    kern = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in block]
    med = statistics.median(kern)
    meds[name] = med
    spans = []
    for col in risc:
        vals = [
            float(r[f"DEVICE {col} KERNEL DURATION [ns]"]) for r in block if r.get(f"DEVICE {col} KERNEL DURATION [ns]")
        ]
        spans.append(
            f"{col[:2]}{col[-1] if col.startswith('TRISC') else ''}={statistics.median(vals):.0f}"
            if vals
            else f"{col[:2]}=-"
        )
    op = block[0].get("OP CODE")
    meds_str = f"{name:<18} {med:>8.0f} ns  [min {min(kern):.0f} max {max(kern):.0f}]"
    print(f"   {meds_str} {' '.join(spans)} | {op} | {plans.get(name, '')}")
if "stock" in meds:
    st = meds["stock"]
    first = next((n for n in names if n != "stock"), None)
    for name in names:
        if name == "stock":
            continue
        print(f"   ratio {name:<18} op/stock={meds[name] / st:.4f} vs_{first}={meds[name] / meds[first]:.4f}")
