"""summarize.py LOG CSV TAG: one line per variant: median / min / max of DEVICE KERNEL DURATION over launches 2..N."""
import csv
import re
import statistics
import sys
from collections import OrderedDict

log, report, tag = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(log, errors="replace").read()
_all = re.findall(r"^BENCH_VARIANT case=(\S+) variant=(\S+)(?: hash=(\d+))?", text, re.M)
_last = OrderedDict()
for _c, _v, _h in _all:  # the precompile pass prints them first; the measured pass is the last occurrence
    _last.pop(_v, None)
    _last[_v] = (_c, _v, _h)
order = list(_last.values())
ok = set(re.findall(r"^BENCH_OK case=\S+ variant=(\S+)", text, re.M))
exit_line = re.findall(r"^EXIT (\d+)", text, re.M)
rows = list(csv.DictReader(open(report))) if report else []
# Group launches by program hash in file order; GenericOp vs stock by OP CODE.
groups = OrderedDict()
for row in rows:
    if row.get("OP TYPE") != "tt_dnn_device":
        continue
    code = row["OP CODE"]
    key = (code, row.get("PROGRAM HASH") or None)
    groups.setdefault(key, []).append(float(row["DEVICE KERNEL DURATION [ns]"]))
by_hash = {h: v for (_, v, h) in order if h}
generic = [(k, v) for k, v in groups.items() if "Generic" in k[0]]
others = [(k, v) for k, v in groups.items() if "Generic" not in k[0]]
case = order[0][0] if order else "?"
lines = []
gi = 0
for _, variant, h in order:
    if variant == "stock":
        # stock may launch several programs per call; take the group with the most launches
        cand = sorted(others, key=lambda kv: -len(kv[1]))
        vals = cand[0][1] if cand else []
        name = cand[0][0][0] if cand else "-"
    else:
        match = [v for (k, v) in generic if k[1] == h]
        if not match and gi < len(generic):
            match = [generic[gi][1]]
        gi += 1
        vals = match[0] if match else []
        name = "GenericOp"
    tail = vals[1:]
    if tail:
        lines.append(
            f"{tag} {case} {variant:14s} OK={int(variant in ok)} n={len(tail)} median={statistics.median(tail):.0f} "
            f"min={min(tail):.0f} max={max(tail):.0f} op={name}"
        )
    else:
        lines.append(f"{tag} {case} {variant:14s} OK={int(variant in ok)} n=0 (no rows) exit={exit_line}")
print("\n".join(lines))
