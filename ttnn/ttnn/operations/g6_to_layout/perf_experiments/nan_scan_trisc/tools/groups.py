# nan_scan_trisc: per-group medians of an ops report written by nst_ab.py. A group = the launches of one
# program (non-softmax rows) from a cache miss (hit False) to the next; launch 1 of each group dropped.
#   python3 groups.py <ops_perf_results.csv> <order: stock,op,nst>
import statistics, subprocess, sys

path, order = sys.argv[1], sys.argv[2].split(",")
root = "/localdev/pmilojevic/campaign/bh-lb-18/slots/chip2"
out = subprocess.run(
    ["python3", f"{root}/.claude/skills/tooling/scripts/ops_csv.py", "rows", path, "--limit", "100000"],
    capture_output=True,
    text=True,
).stdout
import os

launches = int(os.environ.get("BENCH_LAUNCHES", "6"))
groups = []
for line in out.splitlines():
    f = line.split()
    if len(f) < 18 or not f[0].isdigit() or "Softmax" in f[-1]:
        continue
    rec = dict(
        hit=f[4],
        kernel=float(f[6]),
        br=float(f[8]),
        nc=float(f[9]),
        t0=float(f[10]),
        t1=float(f[11]),
        t2=float(f[12]),
        op=f[-1],
    )
    # A group is the BENCH_LAUNCHES launches of one variant (a later group of the same program is a cache hit).
    if not groups or len(groups[-1]) == launches or groups[-1][0]["op"] != rec["op"]:
        groups.append([])
    groups[-1].append(rec)
res = {}
for name, g in zip(order, groups):
    m = lambda k: statistics.median(r[k] for r in g[1:]) if len(g) > 1 else float("nan")
    res[name] = m("kernel")
    print(
        f"  {name:6s} n={len(g)-1:2d} median={m('kernel'):8.0f}  BR={m('br'):.0f} NC={m('nc'):.0f} T0={m('t0'):.0f} T1={m('t1'):.0f} T2={m('t2'):.0f}  [{g[0]['op']}]"
    )
if len(groups) != len(order):
    print(f"  WARNING: {len(groups)} groups for order {order}")
if "op" in res and "nst" in res:
    line = f"  nst/op={res['nst']/res['op']:.4f}"
    if "stock" in res:
        line += f" op/stock={res['op']/res['stock']:.4f} nst/stock={res['nst']/res['stock']:.4f}"
    print(line)
