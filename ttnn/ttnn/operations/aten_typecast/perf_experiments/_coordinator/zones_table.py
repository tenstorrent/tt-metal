"""Compact per-case zone table (Perf 2): zones_table.py <report_dir> — one row per op, p50/max (ns) of key zones."""
import subprocess, sys, os, re

here = os.path.dirname(os.path.abspath(__file__))
names = open(os.path.join(here, "compare.py")).read().split("names = ")[1].split("\ncols")[0]
names = eval(names)
out = subprocess.run(
    [sys.executable, os.path.join(here, "zones.py"), sys.argv[1], "--zones"], capture_output=True, text=True
).stdout
keys = [
    ("NCRISC", "reader_issue"),
    ("NCRISC", "reader_drain"),
    ("TRISC_0", "compute_wait_first"),
    ("TRISC_0", "compute_convert"),
    ("TRISC_1", "compute_convert"),
    ("TRISC_2", "compute_convert"),
    ("BRISC", "writer_wait_first"),
    ("BRISC", "writer_stream"),
    ("BRISC", "writer_barrier"),
    ("BRISC", "BRISC-KERNEL"),
]
short = ["rd_iss", "rd_drn", "u_wait", "u_conv", "m_conv", "p_conv", "w_wait", "w_strm", "w_bar", "BR_kern"]
rows, cur = [], None
for line in out.splitlines():
    m = re.match(r"^(\d+)\s+kernel_ns=\s*(\d+)\s+cores=(\d+)", line)
    if m:
        cur = {"i": int(m[1]), "ns": int(m[2]), "cores": int(m[3])}
        rows.append(cur)
        continue
    m = re.match(r"^\s+(\S+)\s+(\S+)\s+n=\s*\d+\s+p50=\s*(\d+)\s+max=\s*(\d+)", line)
    if m and cur is not None:
        cur[(m[1], m[2])] = (int(m[3]), int(m[4]))
print(f"{'case':24s} {'ns':>6s} {'cor':>4s} " + " ".join(f"{s:>11s}" for s in short) + "   (p50/max)")
for r in rows:
    n = names[r["i"]] if r["i"] < len(names) else str(r["i"])
    print(
        f"{r['i']:2d} {n:21s} {r['ns']:6d} {r['cores']:4d} "
        + " ".join(f"{'%d/%d' % r.get(k, (0, 0)):>11s}" for k in keys)
    )
