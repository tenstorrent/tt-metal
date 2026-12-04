"""endsum.py tag1 tag2 ...: median over runs of the per-core p50 chain end (end_p50) and the per-core max (end_max),
per (case, variant), from tools/timeline.py's analysis (or its saved results/timeline_<tag>.txt); delta vs base."""
import statistics, subprocess, sys, re
from collections import defaultdict

vals = defaultdict(lambda: defaultdict(list))
order = []
from pathlib import Path

saved = Path(__file__).resolve().parent.parent / "results"
for tag in sys.argv[1:]:
    txt = saved / f"timeline_{tag}.txt"  # the saved timeline (raw profiler logs are not kept)
    if txt.exists():
        out = txt.read_text()
    else:
        out = subprocess.run(
            [sys.executable, __file__.replace("endsum.py", "timeline.py"), tag], capture_output=True, text=True
        ).stdout
    case = None
    hdr = None
    for line in out.splitlines():
        if line and not line.startswith(" "):
            case = line.strip()
            if case not in order:
                order.append(case)
        elif line.strip().startswith("variant"):
            hdr = line.split()
        elif line.strip() and hdr:
            f = line.split()
            d = dict(zip(hdr, f))
            vals[case][d["variant"]].append((float(d["end_p50"]), float(d["end_max"])))
for c in order:
    print(c)
    b = statistics.median(x[0] for x in vals[c]["base"]) if "base" in vals[c] else None
    for v, xs in vals[c].items():
        p50 = statistics.median(x[0] for x in xs)
        mx = statistics.median(x[1] for x in xs)
        d = f"{p50 - b:+6.0f} ns" if b is not None and v != "base" else ""
        print(f"   {v:12s} end_p50={p50:6.0f} end_max={mx:6.0f}  {d}")
