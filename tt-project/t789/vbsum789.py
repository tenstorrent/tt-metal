# t789: table of VBench's fast dimensions from the `VB {json}` lines score789.sh's logs hold.
# Per forwards count: each arm's mean over the seeds it shares with k0, and its gap to k0 on those seeds.
# Usage: vbsum789.py [<dir of f{forwards}_k{arm}_s{seed}.log>]
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t789/cmp/vb/fast")
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
got = defaultdict(dict)  # (forwards, arm) -> seed -> {dim: value}
for p in sorted(D.glob("f*_k*_s*.log")):
    f, k, s = re.fullmatch(r"f(\d+)_k(\w+)_s(\d+)", p.stem).groups()
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("VB "):
            got[(f, k)][int(s)] = json.loads(line[3:])
for f in sorted({f for f, _ in got}):
    base = got.get((f, "0"), {})
    print(f"{f} forwards (k0: {len(base)} seeds)")
    for (ff, k), seeds in sorted(got.items()):
        if ff != f:
            continue
        common = sorted(set(seeds) & set(base)) if k != "0" else sorted(seeds)
        cells = []
        for dim in DIMS:
            vals = [seeds[s][dim] for s in common if dim in seeds[s]]
            if not vals:
                cells.append(f"{dim[:10]} -")
                continue
            mean = sum(vals) / len(vals)
            gaps = [seeds[s][dim] - base[s][dim] for s in common if dim in seeds[s] and dim in base.get(s, {})]
            gap = f" ({sum(gaps) / len(gaps):+.4f}, worst seed {min(gaps):+.4f})" if k != "0" and gaps else ""
            cells.append(f"{dim[:10]} {mean:.4f}{gap}")
        print(f"  k{k:5} n={len(common)}  " + "  ".join(cells))
