# t832: table of VBench's fast dimensions from the `VB {json}` lines of post832.sh's logs
# (<phase>__f<forwards>_<arm>_s<seed>.log, phase = <model>_f<frames>_<dense|sol>).
# Per phase and forwards count: each arm's mean over the seeds it shares with the default (k0), and its gap to
# the default on those seeds.
# Usage: vbsum832.py [<dir of logs>]
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t832/vb")
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree")
got = defaultdict(dict)  # (phase, forwards, arm) -> seed -> {dim: value}
for p in sorted(D.glob("*__f*_k*_s*.log")):
    ph, f, k, s = re.fullmatch(r"(\w+?)__f(\d+)_(k\w+)_s(\d+)", p.stem).groups()
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("VB "):
            got[(ph, int(f), k)][int(s)] = json.loads(line[3:])
for ph, f in sorted({(ph, f) for ph, f, _ in got}):
    base = got.get((ph, f, "k0"), {})
    print(f"{ph}, {f} forwards (default: {len(base)} seeds)")
    for (pp, ff, k), seeds in sorted(got.items()):
        if (pp, ff) != (ph, f):
            continue
        common = sorted(set(seeds) & set(base)) if k != "k0" else sorted(seeds)
        cells = []
        for dim in DIMS:
            vals = [seeds[s][dim] for s in common if dim in seeds[s]]
            if not vals:
                cells.append(f"{dim[:10]} -")
                continue
            mean = sum(vals) / len(vals)
            gaps = [seeds[s][dim] - base[s][dim] for s in common if dim in seeds[s] and dim in base.get(s, {})]
            gap = f" ({sum(gaps) / len(gaps):+.4f}, worst seed {min(gaps):+.4f})" if k != "k0" and gaps else ""
            cells.append(f"{dim[:10]} {mean:.4f}{gap}")
        print(f"  {k:8} n={len(common)}  " + "  ".join(cells))
