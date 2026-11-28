#!/usr/bin/env python3
# t821: VBench of LightX2V d2 against dense at 10 s from the local scoring passes (the exabox scoring jobs waited
# on nodes held by others): pass "fast" has subject, background and imaging, pass "motion" has motion_smoothness.
# Merges the two by tag and writes the verdict by #707's rule (t769/vbsum769.py compare) over the dimensions that
# every clip has. Usage: vbpart821.py <dir with fast/ and motion/>   writes <dir>/vbench_lightx2v_f243.d2.txt
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t769"))
import vbsum769

d = Path(sys.argv[1])
vb = {}
for sub in ("fast", "motion"):
    for tag, row in vbsum769.load(d / sub).items():
        vb.setdefault(tag, {}).update(row)
tags = [f"lightx2v_f243.{arm}_{m}_ex1_s{s}" for arm in ("dense", "d2") for m in ("t2v", "fl2v") for s in range(5)]
have = [t for t in tags if t in vb]
vbsum769.DIMS = [x for x in vbsum769.DIMS if have and all(x in vb[t] for t in have)]
res, missing, lines = vbsum769.compare(vb, "lightx2v_f243.dense", "lightx2v_f243.d2")
lines.append(f"clips scored: {len(have)} of {len(tags)}; dimensions on all of them: {', '.join(vbsum769.DIMS) or 'none'}")
(d / "vbench_lightx2v_f243.d2.json").write_text(json.dumps({"summary": res, "missing": missing, "dims": vbsum769.DIMS}, indent=1))
(d / "vbench_lightx2v_f243.d2.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
