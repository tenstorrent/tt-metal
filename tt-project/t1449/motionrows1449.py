#!/usr/bin/env python3
"""motionrows1449.py BASE=FIX ...: the motion scene's near-copy frames and hitch from the rows files (rule1449.py's
motion() imports motion1431, which runs its own command line on import and prints its usage instead).
copies() is motion1431.copies (RULE.txt Addendum 6 of the head-dip rule): frame t with mean |frame - previous| under
0.5 x the median of its neighbours, median >= 2.0. Hitch: max / median of mean |frame - previous|, limit 1.61."""
import json
import sys
from pathlib import Path

import numpy as np

X = Path("/home/smarton/fasth3/private/erosmax-colour/t1449/motion/rows")


def copies(d, lim=0.5):
    out = []
    for i, v in enumerate(d):
        nb = [d[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(d)]
        med = float(np.median(nb))
        if med >= 2.0 and v < lim * med:
            out.append(i + 1)
    return out


for pair in sys.argv[1:]:
    b, f = (json.loads((X / f"{c}.json").read_text()) for c in pair.split("="))
    cb, cf = copies(b["motion"]["mad"]), copies(f["motion"]["mad"])
    new = sorted(set(cf) - set(cb))
    mb, mf = (np.array(d["motion"]["mad"]) for d in (b, f))
    print(
        f"motion {f['id']} against {b['id']}: near-copy frames {cb} -> {cf} (new: {new}): {'holds' if not new else 'MISS'}; "
        f"hitch {b['motion']['hitch']} -> {f['motion']['hitch']} (limit 1.61): {'holds' if f['motion']['hitch'] <= 1.61 else 'MISS'}; "
        f"mean |frame - previous| {mb.mean():.3f} -> {mf.mean():.3f}, frames 1-8 {mb[:8].mean():.3f} -> {mf[:8].mean():.3f}, "
        f"worst frame {int(mb.argmax()) + 1} -> {int(mf.argmax()) + 1}; kept_min {b.get('C6')} -> {f.get('C6')}"
    )
