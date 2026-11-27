"""t828: is there more edge energy on the 16-pixel token grid in a Sol clip than in its dense clip, and where from.

Reads the decoded mp4s (every 8th frame). Per clip and direction (x = across vertical grid lines, y = across horizontal
ones) it prints the mean luma step ON the lines of the 16-pixel grid (multiples of 16: the token edges, and the
encoder's macroblock edges), on the lines at 8 mod 16 (the encoder's 8x8 transform edges only: no token edge is
there) and OFF both (inside the blocks). A seam from Sol's token blocks raises the step ON the 16 lines, mostly in y
(a block of 64 tokens in sequence order is a strip one token high); a softer picture lowers the step OFF the lines.
Writes /home/smarton/fasth3/data/t828/gridcheck.json. Changes no clip.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells828 import WORK, cells  # noqa: E402
from sheet828 import frames  # noqa: E402


def steps(path):
    """{dir: {on16, on8, off}} mean absolute luma step over every 8th frame."""
    acc = {d: {k: [] for k in ("on16", "on8", "off")} for d in "xy"}
    for i, f in enumerate(frames(path)):
        if i % 8:
            continue
        luma = f.astype(np.float64).mean(axis=2)
        for d, axis in (("x", 1), ("y", 0)):
            g = np.abs(np.diff(luma, axis=axis)).mean(axis=1 - axis)  # boundary k sits between k and k + 1
            pos = np.arange(1, g.size + 1) % 16
            acc[d]["on16"].append(g[pos == 0].mean())
            acc[d]["on8"].append(g[pos == 8].mean())
            acc[d]["off"].append(g[(pos != 0) & (pos != 8)].mean())
    return {d: {k: float(np.mean(v)) for k, v in a.items()} for d, a in acc.items()}


def main():
    cache, out = {}, {}
    for cell in cells():
        if not cell["source"]:
            continue
        for arm in cell["arms"]:
            row = {}
            for name, stem in (("dense", cell["dense"]), ("sol", arm["stem"])):
                path = stem + ".mp4"
                if path not in cache:
                    cache[path] = steps(path)
                row[name] = cache[path]
            key = f"{cell['id']}_{arm['arm']}@{cell['source']}"
            out[key] = row
            txt = []
            for d in "xy":
                a, b = row["dense"][d], row["sol"][d]
                txt.append(
                    f"{d}: on16 {a['on16']:.3f}->{b['on16']:.3f} on8 {a['on8']:.3f}->{b['on8']:.3f} off {a['off']:.3f}->{b['off']:.3f}"
                    f" ratio16 {a['on16'] / a['off']:.3f}->{b['on16'] / b['off']:.3f}"
                )
            print(key, " | ".join(txt), flush=True)
    (WORK / "gridcheck.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
