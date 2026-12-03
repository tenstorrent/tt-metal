"""Task 1278, step 3b check: is the miss of the 0.05 line the luck of one threshold pattern?

The new join again on task 1254's saved decodes, with the pattern drawn from other seeds (the commit
uses seed 0). Rows only: no seed is picked by its result, the commit keeps seed 0.

    fasth3-cpu <venv-ref python> -I -B seeds1278.py <tree> <seed> [<seed> ...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import join1278 as j  # noqa: E402

r = j.r


def main():
    mod = j.tree_join(sys.argv[1])
    cpu = r.measure(r.yuv_clip(os.path.join(j.L1254, "cpu.yuv")), r.BIG, 9)
    rows = {}
    for seed in [int(s) for s in sys.argv[2:]]:
        def thresholds(shape, seed=seed):
            return (np.random.default_rng(seed).integers(0, 256, size=shape).astype(np.float32) + 0.5) / 256

        mod._fade_thresholds = thresholds
        path = os.path.join(j.DATA, "L", f"join-seed{seed}.yuv")
        joined = j.join_tree(mod)
        joined.reshape(joined.shape[0], -1).tofile(path)
        m = r.measure(r.yuv_clip(path), r.BIG, 9)
        os.remove(path)
        rows[seed] = {w: {"phase3": m[w]["prof17"][3], "d3": m[w]["prof17"][3] - cpu[w]["prof17"][3],
                          "R17": m[w]["R17"], "d17": m[w]["R17"] - cpu[w]["R17"]} for w in ("leaves", "grid", "text")}
        print(f"seed {seed}: " + "   ".join(
            f"{w} phase 3 {v['phase3']:.3f} ({v['d3']:+.3f}) R17 {v['R17']:.3f} ({v['d17']:+.3f})"
            for w, v in rows[seed].items()), flush=True)
    with open(os.path.join(HERE, "rows-3b-seeds.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
