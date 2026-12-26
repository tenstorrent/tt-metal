# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Judges logits that test_p_prompt.py kept (keep=TEXT) because their fp32 reference was not confirmed yet. Host only.

  python tests/p_kept.py TAG TEXT N [most]      work/own/kept_<TAG>TEXT_N.npz against goldens/TEXT; most: the largest mean KL, 0.02

Fails if a kept position is missing in the reference, if a value is not finite, or if the mean KL is above the limit."""
import sys
import numpy as np
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden


def main(tag, text, n, most=0.02):
    g = Golden(text)
    where = {int(q): i for i, q in enumerate(g.logit_positions())}
    with np.load(f"/home/ttuser/bringup-hy41-opus56/work/own/kept_{tag}{text}_{n}.npz") as z:
        at, x = z["at"], z["logits"]
    ref = np.asarray(g.logits()[[where[int(q)] for q in at]])
    assert len(at) and np.isfinite(ref).all() and np.isfinite(x).all(), "not finite, or nothing to judge"
    k, top1 = metrics.compare(ref, x)
    ok = k.mean() <= most
    print(f"RES {'PASS' if ok else 'FAIL'} {text} {n}: KL to fp32 mean {k.mean():.4f}, max {k.max():.4f}, same top token {np.mean(top1):.3f}, positions {at[0]} to {at[-1]}, n {len(k)}; at most {most}")
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), *map(float, sys.argv[4:5])))
