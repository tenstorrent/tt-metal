# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Is there a free precision gain in how the converter packs the routed experts to bfp4 (host only)?

bfp4 = sign + 3-bit magnitude per element, one shared exponent per 16 elements: the packer picks the exponent of the group maximum
(grid step 2^(e-2), |q| <= 7, so the maximum itself may clip by up to 12.5 %). A converter could instead pre-round every group on the grid of
exponent e or e+1, whichever has the smaller squared error, and hand the packer grid-aligned values (which it passes through unchanged:
checked below). This prints the relative squared error of the packer's own choice, of that per-group choice and of bfp8.

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_bfp4_exponent.py --layers 3,20,35
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    best_exponent_bfp4,
    roundtrip,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,20,35")
    ap.add_argument("--experts", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(2)
    base = Qwen4Checkpoint(SNAPSHOT)
    for layer in map(int, a.layers.split(",")):
        p = f"model.language_model.layers.{layer}.mlp.experts"
        sel = (slice(0, a.experts), slice(None), slice(None))
        gu = base.tensor_slice(f"{p}.gate_up_proj", sel).float()
        dn = base.tensor_slice(f"{p}.down_proj", sel).float()
        inter = gu.shape[1] // 2
        for name, w in (
            ("gate", gu[0, :inter].t()),
            ("up", gu[1, inter:].t()),
            ("down", dn[2].t()),
        ):  # device layout [in, out]
            w = w.contiguous()
            ref = (w**2).sum()
            err = lambda q: float(((q - w) ** 2).sum() / ref)  # noqa: E731
            alt = best_exponent_bfp4(w)
            passthrough = float((roundtrip(alt, "bfp4") - alt).abs().max())
            print(
                f"layer {layer:2d} {name:5s} rel sq err: packer bfp4 {err(roundtrip(w, 'bfp4')):.5f}  per-group e-1|e|e+1 {err(alt):.5f}"
                f"  bfp8 {err(roundtrip(w, 'bfp8')):.6f}  (packer passes grid-aligned values: max diff {passthrough:g})"
            )


if __name__ == "__main__":
    main()
