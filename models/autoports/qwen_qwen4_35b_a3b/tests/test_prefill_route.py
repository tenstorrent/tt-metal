#!/usr/bin/env python3
"""Device route layout (QWEN4_PF_DEVROUTE, tt/prefill_route.py) vs the host route layout, both on MOEK + COMBK:
every real row's logits must be bit-identical (one-shot and a 2-chunk continuation), then the T=128 wall time of both.
Run through tools/devjob.sh: QWEN4_PF_MOEK=1 QWEN4_PF_COMBK=1 python -u tests/test_prefill_route.py"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import MOE_MAXI, MOE_MT, MOE_NCORES, PrefillRoute, Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    assert os.environ.get("QWEN4_PF_MOEK") == "1" and os.environ.get("QWEN4_PF_COMBK") == "1"
    base = torch.load(GOLD)["tokens"].tolist()
    md = open_q4_mesh()
    ok = True
    try:
        W = Qwen4Weights(md)
        W.load_all()
        mb = 64
        st = Qwen4State(md, W.cfg, num_blocks=mb + 8, max_blocks_per_user=mb)
        st.page_table[0] = np.random.default_rng(0).permutation(mb)
        P = Qwen4Prefill(md, W, st, max_chunk=4096)
        dev = PrefillRoute(md, W.cfg.n_experts, W.cfg.topk, MOE_NCORES, MOE_MAXI, MOE_MT)
        cases = [
            ("T=128", [(0, 128)]),
            ("T=300", [(0, 300)]),
            ("T=2304", [(0, 2304)]),
            ("512+300", [(0, 512), (512, 812)]),
        ]
        for name, spans in cases:
            outs = {}
            for mode in ("host", "dev"):
                P.devroute = dev if mode == "dev" else None
                lg = [P.prefill(base[a:b], 0, a, all_logits=True) for a, b in spans]
                outs[mode] = torch.cat(lg, 0)
            d = (outs["host"] - outs["dev"]).abs().max().item()
            same = d == 0.0
            ok &= same
            print(
                f"[route] {name}: logits max |host - dev| = {d} over {outs['host'].shape[0]} rows "
                f"-> {'IDENTICAL' if same else 'DIFFERENT'}",
                flush=True,
            )
        for mode in ("host", "dev"):
            P.devroute = dev if mode == "dev" else None
            ts = []
            for _ in range(4):
                ttnn.synchronize_device(md)
                t = time.perf_counter()
                P.prefill(base[:128], 0, 0)
                ts.append(time.perf_counter() - t)
            print(f"[time] T=128 {mode} route: {min(ts[1:]) * 1e3:.1f} ms", flush=True)
    finally:
        ttnn.close_mesh_device(md)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
