#!/usr/bin/env python3
"""A/B bit-identity of numerics-neutral prefill switches, on MOEK + COMBK: with the switch off vs on, every real row's
logits must be bit-identical (one-shot T = 128, 300, 2304 and a 2-chunk continuation); then the T=128 wall time.
  --switch route: device route layout (QWEN4_PF_DEVROUTE, tt/prefill_route.py) vs the host route layout
  --switch hcx:   HC combine / stream mean programs (QWEN4_PF_HCX, tt/prefill_hcx.py) vs the ttnn chains
  --switch convx: causal conv program (QWEN4_PF_CONVX, tt/prefill_convx.py) vs the ttnn chain
  --switch ropex: RoPE program (QWEN4_PF_ROPEX, tt/prefill_ropex.py) vs the ttnn chain
  --switch routetile: route program reading the uint16 top-k tiles (QWEN4_PF_ROUTE_TILE) vs the uint32 RM copy
  --switch arsem:  prefill all-reduces on construction-time global semaphores (QWEN4_PF_ARSEM) vs ttnn.all_reduce
  --switch gdnpro: GDN prologue program (QWEN4_PF_GDNPRO, tt/prefill_gdnpro.py) vs the ttnn chain (prints the
                   difference; a precision change if not identical)
  (--base route,hcx: switches on in both A and B)
Run through tools/devjob.sh: QWEN4_PF_MOEK=1 QWEN4_PF_COMBK=1 python -u tests/test_prefill_route.py [--switch hcx]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import (  # noqa: E402
    MOE_MAXI,
    MOE_MT,
    MOE_NCORES,
    PrefillConvX,
    PrefillGdnPro,
    PrefillHCX,
    PrefillRopeX,
    PrefillRoute,
    Qwen4Prefill,
    Qwen4State,
)
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--switch", default="route", choices=["route", "hcx", "convx", "ropex", "gdnpro", "arsem", "routetile"]
    )
    ap.add_argument("--base", default="", help="switches on in both runs")
    a = ap.parse_args()
    assert os.environ.get("QWEN4_PF_MOEK", "1") == "1" and os.environ.get("QWEN4_PF_COMBK", "1") == "1"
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
        objs = dict(
            route=("devroute", PrefillRoute(md, W.cfg.n_experts, W.cfg.topk, MOE_NCORES, MOE_MAXI, MOE_MT)),
            hcx=("hcx", PrefillHCX(md)),
            convx=("convx", PrefillConvX(md)),
            ropex=("ropex", PrefillRopeX(md)),
        )
        if a.switch == "gdnpro":
            c = W.cfg
            nq, nv = c.lk_heads // 2 * c.lk_dim // 32, c.lv_heads // 2 * c.lv_dim // 32
            objs["gdnpro"] = ("gdnpro", PrefillGdnPro(md, nq, nv, c.lv_heads // 2, 2 * nq + 2 * nv))
            P._cx = P.convx or PrefillConvX(md)
        if a.switch == "routetile":
            objs["routetile"] = ("route_tile", True)
        if a.switch == "arsem":
            objs["arsem"] = ("ar_sems", P.ar_sems or P.make_ar_sems())
        for b in [x for x in a.base.split(",") if x]:
            setattr(P, *objs[b])
        attr, dev = objs[a.switch]

        def use(on):
            setattr(P, attr, dev if on else None)

        cases = [
            ("T=128", [(0, 128)]),
            ("T=300", [(0, 300)]),
            ("T=2304", [(0, 2304)]),
            ("512+300", [(0, 512), (512, 812)]),
        ]
        for name, spans in cases:
            outs = {}
            for mode in ("host", "dev"):
                use(mode == "dev")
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
            use(mode == "dev")
            ts = []
            for _ in range(4):
                ttnn.synchronize_device(md)
                t = time.perf_counter()
                P.prefill(base[:128], 0, 0)
                ts.append(time.perf_counter() - t)
            print(f"[time] T=128 {a.switch} {'on' if mode == 'dev' else 'off'}: {min(ts[1:]) * 1e3:.1f} ms", flush=True)
    finally:
        ttnn.close_mesh_device(md)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
