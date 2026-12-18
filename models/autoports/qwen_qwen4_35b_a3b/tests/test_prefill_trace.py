#!/usr/bin/env python3
"""Traced fresh prefill (tt/prefill_trace.py) vs the untraced prefill: bit-identical last-row logits, and the state
it leaves (GDN recurrent + conv states, PLE conv state, paged K/V/indexer caches) checked through an untraced
continuation chunk whose logits must also be bit-identical. Cases cover capture and replay of each bucket, several
lengths per bucket, different slots and page tables. Then the T=128 wall time traced vs untraced.
Run through tools/devjob.sh: python -u tests/test_prefill_trace.py"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from prefill_trace import PrefillTrace  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


def main():
    base = torch.load(GOLD)["tokens"].tolist()
    md = open_q4_mesh(trace_region_size=256 << 20)
    ok = True
    try:
        W = Qwen4Weights(md)
        W.load_all()
        mb = 64
        st = Qwen4State(md, W.cfg, num_blocks=4 * mb + 8, max_blocks_per_user=mb)
        perm = np.random.default_rng(0).permutation(4 * mb)
        for s in range(4):
            st.page_table[s] = perm[s * mb : (s + 1) * mb]
        P = Qwen4Prefill(md, W, st, max_chunk=4096)
        TR = PrefillTrace(P, buckets=(128, 256))
        # (T, slot, token offset): first per bucket captures, the rest replay
        cases = [(128, 1, 0), (100, 2, 300), (77, 3, 900), (128, 1, 1500), (200, 2, 50), (256, 3, 1000), (130, 1, 700)]
        for T, slot, o in cases:
            toks = base[o : o + T]
            cont = base[o + T : o + T + 40]
            assert TR.eligible(T, 0), T
            a = P.prefill(toks, slot, 0)
            a2 = P.prefill(cont, slot, T)
            b = TR.prefill(toks, slot)
            b2 = P.prefill(cont, slot, T)
            d1 = (a - b).abs().max().item()
            d2 = (a2 - b2).abs().max().item()
            same = d1 == 0.0 and d2 == 0.0
            ok &= same
            print(
                f"[trace] T={T} slot={slot} off={o}: |logits| diff {d1}, continuation diff {d2} "
                f"({TR.stats}) -> {'IDENTICAL' if same else 'DIFFERENT'}",
                flush=True,
            )
        for mode in ("untraced", "traced"):
            ts = []
            for _ in range(5):
                ttnn.synchronize_device(md)
                t = time.perf_counter()
                if mode == "traced":
                    TR.prefill(base[:128], 1)
                else:
                    P.prefill(base[:128], 1, 0)
                ts.append(time.perf_counter() - t)
            print(
                f"[time] T=128 {mode}: {min(ts[1:]) * 1e3:.1f} ms (all {[round(x * 1e3, 1) for x in ts]})", flush=True
            )
        TR.release()
    finally:
        ttnn.close_mesh_device(md)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
