#!/usr/bin/env python3
"""QSA warm-up at a max context that is not a power of two (122880, bucket 131072, page table 1920 blocks): warm
_warm_qsa for one Tp, then run the QSA attention at real starts near the end of the context with a 1920-wide page
table; FAIL if any program compiles after the warm-up (or the warm-up raises).
Run through tools/devjob.sh: python -u tests/debug_warm_ctx.py [--max-ctx 122880 --tp 128]"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import BLOCK, FP32, TILE, TP, Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-ctx", type=int, default=122880)
    ap.add_argument("--tp", type=int, default=128)
    a = ap.parse_args()
    md = open_q4_mesh()
    ok = True
    try:
        W = Qwen4Weights(md)
        W.load_all(verbose=False)
        mb = a.max_ctx // BLOCK
        st = Qwen4State(md, W.cfg, num_blocks=64, max_blocks_per_user=mb)
        st.page_table[0] = np.random.default_rng(0).integers(0, 64, mb)
        P = Qwen4Prefill(md, W, st)
        c = W.cfg
        Tp = a.tp
        n0 = md.num_program_cache_entries()
        nq_ = P._warm_qsa(Tp, a.max_ctx)
        n1 = md.num_program_cache_entries()
        print(f"[warm] Tp={Tp} max_ctx={a.max_ctx}: {nq_} QSA variants, {n1 - n0} programs", flush=True)
        li = next(i for i, lw in W.layers.items() if lw.kind != "gdn")
        at = W.layers[li].attn
        nq = c.n_heads // TP
        z = lambda shape: ttnn.zeros(
            shape, dtype=FP32, layout=TILE, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )  # noqa
        q, gate = z([1, nq, Tp, c.head_dim]), z([1, 1, Tp, nq * c.head_dim])
        k, v = z([1, 1, Tp, c.head_dim]), z([1, 1, Tp, c.head_dim])
        iq, ik = z([1, c.idx_heads, Tp, c.idx_dim]), z([1, 1, Tp, c.idx_dim])
        for p0 in (a.max_ctx - Tp, a.max_ctx - Tp - 64, a.max_ctx - 4 * Tp, P.ctx_len(a.max_ctx) // 2 + 64):
            T = min(Tp, a.max_ctx - p0)
            m0 = md.num_program_cache_entries()
            P._qsa_aligned(li, at, T, p0, st.page_table[0], {}, q, gate, k, v, iq, ik)
            ttnn.synchronize_device(md)
            d = md.num_program_cache_entries() - m0
            ok &= d == 0
            print(f"[run] p0={p0} T={T} (bucket {P.ctx_len(p0 + Tp)}): {d} new programs", flush=True)
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[error] {type(e).__name__}: {e}", flush=True)
    finally:
        ttnn.close_mesh_device(md)
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
