#!/usr/bin/env python3
"""tt/prefill_conv.py vs the ttnn-op conv of tt/prefill.py (tconv + silu), layer-0 taps, fresh and continued.
Run through tools/devjob.sh:  python -u tests/test_prefill_conv.py"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from prefill_conv import PrefillConv  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402


def main():
    md = open_q4_mesh()
    try:
        W = Qwen4Weights(md)
        W.load_layer(0)
        c = W.cfg
        st = Qwen4State(md, c, num_blocks=8, max_blocks_per_user=4)
        P = Qwen4Prefill(md, W, st)
        a = W.layers[0].attn
        kd, vd = 1024, 2048
        conv = PrefillConv(md, kd // 32, vd // 32)
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
        ok = True
        for T, fresh in ((77, True), (300, False), (2, False), (4096, False)):
            Tp = -(-T // 32) * 32
            torch.manual_seed(T)
            y = torch.randn(1, 1, Tp, 6176) * 1.5
            prev_h = torch.zeros(1, 1, 3, 4096) if fresh else torch.randn(1, 1, 3, 4096)
            yd = P.up(y, ttnn.float32)
            prev = P.up(prev_h, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
            ref, _ = P.tconv(P.cols(yd, 0, 4096), prev, a["taps"], 1, T, 3)
            ref = host(ttnn.silu(ref))[0, 0, :T]
            pt = conv.zero_prev if fresh else conv.prev_tile(prev)
            taps = conv.taps_full(0, a["conv_taps"])
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            q, k, v = conv.run(yd, pt, taps)
            ttnn.synchronize_device(md)
            dt = time.perf_counter() - t0
            out = torch.cat([host(q), host(k), host(v)], -1)[0, 0, :T]
            err = float((out - ref).abs().max())
            rel = float((out - ref).norm() / ref.norm())
            good = rel < 4e-3
            ok &= good
            print(
                f"T={T} fresh={fresh}: maxabs {err:.4f} rel {rel:.5f} ({dt * 1e3:.3f} ms) {'ok' if good else 'BAD'}",
                flush=True,
            )
        print("PASS" if ok else "FAIL", flush=True)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
