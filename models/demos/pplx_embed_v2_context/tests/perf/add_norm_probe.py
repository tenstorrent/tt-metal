# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Error and traced time of the core-local add + RMSNorm on random rows, for settings of tt/fused_norm.py.

    python add_norm_probe.py --rows 33,132 old:SPLIT_SUM=0 new:SPLIT_SUM=1"""

import argparse

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.text_ops import replay
from models.demos.pplx_embed_v2_context.tt import fused_norm, placement

FID = {f"HiFi{i}": getattr(ttnn.MathFidelity, f"HiFi{i}") for i in (2, 3, 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="33,132")
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("variants", nargs="+")
    a = p.parse_args()
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        W, eps = 1024, 1e-6
        torch.manual_seed(0)
        g = 0.5 + torch.rand(W)
        gamma, rows = fused_norm.make_gamma(g, dev, zero_centered=False), fused_norm.make_gamma_rows(g, dev)
        rows16 = fused_norm.make_gamma_rows16(g, dev)
        empty = replay(dev, lambda: None, 1)
        for r in [int(x) for x in a.rows.split(",")]:
            shape = (1, 1, 32 * r, W)
            big = torch.ones(W)
            big[::97] = 25.0
            x, d = ((torch.randn(shape) * big).bfloat16().float() for _ in range(2))
            up = lambda t: ttnn.from_torch(
                t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG
            )  # noqa: E731
            tx, td, tz = up(x), up(d), up(torch.zeros(shape))
            norm = lambda y: y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * g  # noqa: E731
            w1, w2 = x + d, x + d + d
            kw = dict(
                eps=eps,
                norm_dtype=ttnn.bfloat8_b,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                logical_shape=shape,
                gamma_rows=rows,
                gamma_rows16=rows16,
            )
            for v in a.variants:
                name, _, kv = v.partition(":")
                for s in filter(None, kv.split(",")):
                    k, val = s.split("=")
                    setattr(fused_norm, k, FID[val] if val in FID else int(val))
                with placement.few_rows(32 * r, True):
                    y, n1 = fused_norm.add_rms_norm(tx, td, gamma, y_local=True, **kw)
                    _, n2 = fused_norm.add_rms_norm(y, td, gamma, a_local=True, y_local=True, y_inplace=True, **kw)
                    y3, n3 = fused_norm.add_rms_norm(
                        y, tz, gamma, a_local=True, y_memory_config=ttnn.L1_MEMORY_CONFIG, **kw
                    )
                    errs = []
                    for t, w in ((n1, norm(w1)), (n2, norm(w2)), (n3, norm(w2)), (y3, w2)):
                        e = ttnn.to_torch(t).float()[:, :, : 32 * r]
                        errs.append(
                            f"{float((e - w).norm() / w.norm()):.5f}/{float((e * w).sum() / (w * w).sum()) - 1:+.5f}"
                        )
                        ttnn.deallocate(t)

                    def one():
                        ttnn.deallocate(
                            fused_norm.add_rms_norm(y, tz, gamma, a_local=True, y_local=True, y_inplace=True, **kw)[1]
                        )

                    us = (replay(dev, one, a.reps) - empty) / a.reps
                    ttnn.deallocate(y)
                print(
                    f"ADDNORM rows {r} {name:12s} {us:6.2f} us  error/scale n first {errs[0]} local {errs[1]} last {errs[2]} y {errs[3]}",
                    flush=True,
                )
            for t in (tx, td, tz):
                ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
