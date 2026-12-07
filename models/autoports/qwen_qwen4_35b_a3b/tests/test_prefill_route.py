# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device routing (prefill.route_dev: ttnn.topk on the fp32 router logits) == host routing (route_host: torch.topk
on the read-back logits): same top-8 sets per token (rows with an injected exact tie at the 8th place may take either
tied expert), the selected logits bitwise, weights within 1e-6; plus the
time of each path (readback + host top-k vs device top-k + small readback) per layer.

  SNAPSHOT=1 tools/devjob.sh pf_route 600 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_route.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, nargs="*", default=[2000, 4096, 32768])
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    mesh = open_mesh()
    ok = True
    g = torch.Generator().manual_seed(0)
    try:
        for S in a.S:
            Sp = (S + 127) // 128 * 128
            lg = torch.randn(Sp, 256, generator=g) * 2
            lg[: S // 4, 100] = lg[: S // 4, 7]
            t = ttnn.from_torch(lg.reshape(PF.NCHIP, 1, Sp // PF.NCHIP, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
            ih, wh = PF.route_host(PF.rows_of(t, S))
            idv, wdv = PF.route_dev(t, S)
            vh = lg[:S].gather(1, ih)
            vd = lg[:S].gather(1, idv)
            # rows with an injected exact tie may pick either tied expert at the 8th place; elsewhere the sets match
            same_set = torch.equal(ih[S // 4 :].sort(1).values, idv[S // 4 :].sort(1).values)
            swaps = int((ih.sort(1).values != idv.sort(1).values).any(1).sum())
            same_val = torch.equal(vh, vd)  # sorted descending in both: equal values position by position
            wdiff = (wh - wdv).abs().max().item()
            ok &= same_set and same_val and wdiff < 1e-6
            th = td = 0.0
            for _ in range(a.reps):
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                PF.route_host(PF.rows_of(t, S))
                th += time.time() - t0
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                PF.route_dev(t, S)
                td += time.time() - t0
            print(
                f"S {S}: top-8 sets equal {same_set}, selected logits equal {same_val}, weight max diff {wdiff:.1e}; "
                f"ms/layer host route {th / a.reps * 1e3:.2f}, device top-k route {td / a.reps * 1e3:.2f}"
            )
            ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
