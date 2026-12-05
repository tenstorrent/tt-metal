# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Time of the prefill GDN chunk rule per call (one chip's 8 heads, as tt/prefill.py calls it): the stock op (fused
default, phased), and ours (tt/gdn_chunk.py, Opts.gdn_fp32_state) split into its parts (the op's prep prim, the
(dl - 1) I tensor, our scan). Device sync around each part; median of --reps.
  SNAPSHOT=1 tools/devjob.sh gdn_time 900 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_gdn_chunk_time
"""

from __future__ import annotations

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.gdn_chunk import _T, BH, HK, C, GdnChunkFp32, K
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import fused_const_tiles

T = ttnn.transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, nargs="+", default=[1024, 8192])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    mesh = open_mesh()
    try:
        rep = ttnn.ReplicateTensorToMesh(mesh)
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,  # noqa: E731
                                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
        consts = fused_const_tiles(mesh)
        eye, tril, ones, masks = consts
        gdnc = GdnChunkFp32(mesh)
        ph = getattr(T, "ChunkGdnPhasedProgramConfig", None) or ttnn.ChunkGdnPhasedProgramConfig
        g0 = torch.Generator().manual_seed(0)
        for Sp in a.S:
            NC = Sp // C
            q = up(torch.randn(1, Sp, 512, generator=g0), ttnn.bfloat16)
            k = up(torch.randn(1, Sp, 512, generator=g0), ttnn.bfloat16)
            v = up(torch.randn(1, Sp, 1024, generator=g0), ttnn.bfloat16)
            g = up(-torch.rand(1, Sp, 8, generator=g0) * 0.1, ttnn.float32)
            b = up(torch.rand(1, Sp, 8, generator=g0), ttnn.float32)
            S0 = up(torch.zeros(1, 8, 128, 128), ttnn.float32)
            kw = dict(scale=K**-0.5, initial_state=S0, output_final_state=True, chunk_size=C, output_head_major=True,
                      eye=eye, tril=tril, ones=ones, masks=masks)  # fmt: skip

            def timed(fn):
                ts = []
                for r in range(a.reps + 1):  # rep 0 compiles
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    out = fn()
                    ttnn.synchronize_device(mesh)
                    if r:
                        ts.append(time.perf_counter() - t0)
                    for t in out if isinstance(out, (list, tuple)) else [out]:
                        ttnn.deallocate(t)
                return sorted(ts)[len(ts) // 2] * 1e3

            res = {}
            res["stock fused"] = timed(lambda: T.chunk_gated_delta_rule(q, k, v, g, b, **kw))
            res["stock phased"] = timed(lambda: T.chunk_gated_delta_rule(q, k, v, g, b, program_config=ph(), **kw))
            res["ours total"] = timed(lambda: gdnc.run(q, k, v, g, b, S0, consts))
            res["ours fused"] = timed(lambda: gdnc.run_fused(q, k, v, g, b, S0, consts))
            prep = lambda: _T.chunk_gdn_prep(q, k, v, g, b, eye, tril, ones, masks, chunk_size=C, v_flat=True,  # noqa: E731
                                             HV=BH, qk_norm=True, scale=K**-0.5, qk_flat=True, Hk=HK)  # fmt: skip
            res["ours: prep prim"] = timed(prep)
            res["ours: (dl - 1) I"] = timed(lambda: gdnc.dlm1(g, Sp))
            pre = prep()
            vbeta, nkd, qdecay, intra, kdec, dl_stock, tinv = pre
            dl = gdnc.dlm1(g, Sp)
            s0 = ttnn.reshape(S0, (BH, K, 128))

            def scan():
                o = ttnn.empty([BH, NC * C, 128], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
                fs = ttnn.empty([BH, K, 128], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
                gdnc._scan([vbeta, nkd, qdecay, intra, kdec, dl, tinv, s0], o, fs, NC)
                return [o, fs]

            res["ours: scan"] = timed(scan)
            for t in list(pre) + [dl]:
                ttnn.deallocate(t)
            for n_, ms in res.items():
                print(f"S {Sp:5d} {n_:20s} {ms:7.3f} ms", flush=True)
            for t in (q, k, v, g, b, S0):
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
