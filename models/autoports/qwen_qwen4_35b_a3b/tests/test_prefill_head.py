# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LM head read from the decode copy (prefill_dense.HeadFromDecode on a decode-layout Matvec of lm_head, bf8, built
as mk/head_stage.py builds it) == the prefill cache's lm_head matmul, bitwise, on random last-token rows; and the
DRAM it holds after the call (the transient scratch is freed).

  SNAPSHOT=1 tools/devjob.sh pf_head 600 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_head.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402


def main():
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_dense import HeadFromDecode

    lm = Checkpoint().get("lm_head.weight")
    V = lm.shape[0] // PF.NCHIP
    ws = [lm[c * V : (c + 1) * V].float().T.contiguous() for c in range(PF.NCHIP)]
    mesh = open_mesh()
    ok = True
    try:
        b = MkBuilder(mesh, batch=1, rpb=3)
        xd = ttnn.from_torch(torch.zeros(1, 1, b.tr, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             tile=ttnn.Tile([b.tr, TILE]), device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        mv = b.add(Matvec("lm_head", ws, b.add(XFeed("xh", (4, 4), 2048, x_dram=xd)), wdtype="bf8", out_dtype="fp32"))
        b.build()
        del ws
        head = PW.load(mesh, "head", names=["lm_head"])
        hd = HeadFromDecode(mesh, mv)
        cfg = PF._cfg()[PF.Opts().dense_fid]
        xr = ttnn.from_torch(torch.randn(1, 1, 32, 2048, generator=torch.Generator().manual_seed(0)),
                             dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ref = ttnn.matmul(xr, head["lm_head"], dtype=ttnn.float32, compute_kernel_config=cfg,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        out = hd.logits(xr, cfg)  # compile
        ttnn.deallocate(out)
        ttnn.synchronize_device(mesh)
        d0 = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
        t0 = time.time()
        out = hd.logits(xr, cfg)
        ttnn.synchronize_device(mesh)
        dt = time.time() - t0
        rc, oc = PF.chips(ref), PF.chips(out)
        eq = all(torch.equal(r.reshape(32, -1)[:, :V], o.reshape(32, -1)[:, :V]) for r, o in zip(rc, oc))
        ttnn.deallocate(out)
        ttnn.synchronize_device(mesh)
        d1 = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
        print(
            f"lm_head from the decode copy == prefill cache lm_head: {eq}; {dt * 1e3:.1f} ms (4 gathered slices + "
            f"matmuls); DRAM per bank after == before: {d1 == d0} ({d0} -> {d1})"
        )
        ok = eq and d1 == d0
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
