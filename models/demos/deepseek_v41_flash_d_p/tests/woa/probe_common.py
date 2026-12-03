# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Op-probe helpers of the wo_a / wq_b / wo_b bank probes (tests/woa/test_qbob_bank_probe.py): replicated uploads,
per-chip read-back, and the device us a call by the real-time profiler (slowest chip, ITERS calls a section). Moved
here from tests/woa/test_woa_probe.py when CU.3 removed that probe (WA.2 step 0, a decided question: bringup/REMOVED.md)."""

from __future__ import annotations

import torch

import ttnn
from models.demos.common.bringup.testing import profiler

ITERS = 20
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _rep(mesh, t, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chips(t) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _maxdiff(a, b) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(_chips(a), _chips(b)))


def time_us(mesh, cands: list) -> dict:
    """cands: [(tag, fn)], fn() -> an output tensor (freed here). Device us a call of each (rt profiler, slowest chip,
    ITERS calls in one section) and the per-chip us ({tag: (us, {chip: us})})."""
    for _, fn in cands:  # (warm: every program built before the profiler starts)
        ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh)
    profiler.enable(mesh, rt=True)
    try:
        for tag, fn in cands:
            profiler.signpost(tag)
            outs = [fn() for _ in range(ITERS)]
            profiler.signpost("gap")
            ttnn.synchronize_device(mesh)
            for o in outs:
                ttnn.deallocate(o)
        profiler.signpost("end")
        profiler.finish_rt()
        prof = profiler.result()
    finally:
        profiler.disable()
    res = {}
    for tag, _ in cands:
        per = {c: ns / ITERS / 1e3 for c, ns in prof["kernel_ns_dev"].get(tag, {}).items()}
        res[tag] = (prof["kernel_ns"].get(tag, float("nan")) / ITERS / 1e3, per)
    return res
