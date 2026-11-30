# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (Galaxy, ~5 min): what the sampled verify / MTP head adds on device over the greedy head, per piece, at
the row counts of a decode step (4 rows per chip) and a k = 3 verify / MTP-verify row family (16).

A Gumbel-coupled sampled step's verify and MTP traces each run, on the head's fp32 logits [1, 1, rows, vocab / cols]
per chip: the greedy head (_greedy_device: untilize, argmax, gather), the candidate program (LMCandidatesOp: each
chip's best K logits per row and its own greedy pick), the device draw (DeviceSampler.sample: ~1.1 ms traced)
and they keep the ROW_MAJOR logits for the coverage fallback. The greedy traces run only the greedy head. The 48-layer
split (2026-11-29) put the sampled verify + MTP replays ~24 ms over the greedy ones; this times each piece, traced
(one trace per piece, replayed REPLAYS times, event-synchronized mean), on random logits of the real shape:
- "untilize": the ROW_MAJOR copy of the logits (what _greedy_device and the fallback keep);
- "greedy": untilize + argmax + gather (_greedy_device);
- "candidates K=64": LMCandidatesOp at CANDIDATES_PER_CHIP (today's), and "candidates K=32" (top_k <= 32: no chip needs
  more than 32 candidates).
No assertion beyond the programs running; the numbers decide what to cut."""

import time

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.lm_head_topk import LMCandidatesOp
from models.demos.qwen38_flash_next.tt.sampling import CANDIDATES_PER_CHIP
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

REPLAYS = 50
VOCAB = 248320  # Flash-Next's vocabulary (the LM head's columns), split over the mesh row's chips


def _traced_ms(mesh, run):
    """One trace of run() (it returns the tensors it made), replayed REPLAYS times -> mean ms per replay."""
    for t in run():  # compile
        ttnn.deallocate(t)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = run()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(REPLAYS):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    ms = 1e3 * (time.perf_counter() - t0) / REPLAYS
    ttnn.release_trace(mesh, tid)
    for t in outs:
        ttnn.deallocate(t)
    return ms


@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
def test_sampled_head_cost_galaxy(mesh_device):
    rows, cols = mesh_device.shape
    part = VOCAB // cols
    g = torch.Generator().manual_seed(5)
    for users in (cols, 4 * cols):
        logits = ttnn.from_torch(
            torch.randn(1, 1, users, part, generator=g) * 4,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

        def untilize():
            return [ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)]

        def greedy():  # Qwen38FlashNextModel._greedy_device
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            idx = ttnn.argmax(rm, dim=-1, keepdim=True)
            return [rm, idx, ttnn.gather(rm, dim=-1, index=idx)]

        ops = {k: LMCandidatesOp(mesh_device, users, part, k) for k in (CANDIDATES_PER_CHIP, 32)}
        times = {"untilize": _traced_ms(mesh_device, untilize), "greedy": _traced_ms(mesh_device, greedy)}
        for k, op in ops.items():
            times[f"candidates K={k}"] = _traced_ms(mesh_device, lambda op=op: list(op(logits)))
        print(f"HEAD_COST users {users}: " + ", ".join(f"{name} {ms:.3f} ms" for name, ms in times.items()))
        ttnn.deallocate(logits)
