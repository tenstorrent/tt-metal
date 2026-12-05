# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P3 ``gdn_step`` in the model (b2-gdn): the p3 kernel preset plus the head-major, DRAM height-sharded GDN state.

Off by default (the old interleaved ``[rows, 8, 128, 128]`` state and the 141 us kernel stay the fallback). ``QWEN4_GDN_P3=1`` turns on both
halves, which only make sense together (RESULT.md "State layout contract" of b2-gdn):

* ``configure()``  selects ``QWEN4_GDN_PRESET=p3``; ``gdn_step`` reads its knobs when it is first imported, so the layer factory calls this
  before the layer module is imported, and it raises if ``gdn_step`` was imported earlier without the preset.
* ``alloc_state`` / ``write_state`` / ``read_state``  the layer's recurrent state as ``[HEADS, rows, 128, 128]`` fp32 height-sharded over the
  DRAM banks (one head per bank; ``gdn_step.state_memory_config``) instead of ``[rows, HEADS, 128, 128]`` interleaved. Callers keep passing and
  receiving the lane-major ``[rows, HEADS, 128, 128]`` torch layout.
"""

from __future__ import annotations

import os
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

ENV = "QWEN4_GDN_P3"
GDN_STEP = "models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_step"


def enabled() -> bool:
    return (
        os.environ.get(ENV, "1") == "1"
    )  # coordinator: P3 is the default (bit-identical to the old layout, -1.07 ms/step); QWEN4_GDN_P3=0 turns it off


def configure() -> None:
    """Select the p3 preset (a no-op unless ``QWEN4_GDN_P3=1``); call before ``gdn_step`` is first imported."""
    if not enabled():
        return
    # 40 layers keep ~880 KB of persistent L1 per core (30 layers' conv ring + taps, the experts workspace): the preset's DEPTH_OUT=3
    # (64 KB more output CB than the default) no longer fits next to it ("static CB region clashes with L1 buffers"); 2 is the default size
    os.environ.setdefault("QWEN4_GDN_DEPTH_OUT", "2")
    os.environ.setdefault("QWEN4_GDN_PRESET", "p3")
    gs = sys.modules.get(GDN_STEP)
    if gs is not None and gs.SPLIT_TILES == 0:
        raise RuntimeError(
            f"gdn_step was imported before the p3 preset was selected: set {ENV}=1 in the process environment"
        )


def _memory_config(rows: int, mesh):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

    return gs.state_memory_config(rows, mesh)


def _host(state: torch.Tensor | None, rows: int) -> torch.Tensor:
    """Lane-major ``[rows, HEADS, 128, 128]`` (None = zeros) -> the head-major host tensor."""
    state = torch.zeros(rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM) if state is None else state
    return state.float().permute(1, 0, 2, 3).contiguous()


def alloc_state(mesh, rows: int, state: torch.Tensor | None = None):
    return ttnn.from_torch(
        _host(state, rows),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=_memory_config(rows, mesh),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def write_state(dev, rows: int, state: torch.Tensor | None = None) -> None:
    """Overwrite the sharded state in place (device-side copy: a host-to-device copy cannot target a sharded buffer)."""
    mesh = dev.device()
    fresh = alloc_state(mesh, rows, state)
    ttnn.copy(fresh, dev)
    ttnn.synchronize_device(mesh)
    ttnn.deallocate(fresh)


def read_state(dev) -> torch.Tensor:
    """The state as lane-major ``[rows, HEADS, 128, 128]`` fp32 on the host."""
    t = ttnn.to_torch(dev).float().reshape(D.HEADS, -1, D.HEAD_DIM, D.HEAD_DIM)
    return t.permute(1, 0, 2, 3).contiguous()
