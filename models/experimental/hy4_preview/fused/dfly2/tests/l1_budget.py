# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The L1 budget of a decode model on the mock (spec hy4_specs/dfly2_device_spec.md 3.4 R6): the L1 tensors a core,
the lowest L1 tensor's address, the largest set of program-allocated circular buffers of the programs prepared while
``ProgramBuffers`` was on, and what is left between the two (fused/mtp/tests/test_draft_ring.py's method: a core's
allocatable L1 - tensors - the largest program's own buffers). Nothing here runs a program.
"""

from __future__ import annotations

import ttnn
from models.experimental.hy4_preview.fused.model import reserve as RS


def program_buffers(desc, mesh_shape):
    """The largest set of program-allocated circular buffers on one core of a MeshProgramDescriptor: (bytes, chip,
    core) (tensor-backed buffers take nothing more)."""
    rows, cols = mesh_shape
    worst = (0, None, None)
    for coord in [(r, c) for r in range(rows) for c in range(cols)]:
        mc = ttnn.MeshCoordinate(*coord)
        try:
            prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        except Exception:
            continue
        per_core = {}
        for cb in prog.cbs:
            backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
            if backed:
                continue
            for c in ttnn.corerange_to_cores(cb.core_ranges):
                per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
        if per_core:
            core = max(per_core, key=per_core.get)
            if per_core[core] > worst[0]:
                worst = (per_core[core], coord, core)
    return worst


class ProgramBuffers:
    """While on (a context), every program prepared through ttnn.experimental.prepare_generic_op (the mock's
    launch) is measured: ``worst`` = (bytes, chip, core, the program's index in the order prepared); ``count``."""

    def __init__(self, mesh_shape):
        self.shape, self.worst, self.count = tuple(mesh_shape), (0, None, None, None), 0

    def __enter__(self):
        self._real = ttnn.experimental.prepare_generic_op

        def wrapped(io, desc):
            out = self._real(io, desc)
            b = program_buffers(desc, self.shape)
            if b[0] > self.worst[0]:
                self.worst = (*b, self.count)
            self.count += 1
            return out

        ttnn.experimental.prepare_generic_op = wrapped
        return self

    def __exit__(self, *exc):
        ttnn.experimental.prepare_generic_op = self._real
        return False


L1_BYTES = 1536 * 1024  # a Blackhole worker core's L1


def report(mesh, buffers: ProgramBuffers | None = None, worker_l1_size: int | None = None) -> dict:
    """{"core": a core's allocatable L1 (the bank's size), "tensors": L1 tensors a core, "lowest": the lowest L1
    tensor's address, "buffers": the largest program buffer set measured, "spare": core - tensors - buffers (as if
    the tensors had no gaps: test_draft_ring.py's figure); with ``worker_l1_size`` (what the mesh was opened with):
    "buffers_end" = where the largest set ends (L1_BYTES - worker_l1_size + buffers: the programs' buffers start at
    the bottom of the worker L1) and "margin" = lowest - buffers_end, the bytes between that end and the lowest
    tensor (what a clash message measures)}."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    core, tensors = int(view.total_bytes_per_bank), int(view.total_bytes_allocated_per_bank)
    lowest = min((a for (_, a) in RS.buffers(mesh, "L1")), default=None)
    out = {"core": core, "tensors": tensors, "lowest": lowest}
    if buffers is not None:
        out.update(buffers=buffers.worst[0], where=buffers.worst[1:], programs=buffers.count)
        out["spare"] = core - tensors - buffers.worst[0]
        if worker_l1_size is not None and lowest is not None:
            out["buffers_end"] = L1_BYTES - int(worker_l1_size) + buffers.worst[0]
            out["margin"] = lowest - out["buffers_end"]
    return out
