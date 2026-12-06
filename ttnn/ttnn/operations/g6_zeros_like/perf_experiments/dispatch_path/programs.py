# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dispatch_path variants of g6_zeros_like's cached program. Same plan (the op's own _pd.plan), same kernel body;
only where a core's (start_page, num_pages) lives changes, and with it what one dispatch copies on the host.

  base          the op's CachedProgram (per-core runtime args [start, num]; common [addr])
  common_table  no per-core runtime args; common args [addr, x0, y0, w, (start, num) per bounding-box cell]
  ct_table      no per-core runtime args; common args [addr]; the table is compile-time args
"""

from __future__ import annotations

from pathlib import Path

import ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like_program_descriptor as _pd

KERNEL = str(Path(__file__).parent / "kernels" / "writer_table.cpp")
RANGE_SOURCE = {"per_core": 0, "common_table": 1, "ct_table": 2}


def range_table(plan):
    """[x0, y0, w, (start, num) per cell of the plan's core bounding box]; cells with no core get (0, 0)."""
    xs = [c.core.x for c in plan.cores]
    ys = [c.core.y for c in plan.cores]
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
    cells = [0] * (2 * w * h)
    for c in plan.cores:
        i = (c.core.x - x0) + (c.core.y - y0) * w
        cells[2 * i] = c.start_page
        cells[2 * i + 1] = c.num_pages
    return [x0, y0, w] + cells


class TableProgram:
    """Built once per signature; descriptor_for patches only the address (common arg 0)."""

    def __init__(self, output_tensor, mode):
        p = _pd.plan(output_tensor)
        cb = ttnn.CBDescriptor(
            total_size=p.zero_scratch_bytes,
            core_ranges=p.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=_pd.CB_ZERO_PAGE, data_format=output_tensor.dtype, page_size=p.page_size
                )
            ],
        )
        ct = [_pd.CB_ZERO_PAGE, p.page_size, p.zero_scratch_bytes, p.bank_run_stride, p.head_pages, p.shard_stride]
        ct.append(RANGE_SOURCE[mode])
        ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
        table = range_table(p)
        rt = ttnn.RuntimeArgs()
        self._tail = []
        if mode == "per_core":
            for c in p.cores:
                rt[c.core.x][c.core.y] = [c.start_page, c.num_pages]
        elif mode == "common_table":
            self._tail = table
            assert 1 + len(table) <= 341, len(table)
        else:
            ct.extend(table)
        self._writer = ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=p.all_cores,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=[output_tensor.buffer_address()] + self._tail,
            config=ttnn.DataMovementConfigDescriptor(processor=_pd.WRITER_PROCESSOR, noc=_pd.WRITER_NOC),
        )
        self._cbs = [cb]
        self.mode = mode
        self.num_cores = len(p.cores)

    def descriptor_for(self, output_tensor) -> ttnn.ProgramDescriptor:
        if self._tail:
            self._writer.common_runtime_args = [output_tensor.buffer_address()] + self._tail
        else:
            self._writer.common_runtime_args = [output_tensor.buffer_address()]
        return ttnn.ProgramDescriptor(kernels=[self._writer], semaphores=[], cbs=self._cbs)


def make(output_tensor, variant):
    if variant == "base":
        return _pd.build(output_tensor)
    return TableProgram(output_tensor, variant)


class MemoProgram:
    """ct_table plus a per-address memo of the built dispatch object: a call whose output address was seen
    recently (an optional_tensor reused, or an allocator that hands back a freed buffer) skips the Python
    descriptor build. The descriptor holds no buffer reference, only the uint32 address, so reuse is safe.
    mpd=True memoizes a MeshProgramDescriptor over the device's full mesh (what generic_op's SPMD overload
    builds in C++ on every call) instead of the ProgramDescriptor."""

    MEMO_SIZE = 8

    def __init__(self, output_tensor, mpd):
        self._inner = TableProgram(output_tensor, "ct_table")
        self._mpd = mpd
        self._range = ttnn.MeshCoordinateRange(output_tensor.device().shape) if mpd else None
        self._memo = {}
        self.num_cores = self._inner.num_cores

    def descriptor_for(self, output_tensor):
        addr = output_tensor.buffer_address()
        d = self._memo.get(addr)
        if d is None:
            d = self._inner.descriptor_for(output_tensor)
            if self._mpd:
                d = ttnn.MeshProgramDescriptor({self._range: d})
            if len(self._memo) >= self.MEMO_SIZE:
                self._memo.clear()
            self._memo[addr] = d
        return d


_make_plain = make


def make(output_tensor, variant):
    if variant == "ct_memo":
        return MemoProgram(output_tensor, mpd=False)
    if variant == "ct_mpd_memo":
        return MemoProgram(output_tensor, mpd=True)
    return _make_plain(output_tensor, variant)
