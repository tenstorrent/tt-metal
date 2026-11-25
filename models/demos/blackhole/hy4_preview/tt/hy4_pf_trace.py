# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""B52 (HY4_B52_PFTRACE=1, default OFF): a metal trace of a START-INDEPENDENT segment of the prefill chunk body (static shapes, persistent input / output buffers): the host replays one
trace instead of dispatching its ~50-150 ops (the chain prefill is host-dispatch bound on the 32-chip mesh).

Protocol (D75-1): every persistent tensor (``inp`` / ``out``) is allocated BEFORE the capture, all traces are captured in one burst (``capture_all``) before the eager prefill allocates anything else;
the output is a persistent buffer that the NEXT replay of the same segment overwrites: the caller must consume it (or clone it) before that and must not deallocate it."""
import os

import ttnn


class SegTrace:
    def __init__(self, md, fn, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        self.md, self.fn = md, fn
        self.inp = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, ttnn.DRAM_MEMORY_CONFIG)
        self.out = None
        self.tid = None
        # HY4_B52_OUTCOPY=1: the persistent output is allocated HERE (before the plug / capture) and the traced function ends with a copy into it, so the only allocations
        # inside the capture are intermediates, all freed before the end: after the capture they form ONE contiguous hole that the plug can be re-allocated over exactly.
        self.outcopy = os.environ.get("HY4_B52_OUTCOPY", "0") == "1"
        if self.outcopy:
            self.out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, ttnn.DRAM_MEMORY_CONFIG)

    def capture(self):
        md = self.md
        warm = self.fn(
            self.inp
        )  # compile / populate every program cache and lazily created persistent tensor outside the capture
        if self.outcopy:
            ttnn.copy(warm, self.out)  # warm the copy program too
        ttnn.synchronize_device(md)
        ttnn.deallocate(warm)
        self.tid = ttnn.begin_trace_capture(md, cq_id=0)
        if self.outcopy:
            r = self.fn(self.inp)
            ttnn.copy(r, self.out)
            ttnn.deallocate(r)
        else:
            self.out = self.fn(self.inp)
        ttnn.end_trace_capture(md, self.tid, cq_id=0)
        ttnn.synchronize_device(md)

    def run(self, h):
        ttnn.copy(h, self.inp)
        ttnn.execute_trace(self.md, self.tid, cq_id=0, blocking=False)
        return self.out

    def release(self):
        if self.tid is not None:
            ttnn.release_trace(self.md, self.tid)
            self.tid = None
