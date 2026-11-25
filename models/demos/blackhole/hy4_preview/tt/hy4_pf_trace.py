# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""B52 (HY4_B52_PFTRACE=1, default OFF): a metal trace of a START-INDEPENDENT segment of the prefill chunk body (static shapes, persistent input / output buffers): the host replays one
trace instead of dispatching its ~50-150 ops (the chain prefill is host-dispatch bound on the 32-chip mesh).

Protocol (D75-1): every persistent tensor (``inp`` / ``out``) is allocated BEFORE the capture, all traces are captured in one burst (``capture_all``) before the eager prefill allocates anything else;
the output is a persistent buffer that the NEXT replay of the same segment overwrites: the caller must consume it (or clone it) before that and must not deallocate it."""
import ttnn


class SegTrace:
    def __init__(self, md, fn, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        self.md, self.fn = md, fn
        self.inp = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, ttnn.DRAM_MEMORY_CONFIG)
        self.out = None
        self.tid = None

    def capture(self):
        md = self.md
        warm = self.fn(
            self.inp
        )  # compile / populate every program cache and lazily created persistent tensor outside the capture
        ttnn.synchronize_device(md)
        ttnn.deallocate(warm)
        self.tid = ttnn.begin_trace_capture(md, cq_id=0)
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
