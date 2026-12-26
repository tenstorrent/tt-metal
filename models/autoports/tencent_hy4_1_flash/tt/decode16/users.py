# SPDX-License-Identifier: Apache-2.0
"""The 16-user decode step as a trace, beside the one-user step (tt/backend.py OneUser) whose state it uses: rings, pool, page tables,
weights, the host's engram loop and its feed numbers. After a switch in either direction the next step must be a forced one."""
import numpy as np

import ttnn
from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as D

U = D.U


class SixteenUsers:
    def __init__(self, one, bail=0):
        self.one, self.m, self.trace = one, one.m, None
        items = [x for x in one.d.items if x[0] != D.START and x[0] != D.HEAD]
        items = [x for x in one.d.items if x[0] == D.START] + items + [x for x in one.d.items if x[0] == D.HEAD]
        self.d = D.Decode16(one.m, one.d.w.ck, items, bail=bail, weights=one.d.w, arena=one.d.arena, share=one.d)
        if one.loop:
            self.d.host_page = one.loop.host_addr(0)
        self.d.upload()

    def force(self, last3, pos, slot, sampling):
        """16 rows: the next step consumes last3[u][2] at pos[u]; pos -1: row not in use"""
        o = self.one
        if self.d.arena and self.d.arena.load("sixteen"):
            ttnn.synchronize_device(self.m)  # the host's rows must not come before the image that clears their flags
        o.feed += 1
        o.forced += 1
        if o.forced % 8 == 0:  # the host's loop holds a limited number of reloads
            ttnn.synchronize_device(self.m)
        if o.loop:
            o.loop.reload(o.feed, [[int(t) for t in x] for x in last3], [int(p >= 0) for p in pos])
        self.d.reload([int(x[2]) for x in last3], pos, o.feed, slot, [s.temperature for s in sampling], [s.seed for s in sampling])

    def step(self, blocking=False):
        """submits one step; returns the feed number under which its tokens appear"""
        if self.trace is None:
            self.d.run()
        else:
            ttnn.execute_trace(self.m, self.trace, cq_id=0, blocking=blocking)
        self.one.feed += 1
        return self.one.feed

    def capture(self):
        """after one untraced step: the capture runs nothing"""
        t = ttnn.begin_trace_capture(self.m, cq_id=0)
        self.d.run()
        ttnn.end_trace_capture(self.m, t, cq_id=0)
        self.trace = t

    def tokens(self, feed, timeout_s=10.0):
        """the 16 ids by row; a row not in use has none (0x1ffff)"""
        return self.one.loop.tokens(feed, timeout_s)

    def read_logits(self):
        """[16, 120832] of the last step"""
        return self.d.read_logits()

    def close(self):
        if self.trace is not None:
            ttnn.release_trace(self.m, self.trace)
            self.trace = None
