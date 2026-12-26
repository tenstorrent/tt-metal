# SPDX-License-Identifier: Apache-2.0
"""The device model behind tt/generator_vllm.py. Interface: backend_api.py, rules: serve/CONTRACT.md."""
import os
import time

import numpy as np

import ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, Backend, BackendPlan
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

NONE = 0x1FFFF  # token of a row that is not in use


class OneUser:
    """The one-user decode step as a trace, fed by its own tokens through the host's engram loop.

    Feeds (engram.py): number f answers the token consumed by one step. A steady step takes the feed the step before it
    published; force() is a feed of its own, so the one published by the step before it goes unused."""

    def __init__(self, m, weights, tables, layers=range(42), slots=1, bail=0, start=True):
        self.m, self.layers = m, list(layers)
        self.d = D.Decode(m, weights.ck, D.half_layers(self.layers, start=start, head=True), weights=weights, rings=slots, bail=bail)
        self.d.upload()
        self.feed, self.trace, self.loop = 0, None, None  # feed: the last number given out
        if tables is None:  # tests of steps without engram layers
            return
        a = m.worker_core_from_logical_core(ttnn.CoreCoord(*self.d.r.root))  # one core: see dec.hpp, evw_at
        base = self.d.l1.buffer_address() + M.EVR
        self.loop = E.TokenLoop(tables, list(m.get_device_ids()), [(a.x, a.y, a.x, a.y, base + i * M.EVS) for i in range(4)], max_bucket=16)
        self.d.host_page = self.loop.host_addr(0)

    def force(self, last3, pos, slot=0, sampling=GREEDY):
        """the next step consumes last3[2] at pos"""
        self.feed += 1
        if self.loop:
            self.loop.reload(self.feed, [[int(t) for t in last3]], [1])
        self.d.reload(int(last3[2]), pos, self.feed, slot, sampling.temperature, sampling.seed)

    def step(self, blocking=False):
        """submits one step; returns the feed number under which its token appears"""
        if self.trace is None:
            self.d.run()
        else:
            ttnn.execute_trace(self.m, self.trace, cq_id=0, blocking=blocking)
        self.feed += 1
        return self.feed

    def capture(self):
        """after one untraced step: the capture runs nothing"""
        t = ttnn.begin_trace_capture(self.m, cq_id=0)
        self.d.run()
        ttnn.end_trace_capture(self.m, t, cq_id=0)
        self.trace = t

    def token(self, feed, timeout_s=10.0):
        return int(self.loop.tokens(feed, timeout_s)[0])

    def close(self):
        if self.trace is not None:
            ttnn.release_trace(self.m, self.trace)
        if self.loop:
            self.loop.close()
