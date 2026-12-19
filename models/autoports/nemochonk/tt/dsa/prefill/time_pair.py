# SPDX-License-Identifier: Apache-2.0
"""Isolate one existing adjacent DSA projection pair after full-window checks."""
import statistics
import time
from pathlib import Path

import torch

import ttnn

from .adjacent import bind

FLAGS = ("DSA_DIAGNOSTIC_HOT", "DSA_DIAGNOSTIC_ROWS", "DSA_DIAGNOSTIC_SHORT_K")


class TimingPair:
    def __init__(self):
        self.saved = None

    def observe(self, pair, args, wide, offset):
        assert not (pair.stage.retain_down or pair.stage.stash_up)
        self.saved = pair, args, wide, offset
        return bind(pair, args, wide, offset)

    def measure(self, rt):
        pair, args, wide, offset = self.saved
        _, projected, _, _, n = args
        _, _, update, out = wide
        assert n == 384

        def snapshot():
            return [
                ttnn.to_torch(shard).clone() for x in (projected, update, out) for shard in ttnn.get_device_tensors(x)
            ]

        expected = None

        def trial(up, down):
            nonlocal expected

            def flags(left, right):
                for kernels, mask in ((left, up), (right, down)):
                    assert [Path(k.kernel_source).name for k in kernels] == [
                        "read.cpp",
                        "dsa_io.cpp",
                        "dsa_compute.cpp",
                    ]
                    for i, (kernel, key) in enumerate(zip(kernels, FLAGS, strict=True)):
                        if mask >> i & 1:
                            kernel.defines = [*kernel.defines, (key, "1")]

            op = bind(pair, args, wide, offset, diagnostic=flags)
            op()
            rt.sync()
            trace = rt.capture(op)
            try:
                times = []
                for _ in range(8):
                    start = time.perf_counter_ns()
                    for _ in range(24):
                        rt.replay(trace)
                    rt.sync()
                    times.append((time.perf_counter_ns() - start) / 24000)
                print("projection diagnostic", n, up, down, round(statistics.median(times[1:]), 3), "us", flush=True)
                if not up and not down:
                    got = snapshot()
                    if expected is None:
                        expected = got
                    else:
                        for x, y in zip(expected, got, strict=True):
                            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                        print("projection diagnostic restored", len(got), "rank tensors", flush=True)
            finally:
                rt.release(trace)

        # Only the two unmasked controls produce valid output. Never
        # replay attention or any scored path with these scratch tensors.
        trial(0, 0)
        for mask in (1, 2, 4, 5, 7):
            for up, down in ((mask, 0), (0, mask), (mask, mask)):
                trial(up, down)
        trial(0, 0)
