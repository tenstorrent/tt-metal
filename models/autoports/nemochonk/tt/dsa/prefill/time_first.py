# SPDX-License-Identifier: Apache-2.0
"""Compare an asymmetric launch to the same two serial projections."""

import statistics
import time

import torch

import ttnn

from .adjacent import bind, sequence


class TimingFirst:
    def __init__(self):
        self.pair = self.serial = self.joined = None

    def observe(self, sizes, windows):
        assert sizes == [256] + [384] * 10 and self.serial is None
        self.serial = (windows[0].parts[2], windows[1].parts[0])
        ops = sequence(sizes, windows)
        assert len(ops) == 23
        self.joined = ops[2]
        return ops

    def capture(self, pair, args, wide, offset, *, first256=False):
        if first256:
            assert not offset and self.pair is None
            self.pair = args, wide
        return bind(pair, args, wide, offset, first256=first256)

    def measure(self, rt):
        args, wide = self.pair
        x, projected, mixed, partial, n = args
        _, res, update, out = wide
        assert n == 384
        generator = torch.Generator().manual_seed(272)
        for t in (res, mixed):
            rt.put(t, torch.randn(tuple(t.shape), generator=generator, dtype=torch.bfloat16))
        outputs = ((projected, 0, 384), (partial, 0, 256), (x, 256, 384), (update, 0, 256), (out, 0, 768))

        def snapshot():
            results = []
            for t, start, count in outputs:
                for shard in ttnn.get_device_tensors(t):
                    rows = ttnn.to_torch(shard)
                    assert torch.isnan(rows[:start]).all() and torch.isnan(rows[start + count :]).all()
                    value = rows[start : start + count].clone()
                    assert len(value) == count and torch.isfinite(value).all()
                    results.append(value)
            assert len(results) == 20
            return results

        def serial():
            for op in self.serial:
                op()

        expected = None
        for op in (serial, self.joined, serial):
            for t, _, _ in outputs:
                rt.put(t, torch.full(tuple(t.shape), torch.nan, dtype=torch.bfloat16))
            op()
            rt.sync()
            got = snapshot()
            if expected is None:
                expected = got
            for xval, y in zip(expected, got, strict=True):
                assert torch.equal(xval.view(torch.uint8), y.view(torch.uint8))
            trace = rt.capture(op)
            try:
                times = []
                for _ in range(8):
                    start = time.perf_counter_ns()
                    for _ in range(24):
                        rt.replay(trace)
                    rt.sync()
                    times.append((time.perf_counter_ns() - start) / 24000)
                for xval, y in zip(expected, snapshot(), strict=True):
                    assert torch.equal(xval.view(torch.uint8), y.view(torch.uint8))
                print(
                    "first pair",
                    int(op == self.joined),
                    round(statistics.median(times[1:]), 3),
                    "us, 20 rank tensors exact",
                    flush=True,
                )
            finally:
                rt.release(trace)
