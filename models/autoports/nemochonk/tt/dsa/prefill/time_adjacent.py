# SPDX-License-Identifier: Apache-2.0
"""Time the first and an interior projection with all rank buffers checked."""

import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .adjacent import bind


def markers(tape, schedule):
    # Markers on one chip share a cycle counter. Use a local origin and
    # unwrap the low 32 bits, even for a short run straddling rollover.
    for rank, shard in enumerate(ttnn.get_device_tensors(tape)):
        ticks = ttnn.to_torch(shard).to(torch.int64)
        delta = ((ticks - ticks[0, 0] + 2**31) % 2**32) - 2**31
        delta -= min(delta[:24, 0].min(), delta[48:, 0].min()).item()
        fields = [
            delta[:24, 1].max(),
            *delta[:24, 2:8].amax(0),
            delta[:24, 8].max(),
            *delta[48:80, 1:4].amax(0),
            delta[80:82, 3].max(),
            delta[82:84, 1].max(),
        ]
        assert all(0 < int(x) < 13500000 for x in fields)
        print(
            "adjacent markers",
            schedule or "control",
            rank,
            "us W1 mover start or weights, six packed, written, entry, last TP arrival, exit, sender, pull",
            [round(int(x) / 1350, 2) for x in fields],
            "sender heartbeat, input, fence",
            [[round(int(x) / 1350, 2) for x in row] for row in ticks[80:82, 4:7]],
            flush=True,
        )


class TimingAdjacent:
    def __init__(self, candidate, profile):
        self.candidate = candidate
        self.profile = profile
        self.calls = []

    def observe(self, pair, args, wide, offset, *, first256=False):
        assert pair.stage.adjacent_schedule == self.candidate
        self.calls.append((pair, args, wide, offset, first256))
        return bind(pair, args, wide, offset, first256=first256)

    def measure(self, rt):
        assert [x[3] for x in self.calls] == [0, *range(256, 3712, 384)]
        for pair, args, wide, offset, first in (self.calls[0], self.calls[5]):
            self.time_pair(rt, pair, args, wide, offset, first)

    def time_pair(self, rt, pair, args, wide, offset, first):
        x, projected, mixed, partial, n = args
        _, res, update, out = wide
        assert n == 384 and first == (offset == 0)
        rows = 256 if first else n
        generator = torch.Generator().manual_seed(273 + offset)
        for t in (res, mixed):
            rt.put(t, torch.randn(tuple(t.shape), generator=generator, dtype=torch.bfloat16))
        outputs = (
            (projected, 0, n),
            (partial, 0, rows),
            (x, offset + rows, n),
            (update, offset, rows),
            (out, 3 * offset, 3 * rows),
        )

        def snapshot():
            results = []
            for t, start, count in outputs:
                for shard in ttnn.get_device_tensors(t):
                    values = ttnn.to_torch(shard)
                    assert torch.isnan(values[:start]).all() and torch.isnan(values[start + count :]).all()
                    active = values[start : start + count].clone()
                    assert len(active) == count and torch.isfinite(active).all()
                    results.append(active.view(torch.uint8))
            assert len(results) == 20
            return results

        expected = None

        def trial(schedule, tape=None):
            nonlocal expected
            with patch.object(pair.stage, "adjacent_schedule", schedule):
                op = bind(pair, args, wide, offset, first256=first, profile=tape)
            for t, _, _ in outputs:
                rt.put(t, torch.full(tuple(t.shape), torch.nan, dtype=torch.bfloat16))
            op()
            rt.sync()
            got = snapshot()
            if expected is None:
                expected = got
            assert all(torch.equal(a, b) for a, b in zip(expected, got, strict=True))
            if tape is not None:
                markers(tape, schedule)
                return
            trace = rt.capture(op)
            try:
                times = []
                for _ in range(8):
                    start = time.perf_counter_ns()
                    for _ in range(24):
                        rt.replay(trace)
                    rt.sync()
                    times.append((time.perf_counter_ns() - start) / 24000)
                assert all(torch.equal(a, b) for a, b in zip(expected, snapshot(), strict=True))
                print(
                    "adjacent pair",
                    rows,
                    schedule or "control",
                    round(statistics.median(times[1:]), 3),
                    "us, 20 rank tensors exact",
                    flush=True,
                )
            finally:
                rt.release(trace)

        schedules = pair.stage.adjacent_choices if self.profile else (self.candidate,)
        for name in (None, *schedules, None):
            trial(name)
        if self.profile and not first:
            for name in (None, *schedules):
                trial(name, rt.zeros(84, 16, unsigned=True))
