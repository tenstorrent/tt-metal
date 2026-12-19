# SPDX-License-Identifier: Apache-2.0
"""Check intermediate rank bytes and bracket the tiled projection timing."""

import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .adjacent import bind


class TimingTiles:
    def __init__(self):
        self.calls = []

    def observe(self, pair, args, wide, offset):
        assert pair.stage.tiled_up and args[-1] == 384
        self.calls.append((pair, args, wide, offset))
        return bind(pair, args, wide, offset)

    def measure(self, rt):
        assert len(self.calls) == 9
        # A nonzero interior address, including a nonempty following window.
        pair, args, wide, offset = self.calls[4]
        x, projected, mixed, partial, n = args
        _, res, update, out = wide
        assert offset == 256 + 4 * n
        assert len({t.buffer_address() for t in (x, projected, mixed, partial, res, update, out)}) == 7
        generator = torch.Generator().manual_seed(271)
        for t in (res, mixed):
            rt.put(t, torch.randn(tuple(t.shape), generator=generator, dtype=torch.bfloat16))
        outputs = (
            (projected, 0, n),
            (partial, 0, n),
            (x, offset + n, n),
            (update, offset, n),
            (out, 3 * offset, 3 * n),
        )

        def snapshot():
            values = [
                ttnn.to_torch(t)[start : start + rows].clone()
                for buf, start, rows in outputs
                for t in ttnn.get_device_tensors(buf)
            ]
            assert len(values) == 20 and all(torch.isfinite(v).all() for v in values)
            return values

        expected = None
        for flag in (False, True, False):
            with patch.object(pair.stage, "tiled_up", flag):
                op = bind(pair, args, wide, offset)
            for t, _, _ in outputs:
                rt.put(t, torch.full(tuple(t.shape), torch.nan, dtype=torch.bfloat16))
            op()
            rt.sync()
            got = snapshot()
            if expected is None:
                expected = got
            for a, b in zip(got, expected, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            trace = rt.capture(op)
            try:
                times = []
                for _ in range(8):
                    begin = time.perf_counter_ns()
                    for _ in range(24):
                        rt.replay(trace)
                    rt.sync()
                    times.append((time.perf_counter_ns() - begin) / 24000)
                for a, b in zip(snapshot(), expected, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                print(
                    "adjacent tiles",
                    int(flag),
                    round(statistics.median(times[1:]), 3),
                    "us, 20 rank tensors exact",
                    flush=True,
                )
            finally:
                rt.release(trace)
