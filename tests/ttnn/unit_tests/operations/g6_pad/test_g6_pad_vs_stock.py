# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Production A/B against stock ttnn.pad, device kernel time from the real-time program profiler.

Each production scenario (the golden suite's 63 cases) runs stock ttnn.pad, then g6_pad, on separate copies of the
same input; the summed per-program device durations of each call are appended to generated/g6_pad_vs_stock.csv
(case, stock_ns, stock_programs, g6_ns, g6_programs). Correctness is asserted against torch; perf is measured,
never asserted. Each side is measured on its second call (program cache warm, so no compile in the window)."""
import os
import threading
import time


import pytest
import torch
import ttnn

from eval.golden_tests.g6_pad.feature_spec import SCENARIOS
from ttnn.operations.g6_pad import g6_pad

_MC = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}


@pytest.mark.parametrize("case", list(SCENARIOS), ids=[f"case{c}" for c in SCENARIOS])
def test_vs_stock(device, case):
    s = SCENARIOS[case]
    torch.manual_seed(0)
    if s["dtype"] in (ttnn.int32, ttnn.uint32):
        x = torch.randint(0, 1 << 30, s["shape"], dtype=torch.int32)
    else:
        x = torch.randn(s["shape"]).to(torch.float32 if s["dtype"] == ttnn.float32 else torch.bfloat16)
    mk = lambda: ttnn.from_torch(
        x, dtype=s["dtype"], layout=s["layout"], device=device, memory_config=_MC[s["memory_config"]]
    )
    recs, lock = [], threading.Lock()

    def cb(batch):
        with lock:
            for r in batch.records:
                recs.append((r.end_timestamp - r.start_timestamp) / r.frequency)

    active = ttnn.device.IsProgramRealtimeProfilerActive()
    handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(cb) if active else None

    def timed(fn, x):
        fn(x, s["padding"], s["value"])  # warm (compile) outside the window
        ttnn.synchronize_device(device)
        time.sleep(0.05)
        with lock:
            recs.clear()
        y = fn(x, s["padding"], s["value"])
        ttnn.synchronize_device(device)
        time.sleep(0.1)
        with lock:
            return y, sum(recs), len(recs)

    a, b = mk(), mk()
    _, stock_ns, stock_n = timed(ttnn.pad, a)
    out, g6_ns, g6_n = timed(g6_pad, b)
    if handle is not None:
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    os.makedirs("generated", exist_ok=True)
    with open("generated/g6_pad_vs_stock.csv", "a") as f:
        f.write(f"{case},{stock_ns:.0f},{stock_n},{g6_ns:.0f},{g6_n},{int(active)}\n")
    pad = [v for lo_hi in reversed(s["padding"]) for v in lo_hi]
    exp = torch.nn.functional.pad(x if x.dtype != torch.int32 else x.long(), pad, value=s["value"]).to(x.dtype)
    got = ttnn.to_torch(out)
    assert torch.equal(
        got.view(torch.int32) if got.dtype == torch.float32 else got,
        exp.view(torch.int32) if exp.dtype == torch.float32 else exp.to(got.dtype),
    )
