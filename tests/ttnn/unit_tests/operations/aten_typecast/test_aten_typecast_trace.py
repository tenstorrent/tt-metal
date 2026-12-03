# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Trace-replay time per call for aten_typecast (perf driver; opt-in).

torch-tt on ttnn replays a trace, where a call costs about max(device kernel time, dispatch time) and dispatch grows
with the program's core count (eval/prompts/aten_typecast.txt -> Performance). This driver captures CALLS_PER_TRACE
back-to-back calls in one trace, replays it REPLAYS times, and prints the host wall time per call; it also checks the
traced result exactly.

Opt-in: ATEN_TYPECAST_TRACE=1 scripts/run_safe_pytest.sh tests/.../test_aten_typecast_trace.py -s
(plain mode, not --profile: the profiler's per-op readback would dominate the replay).

The module-level marker only adds the trace region; the device itself is still the root conftest fixture (module
scope, via this directory's conftest).
"""

import os
import time

import pytest
import torch
import ttnn

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from ttnn.operations.aten_typecast import aten_typecast

pytestmark = [
    pytest.mark.use_module_device({"trace_region_size": 1 << 20}),
    pytest.mark.skipif(
        os.environ.get("ATEN_TYPECAST_TRACE") != "1", reason="opt-in perf driver: set ATEN_TYPECAST_TRACE=1"
    ),
]

_T = {"float32": (torch.float32, ttnn.float32), "bfloat16": (torch.bfloat16, ttnn.bfloat16)}
CALLS_PER_TRACE = 32
REPLAYS = 20

SHAPES = [
    pytest.param((1, 128, 3072), id="prefill_3072"),
    pytest.param((1, 128, 1024), id="prefill_1024"),
    pytest.param((2, 3, 64, 512), id="grid_192"),
]
DIRECTIONS = [("bfloat16", "float32"), ("float32", "bfloat16")]
# Knob overrides per case (module single sources, see aten_typecast_program_descriptor.py); {} is the shipped setting.
KNOBS = [{}, {"MIN_TILES_PER_CORE": 4}, {"BANK_AFFINITY": False}]


def _knob_id(k):
    return "-".join(f"{name}={value}" for name, value in k.items()) or "shipped"


@pytest.mark.parametrize("knobs", KNOBS, ids=[_knob_id(k) for k in KNOBS])
@pytest.mark.parametrize("src,dst", DIRECTIONS, ids=[f"{s}-{d}" for s, d in DIRECTIONS])
@pytest.mark.parametrize("shape", SHAPES)
def test_aten_typecast_trace_replay(device, monkeypatch, shape, src, dst, knobs):
    for name, value in knobs.items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(_T[src][0])
    tx = ttnn.from_torch(
        x, dtype=_T[src][1], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)  # compile + program cache, outside the trace
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    outs = [aten_typecast(tx, src=src, dst=dst) for _ in range(CALLS_PER_TRACE)]
    ttnn.end_trace_capture(device, trace_id, cq_id=0)

    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)  # warm replay
    start = time.perf_counter()
    for _ in range(REPLAYS):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    per_call_us = (time.perf_counter() - start) / (REPLAYS * CALLS_PER_TRACE) * 1e6
    print(f"\nTRACE_REPLAY aten_typecast {shape} {src}->{dst} [{_knob_id(knobs)}]: {per_call_us:.2f} us per call")

    assert torch.equal(ttnn.to_torch(outs[-1]).reshape(shape), x.to(_T[dst][0]))
    ttnn.release_trace(device, trace_id)
