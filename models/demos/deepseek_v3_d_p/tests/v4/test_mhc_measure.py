# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 Flash mHC, one 160-token slice with an identity sublayer on one Blackhole."""

import os
from math import prod

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]


@pytest.fixture
def handoff(device):
    cfg = MHCConfig(dim=5120, norm_eps=1e-20)
    tokens, width = 160, cfg.n * cfg.dim
    rng = torch.Generator().manual_seed(41)
    fn = torch.randn(cfg.mix_hc, width, generator=rng) * 0.02
    base = torch.randn(cfg.mix_hc, generator=rng)
    wrap = TtMHCWrap(device, cfg, fn, base, torch.full((3,), 0.1))

    def upload(tensor):
        return ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32)

    streams = upload(torch.randn(1, 1, tokens, width, generator=rng))
    carry = upload(torch.rand(1, 1, tokens, cfg.n, generator=rng))

    def step():
        return wrap.forward_with_pre(streams, carry, lambda hidden: hidden)

    # Mandatory FP32 traffic for a fused block. Read parameters once and read and
    # write both states once. Include tile padding but exclude intermediate spills.
    def elements(t):
        return prod(t.padded_shape)

    payload = 4 * (elements(wrap.fn_T) + elements(wrap.consts) + 2 * (elements(streams) + elements(carry)))
    yield step, payload
    free([streams, carry, wrap.fn_T, wrap.consts])


def test_mhc_is_deterministic(device, handoff):
    step, _ = handoff
    failure = check_determinism(device, step, lambda: TracedStep(device, step))
    assert failure is None, failure


def test_mhc_performance(device, handoff, request, capsys):
    step, payload = handoff
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    eager, output = time_untraced(step, lambda: ttnn.synchronize_device(device))
    try:
        expected = [ttnn.to_torch(t) for t in output]
    finally:
        free(output)
    with TracedStep(device, step) as traced:
        traced.capture()
        replay = time_traced(traced)
        for name, ref, got in zip(("streams", "carry"), expected, traced.output, strict=True):
            assert_equal(ref, ttnn.to_torch(got), name=name)

    # Blackhole peak DRAM GB/s from ttnn/core/operation.cpp. These ratios compare
    # the compulsory I/O floor with synchronized wall time, including dispatch.
    floor_ms = payload / (512 * 1e6)
    samples = {"untraced": eager, "traced": replay}
    # Grouped coefficient split and optimized addcmul, Blaze bh_sc1_high_power run 50140979538 job 154618761483.
    # Eager target is the median of five process minima (10 timed after 10 warm): 2.309, 2.260, 2.328, 2.296, 2.292 ms.
    # Replays (1.500, 1.493, 1.493, 1.490, 1.491 ms) stayed within the band from run 50138716420.
    targets = {"untraced": 2.296, "traced": 1.495} if os.getenv("DSV41_GATE_MHC") == "1" else {}
    results = {mode: (times, min(times), targets.get(mode), MARGIN[mode]) for mode, times in samples.items()}
    with capsys.disabled():
        print(
            f"mHC clock {clock.status}, {payload} B, DRAM floor {floor_ms:.6f} ms, "
            f"eager {floor_ms/min(eager):.2%}, traced {floor_ms/min(replay):.2%}, "
            f"gap {min(eager)-min(replay):.3f} ms"
        )
        gate("mHC 160", results)
