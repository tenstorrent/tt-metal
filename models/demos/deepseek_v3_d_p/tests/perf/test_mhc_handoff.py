# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 Flash mHC, one 160-token slice with an identity sublayer on one Blackhole."""

from math import prod

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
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
        replay = [time_traced(traced)[0] for _ in range(10)]
        for name, ref, got in zip(("streams", "carry"), expected, traced.output, strict=True):
            assert_equal(ref, ttnn.to_torch(got), name=name, bitwise=True)

    # Blackhole peak DRAM GB/s from ttnn/core/operation.cpp. These ratios compare
    # the compulsory I/O floor with synchronized wall time, including dispatch.
    floor_ms = payload / (512 * 1e6)
    samples = {"eager": eager, "traced": replay}
    with capsys.disabled():
        for mode, times in samples.items():
            print(
                f"mHC 160 {mode}, CPU clock {clock.status}, synchronized ms {times}, "
                f"{payload} B compulsory I/O, DRAM floor {floor_ms:.6f} ms, "
                f"effective peak fraction {floor_ms / min(times):.2%}"
            )
