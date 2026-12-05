# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the b6 prefill plan scripts (no device, stdlib model).

env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q test_prefill_plan_no_device.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import prefill_cost_model as pm  # noqa: E402


def test_ar_anchor_and_ring_order():
    assert abs(pm.ring("ar", 32 * 2048 * 2.0) - 15.38) < 0.2  # measured 128 KB all_reduce on the 1x4 ring (b0)
    big = 65536 * 2048 * 2.0
    assert (
        abs((pm.ring("rs", big) + pm.ring("ag", big)) / pm.ring("ar", big) - 1.0) < 0.1
    )  # RS + AG moves the bytes of an AR


def test_calibration_recovers_measured_slab():
    cal = {r[0]: r for r in pm.CAL_ROWS}
    assert 1.3 < cal[2048][3] < 2.0  # the raw model is optimistic by <= 2x against the Qwen3.8 QB2 slab
    for tc in (128, 2048):  # the two fitted points are reproduced
        got = pm.chunk_time_us(pm.QWEN38, "S0", "A", 1, tc, 0)["total_us"]
        assert abs(got - pm.MEASURED_Q38[tc]) / pm.MEASURED_Q38[tc] < 1e-6
    assert 0 < pm.FIXED_US["S0"] * pm.QWEN38["L"] < 150e3  # fixed per-pass cost below the 128-row pass itself


def test_flops_per_token_matches_spec():
    d = pm.QWEN4
    H = d["H"]
    gdn = 2 * H * (8192 + 4096 + 64) + 2 * 4096 * H
    qsa = 2 * H * (8192 + 512 + 512 + 640) + 2 * 4096 * H
    moe = 2 * 3 * H * d["I"] * (d["K"] + 1) + 2 * H * d["E"]
    hc = 2 * (2 * 4 * H * d["R"] + 4 * 4 * H) * 1
    total = d["n_gdn"] * gdn + d["n_qsa"] * qsa + d["L"] * moe + 2 * d["L"] * hc
    assert (
        5.0e9 < total < 6.4e9
    )  # spec: 6.65 GFLOP/token incl. the 1.02 GFLOP LM head (not needed in prefill except the last row)


def test_option_and_stack_ordering():
    for U in (32, 1):
        a = pm.chunk_time_us(pm.QWEN4, "S1", "A", U, 1024, 0)["total_us"]
        b = pm.chunk_time_us(pm.QWEN4, "S1", "B", U, 1024, 0)["total_us"]
        assert b < a  # sequence-sharded residual: same link bytes, 4x less HC / elementwise per chip
        assert pm.chunk_time_us(pm.QWEN4, "S0", "B", U, 1024, 0)["total_us"] > b
    t = [pm.ttft_s(pm.QWEN4, "S1", "B", 1, p, 2048) for p in (1024, 8192, 32768)]
    assert t[0] < t[1] < t[2]


def test_dram_fits():
    assert pm.dram_gib("B", 32768)["free"] > 10
    assert (
        pm.dram_gib("C1", 32768)["free"] < 3
    )  # replicated experts do not leave room for 32K context + a 2048-token chunk
    assert pm.routing(128)[0] < pm.routing(1024)[0] < 256
