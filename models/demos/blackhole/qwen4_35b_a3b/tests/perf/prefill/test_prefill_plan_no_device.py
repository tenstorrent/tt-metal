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


# ---- layout shootout (prefill_layouts.py): measured one-chip tables + the ranking invariants the decision rests on
import prefill_layouts as pl  # noqa: E402


def test_measured_tables_load_and_interpolate():
    assert pl.DENSE and pl.SCAN and pl.SDPA_EFF and pl.HCP  # b6/e1/*.jsonl are present
    st = pl.STK["S1"]
    assert abs(pl.dense_us("gdn_in_tp4", 512, st) - 88.0) < 5.0  # e1_dense.py: 88 us (auto cfg) at M=512
    assert pl.dense_us("gdn_in_full", 1024, st) < 4 * pl.dense_us(
        "gdn_in_tp4", 1024, st
    )  # full width is more efficient per flop than the TP4 shard
    assert abs(pl.scan_meas(4, 2048, 8) - 451.07) < 1.0  # BH=32, T=2048 measured
    assert pl.scan_meas(1, 1024, 32) == pl.scan_meas(4, 1024, 8)  # the stock op depends on BH only
    assert pl.sdpa_tf(8) < pl.sdpa_tf(64) < pl.sdpa_tf(256) + 1e-9  # utilisation grows with parallel work units


def test_moe_tiers_order_and_measured_anchors():
    s0, u, k = pl.STOCK128_US, pl.UNIFIED_US, pl.PACKED_US
    a = 47  # active experts of one 128-token call
    assert abs(s0[0] + s0[1] * a - 402.0) < 6.0  # stock128 block, e1 draw A=47: 402.5 us

    def uni(A, P):
        return u[0] * A + max(u[1], u[2] * P - u[3])

    assert abs(uni(60, 10070) - 1771.5) / 1771.5 < 0.08  # unified op, 4096 tokens on 64 local experts
    assert abs(uni(230, 32768) - 6396.4) / 6396.4 < 0.08  # 256 local experts, 4096 tokens (DP4-replicated case)
    assert abs(uni(232, 262144) - 18964.3) / 18964.3 < 0.08
    assert (
        k[0] + 60 * max(k[1], k[2] * 168) + pl.MOE_GLUE_US_PER_TOKEN["packed"] * 4096
        < uni(60, 10070) + pl.MOE_GLUE_US_PER_TOKEN["unified"] * 4096
    )


def test_layout_ranking_invariants():
    for stack, kern in (("S0", False), ("S1U", False), ("S1", True)):
        rows = {n: r["max"][0] for n, r in pl.rank_rows(stack, 1, 8192, kern) if "max" in r}
        assert min(rows, key=rows.get) == "L4 SP4"  # one prompt: sequence sharding wins in every MoE tier
        assert rows["L4 SP4"] < rows["L2 TP4+seqres"] < rows["L1 TP4"]
        assert rows.get(pl.DP4_REPL, 1e9) > 1.5 * rows["L4 SP4"]  # a one-chip-per-prompt layout idles 3 chips at U=1
    # the unified op needs the per-expert copy (x4 when experts are replicated): DP4-replicated cannot fit
    d = pl.dram_check((4, 1, 1), next(pl.options_for((4, 1, 1), None, {"moe_group": 1})), "S1U", 8192, 4, 2048)
    assert d["free"] < 0
    d4 = pl.dram_check((1, 4, 1), next(pl.options_for((1, 4, 1), None, None)), "S1U", 32768, 1, 2048)
    assert d4["free"] > 5.0


def test_ring_fit_reproduces_window_points_and_a2a_choice():
    if not pl.RING_FIT_APPLIED:  # ring window files absent (a fresh checkout): nothing to check
        return
    for kind, nbytes, us in (
        ("ar", 33554432, 519.2),
        ("rs", 33554432, 306.3),
        ("ag", 33554432, 218.5),
    ):  # b6/ring/ring4.jsonl, 32 MB per-chip tensor
        assert abs(pl.ring(kind, nbytes) - us) / us < 0.10
    held = 17.0e6  # one 4096-token chunk of q|k|v|g|beta held per chip
    stock = pl.A2A_FIXED[4] + pl.A2A_BYTES_FACTOR * 0.75 * held / pl.HW["link_rs"][1] * 1e6
    assert 1300 < stock < 1700  # stock all_to_all_async at 11.6 GB/s of held bytes: ~1.5 ms
    assert pl.coll("a2a", 4, held) < 0.5 * stock  # the all-gather based re-shard is chosen (>= 2x faster)
    assert pl.coll("a2a", 2, held) > 0  # pair: all-gather based only (the stock op is Ring-only)
