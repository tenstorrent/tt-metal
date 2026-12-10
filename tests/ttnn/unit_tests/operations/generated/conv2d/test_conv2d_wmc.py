# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The weight multicast (WMC): the weight slice of an N group multicast down its g_m clusters.

The wave: the slice is cut into Plan.wmc_shares shares, each read from DRAM by one of the group's members and
multicast in K order into every member's weight slots, rectangle by rectangle of the group (a group that wraps a
grid row is several rectangles), with a landing value relayed behind each share. A member outside the rectangles
pulls the slice from the wave (Plan.wmc_self_tail); a group of more shares than WMC_DRAM_READERS reads them in a
chain; in the PIPE wave (Plan.wmc_pipe) the DRAM reads go under the multicasts.

1. Pinned plans of the wave on small calls: one N group in one grid row; two N groups whose clusters span two grid
   rows; the K split (the slice in two rings, shares over both); BAND and UNBAND inputs. Each against the torch
   reference, and bit for bit against the same plan without the multicast (the same products in the same order).
2. Pinned plans that take the PIPE wave through each of its paths: the pull of a member outside the
   rectangles, the read chain, three rectangles a group, the bias injector, the fused two-tile-row unit. Bit for
   bit against the plan without the multicast, and in one device session between other programs (raw multicasts,
   semaphores and sticky transaction tags).
3. One N group whose slice exceeds one ring: held in the two weight rings on its own (cb_weight / cb_weight_hi, the
   window in one ring), delivered by the wave. The plan the split WS2D+WMC gives ResNet-50 layer3's 3x3 on a batch
   of 16, with its values; a small call pinned to that form, bit for bit against the plan without the multicast;
   and a session.
4. The placement: a WS2D+WMC plan of the one-tile-row unit with several N groups puts each group on grid rows of its
   own where that makes a share of the wave fewer multicasts; elsewhere the clusters stay row-major.
"""

import dataclasses

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    RESNET_PCC,
    YOLO_PCC,
    assert_close,
    call_arguments,
    check_model_call,
    compute_config,
    put,
    random_values,
    resnet_call,
    torch_conv2d,
    yolo_call,
)
from ttnn.operations.generated.conv2d import conv2d_neon as neon
from ttnn.operations.generated.conv2d import conv2d_padgrid as padgrid
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


@pytest.fixture
def own_split(monkeypatch):
    """These tests pin plans of the op's own split from what the rule answers for their calls, so the rule runs
    without the designs that would take those calls (PADGRID, and NEON for some 1x1 calls); those have tests of
    their own."""
    monkeypatch.setattr(padgrid, "PADGRID", False)
    monkeypatch.setattr(neon, "NEON", False)


# --- 1. the wave on small calls -------------------------------------------------------------------------------------

# (n, h, w, c_in, c_out, kernel, stride, padding, layout, where, pinned plan)
CASES = {
    "one_group_4_members": (
        *(2, 16, 16, 64, 64, (3, 3), (1, 1), (1, 1), RM, "L1/height"),
        {"g_m": 4, "g_n": 1, "rounds_per_group": 1},
    ),
    "two_groups_span_rows": (
        *(3, 16, 16, 64, 64, (3, 3), (1, 1), (1, 1), RM, "L1/height"),
        {"g_m": 6, "g_n": 2, "rounds_per_group": 1},
    ),
    "k_split_two_rings": (
        *(8, 8, 8, 512, 64, (3, 3), (1, 1), (1, 1), RM, "L1/height"),
        {"g_m": 4, "g_n": 1, "rounds_per_group": 1},
    ),
    "band_dram_3_members": (
        *(2, 12, 12, 32, 96, (3, 3), (1, 1), (1, 1), RM, "DRAM"),
        {"g_m": 3, "g_n": 3, "rounds_per_group": 1},
    ),
    "unband_tile_4_members": (
        *(3, 12, 12, 64, 64, (3, 3), (1, 1), (1, 1), TILE, "L1"),
        {"g_m": 4, "g_n": 2, "rounds_per_group": 1},
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_weight_multicast(device, case, monkeypatch, own_split):
    # The cases' slices are small: lift the plan rule's slice gate so their plans take the multicast.
    monkeypatch.setattr(artifacts, "WMC_MIN_SLICE_TILES", 0)
    n, h, w, c_in, c_out, kernel, stride, padding, layout, where, pinned = CASES[case]
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel)

    def call(mcast):
        arguments = call_arguments(
            device, put(x, where, device, layout), wt, b, n, h, w, stride, padding, compute_config=compute_config(True)
        )
        plan = dataclasses.replace(planning.plan_of(**arguments), weight_mcast=mcast, **pinned)
        assert (plan.g_m - 1) * plan.rounds_per_group < plan.num_rounds <= plan.g_m * plan.rounds_per_group
        assert plan.geo.n_t % plan.g_n == 0 and plan.wmc == mcast
        return ttnn.to_torch(_run(arguments, plan=plan)[0]).double(), plan

    got, plan = call(True)
    if case == "k_split_two_rings":
        assert plan.k_hi > 0, plan.knobs()
    assert_close(got, torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding), True)
    reference, _ = call(False)
    assert torch.equal(got, reference), (got - reference).abs().max()


# --- 2. the PIPE wave: the pull, the read chain, the bias injector --------------------------------------------------

# (images, h, w, c_in, c_out, pinned split, pinned plan, force a pulled tail, pullers expected, shares at least)
PIPE_WAVE = {
    # 9 members: row 0 and (0, 1) alone in row 1 -> one puller; 8 wave members, 8 shares, the chain (4 at a time)
    "gm9_gn1_tail": (18, 8, 8, 256, 256, "WS2D+WMC", {"g_m": 9, "g_n": 1, "rounds_per_group": 1}, True, 1, 8),
    # two groups of 9 (2 at a time): group 0 has the puller (0, 1); group 1 (7 + 2 members) has none
    "gm9_gn2_tail": (18, 8, 8, 256, 512, "WS2D+WMC", {"g_m": 9, "g_n": 2, "rounds_per_group": 1}, "any", 1, 7),
    # 17 members: rows 0-1 and (0, 2) -> one puller, 16 wave members, 9 shares (more than WMC_DRAM_READERS: the
    # chain), the group's bias by its injector
    "gm17_gn1_tail": (34, 8, 8, 256, 256, "WS2D+WMC", {"g_m": 17, "g_n": 1, "rounds_per_group": 1}, True, 1, 9),
    # the same group without the pulled tail: 17 wave members over 3 rectangles, 9 shares
    "gm17_gn1_wave": (34, 8, 8, 256, 256, "WS2D+WMC", {"g_m": 17, "g_n": 1, "rounds_per_group": 1}, False, 0, 9),
    # the fused two-tile-row unit, each N group on grid rows of its own: 2 groups of 5 on two rows each
    "fused2_gm5_gn2": (
        *(20, 8, 8, 256, 256, "WS2D+WMC+FUSED2", {"g_m": 5, "g_n": 2, "rounds_per_group": 1}),
        *(False, 0, 5),
    ),
}


def _pipe_wave_call(device, case, monkeypatch):
    """(call(mcast) -> the output tensor of the case's pinned plan with or without the multicast, the reference)."""
    n, h, w, c_in, c_out, split, pinned, force, pullers, min_shares = PIPE_WAVE[case]
    monkeypatch.setattr(planning, "PINNED", split)
    if force:  # a pulled tail wherever the plan is structurally able to have one
        base = artifacts.Plan.wmc_self_tail.fget
        forced = lambda p: bool(  # noqa: E731
            p.wmc
            and p.grid_x
            and p.kw_hi > 0
            and p.k_hi == 0
            and (force == "any" or p.group_rows(True) < p.group_rows(False))
        ) or base(p)
        monkeypatch.setattr(artifacts.Plan, "wmc_self_tail", property(forced))
    x, wt, b = random_values(n, h, w, c_in, c_out, (3, 3), weight_scale=0.05)

    def call(mcast):
        arguments = call_arguments(
            device,
            put(x, "L1/height", device),
            wt,
            b,
            n,
            h,
            w,
            (1, 1),
            (1, 1),
            compute_config=compute_config(False, ttnn.MathFidelity.LoFi, True),
        )
        plan = dataclasses.replace(planning.plan_of(**arguments), weight_mcast=mcast, **pinned)
        assert (plan.g_m - 1) * plan.rounds_per_group < plan.num_rounds <= plan.g_m * plan.rounds_per_group
        if mcast:
            assert plan.wmc and plan.wmc_shares >= min_shares, (plan.wmc, plan.wmc_shares)
            assert plan.wmc_self_members == pullers, plan.wmc_self_members
            assert plan.wmc_pipe, (plan.wmc_shares, plan.wmc_dram_readers)
            if split == "WS2D+WMC":  # the slice in two weight rings on its own, the window in one
                assert plan.kw_hi > 0 and plan.k_hi == 0, plan.knobs()
        return _run(arguments, plan=plan)[0]

    return call, torch_conv2d(x.reshape(n, h, w, c_in), wt, b, (1, 1), (1, 1))


@pytest.mark.parametrize("case", list(PIPE_WAVE))
def test_pipe_wave_plans(device, case, monkeypatch):
    call, expected = _pipe_wave_call(device, case, monkeypatch)
    got = ttnn.to_torch(call(True)).double()
    assert_close(got, expected, False)
    assert torch.equal(got, ttnn.to_torch(call(False)).double())


@pytest.mark.parametrize("case", ["gm9_gn2_tail", "gm17_gn1_tail", "fused2_gm5_gn2"])
def test_pipe_wave_sessions(device, case, monkeypatch):
    """One device session: another program first (the same call without the wave: implicit-sync reads on the weight
    reader's hart), the PIPE wave twice (the second call meets what the first left in the semaphores and the tag
    registers), a program of tt-metal's own on its output (ttnn.to_layout: untagged transfers), then the other program
    and the wave once more."""
    call, expected = _pipe_wave_call(device, case, monkeypatch)
    plain = ttnn.to_torch(call(False)).double()  # another program first
    first = call(True)
    second = call(True)
    rows = ttnn.to_layout(second, ttnn.ROW_MAJOR_LAYOUT)  # a program of tt-metal's own after it
    got = ttnn.to_torch(rows).double().reshape(expected.shape)
    assert_close(got, expected, False)
    assert torch.equal(ttnn.to_torch(first).double().reshape(expected.shape), got)
    assert torch.equal(plain.reshape(expected.shape), got)
    again = ttnn.to_torch(call(False)).double().reshape(expected.shape)
    third = ttnn.to_torch(call(True)).double().reshape(expected.shape)
    assert torch.equal(again, got) and torch.equal(third, got)


# --- 3. one N group whose slice exceeds one ring --------------------------------------------------------------------


def _resnet_layer3_3x3(device):
    """ResNet-50 layer3's 3x3 on a batch of 16: 256 channels at 14 x 14."""
    return resnet_call(device, 14, 14, 256, 256, (3, 3), (1, 1), (1, 1))


def test_one_group_plan_and_values(device, monkeypatch, own_split):
    """ResNet-50 layer3's 3x3 on a batch of 16 with the split WS2D+WMC pinned (the rule itself gives the call another
    split): 25 x 1, N_b = 8, the slice in rings of 40 and 32 taps' tiles, the window in one, the group closed into
    one rectangle by pads; the values against the reference."""
    monkeypatch.setattr(planning, "PINNED", "WS2D+WMC")
    seen = []
    plan_of = planning.plan_of
    monkeypatch.setattr(planning, "plan_of", lambda **kw: seen.append(plan_of(**kw)) or seen[-1])
    check_model_call(*_resnet_layer3_3x3(device), RESNET_PCC)
    plan = seen[-1]
    assert (plan.g_m, plan.g_n, plan.n_b, plan.rounds_per_group) == (25, 1, 8, 1), plan.knobs()
    assert (plan.k_lo, plan.kw_lo, plan.kw_hi) == (72, 40, 32), plan.knobs()
    # The group is closed into the 8 x 4 box by 7 pads, one rectangle: no member pulls the slice. A window of several
    # entries a tile-row is cut in shares of WMC_SHARE_TILES_TAPS = 48 tiles (576 / 48 = 12).
    assert plan.wmc and plan.wmc_self_tail and plan.wmc_self_members == 0 and plan.wmc_shares == 12
    pads = artifacts.wmc_pad_groups(plan, artifacts.plan_cores(plan, device.compute_with_storage_grid_size()))
    assert list(pads) == [0] and len(pads[0]) == 7, pads
    assert planning.split_of(plan) == "WS2D+WMC"


def test_weight_only_split_multicast(device, own_split):
    """A 3x3, 256 -> 256 call on 4 images of 8 x 8 (8 tile-rows), pinned to g_m = 2, g_n = 1: the slice (72 x 8 tiles)
    in two rings on its own, multicast to the other member; equal bit for bit to the same plan without the multicast,
    and to the reference."""
    n, h, w, c_in, c_out = 4, 8, 8, 256, 256
    x, wt, b = random_values(n, h, w, c_in, c_out, (3, 3), weight_scale=0.05)

    def call(mcast):
        arguments = call_arguments(
            device,
            put(x, "L1/height", device),
            wt,
            b,
            n,
            h,
            w,
            (1, 1),
            (1, 1),
            compute_config=compute_config(False, ttnn.MathFidelity.LoFi, True),
        )
        plan = dataclasses.replace(planning.plan_of(**arguments), weight_mcast=mcast, g_m=2, g_n=1, rounds_per_group=1)
        assert plan.n_b == 8 and plan.k_hi == 0 and plan.kw_hi > 0 and plan.wmc == mcast, plan.knobs()
        return ttnn.to_torch(_run(arguments, plan=plan)[0]).double()

    got = call(True)
    assert_close(got, torch_conv2d(x.reshape(n, h, w, c_in), wt, b, (1, 1), (1, 1)), False)
    assert torch.equal(got, call(False))


def test_model_call_after_and_before_other_programs(device, own_split):
    """One session: tt-metal's softmax, ResNet-50 layer3's 3x3 on a batch of 16 twice (the pulling member and the
    DRAM read chain of the wave, the fused unpack), then a tt-metal program (an untilize: untagged transfers)."""
    t = ttnn.from_torch(torch.randn(1, 1, 32, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
    for _ in range(2):
        check_model_call(*_resnet_layer3_3x3(device), RESNET_PCC)
    out = ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert tuple(ttnn.to_torch(rm).shape) == (1, 1, 64, 64)


# --- 4. the wave's groups on grid rows of their own -----------------------------------------------------------------

OWN_SPLIT = "WS2D+WMC"  # the one-tile-row unit with the weight multicast


def test_compact_placement(device):
    """YOLOv8l's 3x3 on 256 channels at 40 x 40 with the split WS2D+WMC pinned (13 M groups x 2 N groups): row-major a
    group is three rectangles; on grid rows of its own it is one (a 7 x 2 box closed by one idle core)."""
    grid = device.compute_with_storage_grid_size()
    arguments = yolo_call(device, 40, 40, 256, 256, 3, 1)[0]
    plan = planning.plan_of(**arguments, split=OWN_SPLIT)
    assert (plan.g_m, plan.g_n, plan.m_b, plan.mb2) == (13, 2, 1, False)
    assert artifacts.wave_multicasts(plan, grid, False) == 3 and artifacts.wave_multicasts(plan, grid, True) == 1
    assert artifacts.compact_placement(plan, grid)
    cores = artifacts.plan_cores(plan, grid)
    assert {c.y for c in cores[:13]} == {0, 1} and {c.y for c in cores[13:]} == {2, 3}
    pads = artifacts.wmc_pad_groups(plan, cores)
    assert sorted(pads) == [0, 1] and all(len(p) == 1 for p in pads.values())


@pytest.mark.parametrize(
    "call", ["yolo_20x20_256_to_256_3x3", "yolo_20x20_1280_to_512_1x1", "resnet_14x14_1024_to_256"]
)
def test_placement_stays_row_major(device, call):
    """A plan whose groups are one rectangle each row-major keeps row-major."""
    if call == "yolo_20x20_256_to_256_3x3":
        arguments = yolo_call(device, 20, 20, 256, 256, 3, 1)[0]
    elif call == "yolo_20x20_1280_to_512_1x1":
        arguments = yolo_call(device, 20, 20, 1280, 512, 1, 1)[0]
    else:  # ResNet-50's 1x1 that narrows a block of layer3, one image
        arguments = resnet_call(device, 14, 14, 1024, 256, (1, 1), n=1)[0]
    grid = device.compute_with_storage_grid_size()
    plan = planning.plan_of(**arguments)
    if isinstance(plan, artifacts.Plan) and plan.wmc and plan.g_n > 1 and not plan.mb2:
        assert artifacts.wave_multicasts(plan, grid, False) == 1
        assert not artifacts.compact_placement(plan, grid)


@pytest.mark.parametrize(
    "shape", [(40, 256, 256, 3, 1), (80, 256, 256, 3, 2)], ids=["40x40_256_to_256", "80x80_256_to_256_s2"]
)
def test_values_compact_placement(device, shape, monkeypatch):
    """The two calls of YOLOv8l whose groups the placement moves, with the split WS2D+WMC pinned."""
    monkeypatch.setattr(planning, "PINNED", OWN_SPLIT)
    side, c_in, c_out, kernel, stride = shape
    arguments, x, weight, bias = yolo_call(device, side, side, c_in, c_out, kernel, stride)
    check_model_call(arguments, x, weight, bias, YOLO_PCC)
