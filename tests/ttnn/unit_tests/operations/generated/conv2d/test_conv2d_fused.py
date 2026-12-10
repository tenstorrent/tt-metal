# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The fused units of conv2d's own split (FUSED2), and the parts of the weight multicast they rely on.

A fused unit is two output tile-rows x N_b channel tiles that a NEO computes without tilizing its window: it unpacks
the gathered row-major entries straight into the product, in subblocks of N_sub <= DEST/2 channel tiles.

1. The several-entry unit (a window of several entries a tile-row, such as a 3x3): the plan the rule gives
   ResNet-50's layer3 3x3 and its values; every NEO ran its own tile-rows (the thread-tag probe: NEO t adds every
   product t + 1 times, which a correct result alone does not show); one device session with tt-metal's programs
   before and after; ragged last units; one and two N groups, a 16-bit and a 32-bit accumulator.
2. The one-entry unit (a 1x1 window: the unit's two entries stay in the ring over the unit), with the weight
   multicast or with every cluster's resident slice: the tag probe in every subblock, values, and the two calls
   that keep the one-tile-row unit.
3. The fused tilize of unit 0: a multicast plan's one-tile-row unit 0 unpacks its window straight from the gathered
   entries; bit for bit the same plan built with the tilize.
4. The slice laid out N-subblock-major: a multicast plan whose one-tile-row unit has several subblocks runs unit
   0's subblocks as the wave lands them.
5. The output ring: the NEOs pack in place into the output's own shard, the ReLU by the packer, whose mode must not
   leak into tt-metal's next program.
6. The wave's pads: an N group closed into one rectangle by idle cores.
7. The weight multicast's gates: which slices are multicast, in how many shares, and who reads the bias.
"""

import dataclasses

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    RESNET_PCC,
    assert_close,
    call_arguments,
    check_model_call,
    compute_config,
    expected_of,
    pcc,
    put,
    random_values,
    resnet_call,
    torch_conv2d,
    yolo_call,
)
from ttnn.operations.generated.conv2d import conv2d_neon, conv2d_padgrid
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

HIFI4, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.LoFi


@pytest.fixture
def rule_without(monkeypatch):
    """Several tests pin plans of the op's own split from what the rule answers for their calls, so the rule runs
    without the designs that would take these calls: `rule_without(conv2d_padgrid)` switches PADGRID off for the
    test (test_conv2d_padgrid.py and test_conv2d_neon.py test those designs)."""
    switches = {conv2d_padgrid: "PADGRID", conv2d_neon: "NEON"}

    def switch_off(*designs):
        for design in designs:
            monkeypatch.setattr(design, switches[design], False)

    return switch_off


def _call(
    device,
    n,
    h,
    w,
    c_in,
    c_out,
    kernel=(3, 3),
    stride=(1, 1),
    *,
    relu=False,
    fp32=False,
    fidelity=LOFI,
    approx=True,
    weight_scale=1.0,
    seed=0,
):
    """A call on a row-major input height-sharded in L1, the window padded by half its size: its arguments, and the
    input, weight and bias they were built from as torch tensors."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel, weight_scale=weight_scale, seed=seed)
    activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None
    arguments = call_arguments(
        device,
        put(x, "L1/height", device),
        weight,
        bias,
        n,
        h,
        w,
        stride,
        (kernel[0] // 2, kernel[1] // 2),
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, activation=activation),
        compute_config=compute_config(fp32, fidelity, approx),
    )
    return arguments, x, weight, bias


def _bias_free(arguments, x, weight):
    """The convolution without its bias and activation, as rows of positions: what the tag probe multiplies."""
    n, h, w = arguments["batch_size"], arguments["input_height"], arguments["input_width"]
    return torch_conv2d(x.reshape(n, h, w, -1), weight, None, arguments["stride"], arguments["padding"])[0, 0]


def _check(got, expected, min_pcc=0.995):
    got = got.double()[..., : expected.shape[-2], : expected.shape[-1]]
    measured = pcc(got, expected)
    assert measured > min_pcc, measured


def _plan_the_op_took(monkeypatch, arguments, x, weight, bias, min_pcc):
    """Make a model's call through the public entry point, check what it returns, and return the plan the rule gave
    it."""
    seen = []
    plan_of = planning.plan_of
    monkeypatch.setattr(planning, "plan_of", lambda **kw: seen.append(plan_of(**kw)) or seen[-1])
    check_model_call(arguments, x, weight, bias, min_pcc)
    return seen[-1]


def _softmax_first(device, rows):
    """Another program before the op in the session: tt-metal's own Quasar softmax."""
    t = ttnn.from_torch(torch.randn(1, 1, rows, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))


def _untilize_keeps_negatives(device):
    """tt-metal's untilize after the op returns a tensor with negatives exactly: the packer's ReLU mode did not
    leak into the next program."""
    neg = torch.randn(1, 1, 64, 64).to(torch.bfloat16)
    rm = ttnn.to_layout(ttnn.from_torch(neg, layout=ttnn.TILE_LAYOUT, device=device), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm).to(torch.bfloat16), neg)


def _assert_tags(got, ref, plan, positions, subblocks, tolerance):
    """Under the tag probe tile-row r, of unit r // 2 and NEO (r // 2) % C, is (that NEO + 1) times the bias-free
    reference, in each of the `subblocks` runs of N_sub channel tiles. `got` is the output less its bias."""
    for r in range(plan.geo.m_t):
        rows = slice(32 * r, min(32 * (r + 1), positions))
        for s in range(subblocks):
            cols = slice(32 * plan.n_sub * s, 32 * plan.n_sub * (s + 1))
            multiple = (got[rows, cols] * ref[rows, cols]).sum() / (ref[rows, cols] * ref[rows, cols]).sum()
            assert abs(multiple.item() - ((r // 2) % plan.C + 1)) < tolerance, (r, s, multiple.item())


# ---------------------------------------------------------------------------
# 1. The several-entry unit
# ---------------------------------------------------------------------------


def test_fused2_plan_of_resnet_layer3_3x3(device, monkeypatch, rule_without):
    """ResNet-50's layer3 3x3 (16 x 14 x 14, 256 -> 256) under the op's own split: the rule takes FUSED2 on 13 x 2
    clusters, two tile-rows x 4 channel tiles a NEO, each N group on its own two grid rows (no pads there); the
    values within the model's tolerance."""
    rule_without(conv2d_padgrid)
    call = resnet_call(device, 14, 14, 256, 256, (3, 3), (1, 1), (1, 1))
    plan = _plan_the_op_took(monkeypatch, *call, RESNET_PCC)
    assert planning.split_of(plan) == "WS2D+WMC+FUSED2", plan.knobs()
    assert (plan.g_m, plan.g_n, plan.m_b, plan.n_b, plan.rounds_per_group) == (13, 2, 2, 4, 1), plan.knobs()
    grid = device.compute_with_storage_grid_size()
    assert artifacts.compact_placement(plan, grid)
    cores = artifacts.plan_cores(plan, grid)
    assert {c.y for c in cores[: plan.g_m]} == {0, 1} and {c.y for c in cores[plan.g_m :]} == {2, 3}


def _fused2_plan(arguments, g_n):
    """The fused two-tile-row plan of a 3x3 call on g_n N groups, one round a group (at least two M groups, so that
    the weight is multicast)."""
    geo = planning.plan_of(**arguments).geo
    best = artifacts.choose_plan(geo, 32, artifacts.l1_budget(), grid_x=8, fused=True)
    rounds = -(-geo.m_t // (best.C * 2))
    plan = artifacts.Plan(geo, best.threads, rounds, g_n, 1, 2, False, True, 8)
    assert plan.mb2 and plan.g_m > 1 and geo.row_entries > 1, plan.knobs()
    return plan


# id: (N groups, fp32_dest_acc_en, fidelity, approximation, the N_b of 128 output channels)
FUSED2_CELLS = {
    "one_n_group": (1, False, LOFI, True, 4),
    "two_n_groups": (2, False, LOFI, True, 2),
    "two_n_groups_fp32": (2, True, HIFI4, False, 2),
}


@pytest.mark.parametrize("cell", list(FUSED2_CELLS))
def test_fused2_each_neo_computes_its_own_tile_rows(device, cell, rule_without):
    """The tag probe: 3 images of 16 x 16 = 24 tile-rows, 128 -> 128, units of 2; tile-row r is NEO (r // 2) % 4's,
    which adds every product (r // 2) % 4 + 1 times, in every N group."""
    rule_without(conv2d_padgrid)
    g_n, fp32, fidelity, approx, n_b = FUSED2_CELLS[cell]
    n, h, w = 3, 16, 16
    arguments, x, weight, bias = _call(device, n, h, w, 128, 128, fp32=fp32, fidelity=fidelity, approx=approx)
    plan = _fused2_plan(arguments, g_n)
    assert plan.n_b == n_b and plan.n_sub == n_b, plan.knobs()
    got = ttnn.to_torch(_run(arguments, plan=plan, tag_threads=True)[0]).double()[0, 0, :, :128]
    got = got - bias.double().reshape(1, -1)
    _assert_tags(got, _bias_free(arguments, x, weight), plan, n * h * w, subblocks=g_n, tolerance=0.5)


@pytest.mark.parametrize("g_n", [1, 2])
def test_fused2_after_and_before_other_programs(device, g_n, rule_without):
    """One session: tt-metal's softmax, the fused unit twice (ReLU by the packer), then tt-metal's untilize of its
    output and of a tensor with negatives (the packer's ReLU mode must not leak)."""
    rule_without(conv2d_padgrid)
    _softmax_first(device, 64)
    n, h, w = 3, 16, 16
    for seed in (0, 1):
        arguments, x, weight, bias = _call(device, n, h, w, 128, 128, relu=True, seed=seed)
        out = _run(arguments, plan=_fused2_plan(arguments, g_n))[0]
        rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        _check(ttnn.to_torch(ttnn.from_device(rm)), expected_of(arguments, x, weight, bias))
    _untilize_keeps_negatives(device)


# id: (N, H, W, N groups, fp32_dest_acc_en, the PCC to exceed)
FUSED2_VALUES = {
    "ragged_13": (2, 14, 14, 1, False, 0.995),  # 13 tile-rows: a unit whose second tile-row is past the last
    "one_28": (1, 28, 28, 1, False, 0.995),  # 25 tile-rows
    "ragged_13_two_n_groups": (2, 14, 14, 2, False, 0.99),
    "ragged_13_two_n_groups_fp32": (2, 14, 14, 2, True, 0.995),
}


@pytest.mark.parametrize("cell", list(FUSED2_VALUES))
def test_fused2_values(device, cell, rule_without):
    """3x3, 128 -> 128, bias and ReLU, against the torch reference."""
    rule_without(conv2d_padgrid)
    n, h, w, g_n, fp32, min_pcc = FUSED2_VALUES[cell]
    fidelity, approx = (HIFI4, False) if fp32 else (LOFI, True)
    arguments, x, weight, bias = _call(
        device, n, h, w, 128, 128, relu=True, fp32=fp32, fidelity=fidelity, approx=approx
    )
    out = _run(arguments, plan=_fused2_plan(arguments, g_n))[0]
    _check(ttnn.to_torch(out), expected_of(arguments, x, weight, bias), min_pcc)


# ---------------------------------------------------------------------------
# 2. The one-entry unit: the fused two-tile-row unit over a 1x1 window
# ---------------------------------------------------------------------------


def _fused_one_entry_plan(arguments, wave):
    """The fused two-tile-row plan of a 1x1 call on one N group: with the weight multicast, or with every cluster
    reading its own slice (the resident form)."""
    geo = planning.plan_of(**arguments).geo
    plan = artifacts.choose_plan(geo, 32, artifacts.l1_budget(), grid_x=8, fused=True, weight_mcast=wave)
    assert plan.mb2 and plan.m_b == 2 and geo.row_entries == 1 and plan.wmc == wave, plan.knobs()
    return plan


@pytest.mark.parametrize("wave", [True, False], ids=["wave", "resident"])
def test_fused_one_entry_each_neo_computes_its_own_tile_rows(device, wave):
    """The tag probe on a 1x1 128 -> 256 under a 32-bit accumulator (N_b = 8 in several subblocks of
    N_sub <= DEST/2): NEO t accumulates every product t + 1 times, so tile-row r, of unit r // 2, is
    (unit % C + 1) times the bias-free reference plus the bias, in every subblock."""
    n, h, w, c_in, c_out = 1, 24, 24, 128, 256
    arguments, x, weight, bias = _call(
        device, n, h, w, c_in, c_out, (1, 1), fp32=True, fidelity=HIFI4, approx=False, seed=5
    )
    plan = _fused_one_entry_plan(arguments, wave)
    assert plan.n_b // plan.n_sub > 1, plan.knobs()
    got = ttnn.to_torch(_run(arguments, plan=plan, tag_threads=True)[0]).double()[0, 0, :, :c_out]
    got = got - bias.double().reshape(1, -1)
    ref = _bias_free(arguments, x, weight)
    _assert_tags(got, ref, plan, n * h * w, subblocks=plan.n_b // plan.n_sub, tolerance=0.05)


# id: (N, H, W, C_out, stride, fp32_dest_acc_en, the PCC to exceed), all at HiFi4 with bias and ReLU
FUSED_ONE_ENTRY_VALUES = {
    "s1_ragged": (1, 23, 23, 128, 1, False, 0.99),  # 23 x 23: a ragged last unit
    "s2": (2, 32, 32, 128, 2, False, 0.99),
    "s1_ragged_c256_fp32": (1, 23, 23, 256, 1, True, 0.995),  # several subblocks a unit
}


@pytest.mark.parametrize("wave", [True, False], ids=["wave", "resident"])
@pytest.mark.parametrize("cell", list(FUSED_ONE_ENTRY_VALUES))
def test_fused_one_entry_values(device, wave, cell):
    """1x1 from 128 channels, bias and ReLU, against the torch reference."""
    n, h, w, c_out, stride, fp32, min_pcc = FUSED_ONE_ENTRY_VALUES[cell]
    arguments, x, weight, bias = _call(
        device,
        n,
        h,
        w,
        128,
        c_out,
        (1, 1),
        (stride, stride),
        relu=True,
        fp32=fp32,
        fidelity=HIFI4,
        approx=False,
        seed=3,
    )
    out = _run(arguments, plan=_fused_one_entry_plan(arguments, wave))[0]
    _check(ttnn.to_torch(out), expected_of(arguments, x, weight, bias), min_pcc)


def test_fused_one_entry_is_not_for_dense_or_dram_gathers(device):
    """The two carve-outs: DENSE's one-entry window and a 1x1 gathered straight from DRAM keep the one-tile-row
    unit. (72 channels in: a count regime TAPS cannot lay out, so the call stays DENSE; 80, a multiple of 16, would
    be TAPS, whose unit is the fused one.)"""
    dense, *_ = _call(device, 1, 24, 24, 72, 96, (1, 1), approx=False)
    assert not artifacts.mb2_geometry(planning.plan_of(**dense).geo)
    dram, *_ = yolo_call(device, 24, 24, 128, 128, 1)  # from the host, the split that reads it from DRAM pinned
    assert not artifacts.mb2_geometry(planning.plan_of(split="BAND", **dram).geo)


# ---------------------------------------------------------------------------
# 3. The fused tilize of unit 0
# ---------------------------------------------------------------------------

# id: (N, H, W, C_in, C_out, kernel, pinned plan, whether unit 0 is fused). A plan whose window is one entry (a 1x1)
# keeps the tilize.
FUSED_TILIZE_CASES = {
    "3x3_two_rounds": (2, 16, 16, 64, 64, (3, 3), {"g_m": 2, "g_n": 1, "rounds_per_group": 2}, True),
    "3x3_weight_split": (4, 8, 8, 256, 256, (3, 3), {"g_m": 2, "g_n": 1, "rounds_per_group": 1}, True),
    "5x5_pad2": (2, 12, 12, 32, 64, (5, 5), {"g_m": 3, "g_n": 1, "rounds_per_group": 1}, True),
    "1x1_kept": (2, 16, 16, 256, 128, (1, 1), {"g_m": 2, "g_n": 1, "rounds_per_group": 2}, False),
}


@pytest.mark.parametrize("case", list(FUSED_TILIZE_CASES))
def test_fused_tilize(device, case, monkeypatch, rule_without):
    """The progressive unit 0 of a multicast plan whose tile-row window is several entries is not tilized: its
    product unpacks the window straight from the gathered entries, the weight streaming in N_b tiles a run
    (`conv2d_program_artifacts.fused_tilize`). Each pinned plan against the torch reference, and bit for bit against
    the same plan built without the fused unpack (the tilize, then the product)."""
    rule_without(conv2d_padgrid, conv2d_neon)
    monkeypatch.setattr(artifacts, "WMC_MIN_SLICE_TILES", 0)  # small slices: let the plans take the multicast
    n, h, w, c_in, c_out, kernel, pinned, fused = FUSED_TILIZE_CASES[case]

    def call():
        arguments, x, weight, bias = _call(device, n, h, w, c_in, c_out, kernel, weight_scale=0.05)
        plan = dataclasses.replace(planning.plan_of(**arguments), weight_mcast=True, **pinned)
        assert artifacts.wmc_progressive(plan), plan.knobs()
        return ttnn.to_torch(_run(arguments, plan=plan)[0]).double(), plan, expected_of(arguments, x, weight, bias)

    got, plan, expected = call()
    assert artifacts.fused_tilize(plan) == fused, plan.knobs()
    assert_close(got, expected, False)
    if fused:
        monkeypatch.setattr(artifacts, "fused_tilize", lambda plan: False)
        reference, _, _ = call()
        assert torch.equal(got, reference), (got - reference).abs().max()


# ---------------------------------------------------------------------------
# 4. The slice laid out N-subblock-major
# ---------------------------------------------------------------------------

SUB_MAJOR_SPLIT = "WS2D+WMC"  # pinned: the one-tile-row unit under the weight multicast


def test_sub_major_plan_of_resnet_layer3_widening_1x1(device):
    """ResNet-50's layer3 1x1 that widens a block (16 x 14 x 14, 256 -> 1024) with the one-tile-row unit pinned:
    25 x 1 clusters, N_b = 32 in subblocks of 8, so the slice is laid out N-subblock-major
    (`conv2d_program_artifacts.wmc_sub_major`) and unit 0 runs its subblocks as the wave lands them, where a
    one-subblock plan waits for the whole slice. A fused plan of the same call is not such a plan."""
    arguments, *_ = resnet_call(device, 14, 14, 256, 1024, (1, 1), activation=None)
    plan = planning.plan_of(split=SUB_MAJOR_SPLIT, **arguments)
    assert (plan.g_m, plan.g_n, plan.n_b, plan.n_sub) == (25, 1, 32, 8)
    assert artifacts.wmc_sub_major(plan) and not artifacts.wmc_progressive(plan)
    assert plan.knobs()["wmc_sub_major"] is True
    fused = planning.plan_of(split="WS2D+WMC+FUSED2", **arguments)
    assert fused.mb2 and not artifacts.wmc_sub_major(fused)


def test_one_subblock_plan_is_not_sub_major(device):
    """1x1, 1024 -> 256 (N_b 8 = N_sub): K-major is already the layout, and the unit is the progressive one."""
    arguments, *_ = _call(device, 4, 14, 14, 1024, 256, (1, 1))
    plan = planning.plan_of(split=SUB_MAJOR_SPLIT, **arguments)
    assert plan.n_b == plan.n_sub and artifacts.wmc_progressive(plan) and not artifacts.wmc_sub_major(plan)


# id: (N, H, W, C_in, C_out, what the call changes of a 1x1 at LoFi with a 16-bit accumulator)
SUB_MAJOR_SHAPES = {
    "sub8_x4": (16, 14, 14, 256, 1024, {}),  # 4 subblocks of 8: a share is a subblock
    "sub4_x8_fp32": (4, 14, 14, 128, 1024, {"fp32": True}),  # 8 subblocks of 4 under a 32-bit accumulator
    "relu": (8, 14, 14, 64, 1024, {"relu": True}),  # the packer's ReLU over the subblocks
    # a 3x3 window whose slice lies in the two weight rings on its own, each ring N-subblock-major
    "two_rings_3x3": (16, 14, 14, 256, 256, {"fp32": True, "kernel": (3, 3)}),
}


@pytest.mark.parametrize("name", list(SUB_MAJOR_SHAPES))
def test_sub_major_values(device, name):
    n, h, w, c_in, c_out, changed = SUB_MAJOR_SHAPES[name]
    changed = {"kernel": (1, 1), **changed}
    arguments, x, weight, bias = _call(device, n, h, w, c_in, c_out, **changed)
    plan = planning.plan_of(split=SUB_MAJOR_SPLIT, **arguments)
    assert planning.split_of(plan) == SUB_MAJOR_SPLIT and artifacts.wmc_sub_major(plan), (
        plan.g_m,
        plan.g_n,
        plan.n_b,
        plan.n_sub,
    )
    got = ttnn.to_torch(_run(arguments, plan=plan)[0]).double()[..., :c_out]
    assert_close(got, expected_of(arguments, x, weight, bias), changed.get("fp32", False))


# ---------------------------------------------------------------------------
# 5. The output ring
# ---------------------------------------------------------------------------


def test_out_ring_session(device, rule_without):
    """tt-metal's softmax, twice a call on one N group whose output the NEOs pack in place (the ring borrowed from
    the output's own shard), then tt-metal untilizes a tensor with negatives exactly (the packer's ReLU mode is
    back to none)."""
    rule_without(conv2d_padgrid)
    _softmax_first(device, 32)
    n, h, w = 4, 8, 8
    for seed in (0, 1):
        arguments, x, weight, bias = _call(device, n, h, w, 64, 64, relu=True, seed=seed)
        plan = planning.plan_of(**arguments)
        assert plan.g_n == 1 and not plan.out_dram, plan.knobs()
        out = _run(arguments, plan=plan)[0]
        _check(ttnn.to_torch(out), expected_of(arguments, x, weight, bias))
    _untilize_keeps_negatives(device)


# ---------------------------------------------------------------------------
# 6. The wave's pads
# ---------------------------------------------------------------------------


def test_padded_wave(device, monkeypatch, rule_without):
    """ResNet-50's layer3 1x1 that widens a block (16 x 14 x 14, 256 -> 1024) on 25 x 1 clusters, the output ring
    borrowed from the shard: the 25 members are closed into the 8 x 4 box by 7 pads, one rectangle, so that every
    share is one multicast; the values within the model's tolerance. In one session after tt-metal's softmax and
    before tt-metal's untilize of a tensor with negatives (the pads' cores run the program too)."""
    rule_without(conv2d_padgrid)
    _softmax_first(device, 32)
    call = resnet_call(device, 14, 14, 256, 1024, (1, 1), activation=None)
    plan = _plan_the_op_took(monkeypatch, *call, RESNET_PCC)
    assert plan.g_n == 1 and plan.g_m == 25 and plan.wmc, plan.knobs()
    cores = artifacts.plan_cores(plan, device.compute_with_storage_grid_size())
    pads = artifacts.wmc_pad_groups(plan, cores)
    assert list(pads) == [0] and len(pads[0]) == 7, pads
    _untilize_keeps_negatives(device)


# ---------------------------------------------------------------------------
# 7. The weight multicast's gates: the slice size, the shares, the bias injector
# ---------------------------------------------------------------------------


def test_wmc_small_slice_is_multicast_in_two_shares(device):
    """1x1 320 -> 128 at 40 x 40 from L1 shards on 13 x 1 (one tile-row a NEO): a 40-tile slice is multicast, in
    two shares; its group's own bias reads would be 52 tiles, under WMC_BIAS_INJECT_MIN_TILES: every member reads
    its own, first of all."""
    arguments, x, weight, bias = _call(device, 1, 40, 40, 320, 128, (1, 1), approx=False, seed=2)
    geo = planning.plan_of(**arguments).geo
    plan = artifacts.Plan(geo, artifacts.THREAD_PLAN, 13, 1, 1, 1, False, True, 8)
    assert plan.wmc and plan.geo.k_t * plan.n_b == 40 and plan.wmc_shares == 2, plan.knobs()
    assert plan.g_m * plan.n_b < artifacts.WMC_BIAS_INJECT_MIN_TILES and not plan.wmc_bias_inject, plan.knobs()
    _check(ttnn.to_torch(_run(arguments, plan=plan)[0]), expected_of(arguments, x, weight, bias))


def test_wmc_bias_injector(device):
    """1x1 256 -> 512 at 40 x 40 from L1 shards: N_b = 16 over 7 M groups is 112 bias tiles of own reads, so one
    member reads the bias and multicasts it; in one session with tt-metal programs before and after."""
    _softmax_first(device, 32)
    for seed in (0, 1):
        arguments, x, weight, bias = _call(device, 1, 40, 40, 256, 512, (1, 1), relu=True, approx=False, seed=seed)
        plan = planning.plan_of(**arguments)
        assert plan.wmc and plan.wmc_bias_inject, plan.knobs()
        _check(ttnn.to_torch(_run(arguments, plan=plan)[0]), expected_of(arguments, x, weight, bias))
    _untilize_keeps_negatives(device)


def test_wmc_slice_under_the_gate_keeps_its_own_reads(device):
    """An 8-tile slice (1x1 128 -> 64) stays on every cluster's own read: a slice that small is not worth the
    wave."""
    arguments, *_ = _call(device, 1, 40, 40, 128, 64, (1, 1), approx=False)
    plan = planning.plan_of(**arguments)
    assert plan.geo.k_t * plan.n_b < artifacts.WMC_MIN_SLICE_TILES and not plan.wmc, plan.knobs()
