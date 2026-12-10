# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime PLANES (split PLANES+WMC+FUSED2): an input from the host uploaded as tap planes into each cluster's L1,
every window tile unpacked in place (no band staged, nothing gathered), each N group's weight slice by the wave along
grid rows of its own, the output's tiles written to DRAM.

1. The plan rule: the 3x3 calls of YOLOv8l it gives PLANES and their plans (the grid, the row-pairs a NEO, the
   wave and its shares, where the bias injector reads the bias's rows alone); the calls it leaves to another split;
   and the calls PLANES cannot take, which the split pinned refuses with a ValueError that names the predicate (an
   input on the device; an output that is not left in DRAM; a slice larger than a ring; a tile-layout input;
   channels that are no whole tiles; several images under a window taller than its stride; no weight multicast).
2. Its values against torch through the public entry point: every call of YOLOv8l the rule takes (one with a ReLU
   too), and the corners of its predicates, each with the split pinned (a NEO of several row-pairs, an N group over
   two grid rows, a unit of several passes under a 32-bit accumulator, one channel tile a cluster, a 5x5 window, a
   3x3 without padding, strides of 2 under a 3x3 (an odd number of output tile-rows) and under a 1x1 window, several
   images under a 1x1 window with a stride).
3. One device session: the op's own split (PLANES off), PLANES twice, a tt-metal program (ttnn.to_layout) on each
   output, PLANES' results bit for bit alike and bit for bit the op's own split's; and a call three times with a
   tt-metal program after each.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    YOLO_PCC,
    check_model_call,
    put,
    resnet_call,
    yolo_call,
)
from ttnn.operations.generated.conv2d import conv2d
from ttnn.operations.generated.conv2d import conv2d_planes as planes
from ttnn.operations.generated.conv2d import planning

SPLIT = planes.SPLIT

# Convolutions of YOLOv8l at 640 pixels, one image from the host: (side, C_in, C_out, kernel, stride).
MID_3X3 = (40, 256, 256, 3, 1)  # two channel tiles a unit
HEAD_3X3 = (40, 512, 64, 3, 1)  # one channel tile a unit

# The calls of YOLOv8l the rule gives PLANES.
TAKEN = {
    "40x40_256_to_256": MID_3X3,
    "20x20_256_to_256": (20, 256, 256, 3, 1),
    "20x20_512_to_256": (20, 512, 256, 3, 1),
    "40x40_512_to_256": (40, 512, 256, 3, 1),
    "80x80_256_to_256": (80, 256, 256, 3, 1),
    "80x80_128_to_128": (80, 128, 128, 3, 1),
    "20x20_512_to_64": (20, 512, 64, 3, 1),
    "80x80_256_to_256_s2": (80, 256, 256, 3, 2),
    "80x80_256_to_512_s2": (80, 256, 512, 3, 2),
    "160x160_128_to_256_s2": (160, 128, 256, 3, 2),
    "40x40_512_to_64": HEAD_3X3,
    "80x80_256_to_64": (80, 256, 64, 3, 1),
}


def _yolo(device, side, c_in, c_out, kernel, stride, **keywords):
    """A convolution of YOLOv8l, from the host: (arguments, input, weight, bias)."""
    return yolo_call(device, side, side, c_in, c_out, kernel, stride, **keywords)


def _host_call(device, n, h, w, c_in, c_out, kernel, stride, *, pad=None, fp32=False, activation=None):
    """A call from the host as YOLOv8l's op tests make it (LoFi; a 16-bit accumulator unless `fp32`), of any shape:
    the window is padded to keep the image's size at stride 1 unless `pad` says otherwise."""
    pad = (kernel - 1) // 2 if pad is None else pad
    return yolo_call(
        device, h, w, c_in, c_out, kernel, stride, n=n, padding=pad, activation=activation, fp32_dest_acc_en=fp32
    )


def _plan(device, shape, split=None):
    arguments, _, _, _ = _yolo(device, *shape)
    return planning.plan_of(**arguments, split=split)


# ---------------------------------------------------------------------------
# 1. The plan rule
# ---------------------------------------------------------------------------


def test_rule_plan(device):
    """YOLOv8l's 3x3 on 256 channels at 40 x 40: PLANES on 7 M groups x 4 N groups, four row-pairs a cluster, one a
    NEO, two channel tiles a unit in one pass, three planes, the head-first wave in 7 shares."""
    plan = _plan(device, MID_3X3)
    assert planning.split_of(plan) == SPLIT
    assert (plan.g_m, plan.g_n, plan.rounds_per_group, plan.units_per_neo, plan.n_b, plan.passes) == (7, 4, 4, 1, 2, 1)
    assert plan.n_sub == 2
    assert plan.geo.k_t == 72 and plan.plane_count == 3 and plan.shard_sticks == 3 * (256 + 2 * 40)
    assert plan.wmc and plan.wave == "head" and plan.wmc_shares == 7 and plan.wmc_dram_readers == 2
    assert plan.out_dram and plan.footprint_bytes() <= 1 << 20
    # each N group on a grid row of its own: one rectangle a group
    cores = planes.planes_cores(plan, device.compute_with_storage_grid_size())
    assert all({c.y for c in cores[n * 7 : (n + 1) * 7]} == {n} for n in range(4))


def test_rule_plan_one_channel_tile(device):
    """YOLOv8l's 3x3 from 512 to 64 channels at 40 x 40: PLANES on 7 x 2, a unit of one channel tile."""
    plan = _plan(device, HEAD_3X3)
    assert planning.split_of(plan) == SPLIT
    assert (plan.g_m, plan.g_n, plan.units_per_neo, plan.n_sub) == (7, 2, 1, 1)


@pytest.mark.parametrize("name", list(TAKEN))
def test_rule_takes(device, name):
    assert planning.split_of(_plan(device, TAKEN[name])) == SPLIT


# The calls of YOLOv8l the rule leaves to another split.
LEFT = {
    "40x40_512_to_512_s2": (40, 512, 512, 3, 2),  # no PLANES plan: a slice of 576 tiles a cluster exceeds a ring
    "40x40_2048_to_512_1x1": (40, 2048, 512, 1, 1),  # a matrix product: its output is not left in DRAM
}


@pytest.mark.parametrize("name", list(LEFT))
def test_rule_leaves(device, name):
    assert planning.split_of(_plan(device, LEFT[name])) != SPLIT


def test_rule_leaves_an_input_on_the_device(device):
    """ResNet-50's 3x3 on 256 channels at 14 x 14, a batch of 16 height-sharded in L1: not PLANES'."""
    arguments, _, _, _ = resnet_call(device, 14, 14, 256, 256, (3, 3), (1, 1), (1, 1))
    assert planning.split_of(planning.plan_of(**arguments)) != SPLIT


def test_rule_ranks_the_grids(device):
    """The plan rule's own choices where several grids fit (PlanesPlan.rank: the chain, the landing, the delivery over
    the group's rows, then the last passes' tiles written): four row-pairs a NEO on 7 x 4 for 256 channels at 80 x 80,
    two grid rows a group for 128 channels (one channel tile a cluster has no snake; one group over the whole grid
    delivers over four rows and writes everything at the end), and the PIPE wave for a group of two members."""
    big = _plan(device, (80, 256, 256, 3, 1))
    assert (big.g_m, big.g_n, big.units_per_neo, big.shard_bytes > 1 << 20) == (7, 4, 4, True)
    wide = _plan(device, (80, 128, 128, 3, 1))
    assert (wide.g_m, wide.g_n, wide.units_per_neo, wide.n_b) == (14, 2, 2, 2)
    small = _plan(device, (20, 256, 256, 3, 1))
    assert (small.g_m, small.g_n, small.wave, small.wmc_shares) == (2, 4, "pipe", 2)


def test_head_shares_ramp_with_one_channel_tile(device):
    """The head-first wave of a plan of one channel tile a unit ramps its first shares up to a whole one
    (PLANES_HEAD_RAMP); a plan of two keeps a half first share, then whole ones."""
    narrow = _plan(device, HEAD_3X3)
    assert (narrow.n_b, narrow.wave, narrow.head_rows) == (1, "head", [12, 16, 20, 24, 24, 24, 24])
    assert sum(narrow.head_rows) == narrow.geo.k_t and narrow.knobs()["head_share_rows"] == narrow.head_rows
    wide = _plan(device, MID_3X3)
    assert (wide.n_b, wide.wave) == (2, "head") and wide.head_rows[0] < wide.head_rows[1] == wide.head_rows[-1]
    assert len(set(wide.head_rows[1:])) == 1


@pytest.mark.parametrize(
    "shape, rows",
    [
        ((80, 128, 128, 3, 1), True),  # 2 bias tiles against a first share of 8
        (HEAD_3X3, False),  # 1 against 12: the bias lands under the first share's read
    ],
    ids=["80x80_128_to_128", "40x40_512_to_64"],
)
def test_bias_rows_rule(device, shape, rows):
    """On a head-first wave whose bias, read whole, would be delivered after the first share has been read, the bias
    injector reads the bias's rows alone."""
    plan = _plan(device, shape)
    assert planning.split_of(plan) == SPLIT
    assert plan.knobs()["head_bias_rows"] is rows


def _refused_calls(device):
    """{why PLANES cannot take the call: the call's arguments}, each built on the device."""

    def tile_layout_input():
        arguments, x, _, _ = _yolo(device, *MID_3X3)
        arguments["input_tensor"] = put(x, "host", device, ttnn.TILE_LAYOUT)
        return arguments

    return {
        "from the host": lambda: resnet_call(device, 14, 14, 256, 256, (3, 3), (1, 1), (1, 1))[0],
        "interleaved in DRAM": lambda: _yolo(device, 40, 2048, 512, 1, 1)[0],
        "exceeds a ring": lambda: _yolo(device, 40, 512, 512, 3, 2)[0],
        "row-major input from the host": tile_layout_input,
        "multiple of 32": lambda: _host_call(device, 1, 20, 20, 48, 64, 3, 1)[0],
        "one image": lambda: _host_call(device, 2, 20, 20, 64, 64, 3, 1)[0],
        "weight multicast only": lambda: _host_call(device, 1, 8, 8, 32, 32, 3, 1)[0],
    }


@pytest.mark.parametrize(
    "why",
    [
        "from the host",
        "interleaved in DRAM",
        "exceeds a ring",
        "row-major input from the host",
        "multiple of 32",
        "one image",
        "weight multicast only",
    ],
)
def test_pinned_split_refuses(device, expect_error, why):
    arguments = _refused_calls(device)[why]()
    with expect_error(ValueError, why):
        planning.plan_of(**arguments, split=SPLIT)


# ---------------------------------------------------------------------------
# 2. Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(TAKEN))
def test_values_yolo_calls(device, name):
    arguments, x, weight, bias = _yolo(device, *TAKEN[name])
    assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
    check_model_call(arguments, x, weight, bias, YOLO_PCC)


def test_values_relu(device):
    arguments, x, weight, bias = _yolo(device, *MID_3X3, activation="relu")
    assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
    check_model_call(arguments, x, weight, bias, YOLO_PCC)


# The corners of the predicates: (n, h, w, c_in, c_out, kernel, stride), keywords, and what the split's plan must be.
CORNERS = {
    "one_channel_tile": ((1, 20, 20, 64, 64, 3, 1), {}, lambda p: p.n_b == 1 and p.n_sub == 1),
    "one_n_group": ((1, 24, 24, 32, 64, 3, 1), {}, lambda p: p.g_n == 1 and p.g_m == 3),
    "two_grid_rows": ((1, 56, 56, 64, 64, 3, 1), {"activation": "relu"}, lambda p: p.g_m > 8 and p.g_n == 2),
    "passes_fp32": ((1, 20, 20, 64, 512, 3, 1), {"fp32": True}, lambda p: p.passes == 2 and p.n_sub == 2),
    "window_5x5": ((1, 20, 20, 64, 64, 5, 1), {}, lambda p: p.plane_count == 5),
    "no_padding": ((1, 22, 22, 64, 64, 3, 1), {"pad": 0}, lambda p: p.geo.h_out == 20),
    "stride_2": ((1, 40, 40, 64, 128, 3, 2), {}, lambda p: p.plane_count == 6 and p.geo.m_t % 2 == 1),
    "decimated_1x1": ((1, 40, 40, 256, 256, 1, 2), {}, lambda p: p.plane_count == 1),
    "images_1x1_stride_2": ((4, 20, 20, 128, 128, 1, 2), {}, lambda p: p.geo.n == 4 and p.plane_count == 1),
}


@pytest.mark.parametrize("name", list(CORNERS))
def test_values_corners(device, name, monkeypatch):
    """Each corner with the split pinned (its own plan rule), so that the corner is PLANES' whatever the rule ranks."""
    shape, keywords, expected = CORNERS[name]
    arguments, x, weight, bias = _host_call(device, *shape, **keywords)
    plan = planning.plan_of(**arguments, split=SPLIT)
    assert planning.split_of(plan) == SPLIT and expected(plan), plan.knobs()
    monkeypatch.setattr(planning, "PINNED", SPLIT)
    check_model_call(arguments, x, weight, bias, YOLO_PCC)


# ---------------------------------------------------------------------------
# 3. One device session
# ---------------------------------------------------------------------------


def _same(a, b):
    return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())


@pytest.mark.parametrize("shape", [MID_3X3, HEAD_3X3], ids=["two_channel_tiles", "one_channel_tile"])
def test_session(device, monkeypatch, shape):
    """One device session: the op's own split (PLANES off), a tt-metal program on its output, then PLANES twice with a
    tt-metal program (ttnn.to_layout to row-major: untagged transfers) straight after each; PLANES' results bit for
    bit alike, tile and row-major, and bit for bit the op's own split's (the same products into the same accumulators
    in the same K order). The head-first wave has no ready handshake: with two channel tiles a unit, and with one,
    whose first shares ramp."""

    def call():
        arguments, _, _, _ = _yolo(device, *shape)
        return conv2d(**arguments)[0]

    with monkeypatch.context() as patched:
        patched.setattr(planes, "PLANES", False)
        theirs = ttnn.to_torch(ttnn.to_layout(call(), ttnn.ROW_MAJOR_LAYOUT))
    outs = []
    for _ in range(2):
        out = call()
        outs.append(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        outs.append(ttnn.to_torch(out))
    assert float(outs[0].abs().sum()) > 0
    for got in outs[1:] + [theirs]:
        assert _same(got, outs[0])


def test_session_bias_rows(device):
    """One device session: YOLOv8l's 3x3 on 128 channels at 80 x 80, whose bias injector reads the bias's rows alone,
    three times, a tt-metal program (ttnn.to_layout to row-major: untagged transfers) straight after each; the
    results bit for bit the first's (the bias ring's unread bytes change from call to call: whatever the injector's
    L1 held; nothing of them may reach a sum)."""
    first = None
    for _ in range(3):
        arguments, _, _, _ = _yolo(device, 80, 128, 128, 3, 1)
        got = ttnn.to_torch(ttnn.to_layout(conv2d(**arguments)[0], ttnn.ROW_MAJOR_LAYOUT))
        assert float(got.abs().sum()) > 0
        if first is None:
            first = got
        else:
            assert _same(got, first)
