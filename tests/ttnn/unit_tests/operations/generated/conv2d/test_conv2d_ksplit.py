# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime KSPLIT (split KSPLIT+WMC+FUSED2): K across clusters, the partial sums sent to their owners.

For a 1x1 window at stride 1 on whole channel tiles, from the host, under a 16-bit accumulator: the grid is g_m M
groups x g_k K groups, cluster (m, k) holds M group m's sticks of K slice k's channels (uploaded once, block-sharded
in L1), every NEO makes g_k passes over the output's N blocks, and a pass that is not the owner's writes its partial
sums to the owner of its N block, which adds them onto its own by identity products.

1. The plan rule: the calls of YOLOv8l it gives KSPLIT and their plan; the calls it leaves to another split; and the
   calls KSPLIT cannot take, which the split pinned refuses with a ValueError that names the predicate (a 32-bit
   accumulator; an input on the device; output rows that end inside a tile; a 3x3 window).
2. Its values against torch: YOLOv8l's calls through the public entry point (one with a ReLU too: the partials are
   packed before the packer's ReLU is turned on); a call of two K groups.
3. One device session: the op's own split, KSPLIT twice, a tt-metal program (ttnn.to_layout) on each output.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    YOLO_PCC,
    assert_close,
    call_arguments,
    check_model_call,
    compute_config,
    expected_of,
    put,
    random_values,
    resnet_call,
    yolo_call,
)
from ttnn.operations.generated.conv2d import conv2d
from ttnn.operations.generated.conv2d import conv2d_ksplit as ksplit
from ttnn.operations.generated.conv2d import conv2d_neon as neon
from ttnn.operations.generated.conv2d import planning

SPLIT = ksplit.SPLIT

# YOLOv8l's 1x1 from 2048 to 512 channels at 40 x 40: (side, C_in, C_out) of a 1x1 call at stride 1.
WIDE_1X1 = (40, 2048, 512)


def _yolo_1x1(device, side, c_in, c_out, **keywords):
    """A 1x1 convolution of YOLOv8l at stride 1, from the host: (arguments, input, weight, bias)."""
    return yolo_call(device, side, side, c_in, c_out, 1, **keywords)


# ---------------------------------------------------------------------------
# 1. The plan rule
# ---------------------------------------------------------------------------


def test_rule_plan(device):
    """YOLOv8l's 1x1 from 2048 to 512 channels at 40 x 40: KSPLIT on 7 M groups x 4 K groups, four row-pairs a
    cluster, one a NEO, four passes over N blocks of four channel tiles; each K group's slice of 16 K tiles comes by
    the wave in 7 shares."""
    arguments, _, _, _ = _yolo_1x1(device, *WIDE_1X1)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == SPLIT
    assert (plan.g_m, plan.g_k, plan.rounds_per_group, plan.units_per_neo, plan.n_blk) == (7, 4, 4, 1, 4)
    assert plan.geo.k_t == 16 and plan.wmc and plan.wmc_shares == 7 and plan.wmc_dram_readers == 2


# (the call, the split the rule gives it; None: any split but KSPLIT)
RULE_CALLS = {
    "yolo_40x40_2048_to_512": (WIDE_1X1, SPLIT),
    "yolo_40x40_1280_to_512": ((40, 1280, 512), SPLIT),
    # KSPLIT can take these two, and the rule ranks NEON ahead of it (KSPLIT's side of the comparison carries
    # KSPLIT_FIXED_TILES, what a KSPLIT call takes beyond its rank's terms)
    "yolo_40x40_1024_to_256": ((40, 1024, 256), neon.SPLIT),
    "yolo_80x80_1024_to_256": ((80, 1024, 256), neon.SPLIT),
    "yolo_80x80_640_to_256": ((80, 640, 256), None),
    "yolo_20x20_1280_to_512": ((20, 1280, 512), None),  # 400 output rows end inside a tile
}


@pytest.mark.parametrize("name", list(RULE_CALLS))
def test_rule_calls(device, name):
    shape, expected = RULE_CALLS[name]
    assert ksplit.KSPLIT_FIXED_TILES > 0
    arguments, _, _, _ = _yolo_1x1(device, *shape)
    split = planning.split_of(planning.plan_of(**arguments))
    if expected is None:
        assert split != SPLIT
    else:
        assert split == expected


def test_rule_leaves_an_input_on_the_device(device):
    """ResNet-50's 1x1 from 1024 to 256 channels at 14 x 14, a batch of 16 height-sharded in L1: not KSPLIT's."""
    arguments, _, _, _ = resnet_call(device, 14, 14, 1024, 256, (1, 1))
    assert planning.split_of(planning.plan_of(**arguments)) != SPLIT


def _refused_calls(device):
    """{why KSPLIT cannot take the call: the call's arguments}, each built on the device."""
    return {
        "16-bit accumulator": lambda: _yolo_1x1(device, *WIDE_1X1, fp32_dest_acc_en=True),
        "whole number of tiles": lambda: _yolo_1x1(device, 20, 1280, 512),
        "from the host": lambda: resnet_call(device, 14, 14, 1024, 256, (1, 1)),
        "1x1 window": lambda: yolo_call(device, 40, 40, 256, 256, 3),
    }


@pytest.mark.parametrize("why", ["16-bit accumulator", "whole number of tiles", "from the host", "1x1 window"])
def test_pinned_split_refuses(device, expect_error, why):
    arguments, _, _, _ = _refused_calls(device)[why]()
    with expect_error(ValueError, why):
        planning.plan_of(**arguments, split=SPLIT)


# ---------------------------------------------------------------------------
# 2. Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [WIDE_1X1, (40, 1280, 512)], ids=["40x40_2048_to_512", "40x40_1280_to_512"])
def test_values_yolo_calls(device, shape):
    arguments, x, weight, bias = _yolo_1x1(device, *shape)
    assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
    check_model_call(arguments, x, weight, bias, YOLO_PCC)


def test_values_relu(device):
    """The same call with a fused ReLU: an owner's partial sums and those it receives are packed without it."""
    arguments, x, weight, bias = _yolo_1x1(device, *WIDE_1X1, activation="relu")
    assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
    check_model_call(arguments, x, weight, bias, YOLO_PCC)


def test_values_two_groups(device, monkeypatch):
    """A call of two K groups (g_k = 2: 256 -> 256 channels, N blocks of 4 tiles) and a last M group of one real
    row-pair, the split pinned, against torch at the limits of a bfloat16 result under a 16-bit accumulator."""
    n, h, w, c_in, c_out = 1, 40, 40, 256, 256
    x, weight, bias = random_values(n, h, w, c_in, c_out, (1, 1), nhwc=True)
    arguments = call_arguments(
        device,
        put(x, "host", device),
        weight,
        bias,
        n,
        h,
        w,
        compute_config=compute_config(False, ttnn.MathFidelity.LoFi),
    )
    plan = planning.plan_of(**arguments, split=SPLIT)
    assert plan.g_k in (2, 4)
    monkeypatch.setattr(planning, "PINNED", SPLIT)
    got = ttnn.to_torch(conv2d(**arguments)[0])
    assert_close(got, expected_of(arguments, x, weight, bias), False)


# ---------------------------------------------------------------------------
# 3. One device session
# ---------------------------------------------------------------------------


def test_session(device, monkeypatch):
    """One device session: the op's own split (KSPLIT off), a tt-metal program on its output, then KSPLIT twice with a
    tt-metal program (ttnn.to_layout to row-major: untagged transfers) straight after each; KSPLIT's results bit for
    bit alike, tile and row-major."""

    def call():
        arguments, _, _, _ = _yolo_1x1(device, *WIDE_1X1)
        return conv2d(**arguments)[0]

    with monkeypatch.context() as patched:
        patched.setattr(ksplit, "KSPLIT", False)
        ttnn.to_torch(ttnn.to_layout(call(), ttnn.ROW_MAJOR_LAYOUT))
    outs = []
    for _ in range(2):
        out = call()
        outs.append(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        outs.append(ttnn.to_torch(out))
    assert float(outs[0].abs().sum()) > 0
    for got in outs[1:]:
        assert bool(((got == outs[0]) | (torch.isnan(got) & torch.isnan(outs[0]))).all())
