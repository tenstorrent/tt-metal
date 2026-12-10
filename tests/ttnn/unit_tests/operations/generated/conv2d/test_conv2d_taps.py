# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime TAPS of conv2d, beside regime DENSE, and the reader's lean issue path for small reads.

TAPS: for input channels that are a multiple of 16 but not of 32 a tile-row's window is ONE gathered entry,
tap-major, the taps' blocks back to back and each the tile-row's 32 sticks back to back at the stick's pitch (a run
of adjacent positions is one NoC read, where DENSE issues one read per position and window row). The one-entry fused
two-tile-row unit unpacks it with the stick as its row pitch, against a weight prepared tap-major with every tap
padded to whole tiles. The plan rule picks it beside DENSE.

The lean issue path: a DENSE gather and a per-stick gather with small sticks issue their reads through the API's
stateful read path, a bounded number of reads in flight; the values are unchanged, which the DENSE and stride cases
check.

1. test_values: each call against the torch reference, with the split the rule must pick (or a pinned one), and the
   prepared weight in that split's layout.
2. test_rule, test_resnet_stem_is_taps: the selection rule without a call, and on ResNet-50's folded stem.
3. test_returned_pair_*: a prepared weight handed back selects the layout it was prepared in.
4. test_session_neighbours: TAPS and DENSE calls in one device session between tt-metal's programs.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    TOLERANCE,
    assert_close,
    call_arguments,
    compute_config,
    pcc,
    put,
    random_values,
    resnet_call,
    torch_conv2d,
)
from ttnn.operations.generated.conv2d import SUPPORTED, conv2d, planning

HIFI4, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.LoFi
TAPS_WMC, TAPS_OWN = "WS2D+TAPS+WMC+FUSED2", "WS2D+TAPS+FUSED2"

# name: ((n, h, w, c_in, c_out, kernel, stride, padding), where the input is, activation, fp32_dest_acc_en, fidelity,
#        the split the rule must pick (None: not asserted), the split to pin (None: the rule's pick))
SHAPES = {
    # ResNet-50's folded stem reduced: 4x4 valid, 16 -> 64, two images, ReLU, LoFi, a 16-bit accumulator. 35 x 35
    # out: image-row seams inside the tile-rows, 2,450 positions = 77 tile-rows (a last tile-row past M, a ragged
    # last round)
    "stem_small": ((2, 38, 38, 16, 64, (4, 4), (1, 1), (0, 0)), "L1/height", "relu", False, LOFI, TAPS_WMC, None),
    "stem_small_fp32": ((2, 38, 38, 16, 64, (4, 4), (1, 1), (0, 0)), "L1/height", "relu", True, HIFI4, TAPS_WMC, None),
    # 3x3 same-padded: padded taps zeroed stick by stick; 16, 48 (two tile columns a tap, the second half the next
    # stick's values against zero weight rows) and 80 channels in (three columns)
    "s1_c16": ((1, 40, 40, 16, 64, (3, 3), (1, 1), (1, 1)), "L1/height", None, False, LOFI, TAPS_WMC, None),
    "s1_c48": ((1, 40, 40, 48, 64, (3, 3), (1, 1), (1, 1)), "L1/height", "relu", False, LOFI, TAPS_WMC, None),
    "s1_c48_fp32": ((1, 40, 40, 48, 64, (3, 3), (1, 1), (1, 1)), "L1/height", None, True, HIFI4, TAPS_WMC, None),
    "s1_c80": ((1, 40, 40, 80, 32, (3, 3), (1, 1), (1, 1)), "L1/height", None, False, HIFI4, TAPS_WMC, None),
    # W_out = 37: an image-row seam inside every tile-row; several images
    "seam_c16": ((3, 20, 37, 16, 64, (3, 3), (1, 1), (1, 1)), "L1/height", "relu", False, HIFI4, TAPS_WMC, None),
    # ... and with 32 channels out a weight slice under the multicast's gate (9 tiles): every cluster reads its own
    "own_slice_c16": ((3, 20, 37, 16, 32, (3, 3), (1, 1), (1, 1)), "L1/height", "relu", False, HIFI4, TAPS_OWN, None),
    # a stride of 2: TAPS reads stick by stick there (the rule keeps DENSE: TAPS pinned)
    "s2_c16_taps": ((1, 64, 64, 16, 64, (3, 3), (2, 2), (1, 1)), "L1/height", None, False, LOFI, None, TAPS_WMC),
    # a wide output (256 channels: N_b 8 in subblocks of 4 at 16 bits); the rule picks DENSE for this one-unit
    # call: TAPS pinned
    "nsub_c16": ((1, 40, 40, 16, 256, (3, 3), (1, 1), (1, 1)), "L1/height", "relu", False, LOFI, None, TAPS_WMC),
    # a window of ONE tap (1x1): the same weight rows in both forms
    "one_c16": ((1, 64, 64, 16, 32, (1, 1), (1, 1), (0, 0)), "L1/height", None, False, LOFI, TAPS_OWN, None),
    "one_c48_wmc": ((1, 64, 64, 48, 256, (1, 1), (1, 1), (0, 0)), "L1/height", "relu", False, HIFI4, TAPS_WMC, None),
    # one M group (81 positions: three tile-rows in one round of eight, five of them a repeat)
    "small_c48": ((1, 9, 9, 48, 32, (3, 3), (1, 1), (1, 1)), "L1/height", None, False, HIFI4, None, TAPS_OWN),
    # the input not sharded: interleaved in L1 and in DRAM (BAND), and from the host (the op's own L1 shards)
    "band_l1_c16": (
        (1, 40, 40, 16, 64, (3, 3), (1, 1), (1, 1)),
        "L1",
        None,
        False,
        LOFI,
        None,
        "BAND+TAPS+WMC+FUSED2",
    ),
    "band_dram_c16": (
        (1, 40, 40, 16, 64, (3, 3), (1, 1), (1, 1)),
        "DRAM",
        "relu",
        False,
        LOFI,
        None,
        "BAND+TAPS+WMC+FUSED2",
    ),
    "host_c16": ((2, 38, 38, 16, 64, (4, 4), (1, 1), (0, 0)), "host", "relu", False, LOFI, TAPS_WMC, None),
    # --- DENSE: what TAPS cannot take (3 channels; a window whose two entries a NEO exceed a ring), and DENSE pinned
    # where the rule picks TAPS: its gather on the lean issue path ---
    "dense_c3": ((1, 32, 32, 3, 64, (7, 7), (2, 2), (3, 3)), "L1/height", None, False, LOFI, "WS2D+DENSE", None),
    "dense_7x7_c48": (
        (1, 32, 32, 48, 32, (7, 7), (2, 2), (3, 3)),
        "L1/height",
        "relu",
        False,
        HIFI4,
        "WS2D+DENSE+WMC",
        None,
    ),
    "dense_stem_small": (
        (2, 38, 38, 16, 64, (4, 4), (1, 1), (0, 0)),
        "L1/height",
        "relu",
        False,
        LOFI,
        None,
        "WS2D+DENSE+WMC",
    ),
    "dense_s1_c48": (
        (1, 40, 40, 48, 64, (3, 3), (1, 1), (1, 1)),
        "L1/height",
        "relu",
        True,
        HIFI4,
        None,
        "WS2D+DENSE+WMC",
    ),
    "dense_s2_c16": ((1, 64, 64, 16, 64, (3, 3), (2, 2), (1, 1)), "L1/height", "relu", False, LOFI, None, None),
    "dense_dram_c48": ((2, 9, 9, 48, 32, (3, 3), (1, 1), (1, 1)), "DRAM", None, False, HIFI4, None, "BAND+DENSE"),
    # --- per-stick gathers on whole channel tiles (a stride): the lean issue path where the stick is small ---
    "s2_3x3_c32": ((1, 16, 16, 32, 64, (3, 3), (2, 2), (1, 1)), "L1/height", "relu", False, HIFI4, None, None),
    "s2_1x1_c64": ((4, 5, 6, 64, 32, (1, 1), (2, 2), (0, 0)), "L1/height", "relu", False, HIFI4, None, None),
    "s2_3x3_c512": ((1, 12, 12, 512, 64, (3, 3), (2, 2), (1, 1)), "L1/height", None, False, HIFI4, None, None),
    "s2_3x3_c64_host": ((1, 20, 20, 64, 64, (3, 3), (2, 2), (1, 1)), "host", None, True, HIFI4, None, None),
}


def _values(name, seed=0):
    """(input, weight, bias) of a case as torch tensors, and its reference."""
    (n, h, w, c_in, c_out, kernel, stride, padding), _, activation, _, _, _, _ = SHAPES[name]
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel, seed=seed)
    expected = torch_conv2d(x.reshape(n, h, w, c_in), weight, bias, stride, padding, activation=activation)
    return x, weight, bias, expected


def _arguments(device, name, x, weight, bias):
    """The arguments of a case's call, on a new input tensor. A host input is passed as [N, H, W, C]."""
    (n, h, w, c_in, _, _, stride, padding), where, activation, fp32, fidelity, _, _ = SHAPES[name]
    config = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16)
    if activation == "relu":
        config.activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
    return call_arguments(
        device,
        put(x.reshape(n, h, w, c_in) if where == "host" else x, where, device),
        weight,
        bias,
        n,
        h,
        w,
        stride,
        padding,
        conv_config=config,
        compute_config=compute_config(fp32, fidelity),
        dtype=ttnn.bfloat16,
    )


def _call_of(device, name, seed=0):
    x, weight, bias, expected = _values(name, seed)
    return _arguments(device, name, x, weight, bias), expected


def _grade(output, expected, fp32):
    """The output tensor's shape, dtype, layout and values."""
    assert list(output.shape) == list(expected.shape)
    assert output.dtype == ttnn.bfloat16 and output.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(output).double()
    assert torch.isfinite(got).all()
    assert_close(got, expected, fp32)


@pytest.mark.parametrize("name", list(SHAPES))
def test_values(name, device, monkeypatch):
    """The call against the torch reference, with the split the rule must pick (or the pinned one), and the
    prepared weight in that split's layout."""
    shape, _, _, fp32, _, picked, pinned = SHAPES[name]
    monkeypatch.setattr(planning, "PINNED", pinned)
    arguments, expected = _call_of(device, name)
    split = planning.split_of(planning.plan_of(**arguments))
    if picked or pinned:
        assert split == (pinned or picked), f"{name}: the rule picks {split}"
    output, dims, (prepared, _) = conv2d(**arguments)
    c_in, kernel = shape[3], shape[5]
    taps = kernel[0] * kernel[1]
    rows = taps * (-(-c_in // 32) * 32) if "+TAPS" in split else -(-taps * c_in // 32) * 32
    assert int(prepared.shape[2]) == rows, f"{name}: the prepared weight has {int(prepared.shape[2])} rows, not {rows}"
    _grade(output, expected, fp32)


def test_rule(device, expect_error):
    """The selection rule, without a call: the rule picks TAPS for the reduced stem, a pinned split of either form
    still plans, and a split that cannot take the call is refused with its reason."""

    def plan(name, split=None):
        arguments, _ = _call_of(device, name)
        try:
            return planning.plan_of(**arguments, split=split)
        finally:
            if SHAPES[name][1] != "host":
                ttnn.deallocate(arguments["input_tensor"])

    taps = plan("stem_small")
    knobs = taps.knobs()
    assert planning.split_of(taps) == TAPS_WMC and knobs["unit_tile_rows"] == 2
    assert knobs["k_block_tiles"] == 16 and knobs["window_row_faces"] == 1
    assert knobs["window_block_entries"] == 9  # 16 taps x 32 sticks of 32 B and the slack, in whole tiles
    dense = plan("stem_small", split="WS2D+DENSE+WMC")
    assert planning.split_of(dense) == "WS2D+DENSE+WMC" and dense.knobs()["k_block_tiles"] == 8
    assert planning.split_of(plan("stem_small", split=TAPS_WMC)) == TAPS_WMC
    assert planning.split_of(plan("stem_small", split=TAPS_OWN)) == TAPS_OWN  # every cluster reading its own slice
    # a stride along W: TAPS reads stick by stick (9 reads a position against DENSE's 3): the rule keeps DENSE,
    # and TAPS pinned still plans
    assert "+DENSE" in planning.split_of(plan("dense_s2_c16"))
    assert planning.split_of(plan("s2_c16_taps", split=TAPS_WMC)) == TAPS_WMC
    # 3 channels: no TAPS geometry
    with expect_error(ValueError, "DENSE"):
        plan("dense_c3", split=TAPS_WMC)
    # 7x7 on 48 channels: two entries of 74 tiles a NEO exceed a ring, no fused unit, no TAPS plan
    with expect_error(ValueError, "TAPS"):
        plan("dense_7x7_c48", split=TAPS_OWN)
    # a one-tap window: the same weight rows in both forms
    one = plan("one_c16")
    assert planning.split_of(one) == TAPS_OWN and one.knobs()["k_block_tiles"] == 1


def test_resnet_stem_is_taps(device):
    """ResNet-50's folded stem on a batch of 16 (4x4 valid, 16 -> 64 channels, 115 x 115 in): the rule picks the
    TAPS split on the whole grid, and every split the op has either plans the call under its own name or is refused
    with a ValueError (nothing is dispatched)."""
    arguments, *_ = resnet_call(device, 115, 115, 16, 64, (4, 4))
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == TAPS_WMC, planning.split_of(plan)
    knobs = plan.knobs()
    assert (knobs["unit_tile_rows"], knobs["k_block_tiles"], knobs["n_block_tiles"]) == (2, 16, 2), knobs
    grid = device.compute_with_storage_grid_size()
    if grid.x * grid.y == 32:
        assert (knobs["g_m"], knobs["g_n"], knobs["rounds_per_group"]) == (32, 1, 25), knobs
    for split in planning.SPLITS:
        try:
            pinned = planning.plan_of(**arguments, split=split)
        except ValueError:
            continue
        assert planning.split_of(pinned) == split


def test_returned_pair_selects_its_layout(device, monkeypatch, expect_error):
    """A prepared weight handed back to the op. (The op does not support it today: SUPPORTED leaves `weight_form`
    "returned" out and validate() refuses it; the gate is opened here for the test only.) The pair a TAPS call
    returns (taps x ceil32(C_in) rows), handed back to the same call, is taken as it is, selects the regime that
    laid it out and gives the same output; a split of the other form cannot take it."""
    name = "stem_small"
    fp32, picked = SHAPES[name][3], SHAPES[name][5]
    monkeypatch.setitem(SUPPORTED, "weight_form", ["host", "returned"])
    x, weight, bias, expected = _values(name)
    arguments = _arguments(device, name, x, weight, bias)
    first, _, (prepared_weight, prepared_bias) = conv2d(**arguments)
    assert list(prepared_weight.shape) == [1, 1, 16 * 32, 64]
    first_values = ttnn.to_torch(first)
    again = dict(_arguments(device, name, x, weight, bias), weight_tensor=prepared_weight, bias_tensor=prepared_bias)
    assert planning.split_of(planning.plan_of(**again)) == picked
    with expect_error(ValueError, "prepared"):
        planning.plan_of(**again, split="WS2D+DENSE+WMC")
    second, _, (weight_back, bias_back) = conv2d(**again)
    assert weight_back is prepared_weight and bias_back is prepared_bias
    assert torch.equal(ttnn.to_torch(second), first_values), "the returned pair computes another output"
    _grade(second, expected, fp32)


def test_returned_pair_is_still_refused():
    """A weight on the device is outside what the op supports: validate() refuses it."""
    assert "returned" not in SUPPORTED["weight_form"]


def test_session_neighbours(device):
    """A TAPS call and a DENSE call on the lean issue path in one device session after another program (tt-metal's
    softmax) and before one of tt-metal's own (to_layout of its output), twice over: what one program leaves behind
    for the next (the ring protocols; the lean reads leave the user id in the sticky tag register and hand it
    back), which a test of one call does not show."""
    t = ttnn.from_torch(torch.randn(1, 1, 32, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
    for name, seed in (("stem_small", 0), ("dense_c3", 1), ("s1_c48", 2), ("s2_3x3_c32", 3), ("stem_small", 4)):
        fp32 = SHAPES[name][3]
        arguments, expected = _call_of(device, name, seed=seed)
        output = conv2d(**arguments)[0]
        rows = ttnn.to_torch(ttnn.to_layout(output, ttnn.ROW_MAJOR_LAYOUT))
        measured = pcc(rows, expected)
        assert measured >= TOLERANCE[fp32][0], (name, measured)
        ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
