# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime PADGRID of conv2d and what is layered on it (conv2d_padgrid.py).

PADGRID (split WS2D+PADGRID+WMC+FUSED2): for a window at stride 1 on whole channel tiles and a row-major input
height-sharded in L1, every cluster stages its input rows once as the zero-padded image and computes the output on the
padded grid, so that every window tile is unpacked straight from that band; the writer compacts the real rows into
the output. Its M groups are whole rounds of the NEOs' slots.
IMG (WS2D+PADGRID+IMG+WMC+FUSED2): the M groups are whole images instead (a round may have slots to spare, which
recompute the group's last tile-row and are never stored).
STAIR (+STAIR on either): a cluster deals its M group's padded tile-rows x channel tiles to its NEOs as equal runs of
one staircase path (strips of two channel tiles walked as a boustrophedon), each run in passes of at most DEST tiles,
instead of rounds of slots.
The head-first wave: the weight slice multicast down an N group in shares of whole K tile-rows, the first share
first, each share with a landing semaphore of its own (no ready handshake).

1. The rule (planning.plan_of): which of ResNet-50's 3x3 convolutions get which of these splits and which plan; what
   each split gives when it is pinned, and the calls a pinned split refuses.
2. The placement: every N group keeps its slots, its M groups are dealt to them so that no link carries more of the
   bands' staging than in the slots' order, and every output shard is held by a cluster that computes some of its rows
   (or the clusters stay in the slots' order); the program's two work units and the order of its kernels' ids.
3. The head-first wave: when a plan takes it, its semaphores and arguments, and when its bias injector reads the
   bias's rows alone.
4. Values against torch with each split pinned, on shapes that exercise its paths.
5. Every NEO did its part (the thread-tag probe: NEO t adds every product t + 1 times).
6. One device session with tt-metal's own programs before and after, for each split.
7. The models' calls through the public entry point, with the split the rule gives them.
"""

import importlib

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    RESNET_PCC,
    assert_close,
    call_arguments,
    check_model_call,
    compute_config,
    pcc,
    put,
    random_values,
    resnet_call,
    torch_conv2d,
    yolo_call,
)
from ttnn.operations.generated.conv2d import conv2d
from ttnn.operations.generated.conv2d import conv2d_padgrid as padgrid
from ttnn.operations.generated.conv2d import conv2d_planes as planes
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

PADGRID_SPLITS = (padgrid.SPLIT, padgrid.SPLIT_IMAGES, padgrid.SPLIT_STAIR, padgrid.SPLIT_IMAGES_STAIR)

# ResNet-50's 3x3 convolutions (stride 1, padding 1, a ReLU), as `resnet_call` takes them.
LAYER1_3X3 = dict(h=56, w=56, c_in=64, c_out=64)  # 64 channels at 56 x 56
LAYER2_3X3 = dict(h=28, w=28, c_in=128, c_out=128, act_block_h_override=0)  # 128 channels at 28 x 28
LAYER3_3X3 = dict(h=14, w=14, c_in=256, c_out=256)  # 256 channels at 14 x 14


def _resnet_3x3(device, layer, n=16, **more):
    """One of the 3x3 convolutions above on a batch of `n` images: (arguments, input, weight, bias)."""
    return resnet_call(device, kernel=(3, 3), stride=(1, 1), padding=(1, 1), n=n, **layer, **more)


def _call(device, n, h, w, c_in, c_out, kernel=(3, 3), padding=(1, 1), *, relu=True, fp32=False, shards=None, seed=0):
    """A stride-1 call on a row-major input height-sharded in L1 (over `shards` cores, or over the most that divide
    its rows), at LoFi with approximation on: (arguments, the convolution without its bias, the bias as a row of C_out
    values), the last two in float64."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel, nhwc=True, seed=seed)
    flat = x.reshape(1, 1, n * h * w, c_in)
    activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None
    arguments = call_arguments(
        device,
        put(flat, f"L1/{shards}" if shards else "L1/height", device),
        weight,
        bias,
        n,
        h,
        w,
        (1, 1),
        padding,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, activation=activation),
        compute_config=compute_config(fp32, ttnn.MathFidelity.LoFi, True),
    )
    return arguments, torch_conv2d(x, weight, None, (1, 1), padding), bias.double().reshape(1, -1)


def _xy(cores):
    return [(c.x, c.y) for c in cores]


def _output(arguments, c_out, **hooks):
    return ttnn.to_torch(_run(arguments, **hooks)[0]).double()[..., :c_out]


# --- 1. the rule ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "layer, n, split, groups",
    [
        (LAYER3_3X3, 16, padgrid.SPLIT_IMAGES_STAIR, (16, 2)),  # whole images, the tiles as runs of the staircase
        (LAYER2_3X3, 16, padgrid.SPLIT, (28, 1)),  # whole rounds, in slots
        (LAYER1_3X3, 16, padgrid.SPLIT, (30, 1)),  # whole rounds, in slots
        (LAYER2_3X3, 1, padgrid.SPLIT, (4, 4)),  # one image: whole rounds
        (LAYER3_3X3, 1, None, None),  # one image: no PADGRID plan with the wave
    ],
    ids=["layer3_b16", "layer2_b16", "layer1_b16", "layer2_one_image", "layer3_one_image"],
)
def test_rule_splits(device, layer, n, split, groups):
    """The split the rule gives ResNet-50's 3x3 convolutions (None: one that is not PADGRID's)."""
    arguments, _, _, _ = _resnet_3x3(device, layer, n)
    plan = planning.plan_of(**arguments)
    if split is None:
        assert planning.split_of(plan) not in PADGRID_SPLITS
    else:
        assert planning.split_of(plan) == split
    if groups is not None:
        assert (plan.g_m, plan.g_n) == groups
    assert getattr(plan, "stair", False) == (split in (padgrid.SPLIT_STAIR, padgrid.SPLIT_IMAGES_STAIR))


def test_rule_small_call(device):
    """One image of 16 x 16 positions, 32 -> 64 channels: too little work for PADGRID's fixed cost."""
    arguments, _, _ = _call(device, 1, 16, 16, 32, 64)
    assert planning.split_of(planning.plan_of(**arguments)) not in PADGRID_SPLITS


def test_rule_layer3_batch(device):
    """ResNet-50 layer3's 3x3 on a batch of 16: M groups of whole images, 16 x 2 on the whole grid (7 padded tile-rows
    a group, a band of 258 sticks of which the image's 196 are read), each N group on a 4 x 4 column block, with STAIR
    layered on it (7 tiles a NEO in one pass where the slots give 8) and the head-first wave."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == padgrid.SPLIT_IMAGES_STAIR
    assert (plan.g_m, plan.g_n, plan.rounds_per_group, plan.group_rows, plan.clusters) == (16, 2, 1, 7, 32)
    assert plan.band_sticks == 258 and {plan.real_sticks_of(m) for m in range(plan.g_m)} == {196}
    assert [plan.group_span(m) for m in (0, 1, 15)] == [(0, 7), (7, 7), (105, 7)]
    assert plan.unit_slots == 128
    assert (plan.stair, plan.stair_tiles, plan.stair_passes, plan.stair_len) == (True, 7, 1, 7)
    knobs = plan.knobs()
    assert knobs["group_tile_rows"] == 7 and knobs["head_wave"] is True
    assert knobs["stair_len"] == 7 and knobs["stair_passes"] == 1
    slots = _xy(padgrid.padgrid_slots(plan, device.compute_with_storage_grid_size()))
    for n in range(2):  # one 4 x 4 rectangle an N group
        assert set(slots[n * 16 : (n + 1) * 16]) == {(4 * n + x, y) for x in range(4) for y in range(4)}
    # a 32-bit DEST (4 tiles): the same plan, its run of 7 in passes of 4 and 3
    wide = planning.plan_of(**{**arguments, "compute_config": compute_config(True, ttnn.MathFidelity.LoFi, True)})
    assert planning.split_of(wide) == padgrid.SPLIT_IMAGES_STAIR
    assert (wide.stair_tiles, wide.stair_passes, wide.stair_len) == (7, 2, 4)


def test_rule_layer2_batch(device):
    """ResNet-50 layer2's 3x3 on a batch of 16: the rule takes 28 x 1 of whole rounds in slots, without STAIR.
    Pinned, a split keeps its own plan rule: STAIR on whole images, and 28 x 1 of whole rounds."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER2_3X3)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == padgrid.SPLIT
    assert (plan.g_m, plan.g_n, plan.group_rows, plan.stair) == (28, 1, 0, False)
    assert planning.plan_of(split=padgrid.SPLIT_IMAGES_STAIR, **arguments).stair
    pinned = planning.plan_of(split=padgrid.SPLIT, **arguments)
    assert (pinned.g_m, pinned.g_n) == (28, 1)


def test_pinned_cuts(device, expect_error):
    """Pinned, PADGRID is its plans of whole rounds, PADGRID+IMG its plans of whole images, and neither has STAIR; a
    call whose image is a single M group has no IMG plan (the wave needs two members)."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    rounds = planning.plan_of(split=padgrid.SPLIT, **arguments)
    assert planning.split_of(rounds) == padgrid.SPLIT and (rounds.g_m, rounds.g_n, rounds.group_rows) == (14, 2, 0)
    images = planning.plan_of(split=padgrid.SPLIT_IMAGES, **arguments)
    assert planning.split_of(images) == padgrid.SPLIT_IMAGES and (images.g_m, images.group_rows) == (16, 7)
    assert not images.stair
    one_image, _, _, _ = _resnet_3x3(device, LAYER2_3X3, n=1)
    kept = planning.plan_of(**one_image)
    assert planning.split_of(kept) == padgrid.SPLIT and kept.group_rows == 0
    with expect_error(ValueError, "cannot take this call"):
        planning.plan_of(split=padgrid.SPLIT_IMAGES, **one_image)


def test_stair_pinned_takes_two_channel_tiles(device):
    """ResNet-50 layer2's 3x3 on one image: the rule's plan has one channel tile an N group (the slots' own column) and
    no STAIR; pinned, STAIR ranks only the plans of two channel tiles or more."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER2_3X3, n=1)
    assert not planning.plan_of(**arguments).stair
    pinned = planning.plan_of(split=padgrid.SPLIT_STAIR, **arguments)
    assert pinned.stair and pinned.n_b >= 2


# --- 2. the placement and the program ---------------------------------------------------------------------------------


@pytest.mark.parametrize("split", [None, padgrid.SPLIT, padgrid.SPLIT_IMAGES], ids=["rule", "rounds", "images"])
def test_placement(device, split):
    """ResNet-50 layer3's 3x3 on a batch of 16, with the rule's plan and with each cut pinned: every N group keeps its
    slots, the M groups are dealt to them, the busiest link of the bands' staging carries no more than in the slots'
    order, and every output shard is held by a cluster of an M group that computes some of its rows (the compaction's
    writes land in their writer's own L1 or in a neighbouring group's)."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    plan = planning.plan_of(split=split, **arguments)
    assert planning.split_of(plan) in PADGRID_SPLITS
    grid = device.compute_with_storage_grid_size()
    slots, cores = _xy(padgrid.padgrid_slots(plan, grid)), _xy(padgrid.padgrid_cores(plan, grid))
    assert len(set(cores)) == plan.clusters
    for n in range(plan.g_n):  # every N group in its own slots: the wave's rectangle and the work unit are the slots'
        assert set(cores[n * plan.g_m : (n + 1) * plan.g_m]) == set(slots[n * plan.g_m : (n + 1) * plan.g_m])

    def heaviest(placed):
        return max(padgrid.band_link_loads(plan, placed).values())

    assert heaviest(cores) <= heaviest(slots)
    if split == padgrid.SPLIT:  # whole rounds: 450 KB through one link in the slots' order, 162 KB as dealt
        assert heaviest(slots) == 460800 and heaviest(cores) == 165888
    held = padgrid.own_holders(plan, grid)
    assert held is not None and len(held) == plan.out_shards
    assert len(set(_xy(held))) == len(held), "one shard a core"
    group_of = {cores[n * plan.g_m + m]: m for m in range(plan.g_m) for n in range(plan.g_n)}
    for h, core in enumerate(_xy(held)):
        lo, hi = padgrid.group_out_rows(plan, group_of[core])
        assert lo < (h + 1) * plan.out_shard_rows and h * plan.out_shard_rows < hi, (h, core)
    config = padgrid.padgrid_output_memory_config(plan, grid)
    assert ttnn.corerange_to_cores(config.shard_spec.grid, None, True) != []


def test_placement_without_own_holders(device):
    """ResNet-50 layer2's 3x3 on one image (4 x 4 of whole rounds, 25 output shards on 16 clusters): a shard finds no
    free cluster that computes its rows, so the output keeps its row-major placement and the clusters stay in the
    slots' order; the slots are 2 x 2 column blocks (the N groups fill them exactly)."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER2_3X3, n=1)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == padgrid.SPLIT
    grid = device.compute_with_storage_grid_size()
    assert padgrid.own_holders(plan, grid) is None
    slots = _xy(padgrid.padgrid_slots(plan, grid))
    assert _xy(padgrid.padgrid_cores(plan, grid)) == slots
    for n in range(plan.g_n):
        assert set(slots[n * plan.g_m : (n + 1) * plan.g_m]) == {(2 * n + x, y) for x in range(2) for y in range(2)}


def test_hart_order(device, monkeypatch):
    """The program of ResNet-50 layer3's 3x3 on a batch of 16: two work units of half the clusters each, so the
    weight reader and the band reader run on more nodes than either writer; and the weight reader's id sorts before
    the band reader's. tt-metal deals the data-movement harts by nodes and threads, then by id, so the weight reader,
    which starts the wave, takes the first hart."""
    seen = {}
    op_module = importlib.import_module("ttnn.operations.generated.conv2d.conv2d")
    real = op_module._generic_op

    def capture(io, spec, run_args, tensor_indices):
        seen["spec"] = spec
        return real(io, spec, run_args, tensor_indices)

    monkeypatch.setattr(op_module, "_generic_op", capture)
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) in PADGRID_SPLITS
    _run(arguments, plan=plan)
    units = seen["spec"].work_units
    assert len(units) == 2
    nodes = [sum(r.grid_size().x * r.grid_size().y for r in u.target_nodes.ranges()) for u in units]
    assert sum(nodes) == plan.clusters
    for u in units:
        assert {"band_reader", padgrid.PADGRID_WEIGHT_READER} <= set(u.kernels)
    writers = [k for u in units for k in u.kernels if k.startswith("writer")]
    assert len(writers) == 2 and len(set(writers)) == 2
    assert padgrid.PADGRID_WEIGHT_READER < "band_reader"


# --- 3. the head-first wave -------------------------------------------------------------------------------------------


def test_head_wave_gate(device):
    """A plan takes the head-first wave where every N group is one rectangle and has a member whose hart is free at
    the head for the group's bias."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    plan = planning.plan_of(**arguments)
    assert plan.head_wave(1) and (plan.head_shares, plan.head_readers) == (9, 3)
    assert not plan.head_wave(2)  # a group in two rectangles keeps the wave of the op's other splits
    # every member an injector reading at once: no hart is free for the group's bias at the head
    arguments, _, _ = _call(device, 2, 14, 14, 256, 256)
    small = planning.plan_of(split=padgrid.SPLIT, **arguments)
    assert small.head_wave(1) == (small.head_shares < small.g_m or small.head_shares > small.head_readers)


def test_head_wave_without_handshake():
    """The head-first wave has no ready handshake: its semaphores are the shares' landing words alone."""
    assert "wmc_ready" not in padgrid.WMC_HEAD_SEMAPHORES and "wmc_hand" not in padgrid.HEAD_WAVE_ARGS
    assert len(padgrid.WMC_HEAD_SEMAPHORES) == padgrid.HEAD_MAX_SHARES


def test_head_bias_rows_rule(device):
    """ResNet-50 layer3's 3x3 on a batch of 16: 4 bias tiles against a first share of 16, so the bias read whole lands
    under share 0's read and the injector keeps the read of whole pages."""
    arguments, _, _, _ = _resnet_3x3(device, LAYER3_3X3)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == padgrid.SPLIT_IMAGES_STAIR
    assert plan.knobs()["head_bias_rows"] is False


def test_head_bias_rows_predicate():
    """The bias injector reads the bias's rows alone where the bias read whole (a page read and a tile multicast each,
    one transaction) would be delivered after share 0 has been read."""

    class _Plan:
        n_b = 8

    issue, stream, fixed = padgrid.HEAD_BIAS_ISSUE, padgrid.HEAD_BIAS_STREAM, padgrid.HEAD_BIAS_FIXED
    bias = 8 * (issue + stream) + fixed
    first_rows = bias // (issue * 8)  # rows of 8 tiles whose read takes as long as the bias's delivery
    assert padgrid.head_bias_rows(_Plan(), rows=[first_rows], unit=8)
    assert not padgrid.head_bias_rows(_Plan(), rows=[first_rows + 1], unit=8)


# --- 4. values --------------------------------------------------------------------------------------------------------


def _check_values(device, split, shape, check_plan):
    n, h, w, c_in, c_out, kernel, padding, kw = shape
    arguments, conv, bias = _call(device, n, h, w, c_in, c_out, kernel, padding, **kw)
    plan = planning.plan_of(split=split, **arguments)
    check_plan(plan)
    expected = conv + bias
    if kw.get("relu", True):
        expected = torch.relu(expected)
    assert_close(_output(arguments, c_out, plan=plan), expected, kw.get("fp32", False))


# (n, h, w, c_in, c_out, kernel, padding, what the call changes)
ROUNDS_SHAPES = {
    "b2_14_256": (2, 14, 14, 256, 256, (3, 3), (1, 1), {}),  # padded rows that end inside a tile
    "fp32acc": (4, 14, 14, 256, 256, (3, 3), (1, 1), {"fp32": True}),  # a 32-bit accumulator: two passes a unit
    "norelu_28_64": (2, 28, 28, 64, 64, (3, 3), (1, 1), {"relu": False}),
    "valid_5x5": (4, 12, 12, 64, 96, (5, 5), (0, 0), {}),  # a 5x5 window without padding
    "rect_13": (3, 10, 13, 128, 64, (3, 3), (1, 1), {}),  # an odd output width
    "odd_shards": (4, 14, 14, 128, 128, (3, 3), (1, 1), {"shards": 7}),  # input shards that do not divide an image
}


@pytest.mark.parametrize("name", list(ROUNDS_SHAPES))
def test_values_rounds(device, name):
    _check_values(device, padgrid.SPLIT, ROUNDS_SHAPES[name], lambda plan: None)


IMAGES_SHAPES = {
    "b2_14_256": (2, 14, 14, 256, 256, (3, 3), (1, 1), {}),  # 7 padded tile-rows an image, one round
    "b4_fp32acc": (4, 14, 14, 256, 256, (3, 3), (1, 1), {"fp32": True}),  # two passes a unit
    "norelu_28_64": (2, 28, 28, 64, 64, (3, 3), (1, 1), {"relu": False}),  # 28 an image: four rounds, 4 slots to spare
    "rect_13": (3, 10, 13, 128, 64, (3, 3), (1, 1), {}),  # 5 an image
}


@pytest.mark.parametrize("name", list(IMAGES_SHAPES))
def test_values_images(device, name):
    def slots_to_spare(plan):  # in every group
        assert plan.group_rows and plan.group_rows % (plan.C * plan.m_b)

    _check_values(device, padgrid.SPLIT_IMAGES, IMAGES_SHAPES[name], slots_to_spare)


# (n, h, w, c_in, c_out, kernel, padding, what the call changes, the split pinned)
STAIR_SHAPES = {
    "b2_14_256": (2, 14, 14, 256, 256, (3, 3), (1, 1), {}, padgrid.SPLIT_IMAGES_STAIR),  # one pass of 7
    "b4_fp32acc": (4, 14, 14, 256, 256, (3, 3), (1, 1), {"fp32": True}, padgrid.SPLIT_IMAGES_STAIR),  # passes of 4, 3
    "norelu_28_64": (2, 28, 28, 64, 64, (3, 3), (1, 1), {"relu": False}, padgrid.SPLIT_IMAGES_STAIR),  # 2 passes of 7
    "rect_13": (3, 10, 13, 128, 64, (3, 3), (1, 1), {}, padgrid.SPLIT_IMAGES_STAIR),  # runs of 3, the last 1
    "b4_rounds_384": (4, 14, 14, 128, 384, (3, 3), (1, 1), {}, padgrid.SPLIT_STAIR),  # whole rounds, 6 channel tiles
}


@pytest.mark.parametrize("name", list(STAIR_SHAPES))
def test_values_stair(device, name):
    def stair(plan):
        assert plan.stair

    *shape, split = STAIR_SHAPES[name]
    _check_values(device, split, tuple(shape), stair)


# --- 5. every NEO did its part ----------------------------------------------------------------------------------------


def _multiple(got, ref):
    """How many times `got` holds the product `ref`."""
    return ((got * ref).sum() / (ref * ref).sum()).item()


def test_neo_tags_rounds(device):
    """2 x 14 x 14, 64 -> 64: 14 padded tile-rows (16 sticks a padded row), rounds of 8: NEO t takes padded tile-rows
    8r + 2t and 8r + 2t + 1, whose real rows are output rows [28 P, 28 P + 28): each carries t + 1 times the product."""
    arguments, conv, bias = _call(device, 2, 14, 14, 64, 64, relu=False)
    plan = planning.plan_of(split=padgrid.SPLIT, **arguments)
    assert plan.wp == 16 and plan.m_pad_t == 14
    got = _output(arguments, 64, plan=plan, tag_threads=True)[0, 0] - bias
    ref = conv[0, 0]
    for p in range(plan.m_pad_t):
        rows = slice(28 * p, 28 * p + 28)
        neo = (p % (plan.C * plan.m_b)) // plan.m_b
        assert round(_multiple(got[rows], ref[rows])) == neo + 1, (p, _multiple(got[rows], ref[rows]))


def test_neo_tags_images(device):
    """2 x 14 x 14, 64 -> 64, M groups of one image (7 padded tile-rows in a round of 8 slots): NEO t takes the group's
    tile-rows 2t and 2t + 1, the last NEO's second slot recomputes row 6 and is never stored; padded tile-row P's real
    rows are output rows [28 P, 28 P + 28), each carrying t + 1 times the product."""
    arguments, conv, bias = _call(device, 2, 14, 14, 64, 64, relu=False)
    plan = planning.plan_of(split=padgrid.SPLIT_IMAGES, **arguments)
    assert plan.wp == 16 and plan.m_pad_t == 14 and plan.group_rows == 7
    got = _output(arguments, 64, plan=plan, tag_threads=True)[0, 0] - bias
    ref = conv[0, 0]
    for p in range(plan.m_pad_t):
        rows = slice(28 * p, 28 * p + 28)
        neo = (p % plan.group_rows) // plan.m_b
        assert round(_multiple(got[rows], ref[rows])) == neo + 1, (p, _multiple(got[rows], ref[rows]))


def stair_tile(q, rows, n_b):
    """The kernels' stair_tile: position q of a group's staircase path -> (tile-row of the group, channel tile)."""
    s = q // (2 * rows)
    w = q - s * 2 * rows
    i, x = w, 0
    if n_b - 2 * s >= 2:
        i, x = w >> 1, (w & 1) ^ ((w >> 1) & 1)
    return (rows - 1 - i if s & 1 else i), 2 * s + x


def test_stair_path_covers_every_tile():
    """The path visits every tile of a group once, whatever its rows and channel tiles (strips of one tile included)."""
    for rows in range(1, 30):
        for n_b in (1, 2, 3, 4, 5, 8):
            path = sorted(stair_tile(q, rows, n_b) for q in range(rows * n_b))
            assert path == [(r, c) for r in range(rows) for c in range(n_b)]


@pytest.mark.parametrize("shape", [(2, 14, 14, 64, 128), (2, 10, 13, 64, 96)], ids=["7_rows", "5_rows_3_tiles"])
def test_neo_tags_stair(device, shape):
    """Every output tile (padded tile-row P, channel tile c) carries the multiple of the NEO whose run of the staircase
    holds it; a pass without a tile stores nothing. 2 x 14 x 14, 64 -> 128: 7 rows x 2 or 4 channel tiles;
    2 x 10 x 13, 64 -> 96: 5 rows x 3 (a strip one tile wide, runs of 4, the last 3)."""
    n, h, w, c_in, c_out = shape
    arguments, conv, bias = _call(device, n, h, w, c_in, c_out, relu=False)
    plan = planning.plan_of(split=padgrid.SPLIT_IMAGES_STAIR, **arguments)
    assert plan.stair and plan.group_rows
    got = _output(arguments, c_out, plan=plan, tag_threads=True)[0, 0] - bias
    ref = conv[0, 0]
    rows, n_b = plan.group_rows, plan.n_b
    per = -(-rows * n_b // plan.C)
    owner = {stair_tile(q, rows, n_b): q // per for q in range(rows * n_b)}
    checked = 0
    for p in range(plan.m_pad_t):
        img = p * 32 // plan.img_out
        out_rows = []
        for r in range(32):
            i, j = divmod(p * 32 + r - img * plan.img_out, plan.wp)
            if j < plan.geo.w_out:
                out_rows.append(img * plan.geo.h_out * plan.geo.w_out + i * plan.geo.w_out + j)
        for c in range(plan.n_b * plan.g_n):
            cols = slice(32 * c, 32 * c + 32)
            multiple = _multiple(got[out_rows, cols], ref[out_rows, cols])
            assert round(multiple) == owner[(p % rows, c % n_b)] + 1, (p, c, multiple)
            checked += 1
    assert checked == plan.m_pad_t * plan.n_b * plan.g_n


# --- 6. one device session --------------------------------------------------------------------------------------------


def _session(device, n, first_split, split):
    """A tt-metal program, the op with `first_split` on a call, the op with `split` on the same call, a tt-metal
    program on that output (ttnn.to_layout), `split` again: the rings' and semaphores' state from one program to the
    next."""
    a = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn.to_torch(ttnn.to_layout(a, ttnn.TILE_LAYOUT))
    arguments, conv, bias = _call(device, n, 14, 14, 256, 256)
    expected = torch.relu(conv + bias)
    assert pcc(_output(arguments, 256, plan=planning.plan_of(split=first_split, **arguments)), expected) >= 0.99
    plan = planning.plan_of(split=split, **arguments)
    assert planning.split_of(plan) == split
    out = _run(arguments, plan=plan)[0]
    assert pcc(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)).double()[..., :256], expected) >= 0.99
    assert pcc(_output(arguments, 256, plan=plan), expected) >= 0.99


def test_session_rounds(device):
    """... the op's split without PADGRID, then PADGRID of whole rounds."""
    _session(device, 2, "WS2D+WMC+FUSED2", padgrid.SPLIT)


def test_session_images(device):
    """... PADGRID of whole rounds, then PADGRID+IMG (the head-first wave after itself)."""
    _session(device, 4, padgrid.SPLIT, padgrid.SPLIT_IMAGES)


def test_session_stair(device):
    """... PADGRID+IMG in slots, then STAIR."""
    _session(device, 4, padgrid.SPLIT_IMAGES, padgrid.SPLIT_IMAGES_STAIR)


def test_session_model_calls(device):
    """The head-first wave after another program and before tt-metal's own (ttnn.to_layout of the output), twice, in
    one device session: YOLOv8l's 3x3 from 512 to 64 channels at 40 x 40 (PLANES) and ResNet-50 layer3's 3x3 on a
    batch of 16 (PADGRID); every result of a call is bit for bit its first."""

    def planes_call():
        return yolo_call(device, 40, 40, 512, 64, 3)[0]

    def padgrid_call():
        return _resnet_3x3(device, LAYER3_3X3)[0]

    for call, splits in ((planes_call, (planes.SPLIT,)), (padgrid_call, PADGRID_SPLITS)):
        assert planning.split_of(planning.plan_of(**call())) in splits
        results = []
        for _ in range(2):
            out = conv2d(**call())[0]  # the arguments anew: the ResNet call frees its input
            results.append(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        assert results[0].shape == results[1].shape and torch.equal(results[0], results[1])


# --- 7. the models' calls through the public entry point --------------------------------------------------------------


@pytest.mark.parametrize(
    "layer, split, head_wave",
    [(LAYER3_3X3, padgrid.SPLIT_IMAGES_STAIR, True), (LAYER2_3X3, padgrid.SPLIT, False)],
    ids=["layer3_images_stair", "layer2_rounds"],
)
def test_model_calls(device, layer, split, head_wave):
    """ResNet-50's 3x3 convolutions of layer3 (the head-first wave under its band) and layer2 on a batch of 16, as the
    op picks them: the output's shape, dtype, layout, placement and values, its sizes, and the prepared weight and
    bias."""
    arguments, x, weight, bias = _resnet_3x3(device, layer)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == split
    if head_wave:
        assert plan.head_wave()
    check_model_call(arguments, x, weight, bias, RESNET_PCC)
