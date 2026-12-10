# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime NEON (split WS2D+NEON+WMC+FUSED2): a cluster's NEOs dealt over the output's channel tiles.

For a 1x1 window at stride 1 without padding on whole channel tiles. A cluster takes whole row-pairs (units of two
output tile-rows) and all of the output's channel tiles; its NEOs all work on the same row-pairs, NEO t on its own
N_neo channel tiles. The cluster's input sticks are staged once into one band every NEO unpacks its window tiles from
in place; a pass is R tile-rows x N_sub channel tiles of accumulators over the whole K; the weight slice is multicast
with its slots pass-major, by the head-first wave; the output is packed in place into the cluster's own shard.

1. The rule: the models' 1x1 convolutions NEON takes and the plans it gives them (M groups, row-pairs a cluster, a
   pass's tile-rows and channel tiles, pass groups), the calls it leaves to the op's other plans, and the calls it
   cannot take, which the split pinned refuses with a ValueError that names the predicate. The plan of ResNet-50's
   two 1x1 convolutions of layer3: the wave's shares, where the clusters sit, the bias injector's reads.
2. Values, NEON pinned, against the torch reference: a last tile-row that ends inside a tile and a last row-pair of
   one tile-row, a 32-bit accumulator (four passes a row-pair), one pass a row-pair (the slice K-major), a ReLU, an
   input shard that does not divide the clusters' rows, a wave whose DRAM reads do not go under its multicasts (a
   pinned plan).
3. Every NEO ran (the thread-tag probe: NEO t adds every product t + 1 times on its own channel tiles of every
   tile-row).
4. The models' calls NEON takes, through the public entry point, against the torch reference.
5. One device session: a tt-metal program, another split of the op, NEON, a tt-metal program on its output, NEON
   again; and a model's call three times with a tt-metal program after each, bit for bit the same.
"""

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
    pcc,
    put,
    random_values,
    relu_config,
    resnet_call,
    torch_conv2d,
    yolo_call,
)
from ttnn.operations._op_placement import on_host
from ttnn.operations.generated.conv2d import conv2d, conv2d_ksplit
from ttnn.operations.generated.conv2d import conv2d_neon as neon
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

SPLIT = neon.SPLIT


def _resnet(h, w, c_in, c_out, **how):
    """A 1x1 convolution of ResNet-50 as the model calls it: `(arguments, input, weight, bias, the PCC asked)`."""
    return lambda device: resnet_call(device, h, w, c_in, c_out, (1, 1), **how) + (RESNET_PCC,)


def _yolo(side, c_in, c_out):
    """A 1x1 convolution of YOLOv8l as the model calls it, from the host."""
    return lambda device: yolo_call(device, side, side, c_in, c_out, 1) + (YOLO_PCC,)


# The models' 1x1 convolutions at stride 1 these tests name. ResNet-50: on a batch of 16 images unless the name says
# one, the input height-sharded in L1; the 1x1 that widens a block has no activation, the one that narrows it a ReLU.
# YOLOv8l at 640 pixels: one image, from the host.
MODEL_CALLS = {
    "resnet50_14x14_256_to_1024": _resnet(14, 14, 256, 1024, activation=None),  # layer3, widens a block
    "resnet50_14x14_1024_to_256": _resnet(14, 14, 1024, 256),  # layer3, narrows a block
    "resnet50_28x28_128_to_512": _resnet(28, 28, 128, 512, activation=None),  # layer2, widens a block
    "resnet50_56x56_64_to_256": _resnet(56, 56, 64, 256, activation=None),  # layer1, widens a block
    "resnet50_14x14_256_to_1024_one_image": _resnet(14, 14, 256, 1024, activation=None, n=1),
    "resnet50_14x14_1024_to_256_one_image": _resnet(14, 14, 1024, 256, n=1),
    "yolov8l_80x80_640_to_256": _yolo(80, 640, 256),
    "yolov8l_80x80_1024_to_256": _yolo(80, 1024, 256),
    "yolov8l_40x40_1024_to_256": _yolo(40, 1024, 256),
    "yolov8l_80x80_768_to_128": _yolo(80, 768, 128),
    "yolov8l_160x160_320_to_128": _yolo(160, 320, 128),
    "yolov8l_40x40_2048_to_512": _yolo(40, 2048, 512),
}


def _call(
    device, n, h, w, c_in, c_out, kernel=(1, 1), stride=(1, 1), padding=(0, 0), *, relu=False, fp32=False, shards=None
):
    """A call on an input height-sharded in L1, over `shards` cores or as many as divide its rows; LoFi with
    approximation. Returns `(arguments, the product without the bias in float64, the bias as a row)`."""
    x, weight, bias = random_values(n, h, w, c_in, c_out, kernel)
    config = relu_config(weights_dtype=ttnn.bfloat16) if relu else ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16)
    arguments = call_arguments(
        device,
        put(x, f"L1/{shards}" if shards else "L1/height", device),
        weight,
        bias,
        n,
        h,
        w,
        stride,
        padding,
        conv_config=config,
        compute_config=compute_config(fp32, ttnn.MathFidelity.LoFi, True),
    )
    product = torch_conv2d(x.reshape(n, h, w, c_in), weight, None, stride, padding)
    return arguments, product, bias.double().reshape(1, -1)


# --- 1. the rule ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        # (M groups, row-pairs a cluster, a pass's tile-rows, N_sub, pass groups), or None: the call is not NEON's
        ("resnet50_14x14_1024_to_256", (25, 2, 4, 2, 1)),  # N_neo 2: one pass of all 4 tile-rows x 2 channel tiles
        ("resnet50_14x14_256_to_1024", (25, 2, 4, 2, 4)),  # N_neo 8: four passes of 4 x 2, the slice in four groups
        ("resnet50_28x28_128_to_512", (28, 7, 2, 4, 1)),  # 14 tile-rows, N_neo 4: the row-pair pass fills DEST
        ("resnet50_56x56_64_to_256", (32, 25, 4, 2, 1)),  # N_neo 2, 50 tile-rows: two row-pairs a pass
        ("yolov8l_80x80_640_to_256", (25, 4, 4, 2, 1)),  # two row-pairs a pass, the band beside the wave
        ("yolov8l_80x80_1024_to_256", (25, 4, 4, 2, 1)),
        ("yolov8l_80x80_768_to_128", None),  # N_neo 1: the same landing, a longer chain
        ("yolov8l_160x160_320_to_128", None),  # N_neo 1
        ("resnet50_14x14_1024_to_256_one_image", None),  # one row-pair a cluster: the whole band before a product
        ("resnet50_14x14_256_to_1024_one_image", None),  # the op cuts the slice over 4 N groups
    ],
)
def test_rule_model_calls(device, name, expected):
    arguments = MODEL_CALLS[name](device)[0]
    plan = planning.plan_of(**arguments)
    if expected is None:
        assert planning.split_of(plan) != SPLIT
        return
    assert planning.split_of(plan) == SPLIT
    assert (plan.g_m, plan.rounds_per_group, plan.pass_rows, plan.n_sub, plan.passes) == expected
    assert plan.pass_rows * plan.n_sub <= artifacts.dest_tiles(plan.geo.fp32_dest_acc_en)
    if on_host(arguments["input_tensor"]):  # an input from the host: L1 shards by NEON's own M groups
        assert plan.geo.host_upload == artifacts.HOST_L1_SHARDS and plan.geo.in_shard_rows == plan.out_shard_rows


@pytest.mark.parametrize(
    "name, expected",
    [
        ("yolov8l_40x40_1024_to_256", (25, 1, 2)),  # (M groups, row-pairs a cluster, N_sub)
        ("yolov8l_40x40_2048_to_512", None),  # a slice of two rings
    ],
)
def test_rule_against_the_ops_own_plan(device, name, expected, monkeypatch):
    """NEON's rule against the op's own plan alone, on two calls KSPLIT's rule also ranks (KSPLIT off)."""
    monkeypatch.setattr(conv2d_ksplit, "KSPLIT", False)
    arguments = MODEL_CALLS[name](device)[0]
    plan = planning.plan_of(**arguments)
    if expected is None:
        assert planning.split_of(plan) != SPLIT
    else:
        assert planning.split_of(plan) == SPLIT and (plan.g_m, plan.rounds_per_group, plan.n_sub) == expected
        assert plan.geo.host_upload == artifacts.HOST_L1_SHARDS and plan.geo.in_shard_rows == plan.out_shard_rows


@pytest.mark.parametrize(
    "shape, why",
    [
        ((2, 14, 14, 64, 128, (3, 3), (1, 1), (1, 1)), "1x1 window"),  # a window of several positions
        ((2, 14, 14, 64, 128, (1, 1), (2, 2), (0, 0)), "1x1 window"),  # a stride
        ((2, 14, 14, 64, 64, (1, 1), (1, 1), (0, 0)), "dealt evenly"),  # 2 channel tiles for 4 NEOs
        ((1, 8, 8, 1024, 1024, (1, 1), (1, 1), (0, 0)), "one ring"),  # a 1,024-tile slice
    ],
    ids=["3x3", "stride_2", "2_channel_tiles", "slice_of_1024_tiles"],
)
def test_rule_refuses(device, expect_error, shape, why):
    n, h, w, c_in, c_out, kernel, stride, padding = shape
    arguments, _, _ = _call(device, n, h, w, c_in, c_out, kernel, stride, padding)
    assert planning.split_of(planning.plan_of(**arguments)) != SPLIT
    with expect_error(ValueError, why):
        planning.plan_of(split=SPLIT, **arguments)


def test_rule_one_group_keeps_another_split(device, expect_error):
    """One M group (2 tile-rows): nothing to multicast the weight to. The rule keeps another split of the op, and the
    split pinned refuses."""
    arguments, _, _ = _call(device, 1, 8, 8, 32, 1024)
    assert planning.split_of(planning.plan_of(**arguments)) != SPLIT
    with expect_error(ValueError, "multicast"):
        planning.plan_of(split=SPLIT, **arguments)


def test_rule_small_call(device):
    """One image of 14 x 14, 64 -> 256 (7 tile-rows, a 16-tile slice): NEON 4 x 1."""
    arguments, _, _ = _call(device, 1, 14, 14, 64, 256)
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == SPLIT and (plan.g_m, plan.rounds_per_group) == (4, 1)


def test_plan_of_the_widening_1x1(device):
    """ResNet-50 layer3's 1x1 that widens a block, on a batch of 16 (256 to 1024 channels at 14 x 14): NEON 25 x 1,
    two row-pairs a cluster, a pass of all 4 tile-rows of the cluster x 2 channel tiles, four pass groups. A slice in
    as many pass groups as shares is cut at its groups, the first group in two halves."""
    arguments = MODEL_CALLS["resnet50_14x14_256_to_1024"](device)[0]
    plan = planning.plan_of(**arguments)
    assert planning.split_of(plan) == SPLIT
    assert (plan.g_m, plan.g_n, plan.rounds_per_group, plan.n_neo, plan.n_sub, plan.passes) == (25, 1, 2, 8, 2, 4)
    assert plan.clusters == 25 and plan.C == 4
    assert plan.pass_rows == 4 and plan.wslot and plan.head_wave() and plan.head_rows == [4, 4, 8, 8, 8]
    # pinned, the same plan; another split of the op pinned is still built
    assert planning.plan_of(split=SPLIT, **arguments).g_m == 25
    assert planning.split_of(planning.plan_of(split="WS2D+WMC", **arguments)) == "WS2D+WMC"


def test_plan_of_the_narrowing_1x1(device):
    """ResNet-50 layer3's 1x1 that narrows a block, on a batch of 16 (1024 to 256 channels at 14 x 14): the head-first
    wave in four shares of whole K tiles, every cluster on a core that holds sticks of its band, the cores of least
    reach left to the wave's injectors, the output's shard m on cluster m."""
    arguments = MODEL_CALLS["resnet50_14x14_1024_to_256"](device)[0]
    plan = planning.plan_of(**arguments)
    assert plan.head_wave() and sum(plan.head_rows) == plan.passes * plan.geo.k_t and len(plan.head_rows) == 4
    assert plan.head_rows == sorted(plan.head_rows)  # the ramp: every share at least as large as the one before
    grid = device.compute_with_storage_grid_size()
    cores = artifacts.shard_local_cores(plan)
    assert cores is not None and len({(c.x, c.y) for c in cores}) == plan.g_m == 25
    shard_at = [tuple(c) for c in plan.geo.in_shard_cores]
    local = 0
    for m, core in enumerate(cores):
        lo, count = plan.band_of(m)
        holders = {shard_at[s // plan.geo.in_shard_rows] for s in range(lo, min(lo + count, plan.geo.source_sticks))}
        local += (core.x, core.y) in holders
    # only clusters moved off an injector's core may sit beside their sticks
    assert local >= plan.g_m - plan.placed_shares
    _, placed, _ = artifacts.cluster_cores(plan, grid)
    assert [(c.x, c.y) for c in placed[: plan.g_m]] == [(c.x, c.y) for c in cores]
    knobs = plan.knobs()
    assert knobs["band_local"] and knobs["head_wave"] and knobs["pass_tile_rows"] == 4


def test_weight_reader_sorts_first():
    """Every kernel of the NEON program is one thread on the same nodes, so tt-metal deals the data-movement harts by
    the kernels' ids: the weight reader, which starts the wave, sorts first and takes the first hart."""
    assert neon.NEON_BAND_READERS == neon.NEON_WRITERS == 1
    assert sorted([neon.NEON_WEIGHT_READER, "band_reader", "writer"])[0] == neon.NEON_WEIGHT_READER


@pytest.mark.parametrize(
    "name, rows",
    [
        ("resnet50_14x14_256_to_1024", True),  # 32 bias tiles against a share 0 of 32
        ("resnet50_56x56_64_to_256", True),  # 8 against 16
        ("resnet50_14x14_1024_to_256", False),  # 8 against 24: the bias lands under share 0's read
    ],
)
def test_bias_rows_rule(device, name, rows):
    """On a head-first wave whose bias, read whole, would be delivered after share 0 has been read, the bias injector
    reads the bias's rows alone."""
    plan = planning.plan_of(**MODEL_CALLS[name](device)[0])
    assert planning.split_of(plan) == SPLIT
    assert plan.knobs()["head_bias_rows"] is rows


# --- 2. values -----------------------------------------------------------------------------------------------------

SHAPES = {
    # 392 positions: 13 tile-rows, the last of 8 positions; 7 row-pairs, the last of one tile-row; two passes
    "b2_14_1024": (2, 14, 14, 256, 1024, {}),
    "fp32acc": (2, 14, 14, 64, 1024, {"fp32": True}),  # N_sub 2: four passes a row-pair
    "one_pass_relu": (4, 14, 14, 64, 256, {"relu": True}),  # N_neo 2 = N_sub: the slice K-major
    "odd_shards": (3, 10, 13, 128, 512, {"shards": 7}),  # 390 positions in 7 shards of 56 sticks
    "wide_k": (1, 16, 16, 512, 512, {}),  # K_t 16, N_neo 4: one pass, 256-tile slice
    "small": (1, 14, 14, 64, 256, {}),  # a 16-tile slice, one share
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_values(device, name):
    n, h, w, c_in, c_out, how = SHAPES[name]
    arguments, product, bias = _call(device, n, h, w, c_in, c_out, **how)
    plan = planning.plan_of(split=SPLIT, **arguments)
    assert planning.split_of(plan) == SPLIT
    expected = product + bias
    if how.get("relu"):
        expected = torch.relu(expected)
    got = ttnn.to_torch(_run(arguments, plan=plan)[0]).double()[..., :c_out]
    assert_close(got, expected, how.get("fp32", False))


def test_values_wave_reads_ahead_of_multicasts(device):
    """A pinned plan whose band outweighs its slice (15 row-pairs a cluster, 16 channel tiles): the wave whose DRAM
    reads do not go under its multicasts and every member's own bias read, with the slice pass-major (a 32-bit
    accumulator: N_sub 2, two passes)."""
    arguments, product, bias = _call(device, 2, 31, 31, 64, 512, fp32=True)
    picked = planning.plan_of(split=SPLIT, **arguments)
    plan = neon.NeonPlan(picked.geo, picked.threads, 3, 1, 15, 2, False, True, picked.grid_x)
    assert plan.wmc and not plan.wmc_pipe and not plan.wmc_bias_inject and plan.wslot and plan.passes == 2
    got = ttnn.to_torch(_run(arguments, plan=plan)[0]).double()[..., :512]
    assert_close(got, product + bias, True)


# --- 3. the thread plan --------------------------------------------------------------------------------------------


def test_every_neo_computes_its_own_channel_tiles(device):
    """2 x 14 x 14, 64 -> 1024: NEO t computes channel tiles [8 t, 8 t + 8) of every tile-row, t + 1 times the
    product under the thread-tag probe."""
    arguments, product, bias = _call(device, 2, 14, 14, 64, 1024)
    plan = planning.plan_of(split=SPLIT, **arguments)
    assert plan.n_neo == 8 and plan.C == 4
    got = ttnn.to_torch(_run(arguments, plan=plan, tag_threads=True)[0]).double()[0, 0] - bias
    ref = product[0, 0]
    for t in range(plan.C):
        cols = slice(t * plan.n_neo * 32, (t + 1) * plan.n_neo * 32)
        for rows in (slice(0, 32), slice(64, 96), slice(384, 392)):
            multiple = (got[rows, cols] * ref[rows, cols]).sum() / (ref[rows, cols] * ref[rows, cols]).sum()
            assert round(multiple.item()) == t + 1, (t, rows, multiple.item())


# --- 4. the models' calls through the public entry point -----------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "resnet50_14x14_1024_to_256",
        "resnet50_14x14_256_to_1024",
        "resnet50_28x28_128_to_512",
        "resnet50_56x56_64_to_256",
        "yolov8l_80x80_640_to_256",
        "yolov8l_80x80_1024_to_256",
        "yolov8l_40x40_1024_to_256",
    ],
)
def test_model_calls(device, name):
    """A model's call the rule gives NEON: everything it returns (the output's shape, dtype, layout, placement and
    values, its sizes, the prepared weight and bias)."""
    arguments, x, weight, bias, min_pcc = MODEL_CALLS[name](device)
    assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
    check_model_call(arguments, x, weight, bias, min_pcc)


# --- 5. one device session -----------------------------------------------------------------------------------------


def test_session(device):
    """One device session: a tt-metal program, another split of the op on the same call, NEON, a tt-metal program on
    NEON's output (ttnn.to_layout), NEON again."""
    a = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn.to_torch(ttnn.to_layout(a, ttnn.TILE_LAYOUT))
    arguments, product, bias = _call(device, 2, 14, 14, 256, 1024)
    expected = product + bias
    own = planning.plan_of(split="WS2D+WMC", **arguments)
    assert pcc(ttnn.to_torch(_run(arguments, plan=own)[0]).double()[..., :1024], expected) >= 0.99
    for _ in range(2):
        arguments, _, _ = _call(device, 2, 14, 14, 256, 1024)
        plan = planning.plan_of(split=SPLIT, **arguments)
        out = _run(arguments, plan=plan)[0]
        got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)).double()[..., :1024]
        assert pcc(got, expected) >= 0.99


@pytest.mark.parametrize(
    "name", ["resnet50_14x14_1024_to_256", "resnet50_14x14_256_to_1024", "yolov8l_80x80_640_to_256"]
)
def test_between_programs(device, name):
    """One device session: a model's call three times, a tt-metal program (ttnn.to_layout to row-major: untagged
    transfers) straight after each; the results bit for bit the first's. (The bias ring's unread bytes change from
    call to call: whatever the injector's L1 held; nothing of them may reach a sum.)"""
    ref = None
    for _ in range(3):
        arguments = MODEL_CALLS[name](device)[0]  # anew for every call: a ResNet call frees its input
        assert planning.split_of(planning.plan_of(**arguments)) == SPLIT
        got = ttnn.to_torch(ttnn.to_layout(conv2d(**arguments)[0], ttnn.ROW_MAJOR_LAYOUT))
        assert float(got.abs().sum()) > 0
        if ref is None:
            ref = got
        else:
            equal = (got == ref) | (torch.isnan(got) & torch.isnan(ref))
            assert bool(equal.all()), f"{int((~equal).sum())} of {equal.numel()} values differ"
