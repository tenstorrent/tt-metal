# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold's LocalStripes regime: the call it is selected for, and its results.

LocalStripes is ContiguousStripe with every stripe that lies wholly in the consuming cluster's own input shard
consumed in place. The selection (regimes.select): ContiguousStripe takes the call, stripes lie in place (`local`),
and the in-place bytes a cluster exceed regimes.LOCAL_MIN_BYTES_PER_CLUSTER (`local_wins`). These tests pin the rule
on ResNet-50's stem at batch 16 (the call the regime was built for) and on calls that lose, and check the results
bit for bit where stripes are read in place: that call, the losing calls forced to the split, and shard layouts of
the tests' own (one core holding the whole input, column-major shard orientation, an image a core, fewer shard cores
than engaged clusters, a padded second round on one cluster).
"""

import functools
import importlib
import math

import pytest
import torch
import ttnn

LS, CS, LSO = "LocalStripes", "ContiguousStripe", "LocalStripes+OwnerPacks"
PAD = (3, 3, 3, 3, 0, 1)
# The package's `fold` attribute is the entry point, so the modules are taken by name.
fold_mod = importlib.import_module("ttnn.operations.generated.fold.fold")
artifacts = importlib.import_module("ttnn.operations.generated.fold.fold_program_artifacts")
regimes = importlib.import_module("ttnn.operations.generated.fold.regimes")

# ResNet-50's stem at batch 16: [16, 3, 224, 224] folded 2 x 2 with a border of 3 and one padded channel.
STEM_BATCH16 = (16, 3, 224, 224)

# Calls on which stripes lie in place but save too little (forced to LocalStripes they are slower), and one with no
# stripe in place.
CALLS = {
    "whole_images": (32, 3, 64, 64),  # 1,024 B a cluster in place
    "batch4": (4, 3, 224, 224),  # 3,584 B a cluster
    # no 32-row window of a stripe without pad rows fits a 42-row shard (a padded stripe's window, 3 rows below the
    # shard, does)
    "batch2_42rows": (2, 3, 224, 224),
}


def _reference(x, padding):
    """fold 2 x 2 of a channels-first batch in torch, in float64 (the values are only moved, so each is exact): the
    images channels last, zero-padded, cut into blocks of 2 x 2 positions, each block laid out along the channels
    (block row, then block column, then channel). `padding` is (top, bottom, left, right, c_front, c_back)."""
    top, bottom, left, right, front, back = padding
    padded = torch.nn.functional.pad(x.double().permute(0, 2, 3, 1), (front, back, left, right, top, bottom))
    n, h, w, c = padded.shape
    return padded.reshape(n, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(n, h // 2, w // 2, 4 * c)


def _height_sharded(shape, device):
    """A height-sharded config in L1 for a row-major tensor of `shape`: its rows (every dimension but the last,
    flattened) dealt evenly to the largest number of the device's cores that divides them."""
    grid = device.compute_with_storage_grid_size()
    rows, width = math.prod(shape[:-1]), shape[-1]
    cores = next(n for n in range(min(grid.x * grid.y, rows), 0, -1) if rows % n == 0)
    return ttnn.create_sharded_memory_config(
        shape=(rows // cores, width),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _every_core(shape, device):
    """The height-sharded config ResNet-50 builds for the result of its fold: every core of the device's compute
    grid, ceil(rows / cores) rows of the result to a core, so that the last shard may be partly empty."""
    grid = device.compute_with_storage_grid_size()
    rows, width = math.prod(shape[:-1]), shape[-1]
    height = -(-rows // (grid.x * grid.y))
    return ttnn.create_sharded_memory_config(
        shape=(1, 1, height, width),
        core_grid=ttnn.num_cores_to_corerangeset(-(-rows // height), grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _stem(device, shape, seed=0):
    """The model's call on a random batch of `shape`: (the arguments of fold, the result expected). The input is
    height-sharded in L1, its rows dealt evenly; the result goes into the config the model builds."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_height_sharded(shape, device),
    )
    expected = _reference(x, PAD)
    return (t, 2, 2, True, list(PAD), _every_core(tuple(expected.shape), device)), expected


def _run(device, shape, seed):
    """One call: the result's values bit for bit, its shape, dtype, layout and memory config, and the input left
    allocated."""
    args, expected = _stem(device, shape, seed)
    out = fold_mod.fold(*args)
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config() == args[5]
    assert torch.equal(ttnn.to_torch(out).double().reshape(expected.shape), expected)
    assert args[0].is_allocated()


@pytest.fixture
def knobs(monkeypatch):
    def turn(**kw):
        monkeypatch.setattr(
            fold_mod, "create_program_artifacts", functools.partial(artifacts.create_program_artifacts, **kw)
        )

    return turn


def _plan(device, shape, **kw):
    args, _ = _stem(device, shape)
    return artifacts.plan_call(*args, **kw)


def test_regime_of_a_call(device, expect_error):
    """The stem at batch 16: LocalStripes (with OwnerPacks layered on it, test_fold_owner_packs.py), 224 of its 384
    stripes in place (176 without pad rows, 78,848 B a cluster, and the 48 with pad rows whose data rows lie in the
    shard, test_fold_pad_rows.py); the calls that save less stay ContiguousStripe; pinning LocalStripes where no
    stripe lies in place is pick()'s ValueError."""
    plan = _plan(device, STEM_BATCH16)
    assert plan.regime == LSO and plan.local, plan.regime
    assert plan.knobs["in_place_stripes"] == 224 and plan.ct_args["in_place"] == 1
    assert plan.ct_args["stripe_depth"] == plan.g.C
    count, saved = plan.in_place_stripes()
    assert saved / len(plan.counts) > regimes.LOCAL_MIN_BYTES_PER_CLUSTER
    for name in ("whole_images", "batch4", "batch2_42rows"):
        p = _plan(device, CALLS[name])
        assert p.regime == CS and p.ct_args["in_place"] == 0 and p.shards is None, (name, p.regime)
    # one round a NEO: a stripe with pad rows in place too, 3 against 2
    assert _plan(device, CALLS["batch4"], split=LS).knobs["in_place_stripes"] == 3
    assert _plan(device, CALLS["batch2_42rows"], split=LS).knobs["in_place_stripes"] > 0
    with expect_error(ValueError, "LocalStripes"):
        _plan(device, CALLS["batch2_42rows"], split=LS, pad_rows=False)


def test_stem_batch16_exact(device, knobs):
    """The stem at batch 16 pinned to LocalStripes (its own pick is LocalStripes+OwnerPacks): the fold torch
    computes, bit for bit."""
    knobs(split=LS)
    _run(device, STEM_BATCH16, seed=3)


@pytest.mark.parametrize("name", ["whole_images", "batch4", "batch2_42rows"])
def test_forced_exact(device, knobs, name):
    """Calls with few stripes in place, forced to LocalStripes: rounds that mix in-place stripes and copies
    (batch2_42rows: only stripes with pad rows, their windows below the shard)."""
    knobs(split=LS)
    _run(device, CALLS[name], seed=11)


# ---------------------------------------------------------------------------
# Shard layouts of its own
# ---------------------------------------------------------------------------


def _own_sharded(device, shape, grid, shard_rows, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    torch.manual_seed(5)
    x = torch.randn(shape, dtype=torch.bfloat16)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [shard_rows, shape[-1]], orientation),
    )
    return x, ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _check_call(device, knobs, x, t, padding, regime, in_place=None, **kw):
    """One call on an input this test shards itself: the regime and in-place count of its plan, then the result
    against torch and the input read back unchanged."""
    expected = _reference(x, padding)
    cfg = _every_core(tuple(expected.shape), device)
    plan = artifacts.plan_call(t, 2, 2, True, padding, cfg, **kw)
    assert plan.regime == regime, plan.regime
    if in_place is not None:
        assert plan.knobs["in_place_stripes"] == in_place, plan.knobs
    knobs(**kw)
    out = fold_mod.fold(t, 2, 2, True, padding, cfg)
    flat = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(flat).double().reshape(expected.shape), expected)
    assert t.is_allocated() and torch.equal(ttnn.to_torch(t), x)


@pytest.mark.parametrize("layout", ["one_core_one_cluster", "col_major", "image_a_core", "4_cores"])
def test_own_shards(device, knobs, layout):
    """One core holding the input with one cluster engaged (every stripe without pad rows in place), column-major
    shard orientation, one whole image a core dealt unlike the units (40 rounds on 32 clusters), and fewer shard
    cores than engaged clusters (a borrowed buffer needs the input on every engaged node: ContiguousStripe)."""
    if layout == "one_core_one_cluster":
        x, t = _own_sharded(device, (1, 3, 96, 64), _crs(0, 0, 0, 0), 288)
        # i-blocks 1 and 2 x 3 channels in place, and (one round: pad rows in place) i-block 0's 3 channels and
        # i-block 3's channels 0 and 1 (channel 2's 32-row window overruns the allocation: copied)
        _check_call(device, knobs, x, t, PAD, LS, in_place=11, split=LS, grid=ttnn.CoreCoord(1, 1))
    elif layout == "col_major":
        x, t = _own_sharded(device, (4, 3, 224, 224), _crs(0, 0, 7, 3), 84, ttnn.ShardOrientation.COL_MAJOR)
        _check_call(device, knobs, x, t, PAD, LS, split=LS)
    elif layout == "image_a_core":
        x, t = _own_sharded(device, (32, 3, 128, 64), _crs(0, 0, 7, 3), 384)
        _check_call(device, knobs, x, t, PAD, LS, split=LS)
    else:
        x, t = _own_sharded(device, (4, 3, 224, 224), _crs(0, 0, 3, 0), 672)
        _check_call(device, knobs, x, t, PAD, CS)


def test_every_neo_runs(device, knobs):
    """All units on one cluster, 6 units: a padded second round (NEOs 2 and 3 recompute unit 4), the whole input on
    that core, so every NEO's stripes are in place."""
    x, t = _own_sharded(device, (1, 4, 32 * 6, 32), _crs(0, 0, 0, 0), 4 * 32 * 6)
    _check_call(device, knobs, x, t, (0, 0, 0, 0, 0, 0), LS, in_place=4 * 6, split=LS, grid=ttnn.CoreCoord(1, 1))
