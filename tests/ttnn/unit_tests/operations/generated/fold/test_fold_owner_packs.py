# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold's LocalStripes+OwnerPacks regime: the calls it is selected for, and its results.

OwnerPacks layers on LocalStripes: stage C takes a unit's j-tiles in pairs, in descending order, and packs each
output row-group of a pair that lies in the computing core's own result shard straight there. The selection
(regimes.select): LocalStripes is selected, stage C can pack in place (`owner`: faces mode, a result height-sharded
in L1, pairs that fit), at least regimes.OWNER_MIN_SHARE of the result's rows packed in place and no NEO running
more than regimes.OWNER_MAX_ROUNDS units (`owner_wins`). These tests pin the rule on ResNet-50's stem at batch 16
(the call the regime was built for) and on calls that lose, and check the results bit for bit where row-groups are
packed in place: that call (also into a result buffer that holds junk), calls forced to the regime (partial pairs,
shard ends inside a row-group, several rounds a NEO, thread plans with fewer writer harts than NEOs) and
neighbouring programs in one session.
"""

import functools
import importlib
import math

import pytest
import torch
import ttnn

LS, LSO = "LocalStripes", "LocalStripes+OwnerPacks"
PAD = (3, 3, 3, 3, 0, 1)
# The package's `fold` attribute is the entry point, so the modules are taken by name.
fold_mod = importlib.import_module("ttnn.operations.generated.fold.fold")
artifacts = importlib.import_module("ttnn.operations.generated.fold.fold_program_artifacts")
regimes = importlib.import_module("ttnn.operations.generated.fold.regimes")

# ResNet-50's stem at batch 16: [16, 3, 224, 224] folded 2 x 2 with a border of 3 and one padded channel.
STEM_BATCH16 = (16, 3, 224, 224)

# Calls on which OwnerPacks loses (forced to the pairs they are slower): four rounds a NEO (LocalStripes keeps it),
# and 3% of the result in place (the op's pick is ContiguousStripe: its stripes save too little for LocalStripes
# too).
LOSING = {
    "b64_4_rounds": (64, 3, 224, 224),
    "b4_few_in_place": (4, 3, 224, 224),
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


def _stem(device, shape, to="every_core"):
    """The model's call on a random batch of `shape`: (the arguments of fold, the result expected). The input is
    height-sharded in L1, its rows dealt evenly; the result goes into the config the model builds, or into DRAM."""
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_height_sharded(shape, device),
    )
    expected = _reference(x, PAD)
    cfg = ttnn.DRAM_MEMORY_CONFIG if to == "DRAM" else _every_core(tuple(expected.shape), device)
    return (t, 2, 2, True, list(PAD), cfg), expected


def _plan(device, shape, to="every_core", **kw):
    args, _ = _stem(device, shape, to)
    return artifacts.plan_call(*args, **kw)


@pytest.fixture
def knobs(monkeypatch):
    def turn(**kw):
        monkeypatch.setattr(
            fold_mod, "create_program_artifacts", functools.partial(artifacts.create_program_artifacts, **kw)
        )

    return turn


def test_regime_of_a_call(device, expect_error):
    """The stem at batch 16: LocalStripes+OwnerPacks, one round a NEO, at least OWNER_MIN_SHARE of its result packed
    in place, LocalStripes' in-place stripes kept; twice its batch (two rounds) selected too; the losing calls keep
    their regime; a result in DRAM cannot take the pairs (pinning them is pick()'s ValueError)."""
    plan = _plan(device, STEM_BATCH16)
    assert plan.regime == LSO, plan.regime
    assert plan.local and plan.owner and plan.ct_args["owner"] == 1 and plan.ct_args["in_place"] == 1
    assert plan.knobs["in_place_stripes"] == 224 and plan.knobs["stage_c"] == "j-tile pairs, descending"
    assert plan.knobs["stage_b"] == "every j-tile first"
    total = plan.g.N * plan.g.Ho * plan.g.Wo
    assert plan.knobs["result_rows_in_place"] >= regimes.OWNER_MIN_SHARE * total
    pinned = _plan(device, STEM_BATCH16, split=LS)
    assert pinned.regime == LS and pinned.ct_args["owner"] == 0 and pinned.out_shards is None
    for name, shape in LOSING.items():
        p = _plan(device, shape)
        assert p.regime == (LS if name == "b64_4_rounds" else "ContiguousStripe"), (name, p.regime)
        assert p.ct_args["owner"] == 0 and p.out_shards is None
        assert _plan(device, shape, split=LSO).regime == LSO  # stage C can pack in place: it is a pin
    # twice the batch: one image a result shard, computed by the cluster that holds it, two rounds a NEO: selected
    p = _plan(device, (32, 3, 224, 224))
    assert p.regime == LSO, p.regime
    assert _plan(device, STEM_BATCH16, to="DRAM").regime != LSO
    with expect_error(ValueError, "own result shard"):
        _plan(device, STEM_BATCH16, to="DRAM", split=LSO)


def test_dirty_result_buffer(device):
    """The stem at batch 16 (selected LocalStripes+OwnerPacks) into a result buffer that holds junk (a tensor of 7.0
    placed at the same address and freed): a row the pairs fail to write (a pad zero, a partial pair's tail) shows."""
    args, expected = _stem(device, STEM_BATCH16)
    out = fold_mod.fold(*args)
    mc, shape, addr = out.memory_config(), tuple(out.shape), out.buffer_address()
    assert torch.equal(ttnn.to_torch(out).double().reshape(expected.shape), expected)
    ttnn.deallocate(out)
    junk = ttnn.from_torch(
        torch.full(shape, 7.0, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=mc,
    )
    assert junk.buffer_address() == addr
    ttnn.deallocate(junk)
    out = fold_mod.fold(*args)
    assert out.buffer_address() == addr
    assert torch.equal(ttnn.to_torch(out).double().reshape(expected.shape), expected)


# ---------------------------------------------------------------------------
# Shard layouts of its own: the input sharded so that LocalStripes takes the call (small evenly dealt inputs have no
# stripe in place), the result on every core or on the one computing core
# ---------------------------------------------------------------------------


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _sharded(device, shape, grid, shard_rows, orientation=ttnn.ShardOrientation.ROW_MAJOR, seed=5):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.bfloat16)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [shard_rows, shape[-1]], orientation),
    )
    return x, ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)


def _one_core_result(expected):
    rows = expected.shape[0] * expected.shape[1] * expected.shape[2]
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_crs(0, 0, 0, 0), [rows, expected.shape[3]], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _check_call(device, knobs, x, t, regime, result="every_core", **kw):
    """One call on an input this test shards itself: the regime of its plan, then the result against torch and the
    input read back unchanged."""
    expected = _reference(x, PAD)
    cfg = _every_core(tuple(expected.shape), device) if result == "every_core" else _one_core_result(expected)
    plan = artifacts.plan_call(t, 2, 2, True, PAD, cfg, **kw)
    assert plan.regime == regime, plan.regime
    knobs(**kw)
    out = fold_mod.fold(t, 2, 2, True, PAD, cfg)
    flat = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(flat).double().reshape(expected.shape), expected)
    assert t.is_allocated() and torch.equal(ttnn.to_torch(t), x)
    return plan


def test_image_a_core(device, knobs):
    """One image a core in and out (32 x 3 x 128 x 64, W' = 35 so every pair is partial) with the units dealt unlike
    the result shards (8 to the first row of clusters, 4 to the others: two rounds a NEO on some, 8% of the result in
    place), forced (its own pick is ContiguousStripe: too few input bytes in place a cluster for LocalStripes)."""
    x, t = _sharded(device, (32, 3, 128, 64), _crs(0, 0, 7, 3), 384)
    plan = _check_call(device, knobs, x, t, LSO, split=LSO)
    assert 0 < plan.knobs["result_rows_in_place"] < plan.g.N * plan.g.Ho * plan.g.Wo


def test_col_major_forced(device, knobs):
    """Column-major input shards, 8 clusters computing a result dealt over every core (shard ends inside row-groups
    and inside pairs): forced."""
    x, t = _sharded(device, (4, 3, 224, 224), _crs(0, 0, 7, 3), 84, ttnn.ShardOrientation.COL_MAJOR)
    _check_call(device, knobs, x, t, LSO, split=LSO)


# One cluster holding the whole input and the whole result (2 x 3 x 64 x 64, W' = 35): 6 units, two rounds a NEO, so
# the descriptors are rewritten behind a packer drain, every row-group but the partial pairs' last ones in place; with
# the thread plans that have fewer writer harts than NEOs (every entry pushed, filler packs)
@pytest.mark.parametrize("threads", [None, (1, 2, 1), (2, 4, 2)], ids=["R2C4W4", "R1C2W1", "R2C4W2"])
def test_one_cluster_whole_result(device, knobs, threads):
    x, t = _sharded(device, (2, 3, 64, 64), _crs(0, 0, 0, 0), 384)
    kw = {"split": LSO, "grid": ttnn.CoreCoord(1, 1)}
    if threads:
        kw["threads"] = threads
    plan = _check_call(device, knobs, x, t, LSO, result="one_core", **kw)
    assert plan.knobs["result_rows_in_place"] > 0


def test_session_neighbours(device, knobs):
    """One session: tt-metal programs, the op pinned to LocalStripes and to the pairs alternating on the same call,
    each result checked bit for bit and passed through tt-metal programs (the pairs program buffer descriptors the
    firmware's allocator also hands out: they restart it at kernel start; nothing they leave reaches a neighbour)."""
    t0 = ttnn.from_torch(
        torch.randn(1, 1, 64, 64, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    back = ttnn.to_layout(ttnn.to_layout(t0, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(t0))
    for seed, split in enumerate([LS, LSO, LS, LSO]):
        x, t = _sharded(device, (2, 3, 64, 64), _crs(0, 0, 0, 0), 384, seed=seed)
        expected = _reference(x, PAD)
        cfg = _one_core_result(expected)
        knobs(split=split, grid=ttnn.CoreCoord(1, 1))
        out = fold_mod.fold(t, 2, 2, True, PAD, cfg)
        flat = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
        assert torch.equal(ttnn.to_torch(flat).double().reshape(expected.shape), expected)
        tiled = ttnn.to_layout(ttnn.to_layout(flat, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
        assert torch.equal(ttnn.to_torch(tiled).double().reshape(expected.shape), expected)
