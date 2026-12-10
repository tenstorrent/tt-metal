# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold's two knobs of LocalStripes and OwnerPacks: the calls they are selected for, and their results.

- pad rows in place (CallPlan.pad_rows): a stripe whose data rows lie in the consuming cluster's own shard is consumed
  in place even when it holds pad rows; its 32-row window starts at its first pad row, up to min(top, 31) rows below
  the shard (L1 below the input, read and never kept), and the math thread zeroes the pad rows in DEST before stage
  A's transpose. Selected where the busiest NEO runs at most regimes.PAD_ROWS_MAX_ROUNDS rounds.
- b_all_first (CallPlan.b_all_first): under OwnerPacks every j-tile's stage B runs before the unit's first stage C
  pair (cb_b_rows jbt entries a NEO), where those fit.

These tests pin both on ResNet-50's stem at batch 16 and on a two-round call, and check the results bit for bit where
the window reads junk below the input, through the fallback reader, and on shard layouts of the tests' own (the knob
pinned on).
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
    """The model's call on a random batch of `shape`: (the batch as torch holds it, the arguments of fold). The
    input is height-sharded in L1, its rows dealt evenly; the result goes into the config the model builds."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_height_sharded(shape, device),
    )
    n, c, h, w = shape
    result = (n, (h + 6) // 2, (w + 6) // 2, 4 * (c + 1))
    return x, (t, 2, 2, True, list(PAD), _every_core(result, device))


def _plan(device, shape, **kw):
    _, args = _stem(device, shape)
    return artifacts.plan_call(*args, **kw)


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.fixture
def knobs(monkeypatch):
    def turn(**kw):
        monkeypatch.setattr(
            fold_mod, "create_program_artifacts", functools.partial(artifacts.create_program_artifacts, **kw)
        )

    return turn


def test_rule(device):
    """The stem at batch 16 (one round a NEO): pad rows in place, 224 of its 384 stripes in place (48 of them with pad
    rows, the window 3 rows below the shard), 84 DEST rows zeroed on the busiest NEO, every j-tile's stage B first (4
    B entries a NEO). Twice its batch (two rounds): the op's in-place set, stage B first kept (OwnerPacks). The stem
    pinned to LocalStripes: pad rows in place, the group order."""
    plan = _plan(device, STEM_BATCH16)
    assert plan.regime == LSO and plan.rounds == 1 <= regimes.PAD_ROWS_MAX_ROUNDS
    assert plan.pad_rows and plan.ct_args["pad_in_place"] == 1 and plan.ct_args["pad_margin_rows"] == 3
    assert plan.knobs["in_place_stripes"] == 224 and plan.knobs["padded_in_place_stripes"] == 48
    assert plan.padded_in_place() == (48, 84)
    assert plan.b_all_first and plan.ct_args["b_slots"] == plan.jbt == 4 and plan.ct_args["b_all_first"] == 1
    assert dict((r[0], r[2]) for r in plan.rings)["cb_b_rows"] == plan.threads[1] * plan.jbt
    # the knob off: no stripe with a pad row in place, those stripes' bytes copied again
    off = _plan(device, STEM_BATCH16, pad_rows=False)
    assert not off.pad_rows and off.knobs["in_place_stripes"] == 176 and off.ct_args["pad_margin_rows"] == 0
    assert off.padded_in_place() == (0, 0)
    assert plan.in_place_stripes()[1] > off.in_place_stripes()[1]
    p = _plan(device, (32, 3, 224, 224))
    assert p.regime == LSO and p.rounds == 2 and not p.pad_rows and p.ct_args["pad_in_place"] == 0
    assert p.b_all_first
    pinned = _plan(device, STEM_BATCH16, split=LS)
    assert pinned.regime == LS and pinned.pad_rows and not pinned.b_all_first
    assert pinned.ct_args["b_slots"] == pinned.b_depth


@pytest.mark.parametrize("junk", ["nan", "neg_zero"])
def test_junk_below_input(device, junk):
    """The stem at batch 16 with a tensor of junk (NaN, or -0.0) allocated right below the input's shards, where a
    padded stripe's window reads: every result element bit for bit (a pad zero is +0.0), the input unchanged."""
    x, args = _stem(device, STEM_BATCH16)
    t = args[0]
    mc = t.memory_config()
    rows = mc.shard_spec.shape[0]
    cores = mc.shard_spec.num_cores()
    fill = float("nan") if junk == "nan" else -0.0
    guard = ttnn.from_torch(
        torch.full((1, 1, rows * cores, t.shape[-1]), fill, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=mc,
    )
    assert guard.buffer_address() + rows * t.buffer_aligned_page_size() == t.buffer_address(), (
        guard.buffer_address(),
        t.buffer_address(),
    )
    assert artifacts.plan_call(*args).knobs["padded_in_place_stripes"] > 0
    expected = _reference(x, PAD).to(torch.bfloat16)
    out = fold_mod.fold(*args)
    got = ttnn.to_torch(ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)).reshape(expected.shape)
    assert torch.equal(_bits(got), _bits(expected))
    assert t.is_allocated() and torch.equal(_bits(ttnn.to_torch(t)), _bits(x))


def test_fallback_reader(device, monkeypatch):
    """The stem at batch 16 through kernels/fold_contiguous_reader.cpp (no host list: READER_LIST_MAX_WORDS 0), whose
    in-place test is the compute kernel's: bit for bit."""
    monkeypatch.setattr(artifacts, "READER_LIST_MAX_WORDS", 0)
    x, args = _stem(device, STEM_BATCH16, seed=13)
    assert artifacts.reader_lists(artifacts.plan_call(*args), args[0]) is None
    expected = _reference(x, PAD)
    out = fold_mod.fold(*args)
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config() == args[5]
    assert torch.equal(ttnn.to_torch(out).double().reshape(expected.shape), expected)
    assert args[0].is_allocated()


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


# (shape, shard grid, shard rows, orientation, padding, knobs): one cluster holding the input (a bottom window that
# overruns the allocation stays copied), column-major shards, an image a core over many rounds, a top pad of 7 rows (the
# window 7 rows below the shard), a top pad of 5 with no row padding below.
LAYOUTS = {
    "one_core_one_cluster": (
        (1, 3, 96, 64),
        (0, 0, 0, 0),
        288,
        ttnn.ShardOrientation.ROW_MAJOR,
        PAD,
        {"grid": ttnn.CoreCoord(1, 1)},
    ),
    "col_major": ((4, 3, 224, 224), (0, 0, 7, 3), 84, ttnn.ShardOrientation.COL_MAJOR, PAD, {}),
    "image_a_core": ((32, 3, 128, 64), (0, 0, 7, 3), 384, ttnn.ShardOrientation.ROW_MAJOR, PAD, {}),
    "pad7": (
        (2, 3, 64, 64),
        (0, 0, 0, 0),
        384,
        ttnn.ShardOrientation.ROW_MAJOR,
        (7, 7, 3, 3, 0, 1),
        {"grid": ttnn.CoreCoord(1, 1)},
    ),
    "pad5_s4": (
        (1, 3, 118, 64),
        (0, 0, 0, 0),
        354,
        ttnn.ShardOrientation.ROW_MAJOR,
        (5, 5, 0, 0, 0, 1),
        {"grid": ttnn.CoreCoord(1, 1)},
    ),
}


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_own_shards(device, knobs, layout):
    """Each layout pinned to LocalStripes with pad rows in place (on any number of rounds): bit for bit, the input read
    back unchanged."""
    shape, g, rows, orient, padding, kw = LAYOUTS[layout]
    x, t = _own_sharded(device, shape, _crs(*g), rows, orient)
    expected = _reference(x, padding).to(torch.bfloat16)
    cfg = _every_core(tuple(expected.shape), device)
    plan = artifacts.plan_call(t, 2, 2, True, padding, cfg, split=LS, pad_rows=True, **kw)
    assert plan.pad_rows and plan.knobs["padded_in_place_stripes"] > 0, plan.knobs
    knobs(split=LS, pad_rows=True, **kw)
    out = fold_mod.fold(t, 2, 2, True, padding, cfg)
    got = ttnn.to_torch(ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)).reshape(expected.shape)
    assert torch.equal(_bits(got), _bits(expected))
    assert t.is_allocated() and torch.equal(_bits(ttnn.to_torch(t)), _bits(x))
