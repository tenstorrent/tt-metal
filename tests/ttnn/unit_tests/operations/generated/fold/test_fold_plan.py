# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold under its thread plan and its knobs: every NEO runs, the plan's alternatives, several j-blocks per
image row, each out mode, full-sync DEST, the regime a channels-first call gets (TripleTranspose or
ContiguousStripe) and each of the two on the same geometry, and the op sharing one device session with other
programs.

Each call is on a channels-first bfloat16 batch height-sharded in L1, into a height-sharded config, and its result
is compared bit for bit with the fold computed in torch. The knobs are turned by wrapping the op's
create_program_artifacts with the test-only keyword arguments of plan_call (split, threads, jbt_cap, grid).
"""

import functools
import importlib
import math

import pytest
import torch
import ttnn

# The package's `fold` attribute is the entry point, so the modules are taken by name.
fold_mod = importlib.import_module("ttnn.operations.generated.fold.fold")
artifacts = importlib.import_module("ttnn.operations.generated.fold.fold_program_artifacts")

# (shape, stride_h, stride_w, padding): one geometry per out mode, and the edges of each
CASES = {
    "faces_pad": ((1, 3, 8, 8), 2, 2, (3, 3, 3, 3, 0, 1)),  # C' = 16: faces
    "faces_2jt": ((1, 3, 30, 120), 2, 2, (1, 1, 4, 4, 0, 1)),  # W' = 64: two j-tiles
    "rows": ((1, 5, 16, 16), 4, 4, (0, 0, 0, 0, 0, 3)),  # C' = 128: rows
    "rows_2jt": ((1, 5, 16, 256), 4, 4, (0, 0, 0, 0, 0, 3)),  # rows, W' = 64
    "wide": ((1, 1, 8, 128), 2, 4, (1, 2)),  # C' = 8: wide, W' = 33 (a ragged j-tile)
    "wide_sh3": ((2, 8, 6, 8), 3, 1, (0, 0)),  # C' = 24, I_u = 10 > H' = 2
    "full_sync": ((1, 3, 32, 32), 16, 16, (0, 0)),  # sw = 16 > 8 DEST tiles: full-sync DEST
    "stem": ((1, 3, 64, 64), 2, 2, (3, 3, 3, 3, 0, 1)),  # ResNet-50's stem at W = 64: X_c offset 3
}
# A geometry with W % 32 = 0 and its whole width in one unit is ContiguousStripe's unless a test pins the split:
# rows_2jt, wide, full_sync, stem (and every_neo_runs). The others are TripleTranspose's only.
TT, CS = "TripleTranspose", "ContiguousStripe"


def _six(padding):
    """`padding` in its two-, four- or six-value form as (top, bottom, left, right, c_front, c_back)."""
    p = tuple(padding)
    return (p[0], p[0], p[1], p[1], 0, 0) if len(p) == 2 else p + (0, 0) if len(p) == 4 else p


def _reference(x, stride_h, stride_w, padding):
    """fold of a channels-first batch in torch, in float64 (the values are only moved, so each is exact): the
    images channels last, zero-padded, cut into blocks of stride_h x stride_w positions, each block laid out along
    the channels (block row, then block column, then channel)."""
    top, bottom, left, right, front, back = _six(padding)
    padded = torch.nn.functional.pad(x.double().permute(0, 2, 3, 1), (front, back, left, right, top, bottom))
    n, h, w, c = padded.shape
    blocks = padded.reshape(n, h // stride_h, stride_h, w // stride_w, stride_w, c).permute(0, 1, 3, 2, 4, 5)
    return blocks.reshape(n, h // stride_h, w // stride_w, stride_h * stride_w * c)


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


def _call_of(device, shape, stride_h, stride_w, padding, seed=0):
    """A call on a random batch: (the arguments of fold, the result expected). The input is height-sharded in L1
    and the result goes into a height-sharded config sized for it."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_height_sharded(shape, device),
    )
    expected = _reference(x, stride_h, stride_w, padding)
    return (t, stride_h, stride_w, True, padding, _height_sharded(tuple(expected.shape), device)), expected


def _same(got, expected):
    got = got.double().reshape(expected.shape)
    assert torch.equal(got, expected), (got - expected).abs().max()


def _check(out, args, expected):
    """The result's values bit for bit, its shape, dtype, layout and memory config, and the input left allocated."""
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config() == args[5]
    _same(ttnn.to_torch(out), expected)
    assert args[0].is_allocated()


@pytest.fixture
def knobs(monkeypatch):
    """knobs(threads=..., jbt_cap=..., grid=...) turns the plan for every fold call of the test."""

    def turn(**kw):
        monkeypatch.setattr(
            fold_mod, "create_program_artifacts", functools.partial(artifacts.create_program_artifacts, **kw)
        )

    return turn


def _run(name, device, seed=0):
    args, expected = _call_of(device, *CASES[name], seed=seed)
    _check(fold_mod.fold(*args), args, expected)


def _plan(name, device, **kw):
    args, _ = _call_of(device, *CASES[name])
    return artifacts.plan_call(*args, **kw)


# ---------------------------------------------------------------------------
# Every NEO runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", [TT, CS])
@pytest.mark.parametrize("ib_count", [4, 6], ids=["one_round", "padded_round"])
def test_every_neo_runs(device, knobs, ib_count, split):
    """All units on one cluster: exactly C = 4 units (one each), or 6 (a second round in which NEOs 2 and 3
    recompute unit 4). Unit u is i-block u of the one image, so every NEO owns distinct result rows; the kernels
    size their loops from the plan's counts and get_my_thread_id(), so a NEO that did not run leaves its rows
    unwritten (or its ring undrained: a hang), and the check over every row fails."""
    shape, sh, sw, padding = (1, 4, 32 * ib_count, 32), 2, 2, (0, 0)  # I_u = 16: one unit per 32 input rows
    grid = ttnn.CoreCoord(1, 1)
    threads = artifacts.FOLD_THREAD_PLAN
    args, expected = _call_of(device, shape, sh, sw, padding, seed=1)
    plan = artifacts.plan_call(*args, threads=threads, grid=grid, split=split)
    assert plan.regime == split
    assert plan.num_units == ib_count and list(plan.counts.values()) == [ib_count], plan.counts
    assert plan.threads[1] == 4

    knobs(threads=threads, grid=grid, split=split)
    _check(fold_mod.fold(*args), args, expected)


# ---------------------------------------------------------------------------
# The plan's alternatives and the knobs
# ---------------------------------------------------------------------------

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2), (4, 4, 2), (2, 4, 4)]


@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize(
    "name, split",
    [("faces_pad", None), ("rows", None), ("wide", TT), ("wide", CS), ("wide_sh3", None)],
    ids=["faces_pad", "rows", "wide_TT", "wide_CS", "wide_sh3"],
)
def test_thread_plans(device, knobs, name, split, threads):
    knobs(threads=threads, split=split)
    _run(name, device)


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 4, 4)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("name", ["faces_2jt", "rows_2jt", "wide"])
def test_several_j_blocks(device, knobs, name, threads):
    """jbt = 1: several units across an image row; the reader zeroes each stripe row's pad columns itself."""
    knobs(threads=threads, jbt_cap=1)
    _run(name, device)


@pytest.mark.parametrize(
    "name, split",
    [("faces_2jt", None), ("rows_2jt", TT), ("rows_2jt", CS)],
    ids=["faces_2jt", "rows_2jt_TT", "rows_2jt_CS"],
)
def test_whole_row_blocks(device, knobs, name, split):
    """The default jbt: every j-tile of an image row in one unit."""
    knobs(split=split)
    _run(name, device)


@pytest.mark.parametrize("split", [TT, CS])
@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 4, 4)], ids=lambda p: "R%dC%dW%d" % p)
def test_full_sync_dest(device, knobs, threads, split):
    knobs(threads=threads, split=split)
    _run("full_sync", device)


# ---------------------------------------------------------------------------
# The regime of a channels-first call, and ContiguousStripe against TripleTranspose on one geometry
# ---------------------------------------------------------------------------


def test_regime_of_a_call(device, expect_error):
    """ContiguousStripe takes a call whose input row is whole tiles with the whole width in one unit, whatever the
    out mode (the rule: pick it whenever it takes the call); TripleTranspose takes the rest. Pinning ContiguousStripe
    on a call it cannot take is pick()'s ValueError."""
    for name in ("stem", "rows_2jt", "wide", "full_sync"):
        plan = _plan(name, device)
        assert plan.regime == CS and plan.num_jb == 1 and plan.jbt == plan.g.Wt, (name, plan.regime, plan.jbt)
        assert plan.ct_args["contiguous"] == 1
    for name in ("faces_pad", "faces_2jt", "rows", "wide_sh3"):
        assert _plan(name, device).regime == TT, name
    # A j-block cap below the width (a test's knob) leaves ContiguousStripe out: its stripe is whole input rows.
    plan = _plan("rows_2jt", device, jbt_cap=1)
    assert plan.regime == TT and plan.num_jb == 2
    with expect_error(ValueError, "ContiguousStripe"):
        _plan("faces_2jt", device, split=CS)
    # ResNet-50's own call on one image: ContiguousStripe, one stripe read per shard run.
    args, _ = _call_of(device, (1, 3, 224, 224), 2, 2, (3, 3, 3, 3, 0, 1))
    assert artifacts.plan_call(*args).regime == CS


@pytest.mark.parametrize("split", [TT, CS])
@pytest.mark.parametrize("name", ["stem", "rows_2jt", "wide"])
def test_both_stripes_exact(device, knobs, name, split):
    """The same geometry through either stripe: the result is the fold torch computes, bit for bit."""
    knobs(split=split)
    _run(name, device, seed=2)


# ---------------------------------------------------------------------------
# One device session with other programs (a session per test would hide what one program leaves for the next)
# ---------------------------------------------------------------------------


def _call(name, device, seed):
    args, expected = _call_of(device, *CASES[name], seed=seed)
    return fold_mod.fold(*args), expected


def test_several_folds_share_a_session(device, knobs):
    """fold after fold: every out mode, both channels-first stripes, and plans of different thread counts, on
    one open device."""
    for seed, (name, threads, split) in enumerate(
        [
            ("faces_pad", (2, 4, 4), None),
            ("rows", (1, 1, 1), None),
            ("wide", (4, 4, 2), CS),
            ("rows_2jt", (2, 4, 4), TT),
            ("stem", (2, 4, 4), CS),
            ("full_sync", (2, 2, 2), TT),
            ("stem", (2, 4, 4), TT),
            ("faces_pad", (2, 4, 4), None),
        ]
    ):
        knobs(threads=threads, split=split)
        out, expected = _call(name, device, seed)
        _same(ttnn.to_torch(out), expected)


def test_after_a_tt_metal_program(device):
    """A tt-metal program first (a tilize and an untilize: plain NoC transfers), then fold."""
    t = ttnn.from_torch(
        torch.randn(1, 1, 64, 64, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    back = ttnn.to_layout(ttnn.to_layout(t, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(t))
    for seed, name in enumerate(["faces_pad", "wide"]):
        out, expected = _call(name, device, seed)
        _same(ttnn.to_torch(out), expected)


@pytest.mark.parametrize("name", ["faces_pad", "rows", "wide"])
def test_a_tt_metal_program_follows(device, name):
    """fold, then tt-metal's own programs on its result in the same session: to interleaved L1 (a copy with
    plain NoC transfers, which inherit whatever transaction tag fold's harts left), then to_layout to tiles and
    back to row-major."""
    out, expected = _call(name, device, 0)
    flat = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
    _same(ttnn.to_torch(flat), expected)
    back = ttnn.to_layout(ttnn.to_layout(flat, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
    _same(ttnn.to_torch(back), expected)


# ---------------------------------------------------------------------------
# A valid call past the regime's limits is refused with NotImplementedError
# ---------------------------------------------------------------------------


def test_past_the_ring_cap_is_refused(device, expect_error):
    """66 channels at stride_w 2: a B block of K = 132 tiles per NEO is past one ring's capacity at C = 4, so no
    j-block fits. The call is valid and inside SUPPORTED; the op must refuse it with NotImplementedError naming the
    limit, not with pick()'s ValueError."""
    args, _ = _call_of(device, (1, 66, 8, 8), 2, 2, (0, 0))
    with expect_error(NotImplementedError, "ring"):
        fold_mod.fold(*args)
