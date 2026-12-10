# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold's channels-last regimes: ChannelsLastSlots (the call of ResNet-50's port to Quasar, DRAM to DRAM) and
ChannelsLastRuns (every other channels-last call) under their thread plans, the regime of the port's call, and
both regimes sharing one device session with other programs.

Each call is on a channels-last bfloat16 batch and its result is compared bit for bit with the fold computed in
torch. The knobs are turned by wrapping create_program_artifacts with plan_call's test-only keywords (threads,
jbt_cap, grid).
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

DRAM, L1_HEIGHT = "DRAM", "L1/height"  # where a call's input is, and where its result goes


def _six(padding):
    """`padding` in its two-, four- or six-value form as (top, bottom, left, right, c_front, c_back)."""
    p = tuple(padding)
    return (p[0], p[0], p[1], p[1], 0, 0) if len(p) == 2 else p + (0, 0) if len(p) == 4 else p


def _reference(x, stride_h, stride_w, padding):
    """fold of a channels-last batch in torch, in float64 (the values are only moved, so each is exact): the
    images zero-padded, cut into blocks of stride_h x stride_w positions, each block laid out along the channels
    (block row, then block column, then channel)."""
    top, bottom, left, right, front, back = _six(padding)
    padded = torch.nn.functional.pad(x.double(), (front, back, left, right, top, bottom))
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


def _config(where, shape, device):
    return ttnn.DRAM_MEMORY_CONFIG if where == DRAM else _height_sharded(shape, device)


def _call_of(device, shape, stride_h, stride_w, padding, source=DRAM, to=DRAM, seed=0):
    """A call on a random batch: (the arguments of fold, the result expected). `source` is where the input is
    (interleaved in DRAM, or height-sharded in L1) and `to` where the result goes."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_config(source, shape, device),
    )
    expected = _reference(x, stride_h, stride_w, padding)
    return (t, stride_h, stride_w, False, padding, _config(to, tuple(expected.shape), device)), expected


def _same(got, expected):
    got = got.double().reshape(expected.shape)
    assert torch.equal(got, expected), (got - expected).abs().max()


def _run(device, *call, **where):
    """One call: the result's values bit for bit, its shape, dtype, layout and memory config, and the input left
    allocated."""
    args, expected = _call_of(device, *call, **where)
    out = fold_mod.fold(*args)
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


# ---------------------------------------------------------------------------
# The port's call: its regime, and one read an (image row, DRAM bank)
# ---------------------------------------------------------------------------


def test_port_call_reads_bank_runs(device):
    """ResNet-50's stem at batch 16 as the port to Quasar calls it, channels last from DRAM into DRAM, picks
    ChannelsLastSlots, whose reader issues one DRAM read per (input image row, DRAM bank): no read a page."""
    args, _ = _call_of(device, (16, 224, 224, 8), 2, 2, (3, 3, 3, 3))
    plan = artifacts.plan_call(*args)
    assert plan.regime == "ChannelsLastSlots"
    assert plan.knobs["read_runs"] == "bank" and plan.knobs["reads_per_image_row_bank"] == 1
    # A bank run is one stride column: the reader's de-interleave width is the DRAM bank count.
    assert plan.ct_args["deinterleave"] == artifacts.dram_bank_count(device)


def test_slots_not_taken_off_its_predicate(device, expect_error):
    """The same call with its result in L1 is not the port's layout: ChannelsLastRuns, and pinning Slots raises."""
    args, _ = _call_of(device, (1, 16, 16, 8), 2, 2, (3, 3, 3, 3), to=L1_HEIGHT)
    assert artifacts.plan_call(*args).regime == "ChannelsLastRuns"
    with expect_error(ValueError, "ChannelsLastSlots"):
        artifacts.plan_call(*args, split="ChannelsLastSlots")


# ---------------------------------------------------------------------------
# Every thread runs (one cluster, so every unit is on it)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("height,units", [(64, 16), (36, 18)], ids=["whole_rounds", "padded_round"])
def test_slots_every_neo_runs(device, knobs, height, units):
    """All units on one cluster: 16 (4 whole rounds) or 18 (a fifth round in which NEOs 2 and 3 recompute unit 16).
    Unit u is an i-block of the one image, so every NEO and its writer hart own distinct result rows, and the
    reader harts feed distinct NEOs: a thread that did not run leaves rows unwritten (or a ring undrained: a
    hang), and the check over every row fails."""
    call = ((1, height, 16, 8), 2, 2, (0, 0, 0, 0))
    grid = ttnn.CoreCoord(1, 1)
    args, _ = _call_of(device, *call)
    plan = artifacts.plan_call(*args, grid=grid)
    assert plan.regime == "ChannelsLastSlots"
    assert plan.num_units == units and list(plan.counts.values()) == [units], plan.counts
    assert plan.threads == artifacts.FOLD_THREAD_PLAN and plan.threads[1] == 4
    knobs(grid=grid)
    _run(device, *call, seed=1)


@pytest.mark.parametrize(
    "threads", [(1, 1, 1), (1, 2, 2), (2, 2, 2), (1, 4, 4), (2, 4, 4)], ids=lambda p: "R%dC%dW%d" % p
)
def test_slots_thread_plans(device, knobs, threads):
    knobs(threads=threads)
    _run(device, (2, 32, 32, 8), 2, 2, (3, 3, 3, 3), seed=2)


def test_slots_unit_height_knob(device, knobs):
    """I_u pinned to 1 (jbt_cap turns it): many units a NEO, a cb_slots entry of the whole unit (k = sh rows)."""
    knobs(jbt_cap=1)
    _run(device, (2, 32, 32, 8), 2, 2, (3, 3, 3, 3), seed=3)


@pytest.mark.parametrize("threads", [(1, 1), (2, 2), (3, 3)], ids=lambda p: "R%dW%d" % p)
def test_runs_every_hart_runs(device, knobs, threads):
    """ChannelsLastRuns on one cluster: 4 units (output row-groups), dealt p, p + R, ... over the reader harts and
    drained by the writer hart of the same index; every hart owns distinct result rows."""
    call = ((1, 2, 2, 8), 2, 2, (3, 3, 3, 3))
    where = {"source": L1_HEIGHT, "to": L1_HEIGHT}
    grid = ttnn.CoreCoord(1, 1)
    args, _ = _call_of(device, *call, **where)
    plan = artifacts.plan_call(*args, grid=grid, threads=threads)
    assert plan.regime == "ChannelsLastRuns" and plan.num_units == 4 and list(plan.counts.values()) == [4]
    knobs(grid=grid, threads=threads)
    _run(device, *call, **where, seed=4)


# ---------------------------------------------------------------------------
# One device session with other programs (a session per test would hide what one program leaves for the next)
# ---------------------------------------------------------------------------

# (shape, stride_h, stride_w, padding, where the input is, where the result goes)
SESSION = {
    "slots": ((2, 32, 32, 8), 2, 2, (3, 3, 3, 3), DRAM, DRAM),
    "runs_dram": ((2, 8, 12, 16), 2, 3, (1, 0), DRAM, DRAM),
    "runs_l1": ((1, 16, 16, 8), 2, 2, (3, 3, 3, 3), L1_HEIGHT, L1_HEIGHT),
}


def _call(name, device, seed):
    args, expected = _call_of(device, *SESSION[name], seed=seed)
    return fold_mod.fold(*args), expected, artifacts.plan_call(*args).regime


def test_channels_last_after_programs(device):
    """A tt-metal program first (a tilize and an untilize), then the channels-last regimes one after another, all
    on one open device."""
    t = ttnn.from_torch(
        torch.randn(1, 1, 64, 64, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    back = ttnn.to_layout(ttnn.to_layout(t, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(t))
    regimes = []
    for seed, name in enumerate(["slots", "runs_dram", "slots", "runs_l1", "slots"]):
        out, expected, regime = _call(name, device, seed)
        _same(ttnn.to_torch(out), expected)
        regimes.append(regime)
    assert regimes == [
        "ChannelsLastSlots",
        "ChannelsLastRuns",
        "ChannelsLastSlots",
        "ChannelsLastRuns",
        "ChannelsLastSlots",
    ]


@pytest.mark.parametrize("name", ["slots", "runs_dram", "runs_l1"])
def test_a_tt_metal_program_follows(device, name):
    """fold, then tt-metal's own programs on its result in the same session: a copy to interleaved L1 (plain NoC
    transfers, which inherit whatever transaction tag fold's harts left), then to_layout to tiles and back."""
    out, expected, _ = _call(name, device, 0)
    flat = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
    _same(ttnn.to_torch(flat), expected)
    back = ttnn.to_layout(ttnn.to_layout(flat, ttnn.TILE_LAYOUT), ttnn.ROW_MAJOR_LAYOUT)
    _same(ttnn.to_torch(back), expected)
