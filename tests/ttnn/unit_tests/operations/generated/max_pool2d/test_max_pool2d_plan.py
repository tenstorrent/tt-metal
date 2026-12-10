# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of max_pool2d's plan: how a call is split over clusters and threads, the regimes layered on the base one,
and where the result goes. Every result is bit-exact against torch.

1. every thread of the plan ran: with NEO t masked out of the writer, exactly NEO t's positions stay unwritten;
   the op also runs under other plans ((1, 1, 1), (2, 2, 1), (2, 2, 2));
2. the op in one device session after another program and before a program of tt-metal's own;
3. regime `fold_band_dram_out`, forced: an input that does not fit L1 at once comes back as the sliced result,
   [N, H_out, W_out, C] interleaved in DRAM;
4. a height-sharded and a width-sharded input held by one core, and pools of the op's own result;
5. a block-sharded input: shards with both a row and a column neighbour, both layouts, the result block-sharded on
   the input's grid;
6. unpadded and disjoint windows: wide C, which splits a stick over several channel blocks, and an unpadded
   overlapping pool of a disjoint pool's result in one session;
7. gather batches of several window elements (knob GATHER_ELEMS off its default): batches that cross block
   boundaries and a short last batch, on the band and on the resident-shard path;
8. slices the caller asks for: a DRAM input with two or more slices along H or W comes back as
   [N, H_out, W_out, C] interleaved in DRAM in one session with tt-metal's programs; the same config on an L1 input
   changes nothing;
9. the scheme the caller names for an interleaved input (`applied_shard_scheme`): width and block cut the channels
   over the grid's columns (RM stages only its channel group of each page, partial last group included), in one
   session after another program and before one of tt-metal's own;
10. small interleaved images: the grid-filling block size, one band per cluster staged by its R reader threads
   together (`core_shared_band`, a cluster-local semaphore), and column tiles (a cluster's NEOs on the same columns
   of consecutive output rows, written to other cores' result shards), under several plans, with each NEO masked in
   turn, in one session after another program and before one of tt-metal's own;
11. the result in the interleaved memory config the caller names: every input placement, a channel-split input
   writing its channels into full-C pages (64-B groups, and 2-B ones), column tiles writing L1-interleaved pages on
   every bank, `memory_config` over `applied_shard_scheme`, a sliced call that keeps its DRAM result, and one session
   with tt-metal's programs and a pool of the interleaved result;
12. the separable fold (regime `separable_fold`): column-tile clusters pool their box's rows horizontally, gather
   them back from each other through hband and fold kh of them; both layouts, dilation, asymmetric padding and
   ceil_mode, row tiles that cross images, a last row tile with idle NEOs, windows of 225 elements, values in
   (-1, 0] (a padded position must never win), plans (2, 2, 2) and (4, 4, 2); the same result with the regime off;
13. the result in a sharded memory config the caller names: the caller's shard spec exactly, whatever the op's split
   and the input's placement (height, width and block results; shards narrower than a channel block, so a stick is
   written in pieces, also at offsets off the L1 alignment; shards that do not divide the rows), in one session with
   tt-metal's programs and a pool of the named-sharded result; and the slice configs that slice nothing
   (`Op2DL1Full`, one slice, zero slices) on a DRAM input, pooled at once;
14. a 16-bit accumulator (`fp32_dest_acc_en=False`): a DEST section holds twice the tiles, so the block cap
   n_acc = dest_tiles() - 1 rises from 3 to 7; a one-core shard reaches it (bt = 7) and the SFPU compare-swap max
   over windows of 9 and 25 non-monotonic elements stays bit-exact, both layouts, one and two cores; float32 with it
   stays refused; a float32 result from a bfloat16 input under it runs DEST 32-bit (the target has no pack of a
   float32 tile from a 16-bit DEST), so the plan's block cap is the 32-bit one, and a bfloat16 result under the same
   config keeps the 16-bit DEST;
15. the even cut of a narrow shard: a core's share smaller than C whole ring entries is dealt to all C NEOs in
   sub-entry blocks (Pb < g), not rounded up to whole entries on fewer NEOs; the last NEO owns real positions and
   writes them, bit-exact, both layouts, width- and height-sharded;
16. the halo of a sharded input: the stage-in's runs (a row-major halo read in one transfer per source shard: a shard
   boundary inside an image row, halos above and below a shard, boxes inside one output row, block shards) and the
   halo overlap (knob HALO_OVERLAP, off by default: window rows rotated so the resident ones come first, the
   stage-in waited for on its own transaction id), each against one read per page, both layouts, with a program of
   tt-metal's own on every result in the same session;
17. the untilize band (knob UNTILIZE_TILES): a TILE input's footprint tile-rows are untilized by the NEO
   (kernel-library `untilize`, into a BLOCKED ring) and gathered one stick per read; height shards of 1 to 4 tile
   columns, one core and two, block and width shards, dilation, values in (-1, 0], plans (1, 1, 1), (2, 2, 2) and
   (4, 4, 2), bit-exact and equal to the face-row gather (the knob off);
18. gather runs (knob GATHER_RUNS): with stride 1 along W a run of in-image sticks of one output row is one read (RM:
   resident shard or band slot; TILE: an untilized tile-row), an element clamped at the image's edge read alone;
   width shards (all resident), height shards whose boundaries fall inside an image row (runs split at the staged
   halo, and at tile-rows), dilation with two images and values in (-1, 0], block shards; plans (1, 1, 1) and
   (4, 4, 2), bit-exact and equal to one read per stick (the knob off), with a program of tt-metal's own after each;
19. the shard spread (knob SHARD_SPREAD): a height-sharded input's positions dealt to its shard's cluster and to idle
   helper clusters, which stage their footprint from the shard's core and write into its result shard; one shard and
   several, both layouts, many positions per shard (whole rounds of whole entries per helper), a last shard with
   fewer positions, two images with C not a multiple of 32, dilation with ceil_mode and values in (-1, 0]; plans
   (1, 1, 1) and (4, 4, 2); the result still on the input's cores, bit-exact, equal with the knob off, followed by a
   program of tt-metal's own in the same session;
20. the vertical-first fold (regime `vertical_first`), 21. writer runs, 22. the strided horizontal pass (regime
   `strided_h`), 23. V-row reuse and real-row folds, 24. V operands in place (regime `vrow_in_place`) and two calls
   in one device session, 25. the folds on the NEO's SFPU thread, 26. regime `pack_in_place`, 27. float32 in and
   out, 28. calls run under a pinned split: each is described where its cases are.
"""

import importlib

import pytest
import torch
import ttnn

import ttnn.operations.generated.max_pool2d.max_pool2d_program_artifacts as artifacts
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.max_pool2d import default_compute_kernel_config, max_pool2d
from ttnn.operations.generated.max_pool2d.axes import padding4, pooled_hw
from ttnn.operations.generated.max_pool2d.max_pool2d import _dispatch, geometry, output_spec, plan_of, plan_of_call
from ttnn.operations.generated.max_pool2d.max_pool2d_program_artifacts import (
    REGIME_FOLD_BAND_DRAM_OUT,
    THREAD_PLAN,
    dest_tiles,
    make_plan,
    split_name,
)

# The module max_pool2d.py, which holds PINNED: the package exports the function `max_pool2d` under the module's
# name, so the module is imported by its path.
op_module = importlib.import_module("ttnn.operations.generated.max_pool2d.max_pool2d")

SENTINEL = -1000.0  # exact in bfloat16; never drawn from randn
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _images(n, h, w, c, seed=0):
    torch.manual_seed(seed)
    return torch.randn(1, 1, n * h * w, c, dtype=torch.float32).to(torch.bfloat16)


def _reference(x, n, h, w, c, kernel_size, stride, padding, dilation, ceil_mode=False):
    """The pooled images in float64, as [1, 1, N*H_out*W_out, C]: torch's max pooling of the images as [N, C, H, W],
    extended with minus infinity by the padding and by whatever `ceil_mode` adds below and to the right (torch itself
    takes one padding for both sides)."""
    images = x.double().reshape(n, h, w, c).permute(0, 3, 1, 2)
    top, bottom, left, right = padding4(padding)
    out_h, out_w = pooled_hw(h, w, kernel_size, stride, padding, dilation, ceil_mode)
    # Every window of the output must fit: the last may reach beyond the padding the caller gave.
    below = max(bottom, (out_h - 1) * stride[0] + dilation[0] * (kernel_size[0] - 1) + 1 - h - top)
    beside = max(right, (out_w - 1) * stride[1] + dilation[1] * (kernel_size[1] - 1) + 1 - w - left)
    extended = torch.nn.functional.pad(images, (left, beside, top, below), value=float("-inf"))
    pooled = torch.nn.functional.max_pool2d(
        extended, tuple(kernel_size), stride=tuple(stride), dilation=tuple(dilation)
    )[:, :, :out_h, :out_w]
    return pooled.permute(0, 2, 3, 1).reshape(1, 1, n * out_h * out_w, c)


def _expected(x, n, h, w, c, k, s, p, d=(1, 1)):
    return _reference(x, n, h, w, c, k, s, p, d).to(torch.bfloat16).float()


def _sharded(shard_shape, cores, strategy, device):
    grid = device.compute_with_storage_grid_size()
    core_set = ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=core_set,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _block_sharded(shard_shape, across, down):
    """Block sharding over the rectangle of `across` x `down` cores from the grid's corner."""
    core_set = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=core_set,
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _height(shard_shape, cores):
    """Height shards on `cores` cores, as a function of the device (a table entry is written before there is one)."""
    return lambda device: _sharded(shard_shape, cores, ttnn.ShardStrategy.HEIGHT, device)


def _width(shard_shape, cores):
    return lambda device: _sharded(shard_shape, cores, ttnn.ShardStrategy.WIDTH, device)


def _blocks(shard_shape, across, down):
    return lambda device: _block_sharded(shard_shape, across, down)


def _check(got, expected):
    got = got.float().reshape(expected.shape)
    assert torch.equal(got, expected), f"max diff {(got - expected).abs().max()}"


# ResNet-50's call, height-sharded over two cores: S_core = 128 positions, Pb = 32, one block per NEO, so every
# NEO of both clusters has real positions.
RESNET = dict(n=1, h=32, w=32, c=64, k=(3, 3), s=(2, 2), p=(1, 1))


def _resnet_input(device, layout=ttnn.TILE_LAYOUT, placement="height2"):
    """height2: two height shards [512, 64]. block2x2: a 2 x 2 block grid of shards [512, 32] (two shard rows,
    each owning 128 positions, Pb = 32: every NEO of every cluster still has one real block)."""
    x = _images(1, 32, 32, 64)
    if placement == "height2":
        mem = _sharded([512, 64], 2, ttnn.ShardStrategy.HEIGHT, device)
    else:
        mem = _block_sharded([512, 32], 2, 2)
    return x, ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)


@pytest.mark.parametrize("placement", ["height2", "block2x2"])
@pytest.mark.parametrize("masked_neo", [0, 1, 2, 3])
def test_each_neo_writes_its_own_positions(device, monkeypatch, masked_neo, placement):
    # The vertical-first fold deals whole output rows: a spread share of two rows would leave NEOs 2 and 3
    # without positions, so the shards are pooled on their own clusters (eight rows each, two a NEO).
    monkeypatch.setattr(artifacts, "SHARD_SPREAD", False)
    x, tx = _resnet_input(device, placement=placement)
    g = RESNET
    geo = geometry(g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"], (1, 1))
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config)
    R, C, W = THREAD_PLAN
    pre = torch.full((1, 1, geo.positions, g["c"]), SENTINEL, dtype=torch.bfloat16)
    out = ttnn.from_torch(
        pre, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=plan.output_memory
    )
    mask = ((1 << C) - 1) & ~(1 << masked_neo)
    got = ttnn.to_torch(_dispatch(tx, geo, config, output=out, neo_mask=mask)).float().reshape(geo.positions, -1)
    expected = _expected(x, g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"]).reshape(geo.positions, -1)

    masked = torch.zeros(geo.positions, dtype=torch.bool)
    for (
        cp
    ) in plan.cores:  # NEO t's positions: [t*neo_stride, t*neo_stride + neo_positions) of the core's (the writer's)
        lo = cp.p_start + min(masked_neo * cp.neo_stride, cp.num_positions)
        hi = cp.p_start + min(masked_neo * cp.neo_stride + cp.neo_positions, cp.num_positions)
        masked[lo:hi] = True
    assert masked.any(), "the masked NEO must own real positions in this call"
    assert torch.all(got[masked] == SENTINEL), "the masked NEO's positions were written by someone else"
    assert torch.equal(got[~masked], expected[~masked]), "the other NEOs' positions are wrong"


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 1), (2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_other_thread_plans(device, threads, layout):
    """The kernels size every loop from the plan's counts: the op is right under any valid plan, on an
    interleaved input (the op's own split) with several rounds per NEO."""
    n, h, w, c, k, s, p = 1, 17, 50, 32, (3, 3), (2, 2), (1, 1)
    x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    got = ttnn.to_torch(_dispatch(tx, geo, default_compute_kernel_config(), _thread_plan=threads))
    _check(got, _expected(x, n, h, w, c, k, s, p))


@pytest.mark.parametrize("placement", ["height2", "block2x2"])
def test_after_another_program_and_before_tt_metal(device, placement):
    """One device session: a tt-metal program, then the op, then a tt-metal program on the op's result.
    Every transfer of the op is tagged with the user id and the tag is handed back at the end, so neither the
    program before nor the one after has its transfers counted for a ring."""
    g = RESNET
    x, tx = _resnet_input(device, placement=placement)
    a = ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn.to_layout(a, ttnn.TILE_LAYOUT)  # a program before (tt-metal's tilize; Metal 1 ops do not run here)
    out = max_pool2d(tx, g["n"], g["h"], g["w"], g["c"], list(g["k"]), list(g["s"]), list(g["p"]), [1, 1])
    after = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)  # a program of tt-metal's own after
    tiled = ttnn.to_layout(after, ttnn.TILE_LAYOUT)  # and another
    expected = _expected(x, g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"])
    _check(ttnn.to_torch(ttnn.from_device(tiled)), expected)
    # And the op once more after those, in the same session.
    out2 = max_pool2d(tx, g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"], (1, 1))
    _check(ttnn.to_torch(out2), expected)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_regime_fold_band_dram_out(device, monkeypatch, layout):
    """With the reserve inflated so the result cannot stay in L1, a DRAM input is pooled with the
    result written straight to DRAM, as [N, H_out, W_out, C], interleaved."""
    n, h, w, c, k, s, p = 1, 20, 20, 256, (5, 5), (1, 1), (2, 2)
    x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    config = default_compute_kernel_config()
    # The reserve that leaves the band and the rings of the direct fold but not the output shard (the separable
    # fold's hband and ring need more: short of L1 the plan drops that regime first).
    with monkeypatch.context() as m:
        m.setattr(artifacts, "SEPARABLE_FOLD", False)
        base = make_plan(tx, geo, config)
    out_shard = base.output_memory.shard_spec.shape[0] * c * 2
    reserve = ttnn.get_max_worker_l1_unreserved_size() - base.l1_bytes + out_shard // 2
    plan = make_plan(tx, geo, config, l1_reserve_bytes=reserve)
    assert plan.regime == REGIME_FOLD_BAND_DRAM_OUT
    out = _dispatch(tx, geo, config, _l1_reserve_bytes=reserve)
    assert list(out.shape) == [n, geo.h_out, geo.w_out, c]
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    _check(ttnn.to_torch(out), _expected(x, n, h, w, c, k, s, p))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("scheme", ["height", "width"])
def test_one_core_shard(device, layout, scheme):
    """A shard grid of one core: ResNet-50's single-core call, one shard [1024, 64] on one core (and the width
    form)."""
    g = RESNET
    x = _images(1, 32, 32, 64)
    strategy = ttnn.ShardStrategy.HEIGHT if scheme == "height" else ttnn.ShardStrategy.WIDTH
    mem = _sharded([1024, 64], 1, strategy, device)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    out = max_pool2d(tx, g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"], (1, 1))
    assert out.memory_config().memory_layout == tx.memory_config().memory_layout
    assert out.memory_config().shard_spec.grid == tx.memory_config().shard_spec.grid
    _check(ttnn.to_torch(out), _expected(x, g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"]))


@pytest.mark.parametrize("placement", ["dram", "l1", "width2"])
def test_pool_of_pool(device, placement):
    """The op takes its own result: YOLOv8's SPPF pools three times in a row, each pool taking the previous result
    as it is."""
    n, h, w, c, k, s, p = 1, 8, 8, 64, [5, 5], [1, 1], [2, 2]
    x = _images(n, h, w, c)
    mem = {
        "dram": ttnn.DRAM_MEMORY_CONFIG,
        "l1": ttnn.L1_MEMORY_CONFIG,
        "width2": _sharded([64, 32], 2, ttnn.ShardStrategy.WIDTH, device),
    }[placement]
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    expected = x
    for _ in range(3):
        t = max_pool2d(t, n, h, w, c, k, s, p, [1, 1])
        assert t.is_sharded()
        expected = _expected(expected, n, h, w, c, k, s, p).to(torch.bfloat16)
    _check(ttnn.to_torch(t), expected.float())


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize(
    "case",
    [
        # ResNet-50's pool on a 2 x 4 grid: shard rows of 256 input rows, halo from the shard above and below.
        dict(n=1, h=32, w=32, c=64, k=(3, 3), s=(2, 2), p=(1, 1), shard=[256, 32], across=2, down=4),
        # YOLOv8's SPPF pool with 512 channels, block-sharded over as much of the 8 x 4 grid as shares it evenly: RM
        # shards [16, 64] on the whole grid, a 5 x 5 window whose footprint spans the shard rows above and below and
        # rows beyond them; TILE shards of whole tiles, [32, 64] on 8 x 2.
        dict(n=1, h=8, w=8, c=512, k=(5, 5), s=(1, 1), p=(2, 2), shard=[16, 64], across=8, down=4, tile_down=2),
        # One block: a 1 x 1 grid.
        dict(n=1, h=16, w=16, c=64, k=(3, 3), s=(2, 2), p=(1, 1), shard=[256, 64], across=1, down=1),
    ],
    ids=["resnet_2x4", "sppf512_8x4", "one_core"],
)
def test_block_sharded(device, layout, case):
    """A block-sharded input: the result block-sharded on the input's grid, output rows dealt evenly
    to the shard rows and channels to the shard columns, bit-exact."""
    n, h, w, c, k, s, p = (case[key] for key in ("n", "h", "w", "c", "k", "s", "p"))
    x = _images(n, h, w, c)
    across, down, shard = case["across"], case["down"], case["shard"]
    if layout == ttnn.TILE_LAYOUT and "tile_down" in case:  # the same rows in fewer shards, of whole tiles
        shard = [shard[0] * down // case["tile_down"], shard[1]]
        down = case["tile_down"]
    mem = _block_sharded(shard, across, down)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    out = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1])
    config = out.memory_config()
    assert config.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    assert config.buffer_type == ttnn.BufferType.L1
    assert config.shard_spec.grid == mem.shard_spec.grid
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    assert list(config.shard_spec.shape) == [-(-geo.positions // down), c // across]
    _check(ttnn.to_torch(out), _expected(x, n, h, w, c, k, s, p))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_disjoint_wide_channels(device, layout):
    """C = 4096, 2x2 s2: a stick spans four channel blocks of 1024 (num_channel_blocks > 1). The result is written
    over a sentinel, so a position or a channel block left unwritten shows."""
    n, h, w, c, k, s, p = 1, 8, 8, 4096, (2, 2), (2, 2), (0, 0)
    x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    plan = make_plan(tx, geo, default_compute_kernel_config())
    assert plan.num_channel_blocks > 1, plan.num_channel_blocks
    sentinel = ttnn.from_torch(
        torch.full(plan.output_shape, SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=plan.output_memory,
    )
    out = _dispatch(tx, geo, default_compute_kernel_config(), output=sentinel)
    _check(ttnn.to_torch(out), _expected(x, n, h, w, c, k, s, p))


def test_unpadded_pool_of_disjoint_pool(device):
    """One session: 2x2 s2 (disjoint, unpadded) on a DRAM input, then 3x3 s1 unpadded (overlapping) on its
    height-sharded result, then a tt-metal program on that result."""
    n, h, w, c = 1, 32, 32, 64
    x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    first = max_pool2d(tx, n, h, w, c, [2, 2], [2, 2], [0, 0], [1, 1])
    y = _expected(x, n, h, w, c, (2, 2), (2, 2), (0, 0))
    _check(ttnn.to_torch(first), y)
    second = max_pool2d(first, n, 16, 16, c, (3, 3), (1, 1), (0, 0), (1, 1))
    after = ttnn.to_layout(ttnn.to_memory_config(second, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(
        ttnn.to_torch(ttnn.from_device(after)), _expected(y.to(torch.bfloat16), n, 16, 16, c, (3, 3), (1, 1), (0, 0))
    )


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("c", [17, 1100], ids=["c17", "c1100"])
def test_batched_non_aligned_channels(device, layout, c):
    """Two images, C not a multiple of 32. C = 17: one partial tile column (TILE: one face row of
    the right half is skipped). C = 1100: two channel blocks, the last of 76 channels ending in a partial tile
    column (num_channel_blocks > 1 with a partial last block). The result is written
    over a sentinel, so an unwritten position or channel shows; then, in the same session, its result is pooled
    again and handed to a tt-metal program."""
    n, h, w, k, s, p = 2, 8, 8, (3, 3), (2, 2), (1, 1)
    x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    plan = make_plan(tx, geo, default_compute_kernel_config())
    assert plan.num_channel_blocks == (2 if c > 1024 else 1), plan.num_channel_blocks
    sentinel = ttnn.from_torch(
        torch.full(plan.output_shape, SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=plan.output_memory,
    )
    first = _dispatch(tx, geo, default_compute_kernel_config(), output=sentinel)
    y = _expected(x, n, h, w, c, k, s, p)
    _check(ttnn.to_torch(first), y)
    second = max_pool2d(first, n, 4, 4, c, (2, 2), (1, 1), (0, 0), (1, 1))
    after = ttnn.to_layout(ttnn.to_memory_config(second, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), _expected(y.to(torch.bfloat16), n, 4, 4, c, (2, 2), (1, 1), (0, 0)))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_ceil_mode_dilated_all_negative(device, layout):
    """`ceil_mode=True` with dilation on all-negative input. 10 x 10, 3x3, stride 2, padding 1,
    dilation 2: the size rounds up to 5 x 5 (4 x 4 rounded down), and both ends of the in-window clamp fire —
    the first window's top/left element is padding (-1 -> 1), the last window's bottom/right element lies in the
    row and column ceil_mode adds (11 -> 9). A padded position must never win, so on values in (-1, 0]
    a zero or a leftover sentinel shows. Written over a sentinel, then handed to a tt-metal program in the same
    session."""
    n, h, w, c, k, s, p, d = 2, 10, 10, 32, (3, 3), (2, 2), (1, 1), (2, 2)
    torch.manual_seed(42)
    x = (-torch.rand(1, 1, n * h * w, c, dtype=torch.float32)).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    geo = geometry(n, h, w, c, k, s, p, d, True)
    assert (geo.h_out, geo.w_out) == (5, 5), (geo.h_out, geo.w_out)
    plan = make_plan(tx, geo, default_compute_kernel_config())
    sentinel = ttnn.from_torch(
        torch.full(plan.output_shape, SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=plan.output_memory,
    )
    out = _dispatch(tx, geo, default_compute_kernel_config(), output=sentinel)
    expected = _reference(x, n, h, w, c, k, s, p, d, True).to(torch.bfloat16).float()
    got = ttnn.to_torch(out)
    _check(got, expected)
    assert float(got.float().max()) <= 0.0
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)


@pytest.mark.parametrize("depth_elems", [(4, 2), (4, 4), (3, 3)], ids=lambda d: "depth%d_elems%d" % d)
@pytest.mark.parametrize("case", ["interleaved_rounds", "resnet_height2"])
def test_gather_batches(device, monkeypatch, case, depth_elems):
    """The reader's gather batches GATHER_ELEMS window elements per reserve / barrier / push. Off its default of
    one, a batch spans block boundaries (K = 9 is not a multiple of 2 or 4) and the NEO's last batch is short;
    the ring (WINDOW_DEPTH elements) stays a whole number of batches. interleaved_rounds: the 17 x 50 image in
    DRAM under plan (1, 1, 1), several rounds per NEO, every stick from the band. resnet_height2: ResNet-50's
    height-sharded call in both layouts' gather (bt = 2, most sticks from the resident shard)."""
    depth, elems = depth_elems
    monkeypatch.setattr(artifacts, "WINDOW_DEPTH", depth)
    monkeypatch.setattr(artifacts, "GATHER_ELEMS", elems)
    if case == "interleaved_rounds":
        n, h, w, c, k, s, p = 1, 17, 50, 32, (3, 3), (2, 2), (1, 1)
        x = _images(n, h, w, c)
        layouts = [(ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)]
        plan = (1, 1, 1)
    else:
        g = RESNET
        n, h, w, c, k, s, p = g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"]
        x = _images(n, h, w, c)
        mem = _sharded([512, 64], 2, ttnn.ShardStrategy.HEIGHT, device)
        layouts = [(ttnn.TILE_LAYOUT, mem), (ttnn.ROW_MAJOR_LAYOUT, mem)]
        plan = THREAD_PLAN
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    for layout, mem in layouts:
        tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
        got = ttnn.to_torch(_dispatch(tx, geo, default_compute_kernel_config(), _thread_plan=plan))
        _check(got, _expected(x, n, h, w, c, k, s, p))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("along", ["height", "width"])
def test_sliced_dram_input(device, layout, along):
    """`dram_slice_config` with two or more slices on a DRAM input selects regime fold_band_dram_out (the
    result streamed to DRAM, [N, H_out, W_out, C], interleaved) whatever L1 would allow; batched, C off the tile.
    Run after another program and before one of tt-metal's own, in one session. On an L1 input the same config
    changes nothing (the result is sharded in L1)."""
    n, h, w, c, k, s, p = 2, 12, 10, 40, (3, 3), (2, 2), (1, 1)
    slice_type = ttnn.Op2DDRAMSliceHeight if along == "height" else ttnn.Op2DDRAMSliceWidth
    slices = ttnn.Op2DSliceConfig(slice_type=slice_type, num_slices=3)
    x = _images(n, h, w, c, seed=7)
    expected = _expected(x, n, h, w, c, k, s, p)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert make_plan(tx, geo, default_compute_kernel_config(), sliced=True).regime == REGIME_FOLD_BAND_DRAM_OUT
    ttnn.to_layout(
        ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.TILE_LAYOUT,
    )  # a program before
    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), dram_slice_config=slices)
    assert list(out.shape) == [n, geo.h_out, geo.w_out, c]
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)  # a program of tt-metal's own after
    _check(ttnn.to_torch(ttnn.from_device(tiled)), expected)

    tl1 = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    out_l1 = max_pool2d(tl1, n, h, w, c, k, s, p, (1, 1), dram_slice_config=slices)
    assert list(out_l1.shape) == [1, 1, n * geo.h_out * geo.w_out, c]
    assert out_l1.memory_config().buffer_type == ttnn.BufferType.L1 and out_l1.is_sharded()
    _check(ttnn.to_torch(out_l1), expected)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("buffer", ["DRAM", "L1"])
@pytest.mark.parametrize("scheme,c", [("width", 256), ("block", 96), ("width", 40)])
def test_applied_shard_scheme(device, layout, buffer, scheme, c):
    """`applied_shard_scheme` on an interleaved input shards the result that way in L1. C = 256 width: eight
    channel groups of 32 (eight cores); C = 96 block: three groups beside several position rows; C = 40 width: a
    last group of 8 real channels, whose RM partial-page read stops at the page's alignment."""
    n, h, w, k, s, p = 2, 12, 10, (3, 3), (2, 2), (1, 1)
    layout_of = {"width": ttnn.TensorMemoryLayout.WIDTH_SHARDED, "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED}
    x = _images(n, h, w, c, seed=11)
    expected = _expected(x, n, h, w, c, k, s, p)
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    ttnn.to_layout(
        ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.TILE_LAYOUT,
    )  # a program before
    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), applied_shard_scheme=layout_of[scheme])
    config = out.memory_config()
    assert config.buffer_type == ttnn.BufferType.L1 and config.memory_layout == layout_of[scheme]
    groups = -(-c // config.shard_spec.shape[1])
    assert groups == {256: 8, 96: 3, 40: 2}[c]
    after = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)  # a program of tt-metal's own after
    tiled = ttnn.to_layout(after, ttnn.TILE_LAYOUT)  # and another
    _check(ttnn.to_torch(ttnn.from_device(tiled)), expected)


# Small interleaved images: (n, h, w, c, k, s, p, layout, buffer, what the plan must use).
SMALL_IMAGES = {
    # YOLOv8's SPPF call: Pb = 4, 25 column tiles of 4 rows x 4 columns, one shared band each
    "yolo_dram": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, "DRAM", "tiles"),
    "yolo_dram_tile": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), ttnn.TILE_LAYOUT, "DRAM", None),
    # the small grid: Pb = 1 on 16 clusters, one shared band each; column tiles, since the separable fold gives each
    # NEO 15 window elements there instead of 25
    "yolo_l1": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, "L1", "tiles"),
    # 9 output rows: the last row tile has one row (NEOs 1 to 3 idle there); Pb = 5 divides W_out = 25
    "odd_850": (1, 17, 50, 32, (3, 3), (2, 2), (1, 1), ttnn.ROW_MAJOR_LAYOUT, "DRAM", "tiles"),
    # two images: row tiles cross from one image into the next; C off the tile
    "batched": (2, 6, 10, 40, (3, 3), (1, 1), (1, 1), ttnn.ROW_MAJOR_LAYOUT, "DRAM", "tiles"),
    "batched_tile": (2, 6, 10, 40, (3, 3), (1, 1), (1, 1), ttnn.TILE_LAYOUT, "L1", None),
}


def _small_image(case, device, seed=5):
    n, h, w, c, k, s, p, layout, buffer, _ = SMALL_IMAGES[case]
    x = _images(n, h, w, c, seed=seed)
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    return x, tx, geometry(n, h, w, c, k, s, p, (1, 1)), _expected(x, n, h, w, c, k, s, p)


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(SMALL_IMAGES))
def test_small_interleaved_images(device, case, threads, monkeypatch):
    """The plan fills the grid with row-aligned blocks, and stages one band per cluster where that stages fewer pages
    per reader thread (contiguous or column tiles); bit-exact under every plan. Under the op's own thread plan
    (THREAD_PLAN) the split the case is there for must be the one taken. Regime flat_rows' take of an interleaved
    input is turned off: these are the band options' calls (test_max_pool2d_flat_rows_interleaved.py has the
    regime's own)."""
    monkeypatch.setattr(artifacts, "FLAT_INTERLEAVED", False)
    x, tx, geo, expected = _small_image(case, device)
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config, plan=threads)
    want = SMALL_IMAGES[case][-1]
    if threads == THREAD_PLAN and want is not None:
        assert plan.shared_band, "one band per cluster"
        assert (plan.cores[0].tile_cols > 0) == (want == "tiles"), "column tiles" if want == "tiles" else "contiguous"
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


@pytest.mark.parametrize("masked_neo", [0, 1, 2, 3])
@pytest.mark.parametrize("case", ["yolo_dram", "yolo_l1"])
def test_small_image_each_neo_writes_its_own_positions(device, case, masked_neo, monkeypatch):
    """Every NEO of a shared band's cluster ran, and only on its own positions: with NEO t masked out of the writer,
    exactly NEO t's positions (row t of every column tile; block t of every contiguous range) stay unwritten."""
    monkeypatch.setattr(artifacts, "FLAT_INTERLEAVED", False)  # the band options' writer
    x, tx, geo, expected = _small_image(case, device)
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config)
    assert plan.shared_band
    pre = torch.full((1, 1, geo.positions, geo.c), SENTINEL, dtype=torch.bfloat16)
    out = ttnn.from_torch(
        pre, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=plan.output_memory
    )
    mask = ((1 << THREAD_PLAN[1]) - 1) & ~(1 << masked_neo)
    got = ttnn.to_torch(_dispatch(tx, geo, config, output=out, neo_mask=mask)).float().reshape(geo.positions, -1)
    expected = expected.reshape(geo.positions, -1)
    masked = torch.zeros(geo.positions, dtype=torch.bool)
    for cp in plan.cores:
        lo = masked_neo * cp.neo_stride
        hi = min(lo + cp.neo_positions, cp.num_positions)
        if lo < hi:
            masked[cp.p_start + lo : cp.p_start + hi] = True
    assert masked.any(), "the masked NEO must own real positions in this call"
    assert torch.all(got[masked] == SENTINEL), "the masked NEO's positions were written by someone else"
    assert torch.equal(got[~masked], expected[~masked]), "the other NEOs' positions are wrong"


def test_small_image_after_another_program_and_before_tt_metal(device):
    """One session: a tt-metal program, the op on a shared band with column tiles (its semaphore and its writes to
    other cores' shards), tt-metal programs on its result, the op again, and the op on its own result (the SPPF
    block pools three times in a row)."""
    x, tx, geo, expected = _small_image("yolo_dram", device)
    n, h, w, c, k, s, p = SMALL_IMAGES["yolo_dram"][:7]
    ttnn.to_layout(
        ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.TILE_LAYOUT,
    )  # a program before
    out = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1])
    assert out.is_sharded() and out.memory_config().buffer_type == ttnn.BufferType.L1
    after = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)  # programs of tt-metal's own after
    tiled = ttnn.to_layout(after, ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(tiled)), expected)
    again = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1))
    _check(ttnn.to_torch(again), expected)
    twice = max_pool2d(again, n, h, w, c, k, s, p, (1, 1))
    _check(ttnn.to_torch(twice), _expected(expected.to(torch.bfloat16), n, h, w, c, k, s, p))


# The result in the interleaved memory config the caller names:
# (n, h, w, c, k, s, p, layout, input placement). Placements: "DRAM", "L1" (interleaved), or (strategy, shard shape,
# cores) of a sharded one.
NAMED_RESULT = {
    # column tiles: each cluster writes positions of several output rows, pages on every bank
    "yolo_dram_rm": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, "DRAM"),
    "resnet_hs2_tile": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, ("height", [512, 64], 2)),
    # YOLOv8's width shards [64, 32]: each core writes its 64-B channel group at byte 0 or 64 of a 128-B page
    "yolo_ws2_rm": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, ("width", [64, 32], 2)),
    # narrow RM width shards: 32 cores of one channel, 2-B pieces at byte 2x of a 64-B page
    "narrow_ws32_rm": (1, 16, 16, 32, (3, 3), (2, 2), (1, 1), ttnn.ROW_MAJOR_LAYOUT, ("width", [256, 1], 32)),
    "block2x2_tile": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, ("block", [512, 32], 4)),
    "batched_l1_rm": (2, 6, 10, 40, (3, 3), (1, 1), (1, 1), ttnn.ROW_MAJOR_LAYOUT, "L1"),
}


def _named_result_input(case, device, seed=7):
    n, h, w, c, k, s, p, layout, placement = NAMED_RESULT[case]
    x = _images(n, h, w, c, seed=seed)
    if placement in ("DRAM", "L1"):
        mem = ttnn.DRAM_MEMORY_CONFIG if placement == "DRAM" else ttnn.L1_MEMORY_CONFIG
    elif placement[0] == "block":
        mem = _block_sharded(placement[1], 2, placement[2] // 2)
    else:
        strategy = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH}[placement[0]]
        mem = _sharded(placement[1], placement[2], strategy, device)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    return x, tx, (n, h, w, c, k, s, p), _expected(x, n, h, w, c, k, s, p)


def _assert_interleaved(out, buffer, rows, c):
    config = out.memory_config()
    assert not out.is_sharded() and config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert config.buffer_type == {"DRAM": ttnn.BufferType.DRAM, "L1": ttnn.BufferType.L1}[buffer]
    assert list(out.shape) == [1, 1, rows, c] and out.layout == ttnn.ROW_MAJOR_LAYOUT


@pytest.mark.parametrize("buffer", ["DRAM", "L1"])
@pytest.mark.parametrize("case", list(NAMED_RESULT))
def test_named_interleaved_result(device, case, buffer):
    """`memory_config=ttnn.DRAM_MEMORY_CONFIG` / `ttnn.L1_MEMORY_CONFIG` returns [1, 1, P, C] interleaved
    there, with the values of the call without it."""
    x, tx, (n, h, w, c, k, s, p), expected = _named_result_input(case, device)
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "DRAM" else ttnn.L1_MEMORY_CONFIG
    out = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1], memory_config=mem)
    _assert_interleaved(out, buffer, expected.shape[2], c)
    _check(ttnn.to_torch(out), expected)


def test_named_result_over_scheme_and_slices(device):
    """`memory_config` replaces `applied_shard_scheme`; a sliced DRAM call keeps its [N, H_out, W_out, C] DRAM result
    whatever `memory_config` says."""
    x, tx, (n, h, w, c, k, s, p), expected = _named_result_input("yolo_dram_rm", device)
    out = max_pool2d(
        tx,
        n,
        h,
        w,
        c,
        k,
        s,
        p,
        (1, 1),
        memory_config=ttnn.L1_MEMORY_CONFIG,
        applied_shard_scheme=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    )
    _assert_interleaved(out, "L1", expected.shape[2], c)
    _check(ttnn.to_torch(out), expected)
    slices = ttnn.Op2DSliceConfig(slice_type=ttnn.Op2DDRAMSliceHeight, num_slices=2)
    sliced = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), memory_config=ttnn.L1_MEMORY_CONFIG, dram_slice_config=slices)
    assert sliced.memory_config().buffer_type == ttnn.BufferType.DRAM and not sliced.is_sharded()
    assert list(sliced.shape) == [n, 20, 20, c]
    _check(ttnn.to_torch(sliced), expected)


def test_named_result_after_another_program_and_before_tt_metal(device):
    """One session: a tt-metal program, the op into L1-interleaved pages, tt-metal programs on that result, the op on
    its own interleaved result into DRAM, and the op's default (sharded) placement again."""
    x, tx, (n, h, w, c, k, s, p), expected = _named_result_input("yolo_ws2_rm", device)
    ttnn.to_layout(
        ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.TILE_LAYOUT,
    )  # a program before
    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), memory_config=ttnn.L1_MEMORY_CONFIG)
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)  # a program of tt-metal's own after
    _check(ttnn.to_torch(ttnn.from_device(tiled)), expected)
    twice = max_pool2d(out, n, h, w, c, k, s, p, (1, 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _assert_interleaved(twice, "DRAM", expected.shape[2], c)
    _check(ttnn.to_torch(twice), _expected(expected.to(torch.bfloat16), n, h, w, c, k, s, p))
    again = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1))
    assert again.is_sharded()
    _check(ttnn.to_torch(again), expected)


# The separable fold: (n, h, w, c, k, s, p, d, ceil_mode, layout, buffer).
SEPARABLE = {
    # 225 window elements, stride 2: each NEO folds 4 x 15 + 15 elements instead of 225
    "k15": (1, 16, 16, 64, (15, 15), (2, 2), (7, 7), (1, 1), False, ttnn.ROW_MAJOR_LAYOUT, "L1"),
    "yolo_dram": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), (1, 1), False, ttnn.ROW_MAJOR_LAYOUT, "DRAM"),
    "k7_tile": (1, 12, 12, 32, (7, 7), (1, 1), (3, 3), (1, 1), False, ttnn.TILE_LAYOUT, "L1"),
    # dilated along H, four-value padding, ceil_mode: both window clamps of both passes
    "dilated_asym_ceil": (1, 13, 11, 32, (5, 5), (1, 1), (2, 1, 1, 2), (2, 1), True, ttnn.ROW_MAJOR_LAYOUT, "DRAM"),
    # two images: a row tile crosses from the first into the second; C off the tile
    "batched": (2, 6, 10, 40, (5, 5), (1, 1), (2, 2), (1, 1), False, ttnn.ROW_MAJOR_LAYOUT, "DRAM"),
    "batched_tile": (2, 6, 10, 40, (5, 5), (1, 1), (2, 2), (1, 1), False, ttnn.TILE_LAYOUT, "DRAM"),
    # 9 output rows: the last row tile has one row, NEOs 1 to 3 pool rows of its box but write nothing
    "ragged_rows": (1, 9, 7, 64, (5, 5), (1, 1), (2, 2), (1, 1), False, ttnn.ROW_MAJOR_LAYOUT, "L1"),
}


def _separable_gate_only(monkeypatch):
    """The separable fold wherever its own predicate holds: the selection's weights taken out."""
    monkeypatch.setattr(artifacts, "SEPARABLE_ELEMENT_WEIGHT", 1.0)
    monkeypatch.setattr(artifacts, "SEPARABLE_PASS_ELEMENTS", 0.0)
    monkeypatch.setattr(artifacts, "SEPARABLE_READ_WEIGHT", 0.0)
    monkeypatch.setattr(artifacts, "FLAT_INTERLEAVED", False)  # regime flat_rows takes some of these calls


def test_separable_selection(device, monkeypatch):
    """The separable fold is taken where its elements, each a gather batch of its own, and its horizontal pass with
    its stick-by-stick reads weigh less than the direct fold's elements. A row-major 5x5 pool with stride 1, whose
    direct fold gathers a window row a batch, keeps the direct fold on column tiles of four columns (the first pool
    of YOLOv8l's SPPF block: 256 channels at 20 x 20, interleaved in L1) and takes the separable fold on tiles of one
    column; the 15x15 pool with stride 2, whose direct fold has a batch an element, takes the separable fold; and a
    pinned split takes it on the first call too."""
    config = default_compute_kernel_config()
    monkeypatch.setattr(artifacts, "FLAT_INTERLEAVED", False)  # the band options' own choice

    def planned(case, n, h, w, c, k, s, p, split=None):
        x = torch.zeros(1, 1, n * h * w, c).to(torch.bfloat16)
        tx = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        return make_plan(tx, geometry(n, h, w, c, k, s, p, (1, 1), False), config, split=split)

    yolo = planned("yolo", 1, 20, 20, 256, (5, 5), (1, 1), (2, 2))
    assert artifacts.split_name(yolo) == "fold-band+column-tiles", artifacts.split_name(yolo)
    assert artifacts.window_batch(yolo)[0] == 5
    k15 = planned("k15", 1, 16, 16, 64, (15, 15), (2, 2), (7, 7))
    assert k15.separable and artifacts.window_batch(k15)[0] == 1, artifacts.split_name(k15)
    # one column a tile: the horizontal pass reads 10 sticks, and the separable fold is the faster
    small = planned("yolo_l1", 1, 8, 8, 64, (5, 5), (1, 1), (2, 2))
    assert small.separable and small.cores[0].neo_positions == 1, artifacts.split_name(small)
    pinned = planned("yolo", 1, 20, 20, 256, (5, 5), (1, 1), (2, 2), split="fold-band+column-tiles+separable-fold")
    assert pinned.separable and all(cp.h_blocks for cp in pinned.cores)


@pytest.mark.parametrize("threads", [(2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(SEPARABLE))
def test_separable_fold(device, monkeypatch, case, threads):
    """Under the op's own thread plan (THREAD_PLAN) the plan takes regime `separable_fold` (under (2, 2, 2) where
    its predicate still holds: k15 does), and the result is bit-exact on values in (-1, 0] (a padded position or a
    leftover byte must not win); with the regime off (knob SEPARABLE_FOLD) the direct fold gives the same result. The
    selection's weights are taken out (the regime's own predicate, h_blocks*kw + kh < kh*kw):
    `test_separable_selection` holds the selection."""
    _separable_gate_only(monkeypatch)
    n, h, w, c, k, s, p, d, ceil, layout, buffer = SEPARABLE[case]
    torch.manual_seed(12)
    x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    geo = geometry(n, h, w, c, k, s, p, d, ceil)
    expected = _reference(x, n, h, w, c, k, s, p, d, ceil).to(torch.bfloat16).float()
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config, plan=threads)
    if threads == THREAD_PLAN or case == "k15":
        assert plan.separable and all(cp.h_blocks for cp in plan.cores), "regime separable_fold"
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)
    monkeypatch.setattr(artifacts, "SEPARABLE_FOLD", False)
    assert not make_plan(tx, geo, config, plan=threads).separable
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


@pytest.mark.parametrize("case", ["yolo_dram", "batched", "dilated_asym_ceil"])
def test_separable_row_run_reads(device, monkeypatch, case):
    """Knob ROW_RUN_READS (off by default): a pooled row's element read as one piece of the column
    tile's adjacent sticks where the row lies inside the image, stick by stick at its edges; bit-exact."""
    monkeypatch.setattr(artifacts, "ROW_RUN_READS", True)
    _separable_gate_only(monkeypatch)
    n, h, w, c, k, s, p, d, ceil, layout, buffer = SEPARABLE[case]
    torch.manual_seed(13)
    x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)
    geo = geometry(n, h, w, c, k, s, p, d, ceil)
    config = default_compute_kernel_config()
    assert make_plan(tx, geo, config).separable
    expected = _reference(x, n, h, w, c, k, s, p, d, ceil).to(torch.bfloat16).float()
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


# The result in a sharded memory config the caller names: the caller's shard spec, whatever the op's split. Cases:
# (NAMED_RESULT input case, the result's shards): (scheme, shard shape, cores), block shards (across, down) cores.
NAMED_SHARDED = {
    # [1, 1, 64, 256] shared by the part's 32 cores in rows of 2, in columns of 8 (16 B), or in blocks
    "c256_dram_rm_height": ("c256_dram_rm", ("height", [2, 256], 32)),
    "c256_dram_rm_width": ("c256_dram_rm", ("width", [64, 8], 32)),
    "c256_l1_tile_block": ("c256_l1_tile", ("block", [16, 32], 8, 4)),
    # a sharded input into a result of another scheme on another grid: width-sharded in, height-sharded out
    "yolo_ws2_rm_height": ("yolo_ws2_rm", ("height", [2, 64], 32)),
    "block2x2_tile_width": ("block2x2_tile", ("width", [256, 2], 32)),
    # column tiles writing positions of several output rows into the caller's 32 width shards
    "yolo_dram_rm_width": ("yolo_dram_rm", ("width", [400, 8], 32)),
    # 120 result rows of 40 channels in shards off the L1 alignment: 4 x 3 cores of [40, 12] (24-B pages, the last
    # shard column holding 4 channels), so each 40-channel stick is cut into 12 + 12 + 12 + 4 at odd offsets; and
    # height shards of 32 rows that do not divide 120 (the last one partly empty)
    "batched_l1_rm_block_odd": ("batched_l1_rm", ("block", [40, 12], 4, 3)),
    "batched_l1_rm_height_odd": ("batched_l1_rm", ("height", [32, 40], 4)),
}
NAMED_RESULT["c256_dram_rm"] = (1, 8, 8, 256, (3, 3), (1, 1), (1, 1), ttnn.ROW_MAJOR_LAYOUT, "DRAM")
NAMED_RESULT["c256_l1_tile"] = (1, 8, 8, 256, (3, 3), (1, 1), (1, 1), ttnn.TILE_LAYOUT, "L1")


def _named_sharded_config(device, shards):
    if shards[0] == "block":
        return _block_sharded(shards[1], shards[2], shards[3])
    strategy = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH}[shards[0]]
    return _sharded(shards[1], shards[2], strategy, device)


@pytest.mark.parametrize("case", list(NAMED_SHARDED))
def test_named_sharded_result(device, case):
    """A sharded `memory_config`: the result [1, 1, P, C] carries exactly the caller's shard spec and the values
    of the call without it; the op's own split is unchanged (its clusters write through the result's accessor)."""
    input_case, shards = NAMED_SHARDED[case]
    x, tx, (n, h, w, c, k, s, p), expected = _named_result_input(input_case, device)
    mem = _named_sharded_config(device, shards)
    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), memory_config=mem)
    assert out.is_sharded() and out.memory_config() == mem, out.memory_config()
    assert list(out.shape) == [1, 1, expected.shape[2], c] and out.layout == ttnn.ROW_MAJOR_LAYOUT
    _check(ttnn.to_torch(out), expected)


def test_named_sharded_result_after_another_program_and_before_tt_metal(device):
    """One session: a tt-metal program, the op into the caller's width shards, tt-metal programs on that result, the
    op on its own named-sharded result into block shards, and the slice configs that slice nothing (`whole`, `auto`)
    on a DRAM input, which pool at once into the op's own sharded result."""
    x, tx, (n, h, w, c, k, s, p), expected = _named_result_input("c256_dram_rm", device)
    rows = expected.shape[2]
    ttnn.to_layout(
        ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.TILE_LAYOUT,
    )  # a program before
    width = _named_sharded_config(device, ("width", [rows, c // 32], 32))
    out = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), memory_config=width)
    after = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)  # programs of tt-metal's own after
    _check(ttnn.to_torch(ttnn.from_device(ttnn.to_layout(after, ttnn.TILE_LAYOUT))), expected)
    block = _named_sharded_config(device, ("block", [rows // 4, c // 8], 8, 4))
    twice = max_pool2d(out, n, h, w, c, k, s, p, (1, 1), memory_config=block)
    assert twice.memory_config() == block
    _check(ttnn.to_torch(twice), _expected(expected.to(torch.bfloat16), n, h, w, c, k, s, p))
    for slice_type, number in ((ttnn.Op2DL1Full, 0), (ttnn.Op2DDRAMSliceWidth, 1), (ttnn.Op2DDRAMSliceHeight, 0)):
        config = ttnn.Op2DSliceConfig(slice_type=slice_type, num_slices=number)
        again = max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), dram_slice_config=config)
        assert again.is_sharded() and list(again.shape) == [1, 1, rows, c]
        _check(ttnn.to_torch(again), expected)


# (n, h, w, c, kernel, stride, padding, cores): one or two height shards whose share fills every NEO's block at the
# 16-bit cap (C = 64: 16 positions per tile, Pb = 7 * 16 = 112; C = 32: Pb = 7 * 32 = 224).
SIXTEEN_BIT = {
    "c64_k3_one_core": (1, 28, 16, 64, (3, 3), (1, 1), (1, 1), 1),
    "c64_k5_one_core": (1, 28, 16, 64, (5, 5), (1, 1), (2, 2), 1),
    "c32_k3_one_core": (1, 56, 16, 32, (3, 3), (1, 1), (1, 1), 1),
    "c64_k3_two_cores": (1, 56, 16, 64, (3, 3), (1, 1), (1, 1), 2),
}


def _accumulator(fp32):
    config = default_compute_kernel_config()
    config.fp32_dest_acc_en = fp32
    return config


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("case", list(SIXTEEN_BIT))
def test_sixteen_bit_accumulator(device, case, layout, monkeypatch):
    """With fp32_dest_acc_en=False the block reaches the 16-bit cap, bt = n_acc = dest_tiles() - 1 = 7
    (3 with the 32-bit accumulator), and the result is bit-exact on randn data (non-monotonic windows). The shard
    spread is off: it deals these shards to helper clusters in smaller blocks, and the cap is what is tested."""
    monkeypatch.setattr(artifacts, "SHARD_SPREAD", False)
    n, h, w, c, k, s, p, cores = SIXTEEN_BIT[case]
    x = _images(n, h, w, c, seed=11)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=_sharded([n * h * w // cores, c], cores, ttnn.ShardStrategy.HEIGHT, device),
    )
    config = _accumulator(False)
    plan = make_plan(tx, geometry(n, h, w, c, k, s, p, (1, 1)), config)
    assert dest_tiles(config) - 1 == 7 and plan.block_tiles == 7, plan.block_tiles
    assert make_plan(tx, geometry(n, h, w, c, k, s, p, (1, 1)), _accumulator(True)).block_tiles == 3
    out = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1], compute_kernel_config=config)
    _check(ttnn.to_torch(out), _expected(x, n, h, w, c, k, s, p))


def test_sixteen_bit_accumulator_refuses_float32(device, expect_error):
    """A float32 input with the 16-bit accumulator stays refused: its maxima would lose bits there."""
    tx = ttnn.from_torch(torch.randn(1, 1, 64, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(UnsupportedAxisValue, "float32 input with fp32_dest_acc_en=False"):
        max_pool2d(tx, 1, 8, 8, 32, [3, 3], [2, 2], [1, 1], [1, 1], compute_kernel_config=_accumulator(False))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_sixteen_bit_accumulator_float32_result(device, layout):
    """bfloat16 in, float32 out, fp32_dest_acc_en=False. DEST is 32-bit for this call only (the cap
    of the 32-bit accumulator, 3), the hardware config says so, a bfloat16 result keeps the caller's 16-bit DEST
    (cap 7), and the float32 result is the exact maximum, in one session with a program before and one of
    tt-metal's own after."""
    n, h, w, c, k, s, p, cores = SIXTEEN_BIT["c64_k3_one_core"]
    x = _images(n, h, w, c, seed=18)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=_sharded([n * h * w // cores, c], cores, ttnn.ShardStrategy.HEIGHT, device),
    )
    config = _accumulator(False)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    assert artifacts.dest_is_32_bit(config, ttnn.float32) and not artifacts.dest_is_32_bit(config, ttnn.bfloat16)
    assert artifacts.compute_hw_config(config, ttnn.bfloat16, out_dtype=ttnn.float32).enable_32_bit_dest
    assert not artifacts.compute_hw_config(config, ttnn.bfloat16, out_dtype=ttnn.bfloat16).enable_32_bit_dest
    assert make_plan(tx, geo, config, out_dtype=ttnn.float32).block_tiles <= dest_tiles(config, ttnn.float32) - 1 == 3
    before = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1], compute_kernel_config=config)
    out = max_pool2d(
        tx, n, h, w, c, list(k), list(s), list(p), [1, 1], dtype=ttnn.float32, compute_kernel_config=config
    )
    assert out.dtype == ttnn.float32
    expected = _expected_as(x, ttnn.float32, n, h, w, c, k, s, p)
    _check(ttnn.to_torch(out), expected)
    _check(ttnn.to_torch(before), expected)  # a bfloat16 input's maximum is exact in bfloat16 too
    after = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(after)[..., : expected.shape[-2], : expected.shape[-1]], expected)


# 15. The even cut of a narrow shard: (n, h, w, c, k, s, p, shard shape, cores, strategy). YOLOv8's width-sharded 8 x 8
# call (64 positions a core, g = 32 RM sticks of 64 B: a whole entry would hold the share of 2 NEOs), and a
# height-sharded 16 x 16 pool whose 16 output positions a core would be one NEO's block in whole entries.
EVEN_CUT = {
    "yolo_width2": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), [64, 32], 2, ttnn.ShardStrategy.WIDTH),
    "height4": (1, 16, 16, 64, (3, 3), (2, 2), (1, 1), [64, 64], 4, ttnn.ShardStrategy.HEIGHT),
}


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("case", list(EVEN_CUT))
def test_even_cut_of_narrow_shards(device, monkeypatch, case, layout):
    n, h, w, c, k, s, p, shard, cores, strategy = EVEN_CUT[case]
    # The even cut is the sub-entry block of the direct fold; the vertical-first fold cuts whole output rows.
    monkeypatch.setattr(artifacts, "VERTICAL_FIRST", False)
    x = _images(n, h, w, c, seed=13)
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=_sharded(shard, cores, strategy, device)
    )
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config)
    _, C, _ = THREAD_PLAN
    assert plan.block_positions < plan.positions_per_tile, (plan.block_positions, plan.positions_per_tile)
    last = C - 1
    for cp in plan.cores:
        assert last * cp.rounds * plan.block_positions < cp.num_positions, "the last NEO must own real positions"
    pre = torch.full((1, 1, geo.positions, c), SENTINEL, dtype=torch.bfloat16)
    out = ttnn.from_torch(
        pre, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=plan.output_memory
    )
    got = ttnn.to_torch(_dispatch(tx, geo, config, output=out)).float()
    _check(got, _expected(x, n, h, w, c, k, s, p))


# 27. float32 in and out. A float32 window ring is unpacked straight to DEST (SrcA would keep 10 mantissa bits) and
# folded in DEST sections of bt maxima + CARRY_SECTION_ELEMS elements, the maxima carried between sections through
# RING_CARRY (a ring the compute kernel packs and reloads). (n, h, w, c, k, s, p, placement, full_sync)
FLOAT32 = {
    "k3_dram_rm": (1, 16, 16, 32, (3, 3), (1, 1), (1, 1), "dram_rm", False),  # K = 9: three sections
    "k7_dram_rm": (1, 16, 8, 64, (7, 7), (1, 1), (3, 3), "dram_rm", False),  # K = 49 (separable when fp32 out)
    "k3_height1_tile": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), "height1_tile", False),
    # full sync: 8 fp32 DEST tiles, n_acc = 8 // 4 = 2, and a one-core share large enough for bt = 2
    "k3_height1_rm_full": (1, 28, 16, 32, (3, 3), (1, 1), (1, 1), "height1_rm", True),
}


def _float32_input(case, device, seed=17):
    n, h, w, c, k, s, p, placement, full = FLOAT32[case]
    torch.manual_seed(seed)
    x = torch.randn(1, 1, n * h * w, c, dtype=torch.float32)
    layout = ttnn.TILE_LAYOUT if placement.endswith("tile") else ttnn.ROW_MAJOR_LAYOUT
    mem = (
        ttnn.DRAM_MEMORY_CONFIG
        if placement.startswith("dram")
        else _sharded([n * h * w, c], 1, ttnn.ShardStrategy.HEIGHT, device)
    )
    config = default_compute_kernel_config()
    config.dst_full_sync_en = full
    return x, ttnn.from_torch(x, dtype=ttnn.float32, layout=layout, device=device, memory_config=mem), config


def _expected_as(x, out_dtype, n, h, w, c, k, s, p):
    """The float64 maxima in the result's dtype: unchanged in float32, rounded once to the nearest bfloat16."""
    ref = _reference(x, n, h, w, c, k, s, p, (1, 1))
    return ref.to(torch.bfloat16 if out_dtype == ttnn.bfloat16 else torch.float32).float()


@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.bfloat16], ids=["fp32_out", "bf16_out"])
@pytest.mark.parametrize("threads", [(1, 1, 1), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(FLOAT32))
def test_float32_carry_fold(device, case, threads, out_dtype, monkeypatch):
    """Bit-exact on randn data (non-monotonic windows, so a fold that lost a reload would show), at one compute
    thread and at the plan's, for every number of sections a block needs. The shard spread is off, so a
    one-shard input keeps the large blocks whose sections are counted here."""
    monkeypatch.setattr(artifacts, "SHARD_SPREAD", False)
    n, h, w, c, k, s, p, _, full = FLOAT32[case]
    x, tx, config = _float32_input(case, device)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    plan = make_plan(tx, geo, config, plan=threads, out_dtype=out_dtype)
    assert plan.carry
    assert plan.block_tiles <= dest_tiles(config) // (1 + artifacts.CARRY_SECTION_ELEMS)
    if full and threads == (1, 1, 1):
        assert plan.block_tiles == 2, plan.block_tiles
    got = ttnn.to_torch(_dispatch(tx, geo, config, dtype=out_dtype, _thread_plan=threads))
    _check(got, _expected_as(x, out_dtype, n, h, w, c, k, s, p))


def test_float32_rounds_to_nearest_bfloat16(device):
    """A float32 input with the default bfloat16 result gives each maximum rounded once to the nearest
    bfloat16 by the packer, not truncated: inputs whose low 16 bits are above half an ulp round up."""
    n, h, w, c, k, s, p = 1, 8, 8, 32, (3, 3), (2, 2), (1, 1)
    torch.manual_seed(19)
    x = torch.randn(1, 1, n * h * w, c, dtype=torch.float32)
    x = (x.view(torch.int32) | 0xC000).view(torch.float32)  # every value above the bf16 midpoint: truncation differs
    tx = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1])).float()
    assert got.dtype == torch.float32
    expected = _expected_as(x, ttnn.bfloat16, n, h, w, c, k, s, p)
    truncated = (_reference(x, n, h, w, c, k, s, p, (1, 1)).float().view(torch.int32) & ~0xFFFF).view(torch.float32)
    _check(got, expected)
    assert not torch.equal(got.reshape(truncated.shape), truncated)


def test_float32_after_another_program_and_before_tt_metal(device):
    """One device session: a tt-metal program, the float32 op (three rings: window, carry, pooled), then tt-metal
    programs on its result, and the op again."""
    n, h, w, c, k, s, p = 1, 16, 16, 32, (3, 3), (1, 1), (1, 1)
    x, tx, _ = _float32_input("k3_dram_rm", device)
    a = ttnn.from_torch(torch.ones(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn.to_layout(a, ttnn.TILE_LAYOUT)
    out = max_pool2d(tx, n, h, w, c, list(k), list(s), list(p), [1, 1], dtype=ttnn.float32)
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    expected = _expected_as(x, ttnn.float32, n, h, w, c, k, s, p)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    _check(ttnn.to_torch(max_pool2d(tx, n, h, w, c, k, s, p, (1, 1), dtype=ttnn.float32)), expected)


# 16. The halo of a sharded input.
HALO_CASES = {
    # 850 positions in two height shards of 425 sticks: the shard boundary falls inside an image row (W = 50).
    "odd_rows_height2": dict(
        n=1, h=17, w=50, c=32, k=(3, 3), s=(2, 2), p=(1, 1), shard=[425, 32], cores=2, layouts=["rm"]
    ),
    # 7 x 7 windows over shards of four image rows: halos of several rows, above and below (middle shards: both).
    "k7_height4": dict(
        n=1, h=16, w=8, c=64, k=(7, 7), s=(2, 2), p=(3, 3), shard=[32, 64], cores=4, layouts=["rm", "tile"]
    ),
    # A NEO's block inside one output row (W_out = 32 > its positions): the box covers part of each row.
    "wide_rows_height4": dict(
        n=1, h=8, w=64, c=32, k=(3, 3), s=(2, 2), p=(1, 1), shard=[128, 32], cores=4, layouts=["rm", "tile"]
    ),
    # Two images, stride 1: the halo crosses no image boundary but a shard boundary at an image edge.
    "batched_height2": dict(
        n=2, h=8, w=8, c=64, k=(3, 3), s=(1, 1), p=(1, 1), shard=[64, 64], cores=2, layouts=["rm", "tile"]
    ),
    # Block shards: a row-shard neighbour and a channel group of the page.
    "resnet_block2x2": dict(
        n=1, h=32, w=32, c=64, k=(3, 3), s=(2, 2), p=(1, 1), shard=[512, 32], cores=(2, 2), layouts=["rm", "tile"]
    ),
}
HALO_KNOBS = {
    "default": {},
    "overlap": {"HALO_OVERLAP": True},
    "per_page": {"STAGE_RUNS": False, "HALO_OVERLAP": True},
}


@pytest.mark.parametrize("knobs", list(HALO_KNOBS))
@pytest.mark.parametrize("case", list(HALO_CASES))
def test_halo_stage_in(device, monkeypatch, case, knobs):
    for name, value in HALO_KNOBS[knobs].items():
        monkeypatch.setattr(artifacts, name, value)
    g = HALO_CASES[case]
    n, h, w, c, k, s, p = g["n"], g["h"], g["w"], g["c"], g["k"], g["s"], g["p"]
    x = _images(n, h, w, c, seed=11)
    if isinstance(g["cores"], tuple):
        mem = _block_sharded(g["shard"], *g["cores"])
    else:
        mem = _sharded(g["shard"], g["cores"], ttnn.ShardStrategy.HEIGHT, device)
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    expected = _expected(x, n, h, w, c, k, s, p)
    for layout in g["layouts"]:
        layout_value = {"rm": ttnn.ROW_MAJOR_LAYOUT, "tile": ttnn.TILE_LAYOUT}[layout]
        tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout_value, device=device, memory_config=mem)
        plan = make_plan(tx, geo, default_compute_kernel_config())
        assert plan.stage_run_rows == (g["shard"][0] if layout == "rm" and knobs != "per_page" else 0)
        out = _dispatch(tx, geo, default_compute_kernel_config())
        _check(ttnn.to_torch(out), expected)
        # A program of tt-metal's own on the result, in the same session: the stage-in's transaction id is handed back.
        after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
        _check(ttnn.to_torch(ttnn.from_device(after)), expected)


# 17. The untilize band. name -> (n, h, w, c, k, s, p, d, memory config builder, input scale).
UNTILIZE = {
    "height2_c64": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), _height([512, 64], 2), 1.0),
    "height1_c64": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), _height([1024, 64], 1), 1.0),
    "height2_c128": (1, 32, 32, 128, (3, 3), (2, 2), (1, 1), (1, 1), _height([512, 128], 2), 1.0),
    "block2x2_c64": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), _blocks([512, 32], 2, 2), 1.0),
    "width2_yolo": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), (1, 1), _width([64, 32], 2), 1.0),
    "height4_dilated_negative": (1, 32, 32, 64, (3, 3), (1, 1), (1, 1), (2, 2), _height([256, 64], 4), -1.0),
}


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(UNTILIZE))
def test_untilize_band(device, monkeypatch, case, threads):
    n, h, w, c, k, s, p, d, mem, scale = UNTILIZE[case]
    torch.manual_seed(0)
    if scale < 0:  # values in (-1, 0]: a padded position must never win
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem(device))
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    monkeypatch.setattr(artifacts, "VERTICAL_FIRST", False)  # the untilize band itself, not the vertical-first fold
    plan = make_plan(tx, geo, config, plan=threads)
    assert (
        plan.untilize_tiles == -(-plan.core_channels // 32) and not plan.vfirst
    ), "the call must take the untilize band"
    expected = _expected(x, n, h, w, c, k, s, p, d)
    out = _dispatch(tx, geo, config, _thread_plan=threads)
    _check(ttnn.to_torch(out), expected)
    # Programs of tt-metal's own on the result, in the same session.
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    monkeypatch.setattr(artifacts, "UNTILIZE_TILES", False)  # the face-row gather of the same call
    assert make_plan(tx, geo, config, plan=threads).untilize_tiles == 0
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# 18. Gather runs (knob GATHER_RUNS): with stride 1 along W, one read per run of in-image sticks of an output row, a
# clamped element read alone. name -> (n, h, w, c, k, s, p, d, layout, memory config builder, input scale).
RUNS = {
    # YOLOv8's SPPF call width-sharded as the model passes it: every source resident, runs of 6 to 8 sticks.
    "width2_yolo_rm": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), (1, 1), RM, _width([64, 32], 2), 1.0),
    "width2_yolo_tile": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), (1, 1), TILE, _width([64, 32], 2), 1.0),
    # Shard boundaries inside an image row (192 positions in shards of 64, W = 12): a run splits where the resident
    # shard meets the staged halo; TILE: where a tile-row ends.
    "height3_halo_rm": (1, 16, 12, 64, (3, 3), (1, 1), (1, 1), (1, 1), RM, _height([64, 64], 3), 1.0),
    "height3_halo_tile": (1, 16, 12, 64, (3, 3), (1, 1), (1, 1), (1, 1), TILE, _height([64, 64], 3), 1.0),
    # Dilated, two images, values in (-1, 0]: a clamped element must stay a real element of its window.
    "batched_dilated_negative_rm": (2, 16, 8, 32, (3, 5), (2, 1), (1, 2), (2, 2), RM, _height([64, 32], 4), -1.0),
    "batched_dilated_negative_tile": (2, 16, 8, 32, (3, 5), (2, 1), (1, 2), (2, 2), TILE, _height([64, 32], 4), -1.0),
    # Block shards: a channel group of the page (the resident stride is the shard's page, the entry stick's width).
    "block2x2_rm": (1, 16, 16, 64, (3, 3), (1, 1), (1, 1), (1, 1), RM, _blocks([128, 32], 2, 2), 1.0),
}


@pytest.mark.parametrize("threads", [(1, 1, 1), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(RUNS))
def test_gather_runs(device, monkeypatch, case, threads):
    n, h, w, c, k, s, p, d, layout, mem, scale = RUNS[case]
    torch.manual_seed(3)
    if scale < 0:
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=3)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem(device))
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    assert artifacts.gather_runs(make_plan(tx, geo, config, plan=threads)), "the call must gather runs"
    expected = _expected(x, n, h, w, c, k, s, p, d)
    out = _dispatch(tx, geo, config, _thread_plan=threads)
    _check(ttnn.to_torch(out), expected)
    # A program of tt-metal's own on the result, in the same session.
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    monkeypatch.setattr(artifacts, "GATHER_RUNS", False)  # one read per stick, the same call
    assert not artifacts.gather_runs(make_plan(tx, geo, config, plan=threads))
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# 19. The shard spread (knob SHARD_SPREAD). name -> (n, h, w, c, k, s, p, d, ceil_mode, layout, shard rows, shard cores,
# input scale).
SPREAD = {
    # ResNet-50's one-shard call, both layouts: one cluster's shard dealt to 4 (TILE) or 32 (RM) clusters.
    "resnet_one_shard_tile": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), False, TILE, 1024, 1, 1.0),
    "resnet_one_shard_rm": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), False, RM, 1024, 1, 1.0),
    # Its 128-channel call on two shards: four tile columns a tile-row.
    "resnet_two_shards_c128_tile": (1, 32, 32, 128, (3, 3), (2, 2), (1, 1), (1, 1), False, TILE, 512, 2, 1.0),
    # 16,384 positions on one shard: a helper takes whole rounds of whole entries (two rounds per NEO).
    "many_positions_rm": (1, 256, 64, 32, (3, 3), (1, 1), (1, 1), (1, 1), False, RM, 16384, 1, 1.0),
    # 225 output positions over two shards (113 and 112): the last shard's helpers get fewer.
    "uneven_shards_rm": (1, 17, 50, 32, (3, 3), (2, 2), (1, 1), (1, 1), False, RM, 425, 2, 1.0),
    # Two images, C = 100 (row-major pages of 200 B), a window never reaching across images.
    "batched_c100_rm": (2, 16, 16, 100, (3, 3), (2, 2), (1, 1), (1, 1), False, RM, 256, 2, 1.0),
    # Dilation and ceil_mode on four shards, values in (-1, 0]: a clamped element stays inside its window. (With 16
    # positions a shard, 2 x 16 x 8, the helpers would stage several times the shard: no spread, by the read factor.)
    "dilated_ceil_negative_tile": (2, 32, 16, 32, (3, 5), (2, 1), (1, 2), (2, 2), True, TILE, 256, 4, -1.0),
}


@pytest.mark.parametrize("threads", [(1, 1, 1), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(SPREAD))
def test_shard_spread(device, monkeypatch, case, threads):
    n, h, w, c, k, s, p, d, ceil_mode, layout, rows, cores, scale = SPREAD[case]
    torch.manual_seed(5)
    if scale < 0:
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=5)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=_sharded([rows, c], cores, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d, ceil_mode)
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config, plan=threads)
    assert len(plan.cores) > cores, "the call must spread its shards over helper clusters"
    assert sum(cp.num_positions for cp in plan.cores) == geo.positions
    expected = _reference(x, n, h, w, c, k, s, p, d, ceil_mode).to(torch.bfloat16).float()
    out = _dispatch(tx, geo, config, _thread_plan=threads)
    # The result is on the input's cores, whatever clusters pooled it.
    assert out.memory_config().shard_spec.grid == tx.memory_config().shard_spec.grid
    _check(ttnn.to_torch(out), expected)
    # A program of tt-metal's own on the result, in the same session.
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    monkeypatch.setattr(artifacts, "SHARD_SPREAD", False)  # the shard's cluster alone, the same call
    assert len(make_plan(tx, geo, config, plan=threads).cores) == cores
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# 20. The vertical-first fold (regime `vertical_first`, knob VERTICAL_FIRST): a bfloat16 TILE input whose image rows
# start at multiples of 16 positions. Each output row's kh input rows are read as whole or half-shifted tiles, folded in
# DEST and untilized from there into V rows, and the kw elements of each position are then gathered from the V rows
# (element b from element b + sw's entry, shifted, where the stride allows). Two-shard grids on the whole part also
# spread (`shard_spread`). name -> (n, h, w, c, k, s, p, d, shard rows, shards, input scale).
VFIRST = {
    # ResNet-50's op-test call on two shards
    "height2_c64": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), 512, 2, 1.0),
    "height2_c128": (1, 32, 32, 128, (3, 3), (2, 2), (1, 1), (1, 1), 512, 2, 1.0),  # two DEST column blocks a slot
    # all-negative values; half-full slots
    "batched_w16_negative": (2, 16, 16, 32, (3, 3), (2, 2), (1, 1), (1, 1), 256, 2, -1.0),
    "k5s1": (1, 32, 32, 64, (5, 5), (1, 1), (2, 2), (1, 1), 512, 2, 1.0),  # shifted reads with sw = 1
    "dilated_w48": (1, 16, 48, 64, (3, 3), (1, 1), (1, 1), (2, 2), 384, 2, 1.0),  # rows starting mid-tile
}


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(VFIRST))
def test_vertical_first(device, monkeypatch, case, threads):
    n, h, w, c, k, s, p, d, rows, shards, scale = VFIRST[case]
    monkeypatch.setattr(artifacts, "VFIRST_STRIDED_H", False)  # the horizontal gather; strided_h is test 22's
    torch.manual_seed(7)
    if scale < 0:  # values in (-1, 0]: a padded position must never win
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=7)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([rows, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    assert make_plan(tx, geo, config, plan=threads).vfirst, "the call must take the vertical-first fold"
    expected = _expected(x, n, h, w, c, k, s, p, d)
    out = _dispatch(tx, geo, config, _thread_plan=threads)
    _check(ttnn.to_torch(out), expected)
    # A program of tt-metal's own on the result, in the same session.
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    monkeypatch.setattr(artifacts, "VERTICAL_FIRST", False)  # the untilize band of the same call
    assert not make_plan(tx, geo, config, plan=threads).vfirst
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# 22. The strided horizontal pass (regime `strided_h`, knob VFIRST_STRIDED_H), on a vertical-first plan whose predicate
# holds (C a multiple of 32, every cluster's range starting on an output row, the left padding within the guard slot, no
# output column reaching past the image row on the right): the NEO packs each V row into a frame of its own ring
# cb_vrows (a -inf guard slot first) and unpacks the kw horizontal operands of 32 output columns at a time straight from
# the frame with a strided tilize unpack; the reader gathers nothing, the writer drains an output row a block.
# All-negative inputs (the guard slot and the padded rows must never win), one and two tile groups an output row (W_out
# 16 and 56, the last group folding only its real rows, test 23), 32 / 64 / 128 channels, more V rows per NEO than
# frames, one shard spread over helper clusters (each its own output rows). The same call then on vertical-first's
# gather.
# name -> (n, h, w, c, k, s, p, d, shards, input scale).
STRIDED_H = {
    "stem_b4_negative": (4, 112, 112, 64, (3, 3), (2, 2), (1, 1), (1, 1), 32, -1.0),  # ResNet-50's stem pool, 4 images
    "w32_c32_negative": (2, 32, 32, 32, (3, 3), (2, 2), (1, 1), (1, 1), 4, -1.0),
    "w32_c128": (2, 32, 32, 128, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0),  # two DEST column blocks a slot
    "w64_c64_one_shard": (1, 64, 64, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0),  # shard spread
    # C = 96: the packed row's stick pitch (192 bytes) is not the power-of-two entry stick (256); W_out 16 and 48.
    "w32_c96_negative": (2, 32, 32, 96, (3, 3), (2, 2), (1, 1), (1, 1), 2, -1.0),
    "w96_c96": (2, 96, 96, 96, (3, 3), (2, 2), (1, 1), (1, 1), 32, 1.0),
}


@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), THREAD_PLAN], ids=lambda t: "R%dC%dW%d" % t)
@pytest.mark.parametrize("case", list(STRIDED_H))
def test_strided_h(device, monkeypatch, case, threads):
    n, h, w, c, k, s, p, d, shards, scale = STRIDED_H[case]
    torch.manual_seed(5)
    if scale < 0:  # values in (-1, 0]
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=5)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    plan = make_plan(tx, geo, config, plan=threads)
    assert plan.vfirst and plan.vsh, "the call must take the strided horizontal pass"
    expected = _expected(x, n, h, w, c, k, s, p, d)
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)
    monkeypatch.setattr(artifacts, "VFIRST_STRIDED_H", False)  # vertical-first's horizontal gather, the same call
    plan = make_plan(tx, geo, config, plan=threads)
    assert plan.vfirst and not plan.vsh
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# What the predicate refuses: cluster ranges starting mid-row (24 shards of 64 rows of a 32 x 48 image, W_out = 24), and
# an output column whose window reaches past the image row on the right (5 x 5, stride 1, padding 2). Neither takes
# strided_h; pinned there, the plan raises ValueError naming the predicate.
STRIDED_H_REFUSED = {
    "ranges_mid_row": (1, 32, 48, 64, (3, 3), (2, 2), (1, 1), 24),
    "right_overreach": (1, 32, 32, 64, (5, 5), (1, 1), (2, 2), 2),
}


@pytest.mark.parametrize("case", list(STRIDED_H_REFUSED))
def test_strided_h_refused(device, expect_error, case):
    n, h, w, c, k, s, p, shards = STRIDED_H_REFUSED[case]
    x = _images(n, h, w, c, seed=3)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    assert not make_plan(tx, geo, default_compute_kernel_config()).vsh
    assert "strided-h" not in artifacts.split_name(op_module.plan_of_call(tx, n, h, w, c, k, s, p, (1, 1)))
    with expect_error(ValueError, "strided-h"):
        op_module.plan_of_call(tx, n, h, w, c, k, s, p, (1, 1), split="fold-band+vertical-first+strided-h")
    _check(ttnn.to_torch(_dispatch(tx, geo, default_compute_kernel_config())), _expected(x, n, h, w, c, k, s, p))


# 23. V-row reuse and real-row folds (knobs VROW_REUSE, VREUSE_MIN_EXTRA_ROWS, VFIRST_REAL_ROW_FOLDS) on strided_h.
# Consecutive V rows share window rows where sh < kh (the lag (kh - 1) // sh V rows back), so the reader copies each
# window row of a NEO's V rows once into cb_input_tiles and the V fold of a V row takes its rows from the last lag + 1 V
# rows' batches; a NEO with at most lag + 2 - VREUSE_MIN_EXTRA_ROWS V rows keeps the per-slot feed. A fold covers only a
# tile's real rows (two SFPU iterations a band of four rows): the last V slot of an image row (W 112: 16 rows) and the
# last tile group of an output row (W_out 30, 31, 16, 8). Every call runs with strided_h pinned through PINNED: the op's
# own pick for these resident height shards is vrow_in_place (test 24), which reads its operands in place and has no
# reuse ring. Lags 1 and 2, the bottom row clamped (H 33), V rows across images and padded rows, no padding, C 96. Each
# call bit-exact with the feed and folds as selected, with whole-tile folds, and (where reuse is on) with the per-slot
# feed. A reuse ring that does not fit keeps strided_h on the per-slot feed.
# name -> (n, h, w, c, k, s, p, d, shards, input scale, pinned split).
_VSH = "fold-band+vertical-first+strided-h"
VREUSE = {
    "stem_b4": (4, 112, 112, 64, (3, 3), (2, 2), (1, 1), (1, 1), 32, -1.0, _VSH),
    "s1_pad_tb_lag2": (2, 16, 32, 64, (3, 3), (1, 1), (1, 1, 0, 0), (1, 1), 1, 1.0, _VSH),
    "k5_s2_lag2": (1, 64, 64, 64, (5, 5), (2, 2), (2, 2, 2, 0), (1, 1), 1, 1.0, _VSH),
    "k2_s1_negative": (1, 32, 32, 64, (2, 2), (1, 1), (0, 0), (1, 1), 1, -1.0, _VSH),
    "odd_h_bottom_clamp": (2, 33, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), 2, -1.0, _VSH),
    "cross_images_pad_rows": (3, 20, 16, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0, _VSH),
    "stem_b2_c96": (2, 112, 112, 96, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0, _VSH),
    # lag 4: the reuse ring (5 V rows of batches, 800 tiles) is past RING_MAX_BYTES where the per-slot feed's (320) is
    # not, so strided_h keeps the per-slot feed (Plan.vreuse_refused) instead of leaving the regime.
    "k5_s1_ring_refused": (1, 112, 112, 64, (5, 5), (1, 1), (0, 0), (1, 1), 4, 1.0, _VSH),
}
VREUSE_RUNS = [
    (
        "stem_b4",
        THREAD_PLAN,
        False,
    ),  # 2 V rows a NEO, lag 1: too few for the reuse (VREUSE_MIN_EXTRA_ROWS), the per-slot feed
    ("stem_b4", (2, 2, 2), True),  # 4 V rows a NEO
    ("s1_pad_tb_lag2", THREAD_PLAN, True),
    ("k5_s2_lag2", THREAD_PLAN, True),
    ("k2_s1_negative", (2, 2, 2), True),
    ("odd_h_bottom_clamp", (1, 1, 1), True),
    ("cross_images_pad_rows", THREAD_PLAN, True),
    ("stem_b2_c96", THREAD_PLAN, True),
    ("k5_s1_ring_refused", THREAD_PLAN, False),
]


@pytest.mark.parametrize(
    "case,threads,reuse", VREUSE_RUNS, ids=["%s-R%dC%dW%d" % ((r[0],) + tuple(r[1])) for r in VREUSE_RUNS]
)
def test_vrow_reuse(device, monkeypatch, case, threads, reuse):
    n, h, w, c, k, s, p, d, shards, scale, split = VREUSE[case]
    monkeypatch.setattr(op_module, "PINNED", split)
    torch.manual_seed(9)
    if scale < 0:  # values in (-1, 0]: the guard slot and the padded rows must never win
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=9)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    plan = plan_of(tx, geo, config, _thread_plan=threads)
    assert plan.vsh, "the call must take the strided horizontal pass"
    assert artifacts.vrow_reuse(plan) == reuse
    assert plan.vreuse_refused == case.endswith("ring_refused")
    expected = _expected(x, n, h, w, c, k, s, p, d)
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)
    monkeypatch.setattr(artifacts, "VFIRST_REAL_ROW_FOLDS", False)  # whole-tile folds, the same call
    _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)
    if reuse:
        monkeypatch.setattr(artifacts, "VROW_REUSE", False)  # the per-slot feed, the same call
        assert not artifacts.vrow_reuse(plan_of(tx, geo, config, _thread_plan=threads))
        _check(ttnn.to_torch(_dispatch(tx, geo, config, _thread_plan=threads)), expected)


# 21. Writer runs (knob WRITER_RUNS): a sharded result's consecutive positions of one pooled entry inside one shard are
# found with one accessor lookup and written in one write where the entry's stick pitch is the result's page
# (else a write per stick from the run's base). Shard boundaries inside an entry, an interleaved input's own split over
# many clusters, column tiles writing other cores' shards, and a page narrower than the entry stick (C = 96).
# name -> (n, h, w, c, k, s, p, layout, memory config builder).
WRITER_RUNS_CASES = {
    "rm_height3_boundary": (1, 16, 12, 64, (3, 3), (1, 1), (1, 1), RM, _height([64, 64], 3)),
    "tile_c96_stride_mode": (2, 32, 32, 96, (3, 3), (2, 2), (1, 1), TILE, _height([1024, 96], 2)),
    "rm_l1_interleaved_column_tiles": (1, 20, 20, 32, (5, 5), (1, 1), (2, 2), RM, lambda device: ttnn.L1_MEMORY_CONFIG),
    "rm_block2x2": (1, 16, 16, 64, (3, 3), (1, 1), (1, 1), RM, _blocks([128, 32], 2, 2)),
}


@pytest.mark.parametrize("case", list(WRITER_RUNS_CASES))
def test_writer_runs(device, monkeypatch, case):
    n, h, w, c, k, s, p, layout, mem = WRITER_RUNS_CASES[case]
    x = _images(n, h, w, c, seed=11)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem(device))
    geo = geometry(n, h, w, c, k, s, p, (1, 1))
    config = default_compute_kernel_config()
    assert make_plan(tx, geo, config).out_run_rows() > 1, "the call must write runs"
    expected = _expected(x, n, h, w, c, k, s, p)
    out = _dispatch(tx, geo, config)
    _check(ttnn.to_torch(out), expected)
    after = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(ttnn.from_device(after)), expected)
    monkeypatch.setattr(artifacts, "WRITER_RUNS", False)  # a lookup and a write per stick, the same call
    assert make_plan(tx, geo, config).out_run_rows() == 1
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


# 24. V operands in place (regime `vrow_in_place`, knobs VROW_IN_PLACE and VIP_ROTATE). With nothing pinned the op takes
# it on a resident height shard whose NEO ranges start on output rows (the strided_h predicate); each call runs with it
# pinned, then without the rotation, then with strided_h pinned (its own feed), the same result.
# name -> (n, h, w, c, k, s, p, d, height shards, input scale).
_VIP = "fold-band+vertical-first+strided-h+vrow-in-place"
VIP_CASES = {
    "stem_b2_negative": (2, 112, 112, 64, (3, 3), (2, 2), (1, 1), (1, 1), 4, -1.0),
    "w32_c32": (2, 32, 32, 32, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0),
    "w32_c128_negative": (2, 32, 32, 128, (3, 3), (2, 2), (1, 1), (1, 1), 4, -1.0),
    "stem_b2_c96": (2, 112, 112, 96, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0),
    "w64_one_shard": (1, 64, 64, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0),
    "cross_images_pad_rows": (3, 20, 16, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0),
    "odd_h_bottom_clamp": (2, 33, 32, 64, (3, 3), (2, 2), (1, 1), (1, 1), 2, -1.0),
    "s1_pad_tb_lag2": (2, 16, 32, 64, (3, 3), (1, 1), (1, 1, 0, 0), (1, 1), 1, 1.0),
    "k5_s2_lag2": (1, 64, 64, 64, (5, 5), (2, 2), (2, 2, 2, 0), (1, 1), 1, 1.0),
    "k2_s1_negative": (1, 32, 32, 64, (2, 2), (1, 1), (0, 0), (1, 1), 1, -1.0),
}


@pytest.mark.parametrize("case", list(VIP_CASES))
def test_vrow_in_place(device, monkeypatch, case):
    n, h, w, c, k, s, p, d, shards, scale = VIP_CASES[case]
    torch.manual_seed(13)
    if scale < 0:  # values in (-1, 0]: the guard slot and the padded rows must never win
        x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    else:
        x = _images(n, h, w, c, seed=13)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    expected = _expected(x, n, h, w, c, k, s, p, d)
    monkeypatch.setattr(op_module, "PINNED", _VIP)
    plan = plan_of(tx, geo, config)
    assert split_name(plan) == _VIP and artifacts.vrow_in_place(plan) and not artifacts.vrow_reuse(plan)
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)
    monkeypatch.setattr(artifacts, "VIP_ROTATE", False)  # every NEO starts on its first round, the same call
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)
    monkeypatch.setattr(op_module, "PINNED", _VSH)  # strided_h's own feed, the same call
    plan = plan_of(tx, geo, config)
    assert plan.vsh and not artifacts.vrow_in_place(plan)
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


# 24b. Two calls in one device session. The SFPU thread's DEST bank offset is the firmware's thread_local and outlives
# the program: a call whose NEO runs an odd number of DEST sections (here 21: 7 V rows of 2 slots + 1 tile group) leaves
# TRISC3 on bank 1, and the next call dies with `dest_row_bank: row=512` unless st_sfpu_init_ zeroes the offset.
@pytest.mark.parametrize("case", ["w64_h56_c32_odd_sections", "k2_s1_negative"])
def test_vrow_in_place_second_call(device, monkeypatch, case):
    cases = {**VIP_CASES, "w64_h56_c32_odd_sections": (1, 56, 64, 32, (3, 3), (2, 2), (1, 1), (1, 1), 1, -1.0)}
    n, h, w, c, k, s, p, d, shards, scale = cases[case]
    torch.manual_seed(13)
    x = (-torch.rand(1, 1, n * h * w, c)).to(torch.bfloat16)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    expected = _expected(x, n, h, w, c, k, s, p, d)
    monkeypatch.setattr(op_module, "PINNED", _VIP)
    assert split_name(plan_of(tx, geo, config)) == _VIP
    for _ in range(2):
        _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


# 25. The folds on the NEO's SFPU thread (knob SFPU_THREAD, kernels/sfpu_thread.h). Under vrow_in_place, with a window
# of 2..4 and a half-sync DEST, TRISC3 folds DEST section n while the FPU copies section n + 1; each call runs with it
# and then with SFPU_THREAD False (the folds on the math thread), the same exact result. "f16": a 16-bit DEST, where the
# SFPU thread flips its section base; "full": full-sync DEST, and 5x5, where the two threads do not share the fold. No
# window ring is bound under vrow_in_place (binds_window_ring) either way.
SFPU_THREAD_CASES = ("stem_b2_negative", "w32_c32", "w32_c128_negative", "k2_s1_negative", "k5_s2_lag2")


@pytest.mark.parametrize("dest", ["f32", "f16", "full"])
@pytest.mark.parametrize("case", SFPU_THREAD_CASES)
def test_sfpu_thread(device, monkeypatch, case, dest):
    n, h, w, c, k, s, p, d, shards, scale = VIP_CASES[case]
    torch.manual_seed(17)
    x = torch.randn(1, 1, n * h * w, c, dtype=torch.float32)
    if scale < 0:  # values below 0: the guard slot and the padded rows must never win
        x = -x.abs()
    x = x.to(torch.bfloat16)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    geo = geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    config.fp32_dest_acc_en = dest != "f16"
    config.dst_full_sync_en = dest == "full"
    expected = _expected(x, n, h, w, c, k, s, p, d)
    monkeypatch.setattr(op_module, "PINNED", _VIP)
    plan = plan_of(tx, geo, config)
    assert artifacts.vrow_in_place(plan) and not artifacts.binds_window_ring(plan)
    takes = dest != "full" and 2 <= min(k) and max(k) <= 4
    assert (artifacts.sfpu_thread_block_tiles(plan, config) > 0) == takes
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)
    monkeypatch.setattr(artifacts, "SFPU_THREAD", False)  # the folds on the math thread, the same call
    assert artifacts.sfpu_thread_block_tiles(plan, config) == 0
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


def test_vrow_in_place_own_pick(device, expect_error):
    """With nothing pinned the op takes vrow_in_place on ResNet-50's stem call at batch 4 height-sharded over the whole
    part (7 output rows a shard); on 24 shards of a 32 x 48 image (ranges that start mid-row) it does not, and pinned
    there it raises naming the predicate."""

    grid = device.compute_with_storage_grid_size()
    if grid.x * grid.y != 32:
        pytest.skip("made on the whole part")
    k, s, p, d = (3, 3), (2, 2), (1, 1), (1, 1)
    x = _images(4, 112, 112, 64, seed=3)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([4 * 112 * 112 // 32, 64], 32, ttnn.ShardStrategy.HEIGHT, device),
    )
    assert artifacts.split_name(op_module.plan_of_call(tx, 4, 112, 112, 64, k, s, p, d)) == _PIP  # pack_in_place on it
    _check(ttnn.to_torch(max_pool2d(tx, 4, 112, 112, 64, k, s, p, d)), _expected(x, 4, 112, 112, 64, k, s, p, d))
    x = _images(1, 32, 48, 64, seed=3)
    mid = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([64, 64], 24, ttnn.ShardStrategy.HEIGHT, device),
    )
    assert "strided-h" not in artifacts.split_name(op_module.plan_of_call(mid, 1, 32, 48, 64, k, s, p, d))
    with expect_error(ValueError, "strided-h needs"):
        op_module.plan_of_call(mid, 1, 32, 48, 64, k, s, p, d, split=_VIP)


# 26. (a) No ring on the compute kernel's unpack and math threads under vrow_in_place: the V-row frames in a scratchpad
# the compute kernel owns (semaphore vrows_full), the NEO's halo in an L1 buffer the host allocates per call, published
# by an epoch flag the reader writes and the unpacker polls and clears. (b) Regime pack_in_place: where every engaged
# cluster's whole output rows lie in a shard of the result on its own core, the NEO's packer writes them there and the
# program has no pooled ring and no writer; refused (the writer keeps the call) where W_out < 32 is not a multiple of
# 32, or the result's shards are on other cores. Each call runs with its own pin and with the split without
# pack_in_place, the same exact result.
# name -> (n, h, w, c, k, s, p, d, height shards, input scale, pack_in_place taken).
_PIP = _VIP + "+pack-in-place"
PIP_CASES = {
    "stem_b2_negative": (2, 112, 112, 64, (3, 3), (2, 2), (1, 1), (1, 1), 4, -1.0, True),  # W_out 56: shifted group
    "stem_b2_c96": (2, 112, 112, 96, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0, True),
    "stem_b1_c32_negative": (1, 112, 112, 32, (3, 3), (2, 2), (1, 1), (1, 1), 4, -1.0, True),
    "w80_wout40_c128": (1, 80, 80, 128, (3, 3), (2, 2), (1, 1), (1, 1), 2, 1.0, True),  # 24 columns packed over
    "w144_wout72_3groups": (1, 144, 144, 64, (3, 3), (2, 2), (1, 1), (1, 1), 4, 1.0, True),
    "w64_wout32_one_shard": (1, 64, 64, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0, True),  # no shift
    "k5_s2_wout31": (1, 64, 64, 64, (5, 5), (2, 2), (2, 2, 2, 0), (1, 1), 1, 1.0, False),
    "cross_images_pad_rows": (3, 20, 16, 64, (3, 3), (2, 2), (1, 1), (1, 1), 1, 1.0, False),  # W_out 8
}


def _pip_input(device, case, seed=19):
    n, h, w, c, k, s, p, d, shards, scale, _ = PIP_CASES[case]
    torch.manual_seed(seed)
    x = torch.randn(1, 1, n * h * w, c, dtype=torch.float32)
    if scale < 0:  # values below 0: the guard slot and the padded rows must never win
        x = -x.abs()
    x = x.to(torch.bfloat16)
    tx = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded([n * h * w // shards, c], shards, ttnn.ShardStrategy.HEIGHT, device),
    )
    return x, tx, geometry(n, h, w, c, k, s, p, d), _expected(x, n, h, w, c, k, s, p, d)


@pytest.mark.parametrize("case", list(PIP_CASES))
def test_pack_in_place(device, monkeypatch, expect_error, case):
    taken = PIP_CASES[case][-1]
    x, tx, geo, expected = _pip_input(device, case)
    config = default_compute_kernel_config()
    if taken:
        monkeypatch.setattr(op_module, "PINNED", _PIP)
        plan = plan_of(tx, geo, config)
        assert split_name(plan) == _PIP and artifacts.pack_in_place(plan)
        spec, _, indices, extra = artifacts.create_program_artifacts(
            tx, ttnn.allocate_tensor_on_device(output_spec(plan, ttnn.bfloat16), device), plan, config
        )
        assert [k.unique_id for k in spec.kernels] == ["reader", "compute"], "no writer"
        assert not any(r.unique_id == artifacts.RING_POOLED for r in spec.dataflow_buffers), "no pooled ring"
        _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)
    else:
        n, h, w, c, k, s, p, d = PIP_CASES[case][:8]
        with expect_error(ValueError, "pack-in-place needs"):
            op_module.plan_of_call(tx, n, h, w, c, k, s, p, d, split=_PIP)
    monkeypatch.setattr(op_module, "PINNED", _VIP)  # the writer's split, the same call
    plan = plan_of(tx, geo, config)
    assert split_name(plan) == _VIP and not artifacts.pack_in_place(plan)
    spec, _, indices, extra = artifacts.create_program_artifacts(
        tx, ttnn.allocate_tensor_on_device(output_spec(plan, ttnn.bfloat16), device), plan, config
    )
    rings = {r.unique_id for r in spec.dataflow_buffers}
    assert rings == {artifacts.RING_POOLED}, f"the compute kernel's only ring is the output's: {rings}"
    assert len(extra) == 1 and indices == {"input": 0, artifacts.HALO_BUF: 1, "output": 2}
    _check(ttnn.to_torch(_dispatch(tx, geo, config)), expected)


@pytest.mark.parametrize("masked_neo", [0, 3])
def test_pack_in_place_each_neo_packs_its_own_rows(device, monkeypatch, masked_neo):
    """With NEO t's bit of neo_mask clear its packer packs none of its rows: every other position is right and NEO t's
    stay as the result buffer held them (pack_in_place has no writer to probe)."""

    x, tx, geo, expected = _pip_input(device, "stem_b2_c96")
    config = default_compute_kernel_config()
    monkeypatch.setattr(op_module, "PINNED", _PIP)
    plan = plan_of(tx, geo, config)
    assert artifacts.pack_in_place(plan)
    C = plan.plan[1]
    pre = torch.full((1, 1, geo.positions, geo.c), SENTINEL, dtype=torch.bfloat16)
    out = ttnn.from_torch(
        pre, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=plan.output_memory
    )
    mask = ((1 << C) - 1) & ~(1 << masked_neo)
    got = ttnn.to_torch(_dispatch(tx, geo, config, output=out, neo_mask=mask)).float().reshape(geo.positions, -1)
    expected = expected.reshape(geo.positions, -1)
    masked = torch.zeros(geo.positions, dtype=torch.bool)
    for cp in plan.cores:
        lo = masked_neo * cp.neo_stride
        hi = min(lo + cp.neo_positions, cp.num_positions)
        if lo < hi:
            masked[cp.p_start + lo : cp.p_start + hi] = True
    assert masked.any(), "the masked NEO must own real positions in this call"
    assert torch.all(got[masked] == SENTINEL), "the masked NEO's positions were written by someone else"
    assert torch.equal(got[~masked], expected[~masked]), "the other NEOs' positions are wrong"


@pytest.mark.parametrize("where", ["own_cores", "other_cores"])
def test_pack_in_place_named_sharded_result(device, expect_error, where):
    """A height-sharded memory_config the caller names. On the computing cores pack_in_place takes it; on
    cores shifted by one (another core's shard) the writer keeps it; both exact, the result on the named grid."""

    grid = device.compute_with_storage_grid_size()
    n, h, w, c, k, s, p, d, shards, _, _ = PIP_CASES["stem_b2_c96"]
    x, tx, geo, expected = _pip_input(device, "stem_b2_c96")
    start = 0 if where == "own_cores" else 1
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(start, start + shards)]
    mem = ttnn.create_sharded_memory_config(
        shape=[geo.positions // shards, c],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(cc, cc) for cc in coords}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    split = _PIP if where == "own_cores" else _VIP
    assert (
        artifacts.split_name(op_module.plan_of_call(tx, n, h, w, c, k, s, p, d, memory_config=mem, split=split))
        == split
    )
    if where == "other_cores":
        with expect_error(ValueError, "pack-in-place needs"):
            op_module.plan_of_call(tx, n, h, w, c, k, s, p, d, memory_config=mem, split=_PIP)
    op_module.PINNED = split
    try:
        out = max_pool2d(tx, n, h, w, c, k, s, p, d, memory_config=mem)
    finally:
        op_module.PINNED = None
    assert out.memory_config().shard_spec.grid == mem.shard_spec.grid
    _check(ttnn.to_torch(out), expected)


def test_ringless_halo_epochs_and_canaries(device, monkeypatch):
    """The halo flag across calls: with VIP_ROTATE off the NEOs fold their halo rows first, so an unpacker that took an
    earlier call's flag for this call's would read that call's halo; three calls on different inputs (the halo buffer
    lands where the earlier one was), with and without pack_in_place, then a tt-metal program on the result. L1
    tensors allocated on the result's cores just before and after stay as they were (no pack past the shards)."""

    monkeypatch.setattr(artifacts, "VIP_ROTATE", False)
    n, h, w, c, k, s, p, d, shards, _, _ = PIP_CASES["stem_b2_negative"]
    torch.manual_seed(7)
    canary = torch.randn(1, 1, 32 * shards, c).to(torch.bfloat16)
    mem = _sharded([32, c], shards, ttnn.ShardStrategy.HEIGHT, device)
    before = ttnn.from_torch(canary, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = None
    for seed, split in ((1, _PIP), (2, _VIP), (3, _PIP)):
        x, tx, geo, expected = _pip_input(device, "stem_b2_negative", seed=seed)
        monkeypatch.setattr(op_module, "PINNED", split)
        out = max_pool2d(tx, n, h, w, c, k, s, p, d)
        _check(ttnn.to_torch(out), expected)
    after = ttnn.from_torch(canary, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = max_pool2d(tx, n, h, w, c, k, s, p, d)
    _check(ttnn.to_torch(ttnn.to_layout(out, ttnn.TILE_LAYOUT)), expected)
    assert torch.equal(ttnn.to_torch(before), canary)
    assert torch.equal(ttnn.to_torch(after), canary)


# 28. Calls run under a pinned split (PINNED), which reaches the kernels of splits the op would not pick for the call: a
# DRAM input on the direct fold and on the strided horizontal pass, with the result in L1 and written to DRAM as it is
# made, the separable fold writing to DRAM, YOLOv8l's block-sharded SPPF pool without flat_rows.
# name -> (n, h, w, c, k, s, p, layout, placement)
PINNED_CALLS = {
    "resnet_tile_dram": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, "DRAM"),
    "resnet_tile_dram_b2": (2, 32, 32, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, "DRAM"),
    "resnet_tile_height2": (1, 32, 32, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, "height2"),
    "stem_tile_height2": (1, 112, 112, 64, (3, 3), (2, 2), (1, 1), ttnn.TILE_LAYOUT, "height2"),
    "yolo_rm_dram": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, "DRAM"),
    # YOLOv8l's SPPF result as the model holds it: 8 channel groups x 4 row shards
    "yolo_rm_blocks": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), ttnn.ROW_MAJOR_LAYOUT, "block8x4"),
}
PINNED_SPLITS = [
    ("resnet_tile_dram", "fold-band"),
    ("yolo_rm_dram", "fold-band-dram-out+column-tiles+separable-fold"),
    ("resnet_tile_height2", "fold-band+shard-spread+untilized-band"),
    ("resnet_tile_dram_b2", "fold-band+vertical-first+strided-h"),
    ("resnet_tile_dram_b2", "fold-band-dram-out+vertical-first+strided-h"),
    ("resnet_tile_height2", "fold-band+vertical-first+strided-h+vrow-in-place"),
    ("stem_tile_height2", "fold-band+vertical-first+strided-h+vrow-in-place"),
    ("stem_tile_height2", "fold-band+vertical-first+strided-h+vrow-in-place+pack-in-place"),
    ("yolo_rm_blocks", "fold-band+flat-rows"),
    ("yolo_rm_blocks", "fold-band+flat-rows+neo-staged-band"),
    ("yolo_rm_blocks", "fold-band"),
]


def _pinned_input(device, case):
    n, h, w, c, k, s, p, layout, placement = PINNED_CALLS[case]
    x = _images(n, h, w, c)
    if placement == "height2":
        mem = _sharded([n * h * w // 2, c], 2, ttnn.ShardStrategy.HEIGHT, device)
    elif placement == "block8x4":
        mem = _block_sharded([n * h * w // 4, c // 8], 8, 4)
    else:
        mem = ttnn.DRAM_MEMORY_CONFIG
    return x, ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem)


@pytest.mark.parametrize("case,split", PINNED_SPLITS)
def test_pinned_call_is_exact(device, monkeypatch, case, split):
    """With `PINNED` set the op runs that split, and its result is bit-exact."""
    n, h, w, c, k, s, p = PINNED_CALLS[case][:7]
    x, tx = _pinned_input(device, case)
    monkeypatch.setattr(op_module, "PINNED", split)
    assert split_name(plan_of_call(tx, n, h, w, c, k, s, p, (1, 1))) == split
    _check(ttnn.to_torch(max_pool2d(tx, n, h, w, c, k, s, p, (1, 1))), _expected(x, n, h, w, c, k, s, p))


def test_no_such_split(device, expect_error):
    """A name that is no split (`column-band` is no regime) is refused, not ignored."""
    n, h, w, c, k, s, p = PINNED_CALLS["resnet_tile_dram"][:7]
    _, tx = _pinned_input(device, "resnet_tile_dram")
    with expect_error(ValueError, "no split"):
        plan_of_call(tx, n, h, w, c, k, s, p, (1, 1), split="fold-band+column-band")
