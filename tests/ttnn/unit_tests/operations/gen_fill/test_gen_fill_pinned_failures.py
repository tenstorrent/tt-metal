# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: the calls of ttnn's own tests that gen_fill failed (ttnn_pinned_test_failures.md).

(a)/(b) tensors with a tile smaller than 32x32, allocated between 32x32-tile guards: the fill must
        write exactly the target's pages (sized by its own tile), never a neighbour's.
(c)     an int8 input is refused with ttnn.fill's error kind and text.
(d)     L1 sharded outputs (height / width / block / ND) are filled in place by the shard cores.

Each call is replayed on gen_fill and on ttnn.fill with the same input, and the outputs are
compared. ttnn.fill is only the reference; gen_fill never calls it. The guard checks are made on
the gen_fill call alone (before ttnn.fill runs), so they pin gen_fill's writes only.
"""

import gc

import pytest
import torch
import ttnn

from ttnn.operations.gen_fill import gen_fill

TILES = [(16, 32), (32, 16), (8, 32)]


def _tdt(dtype):
    return torch.float32 if dtype == ttnn.float32 else torch.bfloat16


def _with_guards(device, shape, dtype, target_mc, guard_mc, tile_shape, target_value):
    """target between 32x32-tile guards, so a write past the target's end lands in a guard."""
    tdt = _tdt(dtype)
    guards, target = [], None
    for i in range(3):
        g = torch.full(shape, float(i + 2), dtype=tdt)
        guards.append(
            (g, ttnn.from_torch(g, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=guard_mc))
        )
        if i == 0:
            target = ttnn.from_torch(
                torch.full(shape, target_value, dtype=tdt),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=target_mc,
                tile=ttnn.Tile(tile_shape),
            )
    return target, guards


def _check_guards(guards):
    for g, tg in guards:
        assert torch.equal(ttnn.to_torch(tg), g), "a neighboring tensor was overwritten"


def _replay_stock(device, shape, dtype, mc, tile_shape, value, start):
    ref = ttnn.from_torch(
        torch.full(shape, start, dtype=_tdt(dtype)),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
        tile=ttnn.Tile(tile_shape),
    )
    return ttnn.to_torch(ttnn.fill(ref, value, output_tensor=ref))


@pytest.mark.parametrize("tile_shape", TILES, ids=lambda s: f"tile_{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("value", [0.0, 7.0])
def test_non_default_tile_keeps_neighbors(device, tile_shape, dtype, mc, value):
    """(a), and (b) for the fill call zeros_like(t, optional_tensor=t) stands for (value 0.0)."""
    shape = (1, 1, 64, 256)
    target, guards = _with_guards(device, shape, dtype, mc, mc, tile_shape, -1.0)

    out = gen_fill(target, value, output_tensor=target)

    assert out.tile.tile_shape == list(tile_shape)
    got = ttnn.to_torch(out)
    assert torch.equal(got, torch.full(shape, value, dtype=_tdt(dtype)))
    _check_guards(guards)
    assert torch.equal(got, _replay_stock(device, shape, dtype, mc, tile_shape, value, -1.0))


@pytest.mark.parametrize("tile_shape", TILES, ids=lambda s: f"tile_{s[0]}x{s[1]}")
@pytest.mark.parametrize("mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_zero_fill_non_default_tile_keeps_neighbors(device, tile_shape, mc):
    """(b): the (1, 1, 96, 128) zero fill of test_zeros_like_non_default_tile_keeps_neighbors."""
    shape = (1, 1, 96, 128)
    target, guards = _with_guards(device, shape, ttnn.bfloat16, mc, mc, tile_shape, 5.0)

    gen_fill(target, 0.0, output_tensor=target)

    assert torch.equal(ttnn.to_torch(target), torch.zeros(shape, dtype=torch.bfloat16))
    _check_guards(guards)


def test_int8_refused_with_stock_text(device, expect_error):
    """(c): test_unary_rejects_int8_input expects RuntimeError matching this text."""
    t = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.int8), dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "does not support integer input dtype"):
        gen_fill(t, 7)
    with expect_error(RuntimeError, "does not support integer input dtype"):
        ttnn.fill(t, 7)


def _shard_grid(num_cores):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})


def _height_sharded(num_cores, shard_height, width):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_shard_grid(num_cores), [shard_height, width], ttnn.ShardOrientation.ROW_MAJOR),
    )


@pytest.mark.parametrize("tile_shape", TILES, ids=lambda s: f"tile_{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_height_sharded_non_default_tile_keeps_neighbors(device, tile_shape, dtype):
    """(d): test_fill_non_default_tile_height_sharded_keeps_neighbors."""
    shape = (1, 1, 64, 256)
    shard_height = max(tile_shape[0], 16)
    target_mc = _height_sharded(shape[2] // shard_height, shard_height, shape[3])
    target, guards = _with_guards(device, shape, dtype, target_mc, _height_sharded(2, 32, shape[3]), tile_shape, -1.0)

    out = gen_fill(target, 7.0, output_tensor=target)

    assert out.is_sharded()
    assert out.tile.tile_shape == list(tile_shape)
    got = ttnn.to_torch(out)
    assert torch.equal(got, torch.full(shape, 7.0, dtype=_tdt(dtype)))
    _check_guards(guards)


def _sharded_configs():
    cfgs = {
        "height": ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_shard_grid(4), [64, 128], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        "width": ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_shard_grid(4), [256, 32], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        "block": ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
                [128, 64],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
        # Uneven: 3 shards of 96 rows over 256 rows, round-robin on 2 cores.
        "nd": ttnn.MemoryConfig(
            ttnn.BufferType.L1,
            ttnn.NdShardSpec(ttnn.Shape([1, 96, 128]), _shard_grid(2), ttnn.ShardOrientation.ROW_MAJOR),
        ),
    }
    return cfgs


@pytest.mark.parametrize("kind", ["height", "width", "block", "nd"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
@pytest.mark.parametrize("form", ["new", "in_place"])
def test_l1_sharded_matches_stock(device, kind, layout, dtype, form):
    """(d): every L1 shard layout, both call forms, against ttnn.fill on the same input."""
    shape = (1, 256, 128)
    mc = _sharded_configs()[kind]
    tdt = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}[dtype]
    value = 3 if dtype == ttnn.int32 else -2.5
    src = torch.full(shape, 9, dtype=tdt)

    def make():
        return ttnn.from_torch(src, dtype=dtype, layout=layout, device=device, memory_config=mc)

    x = make()
    if form == "in_place":
        out = gen_fill(x, value, output_tensor=x)
        ref = make()
        ref = ttnn.fill(ref, value, output_tensor=ref)
    else:
        out = gen_fill(x, value)
        ref = ttnn.fill(make(), value)
        assert torch.equal(ttnn.to_torch(x), src), "the input was written"
    assert out.is_sharded() and out.memory_config() == ref.memory_config()
    got = ttnn.to_torch(out)
    assert torch.equal(got, torch.full(shape, value, dtype=tdt))
    assert torch.equal(got, ttnn.to_torch(ref))


def test_l1_sharded_cached_program_rebinds_shard(device):
    """A cache hit must fill the new tensor's shard, not the first call's."""
    mc = _sharded_configs()["height"]
    shape = (1, 256, 128)
    a = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    b = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    gen_fill(a, 1.0, output_tensor=a)
    gen_fill(b, 2.0, output_tensor=b)
    assert torch.equal(ttnn.to_torch(a), torch.full(shape, 1.0, dtype=torch.bfloat16))
    assert torch.equal(ttnn.to_torch(b), torch.full(shape, 2.0, dtype=torch.bfloat16))


# Refinement 4: the three test_zeros_like_non_default_tile_keeps_neighbors[l1-*] ids.
# Those ttnn tests call ttnn.zeros_like(target, optional_tensor=target), which is ttnn's C++ op and never
# reaches ttnn.fill / gen_fill (the shim records 0 fill calls for them). The fill they stand for is the
# in-place zero fill below, made in both call forms, with guards in the default tile and in the target's
# own tile on both sides, so an over- or under-run of any page of the target lands in a guard.
@pytest.mark.parametrize("guard_tile", ["default", "same"])
@pytest.mark.parametrize("form", ["in_place", "new"])
@pytest.mark.parametrize("tile_shape", TILES, ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_zeros_like_l1_non_default_tile_keeps_neighbors(device, tile_shape, form, guard_tile):
    shape = (1, 1, 96, 128)
    mc = ttnn.L1_MEMORY_CONFIG
    gtile = None if guard_tile == "default" else ttnn.Tile(tile_shape)
    guards = []

    def guard(i):
        g = torch.full(shape, float(i + 2), dtype=torch.bfloat16)
        kw = {} if gtile is None else {"tile": gtile}
        guards.append(
            (g, ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, **kw))
        )

    guard(0)
    target = ttnn.from_torch(
        torch.full(shape, 5.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
        tile=ttnn.Tile(tile_shape),
    )
    if form == "in_place":
        guard(1)
        guard(2)
        out = gen_fill(target, 0.0, output_tensor=target)
        assert torch.equal(ttnn.to_torch(target), torch.zeros(shape, dtype=torch.bfloat16))
    else:
        out = gen_fill(target, 0.0, memory_config=mc)  # the output is allocated between target and the guards after it
        guard(1)
        guard(2)
        out = gen_fill(target, 0.0, output_tensor=out)  # refill once the neighbours exist
        assert torch.equal(ttnn.to_torch(target), torch.full(shape, 5.0, dtype=torch.bfloat16))
    # In place the output is the target (its own tile); a new output takes ttnn.fill's default 32x32 tile.
    assert out.tile.tile_shape == (list(tile_shape) if form == "in_place" else [32, 32])
    assert torch.equal(ttnn.to_torch(out), torch.zeros(shape, dtype=torch.bfloat16))
    _check_guards(guards)


# Refinement 5: what gen_fill leaves behind for the tests that follow it in the same process.
# The sequence of ttnn's test_fill.py: fills of non-default-tile targets between guards (L1, DRAM, height-
# sharded, both call forms), every tensor freed, then new neighbours and a different op. gen_fill must leave
# no allocation (the L1 allocator and the next allocations' addresses are those of a process that never
# called it), no write that lands after its tensor was freed and the memory reused, and nothing that makes
# a later op write outside its own tensors. Device memory is compared after gc.collect(): what earlier
# *failed* tests leave (tensors held by reference cycles of their tracebacks) is garbage, not op state.
def _l1_allocated(device):
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    blocks = sorted((b["address"], b["size"]) for b in view.block_table if b["allocated"] == "yes")
    return view.total_bytes_allocated_per_bank, blocks


def _probe_addresses(device):
    probes = [
        ttnn.from_torch(
            torch.ones(1, 1, 96, 128, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mc,
            **({} if tile is None else {"tile": ttnn.Tile(tile)}),
        )
        for mc in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)
        for tile in (None, (16, 32))
    ]
    addresses = [p.buffer_address() for p in probes]
    for p in probes:
        ttnn.deallocate(p)
    return addresses


def _fill_sequence(device):
    """The gen_fill calls of test_fill.py's neighbour tests; every tensor is dropped on return."""
    shape = (1, 1, 64, 256)
    for mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        for dtype in (ttnn.bfloat16, ttnn.float32):
            for tile_shape in TILES:
                for value in (0.0, 7.0):
                    target, guards = _with_guards(device, shape, dtype, mc, mc, tile_shape, -1.0)
                    gen_fill(target, value, output_tensor=target)
                    new = gen_fill(target, value)
                    assert torch.equal(ttnn.to_torch(new), torch.full(shape, value, dtype=_tdt(dtype)))
                    _check_guards(guards)
    for tile_shape in TILES:
        shard_height = max(tile_shape[0], 16)
        sharded = ttnn.from_torch(
            torch.full(shape, -1.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_height_sharded(shape[2] // shard_height, shard_height, shape[3]),
            tile=ttnn.Tile(tile_shape),
        )
        gen_fill(sharded, 7.0, output_tensor=sharded)


def test_leaves_nothing_behind(device):
    gc.collect()
    ttnn.synchronize_device(device)
    l1_before = _l1_allocated(device)
    addresses_before = _probe_addresses(device)

    _fill_sequence(device)
    gc.collect()
    ttnn.synchronize_device(device)

    assert _l1_allocated(device) == l1_before, "gen_fill left an L1 allocation behind"
    assert _probe_addresses(device) == addresses_before, "allocations after gen_fill land elsewhere"


def _covers(device, tensor, address):
    """tensor's per-bank range holds address (interleaved: ceil(pages / banks) aligned pages per bank)."""
    banks = ttnn.get_memory_view(device, tensor.memory_config().buffer_type).num_banks
    per_bank = -(-tensor.buffer_num_pages() // banks) * tensor.buffer_aligned_page_size()
    return tensor.buffer_address() <= address < tensor.buffer_address() + per_bank


@pytest.mark.parametrize("mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("tile_shape", TILES, ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_no_write_after_free_and_later_op_keeps_neighbors(device, tile_shape, mc):
    shape = (1, 1, 96, 128)
    # 1. Fill and free at once (no read-back): the next tensors reuse the freed memory, and a write of the
    #    fill that landed after the free would show in them.
    target = ttnn.from_torch(
        torch.full(shape, 5.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
        tile=ttnn.Tile(tile_shape),
    )
    target_address = target.buffer_address()
    gen_fill(target, 0.0, output_tensor=target)
    ttnn.deallocate(target)
    del target
    # 2. New neighbours (the first takes the freed address) and a different op between them.
    a, b = torch.full(shape, 1.5, dtype=torch.bfloat16), torch.full(shape, 2.5, dtype=torch.bfloat16)
    ta, guards = _with_guards(device, shape, ttnn.bfloat16, mc, mc, (32, 32), 1.5)
    assert any(_covers(device, t, target_address) for t in [ta] + [tg for _, tg in guards]), "freed memory not reused"
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    out = ttnn.add(ta, tb, memory_config=mc)
    assert torch.equal(ttnn.to_torch(out), a + b)
    assert torch.equal(ttnn.to_torch(ta), a)
    _check_guards(guards)
