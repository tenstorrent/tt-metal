# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.tile_hash: one 32-bit SFPU hash per 32x32 tile, over the tile's raw device bytes."""

import os
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_ttsim, run_for_blackhole

pytestmark = [
    run_for_blackhole("tile_hash is Blackhole only"),
    pytest.mark.skipif(is_ttsim(), reason="tile_hash is a hardware debug op; not run on the simulator"),
]

TILE = 32
PAGE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.float32: 4096,
    ttnn.uint32: 4096,
    ttnn.int32: 4096,
    ttnn.uint16: 2048,
}
INT_RANGE = {ttnn.uint32: (0, 2**31 - 1), ttnn.int32: (-(2**31), 2**31 - 1), ttnn.uint16: (0, 2**16 - 1)}


def _lane_words():
    """[v, lane]: the word of the 1024-word tile that SFPU lane `lane` reads at step v."""
    v = np.arange(32)[:, None]
    lane = np.arange(32)[None, :]
    return (v // 8) * 256 + (4 * ((v % 8) // 2) + lane // 8) * 16 + 2 * (lane % 8) + v % 2


LANE_WORDS = _lane_words()


def reference_hash(page):
    """The op's hash of one tile page, as its docstring defines it."""
    words = np.zeros(1024, dtype=np.uint64)
    words[: len(page) // 4] = np.frombuffer(page, dtype="<u4")
    m = np.uint64(0xFFFFFFFF)
    h = np.full(32, 0x9E3779B9, dtype=np.uint64)
    for v in range(32):
        h = (h + words[LANE_WORDS[v]]) & m
        h = (h + (h << np.uint64(10))) & m
        h ^= h >> np.uint64(6)
    h = (h + (h << np.uint64(3))) & m
    h ^= h >> np.uint64(11)
    h = (h + (h << np.uint64(15))) & m
    return murmur3_32(h.astype("<u4").tobytes())


def murmur3_32(data, seed=0):
    """MurmurHash3_x86_32 of `data`, a multiple of 4 bytes (the lane hashes are whole words)."""
    m = 0xFFFFFFFF
    rotl = lambda x, r: ((x << r) | (x >> (32 - r))) & m
    h = seed
    for (k,) in np.frombuffer(data, dtype="<u4").reshape(-1, 1).tolist():
        k = rotl((k * 0xCC9E2D51) & m, 15) * 0x1B873593 & m
        h = (rotl(h ^ k, 13) * 5 + 0xE6546B64) & m
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & m
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & m
    return h ^ (h >> 16)


def make_input(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype in INT_RANGE:
        lo, hi = INT_RANGE[dtype]
        return torch.randint(lo, hi, shape, generator=g, dtype=torch.int64).to(torch.int32)
    return torch.randn(shape, generator=g)


def host_bytes(t):
    """The bytes of a host tensor's single shard: its tiles in row-major tile order, as the device stores them."""
    return torch.from_dlpack(t.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).clone()


def tile_shape(shape):
    *lead, h, w = shape
    return (*lead, -(-h // TILE), -(-w // TILE))


def golden(t, dtype, shape):
    """The reference hash of every tile page of device tensor t, read back byte for byte, shaped like the output."""
    raw = host_bytes(t.cpu()).numpy().tobytes()
    page = PAGE_BYTES[dtype]
    out = tile_shape(shape)
    num_tiles = int(np.prod(out))
    assert len(raw) == num_tiles * page, f"{len(raw)} bytes is not {num_tiles} pages of {page}"
    return torch.tensor([reference_hash(raw[i * page : (i + 1) * page]) for i in range(num_tiles)]).reshape(out)


def hashes(out):
    t = ttnn.to_torch(out)
    if t.dtype == torch.uint32:
        t = t.view(torch.int32)
    return t.to(torch.int64) & 0xFFFFFFFF


def to_device(x, dtype, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


@pytest.mark.parametrize(
    "dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32, ttnn.uint32, ttnn.int32, ttnn.uint16]
)
@pytest.mark.parametrize(
    "shape",
    [(32, 32), (1, 1, 64, 96), (2, 3, 40, 70), (640, 576), (640, 1792)],
    ids=["one_tile", "4d", "padded", "640x576", "640x1792"],
)
def test_tile_hash_matches_reference(device, shape, dtype):
    t = to_device(make_input(shape, dtype), dtype, device)
    out = ttnn.experimental.tile_hash(t)
    assert out.dtype == ttnn.uint32
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert tuple(out.shape) == tile_shape(shape)
    assert torch.equal(hashes(out), golden(t, dtype, shape))


def nd_sharded(shard_shape, grid):
    return ttnn.MemoryConfig(
        ttnn.BufferType.L1,
        ttnn.NdShardSpec(
            shard_shape=ttnn.Shape(shard_shape),
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )


GRID_2X2 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize(
    "shape, memory_config",
    [
        ((256, 128), ttnn.L1_MEMORY_CONFIG),
        (
            (256, 128),
            ttnn.create_sharded_memory_config(
                (64, 128),
                core_grid=GRID_2X2,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            ),
        ),
        ((2, 128, 192), nd_sharded([1, 64, 64], GRID_2X2)),
        (
            (256, 128),
            ttnn.create_sharded_memory_config(
                (256, 32),
                core_grid=GRID_2X2,
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            ),
        ),
        (
            (256, 128),
            ttnn.create_sharded_memory_config(
                (128, 64),
                core_grid=GRID_2X2,
                strategy=ttnn.ShardStrategy.BLOCK,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            ),
        ),
    ],
    ids=["l1_interleaved", "height_sharded", "nd_sharded", "width_sharded", "block_sharded"],
)
def test_tile_hash_memory_layouts(device, shape, memory_config, dtype):
    """L1 inputs: interleaved, and height-, ND-, width- and block-sharded. DRAM interleaved is the default elsewhere;
    DRAM sharding is test_tile_hash_dram_sharded."""
    t = to_device(make_input(shape, dtype), dtype, device, memory_config)
    assert torch.equal(hashes(ttnn.experimental.tile_hash(t)), golden(t, dtype, shape))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.TensorMemoryLayout.HEIGHT_SHARDED])
def test_tile_hash_dram_sharded(device, layout, dtype):
    """One shard per DRAM bank, split along the width or the height."""
    banks = device.dram_grid_size().x
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    if layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shape, shard = (128, banks * 64), [128, 64]
    else:
        shape, shard = (banks * 64, 128), [64, 128]
    memory_config = ttnn.MemoryConfig(
        layout, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )
    t = to_device(make_input(shape, dtype), dtype, device, memory_config)
    assert torch.equal(hashes(ttnn.experimental.tile_hash(t)), golden(t, dtype, shape))


@pytest.mark.parametrize("shape", [(128, 128), (640, 1792)], ids=["whole_rows", "rows_split_across_cores"])
def test_tile_hash_l1_output(device, shape):
    t = to_device(make_input(shape, ttnn.bfloat16), ttnn.bfloat16, device)
    out = ttnn.experimental.tile_hash(t, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert torch.equal(hashes(out), golden(t, ttnn.bfloat16, shape))


def test_tile_hash_is_deterministic(device):
    """640x1792 has 20 tile rows, fewer than the cores. Each row is split, so several cores write one output row.

    Two inputs alternate and a batch is odd, so each output buffer last held the other input's hashes: a hash the op
    failed to write is seen as well as a wrong one. TILE_HASH_SOAK_ITERATIONS sets the number of hashes."""
    iterations, batch = int(os.environ.get("TILE_HASH_SOAK_ITERATIONS", 20)), 101
    shape, dtype = (640, 1792), ttnn.bfloat16
    inputs = [to_device(make_input(shape, dtype, seed), dtype, device) for seed in (0, 1)]
    want = [torch.from_numpy(golden(t, dtype, shape).numpy().astype("<u4").view("<i4").copy()) for t in inputs]

    def as_int32(host):
        return torch.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(torch.int32)

    want = [w.flatten() for w in want]
    bad, start = 0, time.monotonic()
    for first in range(0, iterations, batch):
        ids = range(first, min(first + batch, iterations))
        outs = [ttnn.experimental.tile_hash(inputs[i % 2]) for i in ids]
        hosts = [out.cpu(blocking=False) for out in outs]
        ttnn.synchronize_device(device)
        for i, out, host in zip(ids, outs, hosts):
            got = as_int32(host).flatten()
            if torch.equal(got, want[i % 2]):
                continue
            bad += 1
            if bad <= 20:
                tiles = (got != want[i % 2]).nonzero().flatten().tolist()
                stale = sum(int(got[t] == want[1 - i % 2][t]) for t in tiles)
                same = torch.equal(as_int32(out.cpu()).flatten(), got)
                logger.error(
                    f"iteration {i}: {len(tiles)} tiles differ, first {tiles[:8]}; {stale} hold the other input's "
                    f"hash; a second readback is {'the same' if same else 'different'}"
                )
        if first // batch % 5000 == 0 or ids[-1] == iterations - 1:
            logger.info(f"{ids[-1] + 1}/{iterations} hashes, {bad} bad, {time.monotonic() - start:.1f} s")
        # Freed before the next batch allocates, so it gets the same addresses.
        del outs, hosts, out, host
    assert bad == 0, f"{bad} of {iterations} hashes differ"


def test_tile_hash_program_cache_hit_reads_the_new_tensor(device):
    """A second tensor of the same spec reuses the cached program; its hashes must be its own."""
    shape, dtype = (256, 256), ttnn.bfloat16
    a = to_device(make_input(shape, dtype, seed=1), dtype, device)
    b = to_device(make_input(shape, dtype, seed=2), dtype, device)
    assert torch.equal(hashes(ttnn.experimental.tile_hash(a)), golden(a, dtype, shape))
    entries = device.num_program_cache_entries()
    assert torch.equal(hashes(ttnn.experimental.tile_hash(b)), golden(b, dtype, shape))
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize(
    "dtype, byte_in_tile",
    [
        (ttnn.bfloat16, 0),
        (ttnn.bfloat16, 2047),
        (ttnn.bfloat8_b, 5),  # a shared exponent
        (ttnn.bfloat8_b, 1087),  # the last mantissa byte
        (ttnn.float32, 3000),
    ],
)
@pytest.mark.parametrize("bit", [0, 7])
def test_tile_hash_single_bit_flip_changes_only_its_tile(device, dtype, byte_in_tile, bit):
    shape = (128, 160)  # 4 x 5 tiles
    host = ttnn.from_torch(make_input(shape, dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT)
    t = ttnn.to_device(host, device)
    before = hashes(ttnn.experimental.tile_hash(t))

    flipped_tile = 13  # tile row 2, tile column 3
    view = torch.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
    view[flipped_tile * PAGE_BYTES[dtype] + byte_in_tile] ^= 1 << bit
    ttnn.copy_host_to_device_tensor(host, t)
    after = hashes(ttnn.experimental.tile_hash(t))

    assert (after != before).nonzero().tolist() == [[flipped_tile // 5, flipped_tile % 5]]
    assert torch.equal(after, golden(t, dtype, shape))


def test_murmur3_reference_matches_published_vectors():
    # published MurmurHash3_x86_32 vectors
    assert murmur3_32(b"") == 0
    assert murmur3_32(b"", seed=1) == 0x514E28B7
    assert murmur3_32(bytes(4)) == 0x2362F9DE


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_tile_hash_keeps_uniform_tiles_apart(device, dtype):
    """Tiles that each repeat one value give every SFPU lane the same words. Their hashes must still differ by value
    (a fold that xors the lanes maps every such tile to 0 or 0xFFFFFFFF)."""
    values = [0.0, 1.0, 2.0, -1.0, 0.5, 3.0, -0.0, 1e-3, 7.0, -2.0, 100.0, 0.25, -0.5, 4.0, 1e3, 9.0]
    x = torch.cat([torch.full((TILE, TILE), v) for v in values], dim=1)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(ttnn.experimental.tile_hash(t)).to(torch.int64)
    assert torch.equal(out, golden(t, dtype, x.shape))
    assert len(set(out.flatten().tolist())) == len(values)


def test_tile_hash_rejects_rank_1(device, expect_error):
    t = ttnn.from_torch(torch.randn(32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "at least 2 dimensions"):
        ttnn.experimental.tile_hash(t)


def test_tile_hash_rejects_empty(device, expect_error):
    t = ttnn.from_torch(torch.zeros(0, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must not be empty"):
        ttnn.experimental.tile_hash(t)


def test_tile_hash_rejects_row_major(device, expect_error):
    t = ttnn.from_torch(torch.randn(32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "TILE layout"):
        ttnn.experimental.tile_hash(t)
