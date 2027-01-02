# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
indexer_score_dsa in page-table mode (single device).

With ``page_table`` + ``paged_block_rows`` the op reads k as a block pool [NB, 1, block_rows, D] through an int32
table [R, W] that presents the LOGICAL k. The op on the pool + table must equal the op on the same logical k laid out
flat, BITWISE (same kernels, same inputs, only the k tile addresses differ). Covered call forms, block_rows 32 and 512:

  * B = 1 decode window (generic chunk window at the end of the user),
  * per-lane cache_batch_idx on a [R, 1, S, D] logical k,
  * wide form (users back to back) with a runtime kv_len bucket,
  * paged_user_rows = S < W * block_rows (the table keeps W entries per user), per-lane and wide,
  * null-block table entries (0): not read, k tiles zero-filled, even when pool block 0 holds large values.
"""

import pytest
import torch

import ttnn

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_score is Blackhole-only")

HEAD_DIM = 128
TILE = 32
# (block_rows, W): a logical user is W * block_rows rows.
GEOMETRY = pytest.mark.parametrize("block_rows,width", [(32, 8), (512, 2)])
# Larger users: several k bands (multicast) and a window that straddles table entries.
GEOMETRY_LARGE = pytest.mark.parametrize("block_rows,width", [(32, 8), (512, 2), (32, 264), (512, 24)])
GEOMETRY_WIDE = pytest.mark.parametrize("block_rows,width", [(32, 8), (512, 2), (32, 264)])
# paged_user_rows S = 8224 (257 tiles) is a prefix of the W * block_rows table span.
USER_ROWS = 8224
GEOMETRY_USER_ROWS = pytest.mark.parametrize("block_rows,width", [(32, 264), (512, 24)])


def to_device(t, device, dtype, layout):
    return ttnn.from_torch(t, device=device, layout=layout, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def scatter_pool(logical, table, block_rows, num_blocks, generator, user_rows=None):
    """Block pool [num_blocks, 1, block_rows, D]: block table[b][c] holds rows [c * block_rows, (c + 1) * block_rows)
    of user b's logical k (zero padded past user_rows). Every block no entry points at (and block 0) is random."""
    users, _, rows, dim = logical.shape
    pool = torch.randn(num_blocks, 1, block_rows, dim, generator=generator).to(torch.bfloat16)
    for b in range(users):
        for c in range(table.shape[1]):
            block = int(table[b, c])
            if block == 0:
                continue
            chunk = logical[b, 0, c * block_rows : (c + 1) * block_rows]
            pool[block] = 0
            pool[block, 0, : chunk.shape[0]] = chunk
    return pool


class Case:
    """Logical k (users, 1, rows, D), its pool and table, the query tile and the gate, all on the device."""

    def __init__(self, device, users, width, block_rows, seed, user_rows=None, wide=False, table_shape=None):
        generator = torch.Generator().manual_seed(seed)
        self.device, self.users, self.block_rows = device, users, block_rows
        self.user_rows, self.wide = user_rows, wide
        self.rows = user_rows or width * block_rows
        self.width = width
        self.num_blocks = users * width + 8
        self.generator = generator
        self.logical = torch.randn(users, 1, self.rows, HEAD_DIM, generator=generator).to(torch.bfloat16)
        used = -(-self.rows // block_rows)  # table entries a user's rows touch
        ids = 1 + torch.randperm(self.num_blocks - 1, generator=generator)[: users * used]  # distinct, never block 0
        table = torch.zeros(users, width, dtype=torch.int32)  # padding entries stay 0 (null block)
        table[:, :used] = ids.reshape(users, used).to(torch.int32)
        self.set_table(table, table_shape)
        query = torch.randn(1, 1, TILE, HEAD_DIM, generator=generator).to(torch.bfloat16)
        gate = torch.full((1, 1, TILE, 1), HEAD_DIM**-0.5, dtype=torch.bfloat16)
        self.query = to_device(query, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.gate = to_device(gate, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def set_table(self, table, table_shape=None):
        pool = scatter_pool(self.logical, table, self.block_rows, self.num_blocks, self.generator, self.user_rows)
        self.pool_host = pool
        self.pool = to_device(pool, self.device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        shape = table_shape or (1, 1) + tuple(table.shape)
        self.table = to_device(table.reshape(shape), self.device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def dense_k(self, flat):
        logical = self.logical.reshape(1, 1, self.users * self.rows, HEAD_DIM) if flat else self.logical
        return to_device(logical, self.device, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def score(self, paged, flat=False, **kwargs):
        if paged:
            kwargs.update(page_table=self.table, paged_block_rows=self.block_rows)
            if self.user_rows is not None:
                kwargs.update(paged_user_rows=self.user_rows, paged_wide=self.wide)
            k = self.pool
        else:
            k = self.dense_k(flat)
        return ttnn.to_torch(ttnn.experimental.indexer_score_dsa(self.query, k, self.gate, **kwargs))


def compare(case, chunk_start, flat=False, width_limit=None, **kwargs):
    dense = case.score(False, flat=flat, chunk_start_idx=chunk_start, **kwargs)
    paged = case.score(True, chunk_start_idx=chunk_start, **kwargs)
    assert dense.shape == paged.shape
    if width_limit is not None:  # with kv_len only columns [0, kv_len) are written
        dense, paged = dense[..., :width_limit], paged[..., :width_limit]
    assert torch.equal(dense, paged)
    # The comparison must not be vacuous: the window sees real scores.
    assert torch.isfinite(paged).any()


@GEOMETRY_LARGE
def test_indexer_paged_window(device, block_rows, width):
    """B = 1 decode window: the last 32-row tile of the user is the query chunk (chunk_start = rows - 32)."""
    case = Case(device, 1, width, block_rows, seed=1)
    compare(case, case.rows - TILE)


@GEOMETRY
@pytest.mark.parametrize("lane", [0, 3])
def test_indexer_paged_per_lane_cache_batch_idx(device, block_rows, width, lane):
    """k = [R=4, 1, rows, D] logical; cache_batch_idx = lane moves the logical tile offset by lane * rows / 32."""
    case = Case(device, 4, width, block_rows, seed=3 + lane)
    compare(case, case.rows - TILE, cache_batch_idx=lane)


@GEOMETRY_WIDE
@pytest.mark.parametrize("count", [4, 3])
def test_indexer_paged_wide_kv_len(device, block_rows, width, count):
    """Wide form without paged_user_rows: the table is one row [1, R * W] over the users back to back, the logical k
    is the flat [1, 1, R * rows, D]. count < R is a bucket view: kv_len = count * rows, the rest is not written."""
    users = 4
    case = Case(device, users, width, block_rows, seed=7 + count, table_shape=(1, 1, 1, users * width))
    kwargs = {"kv_len": count * case.rows} if count < users else {}
    # Table [1, R * W]: logical k is [1, 1, R * W * block_rows, D], user_rows = rows. Dense and paged output widths
    # both equal users * rows.
    compare(case, count * case.rows - TILE, flat=True, width_limit=count * case.rows, **kwargs)


@GEOMETRY_USER_ROWS
def test_indexer_paged_user_rows_window(device, block_rows, width):
    """paged_user_rows = S < W * block_rows, R = 1: the logical k is [1, 1, S, D]."""
    case = Case(device, 1, width, block_rows, seed=21, user_rows=USER_ROWS)
    compare(case, USER_ROWS - TILE)


@GEOMETRY_USER_ROWS
@pytest.mark.parametrize("lane", [0, 3])
def test_indexer_paged_user_rows_per_lane(device, block_rows, width, lane):
    """paged_user_rows = S, R = 4, cache_batch_idx = lane: the logical batch stride is S / 32 tiles, the table's W."""
    case = Case(device, 4, width, block_rows, seed=23 + lane, user_rows=USER_ROWS)
    compare(case, USER_ROWS - TILE, cache_batch_idx=lane)


@GEOMETRY_USER_ROWS
@pytest.mark.parametrize("count", [4, 3])
def test_indexer_paged_user_rows_wide(device, block_rows, width, count):
    """paged_wide with paged_user_rows = S: the logical k is the flat [1, 1, R * S, D] and bands straddle users
    (S / 32 = 257 tiles). count < R is the bucket view (kv_len = count * S)."""
    users = 4
    case = Case(device, users, width, block_rows, seed=27 + count, user_rows=USER_ROWS, wide=True)
    kwargs = {"kv_len": count * USER_ROWS} if count < users else {}
    compare(case, count * USER_ROWS - TILE, flat=True, width_limit=count * USER_ROWS, **kwargs)


def sparse_case(device, users, reals, block_rows, width, seed, wide=False):
    """User u keeps only its first reals[u] table entries (non-zero ids); every other entry is 0 (null block). Pool
    block 0 holds large values and the dense logical k is ZERO beyond each user's real blocks, so a paged read that
    touched block 0 instead of zero-filling would differ."""
    case = Case(device, users, width, block_rows, seed=seed, user_rows=USER_ROWS, wide=wide)
    generator = torch.Generator().manual_seed(seed + 1000)
    ids = 1 + torch.randperm(case.num_blocks - 1, generator=generator)[: sum(reals)]
    table = torch.zeros(users, width, dtype=torch.int32)
    start = 0
    for user, real in enumerate(reals):
        table[user, :real] = ids[start : start + real].to(torch.int32)
        case.logical[user, :, real * block_rows :] = 0
        start += real
    case.set_table(table)
    pool = case.pool_host.clone()
    pool[0] = (torch.randn(pool[0].shape, generator=generator) * 1000.0 + 500.0).to(torch.bfloat16)
    case.pool = to_device(pool, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    return case


def test_indexer_paged_null_block_reads_as_zeros(device):
    """Only the first 3 table entries are real: the paged output equals the dense op on a logical k that is zero
    beyond those blocks, bitwise on every column (R = 1 window)."""
    case = sparse_case(device, 1, [3], 32, 264, seed=31)
    compare(case, USER_ROWS - TILE)


def test_indexer_paged_null_block_reads_as_zeros_wide(device):
    """Wide form, R = 4, a different number of real blocks per user (none, few, many, all); bands straddle users, so
    zero tiles also come through the per-tile straddle path."""
    users = 4
    case = sparse_case(device, users, [3, 0, 100, 257], 32, 264, seed=33, wide=True)
    compare(case, users * USER_ROWS - TILE, flat=True)
