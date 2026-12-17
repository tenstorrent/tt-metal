# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
indexer_score_dsa page-table mode combined with the per-lane length and row-write arguments (single device).

The op on the pool + table must equal the op on the same logical k laid out flat, BITWISE, on every written region,
and both must equal the dense op without the length / row-write arguments on those regions. Covered, block_rows 32
and 512:

  * paged wide form (users back to back, paged_user_rows = S) + valid_length_tensor + valid_length_lane_rows = S +
    consumed_rows = 1, count of 4 and 3 users (3: kv_len bucket view),
  * paged wide form + consumed_rows = 4 (MTP lanes: rows u*4 .. u*4+3 of lane u's columns),
  * paged window (one user, no lane rows) + consumed_rows = 1 (row 0).

Only the consumed rows / live columns are compared: the op leaves the others unwritten.
"""

import pytest
import torch

import ttnn

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_score is Blackhole-only")

HEAD_DIM = 128
TILE = 32
USER_ROWS = 8224  # 257 tiles: a prefix of the W * block_rows table span
GEOMETRY = pytest.mark.parametrize("block_rows,width", [(32, 264), (512, 24)])
COUNT = pytest.mark.parametrize("count", [4, 3])
LENGTHS = [100, 5000, 8190, 0]  # per-lane valid lengths (key rows); bound = min((len >> 5) + 1, S / 32) tiles


def to_device(t, device, dtype, layout):
    return ttnn.from_torch(t, device=device, layout=layout, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class Case:
    """Logical k (users, 1, USER_ROWS, D), its block pool and table, the query tile and the gate, on the device."""

    def __init__(self, device, users, width, block_rows, seed, wide):
        generator = torch.Generator().manual_seed(seed)
        self.device, self.users, self.block_rows, self.wide = device, users, block_rows, wide
        num_blocks = users * width + 8
        self.logical = torch.randn(users, 1, USER_ROWS, HEAD_DIM, generator=generator).to(torch.bfloat16)
        used = -(-USER_ROWS // block_rows)  # table entries a user's rows touch
        ids = 1 + torch.randperm(num_blocks - 1, generator=generator)[: users * used]  # distinct, never block 0
        table = torch.zeros(users, width, dtype=torch.int32)
        table[:, :used] = ids.reshape(users, used).to(torch.int32)
        pool = torch.randn(num_blocks, 1, block_rows, HEAD_DIM, generator=generator).to(torch.bfloat16)
        for b in range(users):
            for c in range(used):
                chunk = self.logical[b, 0, c * block_rows : (c + 1) * block_rows]
                pool[int(table[b, c])] = 0
                pool[int(table[b, c]), 0, : chunk.shape[0]] = chunk
        self.pool = to_device(pool, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.table = to_device(table.reshape(1, 1, users, width), device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        query = torch.randn(1, 1, TILE, HEAD_DIM, generator=generator).to(torch.bfloat16)
        gate = torch.full((1, 1, TILE, 1), HEAD_DIM**-0.5, dtype=torch.bfloat16)
        self.query = to_device(query, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.gate = to_device(gate, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def score(self, paged, **kwargs):
        if paged:
            kwargs.update(page_table=self.table, paged_block_rows=self.block_rows, paged_user_rows=USER_ROWS)
            kwargs.update(paged_wide=self.wide)
            k = self.pool
        else:
            logical = self.logical.reshape(1, 1, self.users * USER_ROWS, HEAD_DIM) if self.wide else self.logical
            k = to_device(logical, self.device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        return ttnn.to_torch(ttnn.experimental.indexer_score_dsa(self.query, k, self.gate, **kwargs))


def _wide_case(device, block_rows, width, count, seed):
    case = Case(device, 4, width, block_rows, seed=seed, wide=True)
    extra = {"kv_len": count * USER_ROWS} if count < 4 else {}
    return case, extra, count * USER_ROWS - TILE


@GEOMETRY
@COUNT
def test_paged_wide_len_rowwrite(device, block_rows, width, count):
    S = USER_ROWS
    case, extra, start = _wide_case(device, block_rows, width, count, seed=61 + count)
    lengths = torch.tensor(LENGTHS[:count], dtype=torch.int32).reshape(1, 1, 1, count)
    len_t = to_device(lengths, device, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    kwargs = dict(valid_length_tensor=len_t, valid_length_lane_rows=S, consumed_rows=1, **extra)
    dense_len = case.score(False, chunk_start_idx=start, **kwargs)
    paged_len = case.score(True, chunk_start_idx=start, **kwargs)
    dense_full = case.score(False, chunk_start_idx=start, **extra)
    for u in range(count):
        bound = min((LENGTHS[u] >> 5) + 1, S // TILE)
        sl = (..., u, slice(u * S, u * S + bound * TILE))
        assert torch.isfinite(paged_len[sl]).any()
        assert torch.equal(paged_len[sl], dense_len[sl]), f"paged != dense_len, lane {u}"
        assert torch.equal(dense_len[sl], dense_full[sl]), f"dense_len != dense_full, lane {u}"


@GEOMETRY
@COUNT
def test_paged_wide_rowwrite_rows4(device, block_rows, width, count):
    S = USER_ROWS
    case, extra, start = _wide_case(device, block_rows, width, count, seed=71 + count)
    kwargs = dict(valid_length_lane_rows=S, consumed_rows=4, **extra)
    dense_rw = case.score(False, chunk_start_idx=start, **kwargs)
    paged_rw = case.score(True, chunk_start_idx=start, **kwargs)
    dense_full = case.score(False, chunk_start_idx=start, **extra)
    for u in range(count):
        sl = (..., slice(u * 4, u * 4 + 4), slice(u * S, (u + 1) * S))
        assert torch.isfinite(paged_rw[sl]).any()
        assert torch.equal(paged_rw[sl], dense_rw[sl]), f"paged != dense_rw, lane {u}"
        assert torch.equal(dense_rw[sl], dense_full[sl]), f"dense_rw != dense_full, lane {u}"


@GEOMETRY
def test_paged_window_rowwrite(device, block_rows, width):
    case = Case(device, 1, width, block_rows, seed=48, wide=False)
    start = USER_ROWS - TILE
    dense_rw = case.score(False, chunk_start_idx=start, consumed_rows=1)
    paged_rw = case.score(True, chunk_start_idx=start, consumed_rows=1)
    dense_full = case.score(False, chunk_start_idx=start)
    sl = (..., 0, slice(None))
    assert torch.isfinite(paged_rw[sl]).any()
    assert torch.equal(paged_rw[sl], dense_rw[sl]), "paged != dense_rw"
    assert torch.equal(dense_rw[sl], dense_full[sl]), "dense_rw != dense_full"
