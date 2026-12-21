# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the paged pool's per-chunk bookkeeping (``GptOssKVCache.bind_block``) with the H2D copies faked.

A chunk binds the block that holds its start: the engine's row replaces the slot's table row (negative entries ->
the trash block, uploaded only when it changed), then the block id scalar is uploaded. Without a row (warm-up) an
unmapped block writes the trash block.
"""

import pytest
import torch

from models.demos.gpt_oss_d_p.tt.attention import kv_cache as kv_module
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import KV_SLOT_UNIT_TOKENS, GptOssKVCache

BLOCK = 5120
WIDTH = 205
POOL_BLOCKS = 4 * WIDTH


class _Tensor:
    def __init__(self, name):
        self.name = name

    def device(self):
        return None


@pytest.fixture
def pool(monkeypatch):
    copies = []
    monkeypatch.setattr(kv_module.ttnn, "from_torch", lambda values, **kwargs: values.clone())
    monkeypatch.setattr(kv_module.ttnn, "ReplicateTensorToMesh", lambda device: None)
    monkeypatch.setattr(kv_module.ttnn, "copy_host_to_device_tensor", lambda host, dst: copies.append((dst.name, host)))
    kv = GptOssKVCache(
        k=None,
        v=None,
        num_users=2,
        num_layers=64,
        max_seq_len=WIDTH * BLOCK,
        sp=4,
        bounded_sliding=True,
        pool_blocks=POOL_BLOCKS,
        block_tokens=BLOCK,
        page_table=_Tensor("table"),
        block_id=_Tensor("block"),
        block_start=_Tensor("start"),
        table_rows=torch.full((2, WIDTH), POOL_BLOCKS, dtype=torch.int32),
    )
    return kv, copies


def _row(blocks):
    return list(blocks) + [-1] * (WIDTH - len(blocks))


def test_warm_up_writes_the_trash_block(pool):
    kv, copies = pool
    assert kv.bind_block(0, BLOCK) == POOL_BLOCKS
    assert [name for name, _ in copies] == ["block"]
    assert int(copies[0][1].flatten()[0]) == POOL_BLOCKS


def test_a_row_maps_the_chunk_and_uploads_the_table_once(pool):
    kv, copies = pool
    row = _row([17, 3, 600])
    assert kv.bind_block(1, 0, row) == 17
    assert kv.bind_block(1, 2 * BLOCK, row) == 600
    assert [name for name, _ in copies] == ["table", "block", "block"]
    table = copies[0][1]
    assert table[1, :3].tolist() == [17, 3, 600]
    assert bool((table[1, 3:] == POOL_BLOCKS).all()) and bool((table[0] == POOL_BLOCKS).all())
    assert [int(host.flatten()[0]) for name, host in copies[1:]] == [17, 600]
    assert kv.bind_block(1, BLOCK, _row([17, 4, 600])) == 4
    assert [name for name, _ in copies[3:]] == ["table", "block"]


def test_bind_rejects_bad_rows_and_starts(pool, expect_error):
    kv, _ = pool
    with expect_error(AssertionError, "has no block at"):
        kv.bind_block(0, 3 * BLOCK, _row([1, 2]))
    with expect_error(AssertionError, "off the 5120-token grid"):
        kv.bind_block(0, 100, _row([1]))
    with expect_error(AssertionError, "past the pool"):
        kv.bind_block(0, 0, _row([POOL_BLOCKS]))
    with expect_error(AssertionError, "the table is 205 wide"):
        kv.bind_block(0, 0, [1, 2])


def test_pool_slot_units(pool):
    kv, _ = pool
    assert kv.pool_slot_units == POOL_BLOCKS * BLOCK / KV_SLOT_UNIT_TOKENS
    assert 8 < kv.pool_slot_units < 8.01
