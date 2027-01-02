# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch references of the paged QSA KV mappings (opt-in PAGED mode of selection_row / main_tail and the
kv_page_scatter program).

Conventions: page size ``bs`` a power of two >= 32; page table int32 [32, max_blocks] (row u = lane u, rows past the
lanes zero, page 0 the reserved scratch page); physical row of lane u's token t = ``pt[u][t >> shift] * bs + (t & (bs - 1))``.
"""

from __future__ import annotations

import torch


def physical_rows(page_row: torch.Tensor, tokens: torch.Tensor, page_size: int) -> torch.Tensor:
    """int64 physical rows of ``tokens`` (int64, any shape) through one page-table row."""

    shift = page_size.bit_length() - 1
    return page_row.to(torch.int64)[tokens >> shift] * page_size + (tokens & (page_size - 1))


def scatter_index_pool(
    logical_k: torch.Tensor,
    page_table: torch.Tensor,
    block_rows: int,
    num_blocks: int,
    generator=None,
    user_rows: int = None,
) -> torch.Tensor:
    """With ``user_rows`` (S <= W * block_rows) see scatter_index_pool_user_rows.
    Pool [num_blocks, 1, block_rows, 128] holding ``logical_k`` [R, 1, W * block_rows, 128] through
    ``page_table`` [R, W] (any shape with R * W entries, read flattened row-major): logical row j of batch b goes to
    block ptf[(b * W * block_rows + j) // block_rows], row (b * W * block_rows + j) % block_rows.  Blocks the table
    does not name (block 0 included) hold random finite values."""

    if user_rows is not None:
        return scatter_index_pool_user_rows(logical_k, page_table, block_rows, num_blocks, user_rows, generator)
    users, _, rows, width = logical_k.shape
    ptf = page_table.reshape(-1).to(torch.int64)
    pool = torch.randn(num_blocks, 1, block_rows, width, generator=generator).to(logical_k.dtype)
    flat = logical_k.reshape(users * rows, width)
    for index in range(users * rows // block_rows):
        pool[int(ptf[index]), 0] = flat[index * block_rows : (index + 1) * block_rows]
    return pool


def scatter_index_pool_user_rows(
    logical_k: torch.Tensor, page_table: torch.Tensor, block_rows: int, num_blocks: int, user_rows: int, generator=None
) -> torch.Tensor:
    """Pool [num_blocks, 1, block_rows, 128] holding ``logical_k`` [R, 1, user_rows, 128] through ``page_table``
    [R, W] with W * block_rows >= user_rows: logical row j of user b goes to block pt[b][j // block_rows], row
    j % block_rows.  Rows of a partly used last block, blocks the table does not name and block 0 hold random finite
    values."""

    users = logical_k.shape[0]
    width = page_table.reshape(users, -1).shape[1]
    ptf = page_table.reshape(users, width).to(torch.int64)
    pool = torch.randn(num_blocks, 1, block_rows, logical_k.shape[-1], generator=generator).to(logical_k.dtype)
    for user in range(users):
        for index in range((user_rows + block_rows - 1) // block_rows):
            chunk = logical_k[user, 0, index * block_rows : min(user_rows, (index + 1) * block_rows)]
            pool[int(ptf[user, index]), 0, : chunk.shape[0]] = chunk
    return pool


POOL_ZERO_SOURCE = 0xFFFFFFFF
