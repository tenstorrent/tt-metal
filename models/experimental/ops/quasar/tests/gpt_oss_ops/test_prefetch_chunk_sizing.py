# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How the prefetch wrappers size row chunks. Host only: no device is opened.

A matmul over prefetcher pipes keeps, per receiver, its slice of C and the partial sums for every row of A. The
planner rounds the slice's tiles up to a multiple of its four compute threads and caps each buffer at 65535 * 16
bytes, and the buffers together must fit L1.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch

_MAX = 65535 * 16
_MIB = 1 << 20


def _fits(rows, per_core_n, c_tile_bytes, partial_tile_bytes, budget):
    c_bytes, partial_bytes = prefetch._output_slice_bytes(rows * per_core_n, c_tile_bytes, partial_tile_bytes)
    return max(c_bytes, partial_bytes) <= _MAX and c_bytes + partial_bytes <= budget


def test_router_rows_round_to_the_thread_count():
    """GPT-OSS-120B router, bf16, 8k rows: 255 rows of tiles make 510 tiles, which round to 512 and overflow."""
    chunk = prefetch._dense_chunk_tiles(256, 2, ttnn.bfloat16, prefetch._BF16_TILE_BYTES, 4 * _MIB)
    assert chunk == 254
    c_bytes, _ = prefetch._output_slice_bytes(255 * 2, 2048, 2048)
    assert c_bytes > _MAX  # 255 rows would have been accepted without the rounding


def test_partial_sums_bound_a_bf8_output():
    """A bf8 output still keeps bf16 partial sums; they, not C, set the chunk."""
    per_core_n = 45
    unbounded_by_partials = _MAX // (per_core_n * prefetch._tile_bytes(ttnn.bfloat8_b))
    chunk = prefetch._dense_chunk_tiles(64, per_core_n, ttnn.bfloat8_b, prefetch._BF16_TILE_BYTES, 3 * _MIB)
    assert unbounded_by_partials == 21
    assert chunk == 11
    assert _fits(chunk, per_core_n, 1088, 2048, 3 * _MIB)
    assert not _fits(chunk + 1, per_core_n, 1088, 2048, 3 * _MIB)


def test_fp32_partials_shrink_the_chunk():
    bf16 = prefetch._dense_chunk_tiles(64, 45, ttnn.bfloat8_b, prefetch._BF16_TILE_BYTES, 8 * _MIB)
    fp32 = prefetch._dense_chunk_tiles(64, 45, ttnn.bfloat8_b, prefetch._FP32_TILE_BYTES, 8 * _MIB)
    assert fp32 < bf16


def test_small_activation_is_one_chunk():
    assert prefetch._dense_chunk_tiles(1, 80, ttnn.bfloat16, prefetch._BF16_TILE_BYTES, 3 * _MIB) == 1
    assert prefetch._dense_chunk_tiles(4, 45, ttnn.bfloat8_b, prefetch._BF16_TILE_BYTES, 3 * _MIB) == 4


@pytest.mark.parametrize("budget", [int(0.9 * _MIB), int(1.2 * _MIB), 3 * _MIB])
def test_sparse_prefill_down_at_1024_tokens(budget):
    """gpt-oss-20B prefill down at 1024 tokens: 32 tile rows by 45 tiles, bf8 output, bf16 partial sums.

    The whole block needs 1,566,720 bytes of output and 2,949,120 of partials, so it must be split.
    """
    rows_tiles, per_core_n = 32, 45
    chunk = prefetch._sparse_chunk_tiles(rows_tiles, per_core_n, ttnn.bfloat8_b, prefetch._BF16_TILE_BYTES, budget)
    assert 1 <= chunk < rows_tiles
    assert _fits(chunk, per_core_n, 1088, 2048, budget)
    assert chunk == 1 or not _fits(chunk + 1, per_core_n, 1088, 2048, budget)


def test_a_row_that_never_fits_still_returns_one():
    """The op, not the sizing, reports a single row that is too big."""
    assert prefetch._dense_chunk_tiles(8, 4000, ttnn.bfloat16, prefetch._BF16_TILE_BYTES, 4 * _MIB) == 1


def test_mx_outputs_budget_bf16_partials_when_packer_l1_acc_disabled():
    """MX outputs keep BF16 partials in Metal 2.0 matmul/sparse_matmul even with packer_l1_acc=False."""
    cfg = SimpleNamespace(fp32_dest_acc_en=False, packer_l1_acc=False)
    for attr in ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp4"):
        mx_dtype = getattr(ttnn, attr, None)
        if mx_dtype is None:
            continue
        partial_bytes = prefetch._partial_tile_bytes({"compute_kernel_config": cfg}, mx_dtype)
        assert partial_bytes == prefetch._BF16_TILE_BYTES
        chunk = prefetch._dense_chunk_tiles(32, 45, mx_dtype, partial_bytes, 2 * _MIB)
        assert _fits(chunk, 45, prefetch._tile_bytes(mx_dtype), prefetch._BF16_TILE_BYTES, 2 * _MIB)
