# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 state tables and packed execution cases."""

from models.demos.deepseek_v3_d_p.tests.prefill_cases import kimi_k3
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import packed_schedule

KV_HEAD_DIM = 576
KV_RECORD_BYTES = 32 * 704
STATE_WINDOW = kimi_k3.STATE_WINDOW
table_cases = kimi_k3.table_cases
published_table = kimi_k3.published_table
INDEXED = True
TABLE_LAYERS = kimi_k3.TABLE_LAYERS
hybrid_cache = kimi_k3.hybrid_cache


packed_forward = kimi_k3.packed_forward


def migration_window(table, devices, start, length):
    from models.demos.common.prefill.runners.prefill_producer import _decode_kv_chunk, _read_kv_slice

    return tuple(
        _read_kv_slice(table, devices, cid, 3, 1, start + length, dim, _decode_kv_chunk, start=start)
        for cid, dim in enumerate((576, 128))
    )


def packed_four(chunk):
    """Alternate 3, 1, 2, 4, 1, 3, 2 and 1 real lanes so every partial capture replays."""
    lengths = [6 * chunk, chunk + 704, chunk + 896, 6 * chunk + 1344]
    groups = ((0, 1, 2), (0,), (3, 3), (0, 1, 2, 3), (0,), (3, 3, 0), (0, 3), (3,))
    return packed_schedule(chunk, 4, lengths, groups)


def single_forward(chunk):
    """Interleave two users with a partial final chunk."""
    return packed_schedule(chunk, 1, [2 * chunk, chunk + 704], ((0,), (1,), (0,), (1,)))


def completion_runtime():
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    return TtKimiK3Runtime


def packing_case():
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking

    def fields(chunks, record=None):
        packing = MoEBlockPacking(forward_metadata=record) if record is not None else MoEBlockPacking(chunks=chunks)
        return dict(forward_chunks=len(chunks), **packing.ffn_kwargs())

    return fields, None
