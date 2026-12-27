# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_rows_attend`` with checkpoint QSA layer 3's out-projection against exact attention, beside the chain it replaces
(the selection rows as given, sparse_sdpa, the fused post-attention, the out-projection linear), for disjoint, shared and
short selections and every position modulo a block; then the traced times of both. Env: QWEN38_FUSED_DEVICE_TEST=1. Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import upload
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows, qsa_rows_attend, row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ROWS, TP, HEADS, DIM, ENTRIES, TOPK = 4, 4, 6, 256, 2080, 512
CACHE, NO_ENTRY = 32768, 0xFFFFFFFF
QG_FIRST, QG_WIDTH = 8, 3840


def _shards(tensor):
    return [ttnn.to_torch(t).double() for t in ttnn.get_device_tensors(tensor)]


def _error(got, want):
    return float((got - want).norm() / want.norm())


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_qsa_rows_attend(tp_harness):
    mesh = tp_harness.mesh_device
    row_ccl.reserve_rows(ROWS)
    row_ccl.prepare(mesh)
    assert qsa_rows_attend.serves(mesh, ROWS)
    attention = tp_harness.build_builder().build_backbone_layer(3).attention
    out = [w[0, 0, : HEADS * DIM, :2560] for w in _shards(attention.weights.out)]
    packed = row_ccl.packed_partial(mesh)
    rng = torch.Generator().manual_seed(5)
    # keys with a common direction, as a cache's: the scores are far from zero mean and a few entries dominate
    cache_host = torch.randn(1, 1, CACHE, 2 * DIM, generator=rng)
    cache_host[..., DIM:] += 2.0
    cache_host = cache_host.to(torch.bfloat16)
    cache = upload(mesh, cache_host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    qg_shard = ttnn.create_sharded_memory_config(
        (32, QG_WIDTH // 8),
        ttnn.CoreGrid(x=8, y=1),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    def chain(query, qg, selection):
        attended = ttnn.transformer.sparse_sdpa(
            query, cache, selection, DIM, kv_format=ttnn.transformer.SparseKVFormat.BF16, scale=DIM**-0.5,
            k_chunk_size=32, compute_kernel_config=attention.compute_config, q_zero_prefix=DIM, valid_tokens=ROWS,
            k_tilize_helpers=4,
        )  # fmt: skip
        gated = qsa_rows.post_attention_rows(
            attended, qg, memory_config=attention.out_act_memory_config, qg_first=QG_FIRST
        )
        partial = ttnn.linear(
            gated, attention.weights.out, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=attention.out_program_config, compute_kernel_config=attention.projection_compute_config,
        )  # fmt: skip
        ttnn.deallocate(attended)
        ttnn.deallocate(gated)
        return partial

    cases, singles = {}, {}
    # label, position, spread of the queries, share of its blocks that a row selects from a common pool
    for label, position, spread, common in (
        ("disjoint", 30000, 1.0, 0.0),
        ("shared", 32764, 1.0, 1.0),
        ("half", 20001, 8.0, 0.5),
        ("whole", 2046, 1.0, 0.0),
        ("short", 402, 1.0, 0.0),
        ("first", 0, 1.0, 0.0),
    ):
        query_host = torch.zeros(1, 32, 32, 2 * DIM)
        query_host[0, :HEADS, :ROWS, DIM:] = torch.randn(HEADS, ROWS, DIM, generator=rng) * spread + 1.0
        query_host = query_host.to(torch.bfloat16)
        qg_host = torch.randn(1, 1, 32, QG_WIDTH, generator=rng).to(torch.bfloat16)
        ids = torch.full((1, 1, 32, ENTRIES), NO_ENTRY, dtype=torch.int64)
        blocks = torch.zeros(1, 1, ROWS, TOPK, dtype=torch.int64)
        pool = torch.randperm((position + 1) // 4, generator=rng)
        for r in range(ROWS):
            complete, count = (position + r + 1) // 4, min((position + r + 1) // 4, TOPK)
            own = torch.randperm(complete, generator=rng)
            if complete > TOPK:
                shared = pool[: int(common * TOPK)]
                own = torch.cat([shared, own[~torch.isin(own, shared)]])
            blocks[0, 0, r, :count] = own[:count]
            tokens = torch.cat(
                [(own[:count, None] * 4 + torch.arange(4)).reshape(-1), torch.arange(complete * 4, position + r + 1)]
            )
            ids[0, 0, r, : len(tokens)] = tokens
        query = upload(mesh, query_host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        qg = upload(mesh, qg_host, ttnn.bfloat16, memory_config=qg_shard)
        selection = upload(mesh, ids, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        block_ids = upload(mesh, blocks, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        start = upload(mesh, torch.full((1, 1, 1, 1), position), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        cases[label] = (query, qg, selection, block_ids, start)
        gate = torch.sigmoid(qg_host[0, 0, :ROWS, QG_FIRST * 32 : QG_FIRST * 32 + HEADS * 512].double())
        gated = torch.zeros(ROWS, HEADS, DIM, dtype=torch.float64)
        for r in range(ROWS):
            rows = cache_host[0, 0, ids[0, 0, r][ids[0, 0, r] != NO_ENTRY]].double()
            weights = torch.softmax(query_host[0, :HEADS, r, DIM:].double() @ rows[:, DIM:].T / DIM**0.5, dim=-1)
            gated[r] = weights @ rows[:, :DIM] * gate[r].reshape(HEADS, 2, DIM)[:, 1]
        want = [gated.reshape(ROWS, -1) @ w for w in out]
        qsa_rows_attend.run(query, block_ids, start, cache, qg, QG_FIRST + 8, attention.weights.out, packed)
        got = [p.reshape(TP, -1)[:, : ROWS * 640].reshape(TP, 20, 2, ROWS, 16) for p in _shards(packed)]
        got = [g.permute(3, 0, 1, 2, 4).reshape(ROWS, 2560) for g in got]
        partial = chain(query, qg, selection)
        other = [p[0, 0, :ROWS, :2560] for p in _shards(partial)]
        ttnn.deallocate(partial)
        rows_error = [round(max(_error(got[d][r], want[d][r]) for d in range(TP)), 5) for r in range(ROWS)]
        chain_error = [round(max(_error(other[d][r], want[d][r]) for d in range(TP)), 5) for r in range(ROWS)]
        # the draft's form: row 0 alone
        one = upload(mesh, blocks[:, :, :1], ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        singles[label] = one
        qsa_rows_attend.run(query, one, start, cache, qg, QG_FIRST + 8, attention.weights.out, packed, rows=1)
        got = [p.reshape(TP, -1)[:, : ROWS * 640].reshape(TP, 20, 2, ROWS, 16) for p in _shards(packed)]
        got = [g.permute(3, 0, 1, 2, 4).reshape(ROWS, 2560) for g in got]
        single = max(_error(got[d][0], want[d][0]) for d in range(TP))
        logger.info(f"RESULT {label}: one row's error {single:.5f}")
        assert single < 0.012, label
        logger.info(f"RESULT {label}: partial error by row {rows_error}, chain {chain_error}")
        assert max(rows_error) < max(0.012, 1.2 * max(chain_error)), label

    def timed(label, op, reps=20):
        op()
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(reps):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e6 / reps)
        ttnn.release_trace(mesh, trace)
        logger.info(f"RESULT {label}: {statistics.median(times[1:]):.2f} us (min {min(times[1:]):.2f})")

    for label in ("disjoint", "shared", "whole", "short"):
        query, qg, selection, block_ids, start = cases[label]
        timed(f"{label} chain", lambda: ttnn.deallocate(chain(query, qg, selection)))
        timed(
            f"{label} fused",
            lambda: qsa_rows_attend.run(
                query, block_ids, start, cache, qg, QG_FIRST + 8, attention.weights.out, packed
            ),
        )
        timed(
            f"{label} fused, one row",
            lambda: qsa_rows_attend.run(
                query, singles[label], start, cache, qg, QG_FIRST + 8, attention.weights.out, packed, rows=1
            ),
        )
