# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The one-row device-token embed on the column-sharded decode table (``embed_device_token_columns``) against the
vocabulary-sharded owner select, on the checkpoint's model I/O weights: every device's hidden slice bitwise for tokens
at each shard boundary, random tokens and an out-of-range token, then the traced per-call cost of both forms.

Env:  QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp).
"""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    EMBEDDING_NAME,
    LOCAL_VOCAB_SIZE,
    TOKEN_ROW_SHAPE,
    VOCAB_SIZE,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)


def _replay_us(mesh, run, count):
    run()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(count):
        run()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e6)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_embedding_columns_against_owner_select(mesh_device, tp_harness):
    builder = tp_harness.build_builder()
    embedding = builder._build_model_io().embedding
    columns = embedding.decode_columns
    assert columns is not None, "QWEN38_EMBED_COLUMNS is off or the weights carry no column table"

    table = tp_harness.checkpoint.tensor(EMBEDDING_NAME)
    bits = table.view(torch.int16)
    odd_zeros = int(((bits & 0x7F80) == 0).logical_and(bits != 0).sum())
    print(f"RESULT embedding_columns table entries with a zero exponent other than +0.0: {odd_zeros}")

    rng = torch.Generator().manual_seed(4401)
    tokens = [0, 1, 17, LOCAL_VOCAB_SIZE - 1, LOCAL_VOCAB_SIZE, 2 * LOCAL_VOCAB_SIZE - 1, 2 * LOCAL_VOCAB_SIZE]
    tokens += [3 * LOCAL_VOCAB_SIZE - 1, 3 * LOCAL_VOCAB_SIZE, VOCAB_SIZE - 1]
    tokens += [int(t) for t in torch.randint(0, VOCAB_SIZE, (22,), generator=rng)]
    rows = [(t, embedding.upload_token_row(t)) for t in tokens]
    beyond = torch.zeros(TOKEN_ROW_SHAPE, dtype=torch.float32)
    beyond[..., 0] = float(VOCAB_SIZE + 5)
    rows.append(
        (
            VOCAB_SIZE + 5,
            ttnn.from_torch(
                beyond,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            ),
        )
    )
    for token, row in rows:
        embedding.decode_columns = None
        owner = embedding.embed_device_token(row)
        embedding.decode_columns = columns
        local = embedding.embed_device_token(row)
        for d, (a, b) in enumerate(zip(download_shards(owner), download_shards(local))):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"token {token}: device {d} differs"
            if token == VOCAB_SIZE + 5:
                assert not a.view(torch.int16).any(), "the out-of-range token must embed to zeros"
            elif d == 0 and token < VOCAB_SIZE:
                expected = table[token, : a.shape[-1]].view(torch.int16)
                assert torch.equal(a.reshape(-1).view(torch.int16), expected), f"token {token}: not the table row"
        ttnn.deallocate(owner)
        ttnn.deallocate(local)
    print(f"RESULT embedding_columns tokens={len(rows)} all_devices_bitwise=True")

    token_row = rows[5][1]

    def run_owner():
        embedding.decode_columns = None
        ttnn.deallocate(embedding.embed_device_token(token_row))

    def run_columns():
        embedding.decode_columns = columns
        ttnn.deallocate(embedding.embed_device_token(token_row))

    per = {"owner_select": [], "columns": []}
    for _ in range(3):
        per["owner_select"].append(
            (_replay_us(mesh_device, run_owner, 40) - _replay_us(mesh_device, run_owner, 10)) / 30
        )
        per["columns"].append(
            (_replay_us(mesh_device, run_columns, 40) - _replay_us(mesh_device, run_columns, 10)) / 30
        )
    embedding.decode_columns = columns
    for name, xs in per.items():
        print(
            f"RESULT embedding_columns {name} per_call_us median {statistics.median(xs):.2f} all {[round(x, 2) for x in xs]}"
        )
