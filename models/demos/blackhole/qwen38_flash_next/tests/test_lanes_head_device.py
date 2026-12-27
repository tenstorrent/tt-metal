# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lanes_head`` (the LM head beside the final mixer's program) on random weights: every row's id and logit on each device
against torch on the hidden rows the same mixer call gives alone, then the traced times. Prints RESULT lines."""

import os
import statistics
import struct
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests import test_gr_span_device as span_test
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_span, lanes_head, lm_head, transient_l1

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

TP, B, H = 4, 4, 2560
TOP = lanes_head.TOP_MAX


def traced_us(mesh, call, calls=20):
    call()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(calls):
        call()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    for _ in range(6):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times.append((time.perf_counter() - start) * 1e6 / calls)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times[1:])


@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows_of_tile", [4, 8])  # one user's program and two users'
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 32 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_lanes_head(mesh_device, rows_of_tile):
    mesh, upload, ROWS = mesh_device, span_test._upload, rows_of_tile
    span_test.ROWS = ROWS
    res = gr_span.resources(mesh, ROWS)
    transient_l1.group(mesh).allocate()
    rng = torch.Generator().manual_seed(7)
    ref = span_test.Reference(rng)
    blocked = torch.stack([gr_span.block_weights(ref.down[d], ref.up[d]) for d in range(TP)])[:, None]
    weights = upload(mesh, blocked, ttnn.bfloat8_b, dim=0)
    gamma = upload(mesh, ref.gamma.expand(1, B, 32, H).contiguous(), ttnn.float32, dim=3)
    vocabulary = torch.randn(H, lm_head.LOCAL_VOCAB, generator=rng).to(torch.bfloat16)
    columns = [vocabulary.roll(977 * d, dims=1) for d in range(TP)]
    head = ttnn.from_torch(
        lm_head.blocked_host(columns),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=lm_head.blocked_memory_config(mesh),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )
    assert lanes_head.serves(res, head, ROWS)
    vocabulary = vocabulary.double()

    def inputs():
        x = torch.zeros(1, B, 32, H)
        x[0, :, :ROWS] = torch.randn(B, ROWS, H, generator=rng)
        injection = torch.zeros(1, 1, 32, B)
        injection[0, 0, :ROWS] = 1.0
        partials = (torch.randn(TP, ROWS, H, generator=rng) * 0.3).to(torch.bfloat16).float()
        packed = upload(mesh, span_test._packed(partials), ttnn.bfloat16, dim=0, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy(packed, res.packed)
        return x, upload(mesh, injection, ttnn.bfloat16)

    def call(residual, injection, **output):
        hidden, new = gr_span.gr_span(res, res.packed, residual, injection, weights, gamma, epsilon=1e-6, **output)
        ttnn.deallocate(new)
        return hidden

    for step, rows in enumerate((ROWS, 2, ROWS, 1, 2)):
        x, injection = inputs()
        residual = upload(mesh, x, ttnn.bfloat16, dim=3)
        hidden = call(residual, injection, out_memory_config=ttnn.L1_MEMORY_CONFIG)
        want = span_test._shards(hidden)[0][0, 0, :rows].double()
        ttnn.deallocate(hidden)
        residual = upload(mesh, x, ttnn.bfloat16, dim=3)
        consumer, best = lanes_head.consumer(res, head, rows)
        call(residual, injection, consumer=consumer)
        logits = want @ vocabulary
        exact = 0
        for d, page in enumerate(ttnn.get_device_tensors(best)):
            page = ttnn.to_torch(page).reshape(rows, -1).long() & 0xFFFFFFFF
            assert not page[:, 2:].any()
            for r in range(rows):
                value = struct.unpack("<f", struct.pack("<I", int(page[r, 0])))[0]
                largest, at = logits[r].roll(977 * d).max(0)
                own = float(logits[r].roll(977 * d)[int(page[r, 1])])
                exact += int(page[r, 1]) == int(at)
                scale = float(logits[r].std())
                assert abs(own - float(largest)) < 0.05 * scale, (step, d, r, own, float(largest))
                assert abs(value - own) < 0.05 * scale, (step, d, r, value, own)
        logger.info(f"RESULT step {step}: {rows} rows, {exact} of {TP * rows} ids exactly torch's")
        assert exact >= TP * rows * 3 // 4
        residual = upload(mesh, x, ttnn.bfloat16, dim=3)
        consumer, lists = lanes_head.consumer(res, head, rows, top=TOP)
        call(residual, injection, consumer=consumer)
        for d, (page, one) in enumerate(zip(ttnn.get_device_tensors(lists), ttnn.get_device_tensors(best))):
            words, one = ttnn.to_torch(page).reshape(rows, TOP).long() & 0xFFFFFFFF, ttnn.to_torch(one).reshape(
                rows, -1
            )
            assert bool((words[:, :-1] > words[:, 1:]).all())  # descending, every id once
            values, ids = lanes_head.entries(words)
            assert torch.equal(values[:, 0].view(torch.int32), one[:, 0].int()) and torch.equal(
                ids[:, 0], one[:, 1].long()
            )
            for r in range(rows):
                own, scale = logits[r].roll(977 * d), float(logits[r].std())
                assert float((own[ids[r]] - values[r].double()).abs().max()) < 0.05 * scale
                left = own.clone()
                left[ids[r]] = -torch.inf
                assert float(left.max()) < float(values[r, -1]) + 0.05 * scale, (step, d, r)
        ttnn.deallocate(lists)
        ttnn.deallocate(best)

    def mixer():
        ttnn.deallocate(call(residual, injection, out_memory_config=ttnn.L1_MEMORY_CONFIG, out_rows=32, gathered=False))

    def both():
        consumer, best = lanes_head.consumer(res, head, ROWS)
        call(residual, injection, consumer=consumer)
        ttnn.deallocate(best)

    def lists():
        consumer, best = lanes_head.consumer(res, head, ROWS, top=TOP)
        call(residual, injection, consumer=consumer)
        ttnn.deallocate(best)

    logger.info(f"RESULT with {TOP} logits a row {traced_us(mesh, lists):.1f} us")
    logger.info(f"RESULT mixer {traced_us(mesh, mixer):.1f} us, with the head {traced_us(mesh, both):.1f} us")
