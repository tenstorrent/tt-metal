# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``draft_glue``'s programs against torch, bit for bit, with their traced times (RESULT lines)."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import draft_glue

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_draft_glue(mesh_device):
    def up(host, dtype, layout):
        mapper, dram = ttnn.ReplicateTensorToMesh(mesh_device), ttnn.DRAM_MEMORY_CONFIG
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh_device, memory_config=dram, mesh_mapper=mapper
        )

    down = lambda tensor: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]  # noqa: E731
    bf16, fp32, tile, rm = ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    rng = torch.Generator().manual_seed(5)
    runs = {}
    for rows in (4, 5):
        old, raw = (torch.randn(1, 1, 32, 128, generator=rng).to(torch.bfloat16) for _ in range(2))
        window = torch.cat([old[:, :, :3], raw[:, :, :rows]], dim=2)
        for a in range(rows):
            for in_place in (False, True):
                source, other = up(old, bf16, tile), up(torch.ones(1, 1, 32, 128).to(torch.bfloat16), bf16, tile)
                accepted, target = up(torch.full((1, 1, 1, 1), float(a)), fp32, tile), source if in_place else other
                draft_glue.history(accepted, source, up(raw, bf16, tile), target, rows=rows)
                want = torch.zeros(1, 1, 32, 128, dtype=torch.bfloat16)
                want[:, :, :3] = window[:, :, a + 1 : a + 4]
                assert all(torch.equal(got, want) for got in down(target)), (rows, a, in_place)
        inputs = accepted, source, up(raw, bf16, tile), other
        runs[f"history, {rows} rows"] = lambda inputs=inputs, rows=rows: draft_glue.history(*inputs, rows=rows)
    for rows in (4, 5):
        raws = [[torch.randn(1, 1, 32, 128, generator=rng).to(torch.bfloat16) for _ in range(2)] for _ in range(13)]
        old, fresh = (torch.randn(1, n, 4, 640, generator=rng).to(torch.bfloat16) for n in (9, rows))
        for a in range(rows):
            accepted = up(torch.full((1, 1, 1, 1), float(a)), fp32, tile)
            sources = [[up(host, bf16, tile) for host in pair] for pair in raws]
            history = up(old, bf16, tile), up(fresh, bf16, tile)
            draft_glue.commit(accepted, sources, [history], rows=rows)
            for (kept, raw), (target, _) in zip(raws, sources):
                want = torch.zeros(1, 1, 32, 128, dtype=torch.bfloat16)
                want[:, :, :3] = torch.cat([kept[:, :, :3], raw[:, :, :rows]], dim=2)[:, :, a + 1 : a + 4]
                assert all(torch.equal(got, want) for got in down(target)), (rows, a)
            want = torch.cat([old, fresh], dim=1)[:, a + 1 : a + 10]
            assert all(torch.equal(got, want) for got in down(history[0])), (rows, a)
        inputs = accepted, sources, [history]
        runs[f"commit, {rows} rows"] = lambda inputs=inputs, rows=rows: draft_glue.commit(*inputs, rows=rows)
    for k in (2, 3, 4):
        readback = torch.randint(0, 248320, (1, 1, 1, 35), generator=rng).float()
        further = torch.randint(0, 248320, (k - 1,), generator=rng).float()
        lanes = [up(value.reshape(1, 1, 1, 1), fp32, rm) for value in further]
        shapes = (((1, 1, 1, 67), rm), ((1, 1, 1, 32), tile), ((1, 1, 1, 32), rm))
        outputs = [up(torch.full(shape, 7.0), fp32, layout) for shape, layout in shapes]
        inputs = up(readback, fp32, rm), lanes, *outputs
        draft_glue.assemble(*inputs)
        tokens = torch.full((33,), -1.0)
        tokens[: k + 1] = torch.cat([readback.flatten()[1:3], further])
        wanted = torch.cat([readback.flatten(), tokens[:32]]), tokens[:32], tokens[1:]
        for output, want in zip(outputs, wanted):
            assert all(torch.equal(got.flatten(), want) for got in down(output)), k
        runs[f"assemble, {k} drafts"] = lambda inputs=inputs: draft_glue.assemble(*inputs)
    for a in range(5):
        ids = torch.randint(0, 248320, (32,), generator=rng).float()
        lanes = [up(torch.full((1, 1, 1, 1), value), fp32, rm) for value in (float(a), 248319.0, 77.0)]
        accepted = up(torch.full((1, 1, 1, 1), 7.0), fp32, tile)
        position = up(torch.full((1, 1, 1, 1), 65000 + a, dtype=torch.int32), ttnn.uint32, rm)
        inputs = *lanes, up(ids.reshape(1, 1, 1, 32), fp32, rm), accepted, position
        want = torch.cat([torch.tensor([float(a), 248319.0, 77.0]), ids])
        assert all(torch.equal(got.flatten(), want) for got in down(draft_glue.finish(*inputs))), a
        assert all(float(got.flatten()[0]) == a for got in down(accepted))
        assert all(int(got.flatten()[0]) == 65000 + 2 * a + 1 for got in down(position)), a
    runs["finish"] = lambda: draft_glue.finish(*inputs)
    for name, run in runs.items():
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        for _ in range(100):
            run()
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        times = []
        for _ in range(5):
            ttnn.synchronize_device(mesh_device)
            started = time.perf_counter()
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - started) * 1e4)
        ttnn.release_trace(mesh_device, trace)
        logger.info(f"RESULT {name}: exact, {statistics.median(times):.2f} us")
