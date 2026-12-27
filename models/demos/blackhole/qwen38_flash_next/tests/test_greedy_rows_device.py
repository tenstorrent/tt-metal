# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``greedy_rows`` on random logits (ties, negative rows, signed zeros, maxima at the shard and tile edges) against the
same rule in torch: ids, accepted drafts, embedding rows; and ``pick_row``. Prints RESULT lines with the traced times."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_rows as gr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)
TP, V, L = 4, 62080, 640


def _up(mesh, host, dtype, layout, dim=None):
    mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
    return ttnn.from_torch(
        host, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _down(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


def _logits(case, rows, rng):
    x = (torch.randn(rows, TP * V, generator=rng) * 3).to(torch.bfloat16).float()
    if case == "ties":  # many equal maxima, on one device and across devices
        x = x.clamp(max=9.0)
    elif case == "negative":
        x = -x.abs() - 0.5
    elif case == "zeros":  # the maximum is a zero, of either sign
        x = -x.abs().clamp(min=1.0)
        x[:, 5::977] = -0.0
        x[:, 77777::1313] = 0.0
    elif case == "edges":
        for r, at in enumerate((0, V - 1, V, TP * V - 1, 2 * V + 15, 2 * V + 16, 31, 32)[:rows]):
            x[r, at] = 50.0
    return x.to(torch.bfloat16).float()


def _want(x):
    values = x.reshape(-1, TP, V)
    index = torch.stack([torch.stack([(v == v.max()).nonzero()[0, 0] for v in row]) for row in values])
    owner = torch.argmax(values.amax(-1) - torch.arange(TP) * gr.TIE_BREAK, dim=-1)
    return owner * V + index.gather(1, owner[:, None])[:, 0]


def _maxima(mesh, x):
    """Every device's pages ``[1, 1, rows, 16]`` as ``lanes_head`` writes them: the largest logit's bits, its lowest id."""

    values = x.reshape(-1, TP, V)
    pages = torch.zeros(TP, 1, x.shape[0], 16, dtype=torch.int32)
    for r, row in enumerate(values):
        for d, v in enumerate(row):
            pages[d, 0, r, 0] = v.max().view(torch.int32)
            pages[d, 0, r, 1] = (v == v.max()).nonzero()[0, 0]
    return _up(mesh, pages, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dim=0)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_greedy_rows(mesh_device):
    mesh = mesh_device
    row_ccl.prepare(mesh, 4)
    res = gr.resources(mesh)
    rng = torch.Generator().manual_seed(3)
    rm, tile, fp32 = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.float32
    table = torch.randn(4 * V + 1, TP * L, generator=rng).to(torch.bfloat16)
    columns = _up(mesh, table[None, None], ttnn.bfloat16, rm, dim=3)
    source = torch.randn(1, 4, 32, TP * L, generator=rng).to(torch.bfloat16)
    rows32 = _up(mesh, source, ttnn.bfloat16, tile, dim=3)
    timed = {}
    for rows in (1, 4, 5):
        for case in ("plain", "ties", "negative", "zeros", "edges"):
            x = _logits(case, rows, rng)
            want = _want(x)
            logits = _up(mesh, x[None, None], ttnn.bfloat16, tile, dim=3)
            out = gr.greedy_rows(res, None, rows=rows, table=columns, maxima=_maxima(mesh, x))
            for lanes in _down(out.lanes):
                assert torch.equal(lanes.reshape(-1)[:rows].long(), want), (case, "maxima")
            for accepted in range(rows):
                drafts = torch.full((32,), -1.0)
                drafts[: rows - 1] = want[: rows - 1].float()
                if accepted < rows - 1:
                    drafts[accepted] += 1
                drafts = _up(mesh, drafts.reshape(1, 1, 1, 32), fp32, rm)
                index = _up(mesh, torch.full((1, 1, 1, 1), accepted), ttnn.uint32, rm)
                if rows == 1:
                    out = gr.greedy_rows(res, logits, rows=1, table=columns)
                    assert all(int(v) == int(want[0]) for v in _down(out.lanes)), case
                    got = torch.cat(_down(out.embedding), -1).reshape(1, -1)
                    assert torch.equal(got, table[want]), case
                    continue
                out = gr.greedy_rows(res, logits, rows=rows, drafts=drafts, table=columns)
                for d in range(TP):
                    lanes = _down(out.lanes)[d].reshape(-1)
                    assert torch.equal(lanes[:rows].long(), want) and bool((lanes[rows:] == -1).all()), case
                    a = _down(out.accept.tile)[d]
                    assert float(a.reshape(-1)[0]) == accepted == int(_down(out.accept.index)[d])
                    assert float(_down(out.accept.lane)[d]) == accepted
                    assert int(_down(out.accept.next_token)[d]) == int(want[accepted])
                assert torch.equal(torch.cat(_down(out.embedding), -1)[0, 0, :rows], table[want]), case
                one = gr.greedy_rows(res, logits, rows=rows, pick=index, table=columns)
                assert all(int(v) == int(want[accepted]) for v in _down(one.lanes)), (case, accepted)
                assert torch.equal(torch.cat(_down(one.embedding), -1).reshape(-1), table[want[accepted]])
                picked = fp_zeros(mesh)
                gr.pick_row(rows32, index, picked)
                assert torch.equal(torch.cat(_down(picked), -1)[0, :, 0], source[0, :, accepted])
        logger.info(f"RESULT {rows} rows: exact")
        timed[f"{rows} rows"] = lambda x=logits, r=rows: gr.greedy_rows(res, x, rows=r, table=columns)
    timed["pick_row"] = lambda: gr.pick_row(rows32, index, picked)
    for label, op in timed.items():
        op()
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(20):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) / 20 * 1e6)
        ttnn.release_trace(mesh, trace)
        logger.info(f"RESULT {label}: {statistics.median(times):.2f} us")


def fp_zeros(mesh):
    return _up(mesh, torch.zeros(1, 4, 1, TP * L), ttnn.bfloat16, ttnn.TILE_LAYOUT, dim=3)
