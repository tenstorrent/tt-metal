# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``expert_rows.Prediction`` beside the two users' GDN solve: the guess page it leaves against the same integer scores in
torch, over passes with new rows, votes and scale; then the solve's traced time without and with it (RESULT lines)."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_rows_solve_device import (
    _PARAMS,
    MESH_SHAPE,
    ROWS,
    TP,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_moe_rows_timeline_device import _router_host
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import (
    expert_rows,
    gdn_rows_solve,
    gr_span,
    split_routed,
    transient_l1,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)


def _expected(rows, router, votes, scale, guesses):
    """(scores of the 512 experts, next scale), in kernels/predict_writer.cpp's integers."""

    logits = (rows.float() @ router).to(torch.bfloat16).float()
    largest = torch.trunc(logits * 256).long().max(0).values
    off = largest - scale[0]
    per_eighth = (8 << 16) // max(scale[1], 1)
    scores = ((off * per_eighth >> 16) + votes.clamp(max=32) * 3 // 4).clamp(0, 255)
    return scores, (int(largest.sum()) / 512, int(off.abs().sum()) / 512)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("lanes", (2, 4), ids=("two", "four"))
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_expert_prediction(tp_harness, lanes):
    total = lanes * ROWS
    mesh = tp_harness.mesh_device
    _, layer = tp_harness.build_layer(0)
    gdn, w = layer.attention, layer.mlp.weights
    router = _router_host(w).float()
    res = gr_span.resources(mesh, total)
    buffers = gdn_rows_solve.LaneBuffers(gdn, lanes, ROWS)
    res.reserve_preload(split_routed.ROUTER_RUN_BYTES)
    transient_l1.group(mesh).allocate()
    rng = torch.Generator().manual_seed(3)

    def upload(host, dtype, dim=None, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh, memory_config=memory_config, mesh_mapper=mapper
        )

    state = upload(torch.randn(lanes, TP * 12, 128, 128, generator=rng) * 0.05, ttnn.float32, 1)
    window = upload(torch.randn(1, lanes, 32, TP * 2560, generator=rng), ttnn.bfloat16, 3)
    buffers.counts = upload(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    projected = upload(
        torch.randn(1, 1, 32, TP * 4160, generator=rng), ttnn.bfloat16, 3, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    guess, stage = expert_rows.first_guess(mesh), res.stage.tensor
    prediction = expert_rows.Prediction(w.split_router, w.split_router_plan, guess, res.beside, total)
    guesses = prediction.plan.guesses
    votes_at = (4 * guesses + 63) // 64 * 16  # in words

    def solve(prediction):
        gdn_rows_solve.run_lanes(projected, buffers, state, window, gdn.weights.out, res.packed, prediction)

    def page():
        pages = [ttnn.to_torch(t).reshape(-1).to(torch.int64) for t in ttnn.get_device_tensors(guess)]
        assert all(torch.equal(pages[0], other) for other in pages[1:])
        return pages[0]

    scale, missed = (0, 0), 0
    for index in range(6):
        rows = (torch.randn(total, 2560, generator=rng) + torch.randn(1, 2560, generator=rng)).to(torch.bfloat16)
        tiles = rows.reshape(total, 80, 2, 16).permute(1, 2, 0, 3).reshape(1, 1, 1, -1)
        tiles = torch.nn.functional.pad(tiles, (0, stage.shape[3] - tiles.shape[-1]))  # the marks behind the rows
        tiles = tiles.expand(1, 1, stage.shape[2], -1).contiguous()
        source = upload(tiles, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=stage.memory_config())
        ttnn.copy(source, stage)
        ttnn.deallocate(source)
        votes = torch.randint(0, 60, (512,), generator=rng) * (torch.rand(512, generator=rng) < 0.2)
        host = page().clone()
        word = votes.reshape(-1, 4) * torch.tensor([1, 1 << 8, 1 << 16, 1 << 24])
        host[votes_at : votes_at + 128] = word.sum(1)
        ttnn.copy(upload(host.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), guess)
        if index % 3 == 1:  # a pass without it between: the hub's count of arrivals stays in step
            solve(None)
            ttnn.copy(
                upload(tiles, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=stage.memory_config()), stage
            )
        solve(prediction)
        after = page()
        scores, scale_next = _expected(rows, router, votes, scale, guesses)
        got, best = after[:guesses], scores.topk(guesses).values
        assert len(set(got.tolist())) == guesses
        words = after[votes_at + 128 : votes_at + 130]
        words = torch.where(words >= 1 << 31, words - (1 << 32), words).tolist()
        short = int((best.sort().values - scores[got].sort().values).clamp(min=0).sum())
        logger.info(
            f"RESULT pass {index}: scale {words} against {scale_next}, scores short of the best {short} of {int(best.sum())}"
        )
        assert abs(words[0] - scale_next[0]) < 6 and abs(words[1] - scale_next[1]) < 6
        if index:  # the first pass has no scale: every score is 0 or 255
            assert short <= 0.03 * int(best.sum())
        assert torch.equal(after[votes_at : votes_at + 128], host[votes_at : votes_at + 128])
        scale = tuple(words)

    for label, with_it in (("alone", None), ("with the prediction", prediction)):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(20):
            solve(with_it)
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(8):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e6 / 20)
        ttnn.release_trace(mesh, trace)
        logger.info(f"RESULT solve {label}: {statistics.median(times[1:]):.1f} us")
