# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_span`` (the verify's boundary between two halves as one program) on random weights against the same arithmetic in
torch, repeated calls (the residual moves in place, both landing parities), then its traced time. Prints RESULT lines."""

import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_weight_memory_config
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import (
    gdn_in,
    gr_span,
    halfprog,
    row_ccl,
    split_routed,
    transient_l1,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

TP, ROWS, B, H, L = 4, 4, 4, 2560, 640  # ROWS: set by the test
EPS = 1e-6
AHEAD_KERNEL = str(Path(__file__).parent / "kernels" / "weights_ahead.cpp")


def _upload(mesh, host, dtype, dim=None, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
    return ttnn.from_torch(
        host, dtype=dtype, layout=layout, device=mesh, memory_config=memory_config, mesh_mapper=mapper
    )


def _shards(tensor):
    return [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(tensor)]


def _packed(partials):
    """[TP, ROWS, 2560] -> row_ccl's packed partial host tensor [TP, 1, TP, 2560]: page d = slice d's packed rows."""

    faces = partials.reshape(TP, ROWS, TP, 20, 2, 16).permute(0, 2, 3, 4, 1, 5)  # [src][slice][tile][face][row][16]
    return faces.reshape(TP, 1, TP, ROWS * L)


class Reference:
    def __init__(self, rng):
        self.gamma = (1.0 + 0.2 * torch.randn(1, B, 1, H, generator=rng)) / B
        self.down = torch.randn(TP, B * L, 384, generator=rng) * 0.02
        self.down[:, :, 324:] = 0
        self.up = torch.randn(TP, 384, B * L, generator=rng) * 0.05
        self.up[:, 320:] = 0

    def span(self, x, partials, inj):
        """x [B, ROWS, H], partials [TP, ROWS, H], inj [ROWS, B]."""

        block = partials.sum(0)
        x = x + block[None] * inj.T[:, :, None]
        n = x * self.gamma[0] * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
        n_dev = n.reshape(B, ROWS, TP, L).permute(2, 1, 0, 3).reshape(TP, ROWS, B * L)
        q = torch.einsum("drk,dkc->rc", n_dev, self.down)
        lr = torch.nn.functional.silu(q[:, :320])
        new_inj = 2 * torch.sigmoid(q[:, 320:324])
        gate = torch.sigmoid(torch.einsum("rk,dkn->drn", lr, self.up[:, :320]))
        hidden = (gate * n_dev).reshape(TP, ROWS, B, L).sum(2).permute(1, 0, 2).reshape(ROWS, H)
        return x, hidden, new_inj


def _error(got, want):
    return float((got - want).norm() / want.norm())


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 32 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
@pytest.mark.parametrize("rows", gr_span.SPAN_ROWS)
def test_gr_span(mesh_device, rows, monkeypatch):
    global ROWS
    ROWS = rows
    mesh = mesh_device
    if ROWS <= row_ccl.ROWS_MAX:
        row_ccl.reserve_rows(ROWS)
    res = gr_span.resources(mesh, ROWS)
    res.reserve_preload(split_routed.ROUTER_RUN_BYTES)  # of the group: before its layout
    transient_l1.group(mesh).allocate()
    projection = gdn_in.rows_resources(mesh, ROWS)
    logger.info(f"RESULT workers {res.workers} hub {res.hub} in-proj {projection.placement.worker_cores}")
    rng = torch.Generator().manual_seed(7)
    ref = Reference(rng)
    blocked = torch.stack([gr_span.block_weights(ref.down[d], ref.up[d]) for d in range(TP)])[:, None]
    weights = _upload(mesh, blocked, ttnn.bfloat8_b, dim=0)
    gamma = _upload(mesh, ref.gamma.expand(1, B, 32, H).contiguous(), ttnn.float32, dim=3)
    x = torch.randn(B, ROWS, H, generator=rng).to(torch.bfloat16).float()
    tile_rows = torch.zeros(1, B, 32, H)
    tile_rows[0, :, :ROWS] = x
    residual = _upload(mesh, tile_rows, ttnn.bfloat16, dim=3)
    inj = 2 * torch.sigmoid(torch.randn(ROWS, B, generator=rng)).to(torch.bfloat16).float()
    inj_tile = torch.zeros(1, 1, 32, B)
    inj_tile[0, 0, :ROWS] = inj
    injection = _upload(mesh, inj_tile, ttnn.bfloat16)
    packed = res.packed
    for step in range(5):
        partials = (torch.randn(TP, ROWS, H, generator=rng) * 0.3).to(torch.bfloat16).float()
        host = _upload(mesh, _packed(partials), ttnn.bfloat16, dim=0, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy(host, packed)
        ttnn.deallocate(host)
        hidden, new_injection = gr_span.gr_span(
            res, packed, residual, injection, weights, gamma, epsilon=EPS, out_memory_config=ttnn.L1_MEMORY_CONFIG
        )
        x, want, inj = ref.span(x, partials, inj)
        got_x = torch.cat(_shards(residual), dim=3)
        assert not got_x[:, :, ROWS:].any(), "residual rows past the valid ones changed"
        errors = {
            "residual": _error(got_x[0, :, :ROWS], x),
            "hidden": max(_error(h[0, 0], want) for h in _shards(hidden)),
            "injection": max(_error(i[0, 0, :ROWS], inj) for i in _shards(new_injection)),
        }
        by_row = [round(_error(_shards(hidden)[0][0, 0, r], want[r]), 5) for r in range(ROWS)]
        logger.info(f"RESULT step {step} relative errors {errors}, hidden by row {by_row}")
        assert max(errors.values()) < 0.02, errors
        ttnn.deallocate(hidden)
        ttnn.deallocate(injection)
        injection = new_injection

    # each device's own slice (the final mixer's read), for four rows and for one, the partial as a tile row; three rounds
    # a call: the next calls start on either landing parity
    for step, out_rows in enumerate((ROWS, 1, 1, ROWS, ROWS)):
        rows_partial = (torch.randn(TP, ROWS, H, generator=rng) * 0.3).to(torch.bfloat16).float()
        tile_partial = torch.zeros(TP, 1, 32, H)
        tile_partial[:, 0, :ROWS] = rows_partial
        partial = _upload(mesh, tile_partial, ttnn.bfloat16, dim=0)
        hidden, new_injection = gr_span.gr_span(
            res, partial, residual, injection, weights, gamma, epsilon=EPS,
            out_memory_config=ttnn.L1_MEMORY_CONFIG, out_rows=out_rows, gathered=step == 4,
        )  # fmt: skip
        x, want, inj = ref.span(x, rows_partial, inj)
        got = _shards(hidden)
        got = got[0][0, 0] if step == 4 else torch.cat(got, dim=3)[0, 0]
        assert got.shape == (out_rows, H)
        error = _error(got, want[:out_rows])
        logger.info(f"RESULT local rows {out_rows}: relative error {error}")
        assert error < 0.02
        ttnn.deallocate(partial)
        ttnn.deallocate(hidden)
        ttnn.deallocate(injection)
        injection = new_injection

    # the same boundary with the GDN projection workers in the program: against the matmul of the gathered rows
    qkvzab = torch.randn(1, 1, H, TP * 4160, generator=rng) * 0.02
    proj = _upload(
        mesh,
        qkvzab,
        ttnn.bfloat8_b,
        dim=3,
        memory_config=dram_sharded_weight_memory_config(mesh, H, 4160, num_workers_per_dram_bank=2),
    )
    qkv = _upload(mesh, torch.zeros(1, 1, 32, H), ttnn.bfloat16)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 4160]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
    )
    consumer = gdn_in.rows_consumer(proj, out, projection, qkv=qkv)
    if ROWS > row_ccl.ROWS_MAX:  # the lanes' form
        consumer, out = gdn_in.lanes_consumer(proj, ROWS)
    _, new_injection = gr_span.gr_span(res, packed, residual, injection, weights, gamma, epsilon=EPS, consumer=consumer)
    x, want, inj = ref.span(x, partials, inj)
    for d, got in enumerate(_shards(out)):
        error = _error(got[0, 0, :ROWS], want @ qkvzab[0, 0, :, d * 4160 : (d + 1) * 4160])
        logger.info(f"RESULT projection device {d}: relative error {error}")
        assert error < 0.03
    # every core of the grid has the rows in its stage, the hub too: the next program may take them there
    for d, page in enumerate(ttnn.get_device_tensors(res.stage.tensor)):
        stage = (
            ttnn.to_torch(page)
            .float()
            .reshape(page.shape[2], -1)[:, : ROWS * H]
            .reshape(-1, 80, 2, ROWS, 16)
            .permute(0, 3, 1, 2, 4)
            .reshape(-1, ROWS, H)
        )
        off = [i for i, held in enumerate(stage) if _error(held, want) > 0.02]
        logger.info(f"RESULT stage device {d}: {len(stage)} cores, without the rows: {off}")
        assert not off

    # what the program before read of the weights: all, some or no blocks; one with less room than its
    # weights streams through the region
    for width, room, cases in ((4160, 240, (0, 6, 10)), (3840, 240, (0, 6, 10)), (3840, 168, (0, 3, 7))):
        monkeypatch.setattr(gdn_in, "HELD_TILES_MAX", room)
        host = torch.randn(1, 1, H, TP * width, generator=rng) * 0.02
        memory = dram_sharded_weight_memory_config(mesh, H, width, num_workers_per_dram_bank=2)
        weight = _upload(mesh, host, ttnn.bfloat8_b, dim=3, memory_config=memory)
        for blocks in cases:
            held = gdn_in.WeightAhead.allocate(weight, res, weights)
            assert held.whole == (room == 240)
            blocks = min(blocks, held.blocks)
            cores = halfprog.core_set(list(held.runs))
            runtime = [(ttnn.CoreCoord(*c), [*held.args(c), blocks]) for c in held.runs]
            kernel = fp.reader_kernel(AHEAD_KERNEL, cores, [], runtime, defines=held.defines)
            fp.run_program([weight, held.region], fp.program_descriptor([kernel]))
            taker, projected = gdn_in.lanes_consumer(weight, ROWS, held)
            _, after = gr_span.gr_span(
                res, packed, residual, new_injection, weights, gamma, epsilon=EPS, consumer=taker, held=held
            )
            x, want, inj = ref.span(x, partials, inj)
            ttnn.deallocate(new_injection)
            ttnn.deallocate(held.region)
            new_injection = after
            for d, got in enumerate(_shards(projected)):
                error = _error(got[0, 0, :ROWS], want @ host[0, 0, :, d * width : (d + 1) * width])
                logger.info(f"RESULT width {width}, {blocks} blocks held, device {d}: relative error {error}")
                assert error < 0.03
            ttnn.deallocate(projected)
        ttnn.deallocate(weight)

    def timed(label, op, reps=40):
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
        logger.info(f"RESULT {label}: {statistics.median(times[1:]):.2f} us per program (min {min(times[1:]):.2f})")

    def span():
        hidden, i = gr_span.gr_span(
            res, packed, residual, new_injection, weights, gamma, epsilon=EPS, out_memory_config=ttnn.L1_MEMORY_CONFIG
        )
        ttnn.deallocate(hidden)
        ttnn.deallocate(i)

    def span_local():
        hidden, i = gr_span.gr_span(
            res, packed, residual, new_injection, weights, gamma, epsilon=EPS,
            out_memory_config=ttnn.L1_MEMORY_CONFIG, gathered=False,
        )  # fmt: skip
        ttnn.deallocate(hidden)
        ttnn.deallocate(i)

    def span_projection():
        _, i = gr_span.gr_span(res, packed, residual, new_injection, weights, gamma, epsilon=EPS, consumer=consumer)
        ttnn.deallocate(i)

    if os.environ.get("QWEN38_GR_SPAN_STAMPS") == "1":
        res.stamps = _upload(
            mesh, torch.zeros(1, 1, 1, 42 * 16, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        for label, op in (("tensor", span), ("projection", span_projection)):
            op()
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(20):
                op()
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            for _ in range(3):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            ttnn.release_trace(mesh, trace)
            for d, page in enumerate(ttnn.get_device_tensors(res.stamps)):
                rows_ = (ttnn.to_torch(page).reshape(42, 16).to(torch.int64) & 0xFFFFFFFF).tolist()
                t0 = min(r[0] for r in rows_ if r[0])
                us = lambda r: [round((v - t0) / 1350, 1) if v else None for v in r]
                logger.info(f"RESULT {label} device {d} hub {us(rows_[41])} brisc {us(rows_[40])}")
                if d in (0, 3):
                    for j in (0, 10):
                        logger.info(
                            f"RESULT {label} device {d} worker {j} reader {us(rows_[2 * j])} writer {us(rows_[2 * j + 1])}"
                        )
        res.stamps = None

    span_projection()
    span_local()
    for _ in range(2):
        timed("gr_span to a tensor", span)
        timed("gr_span to the devices' slices", span_local)
        timed("gr_span with the projection", span_projection)
