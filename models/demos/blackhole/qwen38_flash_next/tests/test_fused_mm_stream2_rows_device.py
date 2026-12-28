# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mm_stream2.linear`` at R = 2..8 live rows (the MTP verify rows) against the stock DRAM-sharded decode linear, BIT FOR BIT
on one die: for every shape of the decode table, bf8 / bf16 / bf4 weights, R in {2, 3, 4, 5, 6, 8}, a 32-row tile whose rows
past R are zero (the verify tile, ``live_rows=R``) and the R-row activation (the MoE's 5-row form), the whole 32-row result
tile compared (rows R.. must be the stock op's exact zeros), the fp32 DRAM form (the MoE router), and a trace replay.

Run: QWEN38_FUSED_DEVICE_TEST=1 MESH_DEVICE=P150x8 TT_VISIBLE_DEVICES=<8 ids> pytest this_file -s  (one die opened)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_fused_mm_stream2_device import SHAPES, stock_config
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mm_stream2 as m2

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a device")

BF16 = ttnn.bfloat16
ROWS = [int(r) for r in os.environ.get("MM_ROWS", "2,3,4,5,6,8").split(",")]
OPS = [o for o in os.environ.get("MM_OPS", ",".join(SHAPES)).split(",") if o]


def make_act(device, act_cfg, k, rows, tile_rows, seed):
    """``tile_rows`` logical rows (32: the verify tile, R live rows then zeros; R: the live rows only)."""
    g = torch.Generator().manual_seed(1000 + seed)
    a = torch.zeros(1, 1, tile_rows, k)
    a[:, :, :rows, :] = torch.randn(rows, k, generator=g) * 0.5 * (1 + 0.3 * seed)
    return ttnn.to_memory_config(
        ttnn.from_torch(
            a.to(torch.bfloat16),
            dtype=BF16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        act_cfg,
    )


def host(t, n):
    return ttnn.to_torch(ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)).reshape(-1, t.shape[-1])[:, :n]


def ulp_report(ref, got):
    a, b = ref.float(), got.float()
    return f"max abs {float((a - b).abs().max()):.3e}"


@pytest.mark.xfail(
    strict=False, reason="the first mesh open of a fresh process queries the system mesh before the fabric is up"
)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("attempt", [0, 1])
def test_00_first_open_primer(mesh_device, attempt):
    assert mesh_device is not None


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("op", OPS)
def test_rows_bitwise_vs_stock(mesh_device, op):
    device = mesh_device
    spec = SHAPES[op]
    k, n = spec["k"], spec["n"]
    act_cfg, prog, ccfg, wcfg, nb = stock_config(device, spec)
    g = torch.Generator().manual_seed(11)
    weight = ttnn.from_torch(
        (torch.randn(1, 1, k, n, generator=g) * 0.02).to(torch.bfloat16),
        dtype=spec["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=wcfg,
    )
    kw = dict(memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=prog, compute_kernel_config=ccfg)
    failures = []
    for rows in ROWS:
        for tile_rows in (32, rows):
            before = m2.ROW_CALLS.get((k, n, rows), 0)
            for call in range(4):  # the first calls learn the shape / re-lay the weight (stock); later ones stream
                act = make_act(device, act_cfg, k, rows, tile_rows, call)
                ref = ttnn.linear(act, weight, **kw)
                if call >= 2:  # dirty the L1 the (fresh) streamed output will land on: its rows R.. must still be zeros
                    dirty = ttnn.to_memory_config(
                        ttnn.from_torch(
                            torch.full((1, 1, 32, n), 7.0).to(torch.bfloat16),
                            dtype=BF16,
                            layout=ttnn.TILE_LAYOUT,
                            device=device,
                        ),
                        ref.memory_config(),
                    )
                    ttnn.deallocate(dirty)
                got = m2.linear(act, weight, live_rows=rows, **kw)
                assert tuple(got.shape) == tuple(ref.shape), (tuple(got.shape), tuple(ref.shape))
                assert got.memory_config() == ref.memory_config()
                ref_t, got_t = host(ref, n), host(got, n)
                eq = torch.equal(ref_t.view(torch.int16), got_t.view(torch.int16))
                # the consumers' view: the interleaved copy keeps the whole-tile padded width of the stock op's
                moved, moved_ref = ttnn.to_memory_config(got, ttnn.L1_MEMORY_CONFIG), ttnn.to_memory_config(
                    ref, ttnn.L1_MEMORY_CONFIG
                )
                assert m2.fp._padded_shape(moved) == m2.fp._padded_shape(moved_ref), (
                    m2.fp._padded_shape(moved),
                    m2.fp._padded_shape(moved_ref),
                )
                ttnn.deallocate(moved)
                ttnn.deallocate(moved_ref)
                if not eq:
                    bad = ref_t.view(torch.int16) != got_t.view(torch.int16)
                    failures.append((rows, tile_rows, call, int(bad.sum()), ulp_report(ref_t, got_t)))
                logger.info(f"{op} R={rows} tile_rows={tile_rows} call {call}: bitwise {eq} ({tuple(ref_t.shape)})")
                for t in (act, ref):
                    ttnn.deallocate(t)
                ttnn.deallocate(got)
            assert m2.ROW_CALLS.get((k, n, rows), 0) - before >= 2, f"the streamed program did not run (R={rows})"
    assert not failures, failures


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_router_f32_dram_and_trace(mesh_device):
    """The MoE router's fp32 DRAM form at R live rows (the stock op's rows widened) and a traced replay of the L1 form."""
    device = mesh_device
    spec = SHAPES["router"]
    k, n = spec["k"], spec["n"]
    act_cfg, prog, ccfg, wcfg, nb = stock_config(device, spec)
    g = torch.Generator().manual_seed(12)
    weight = ttnn.from_torch(
        (torch.randn(1, 1, k, n, generator=g) * 0.02).to(torch.bfloat16),
        dtype=spec["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=wcfg,
    )
    kw = dict(memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=prog, compute_kernel_config=ccfg)
    for rows in (4, 5, 8):
        for call in range(4):
            act = make_act(device, act_cfg, k, rows, rows, call)
            ref = ttnn.to_memory_config(ttnn.linear(act, weight, **kw), ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)
            got = m2.linear(act, weight, f32_dram=True, live_rows=rows, **kw)
            if got.dtype != ttnn.float32:  # a stock / warmup call returns the shard
                got = ttnn.to_memory_config(got, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)
            ref_t = ttnn.to_torch(ref).reshape(-1, ref.shape[-1])[:rows, :n]
            got_t = ttnn.to_torch(got).reshape(-1, got.shape[-1])[:rows, :n]
            eq = torch.equal(ref_t, got_t)
            logger.info(f"router f32 R={rows} call {call}: bitwise {eq}")
            assert eq, (rows, call, ulp_report(ref_t, got_t))
    # trace: the verify tile at R = 4
    spec = SHAPES["qsa_proj"]
    k, n = spec["k"], spec["n"]
    act_cfg, prog, ccfg, wcfg, nb = stock_config(device, spec)
    weight = ttnn.from_torch(
        (torch.randn(1, 1, k, n, generator=g) * 0.02).to(torch.bfloat16),
        dtype=spec["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=wcfg,
    )
    kw = dict(memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=prog, compute_kernel_config=ccfg)
    for call in range(3):  # eager warm: re-lay, learn
        act = make_act(device, act_cfg, k, 4, 32, call)
        warm = m2.linear(act, weight, live_rows=4, **kw)
    ref_t = host(ttnn.linear(act, weight, **kw), n)
    streamed = m2.ROW_CALLS.get((k, n, 4), 0)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out = m2.linear(act, weight, live_rows=4, **kw)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        assert m2.ROW_CALLS.get((k, n, 4), 0) == streamed + 1, "the capture did not stream"
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        got_t = host(out, n)
        assert torch.equal(ref_t.view(torch.int16), got_t.view(torch.int16)), "trace replay differs"
    finally:
        ttnn.release_trace(device, trace)


@pytest.mark.skipif(os.environ.get("MM_TIME") != "1", reason="timing study: MM_TIME=1")
@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("op", OPS)
def test_traced_us_vs_stock(mesh_device, op):
    """Traced us per call of the stock linear and of ``mm_stream2.linear`` at R = 1 (the decode row), 4, 5, 8."""
    import json

    from models.demos.blackhole.qwen38_flash_next.tests.moe_experts_support import traced_wall_us

    device = mesh_device
    spec = SHAPES[op]
    k, n = spec["k"], spec["n"]
    act_cfg, prog, ccfg, wcfg, nb = stock_config(device, spec)
    g = torch.Generator().manual_seed(11)
    weight = ttnn.from_torch(
        (torch.randn(1, 1, k, n, generator=g) * 0.02).to(torch.bfloat16),
        dtype=spec["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=wcfg,
    )
    kw = dict(memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=prog, compute_kernel_config=ccfg)
    for rows in (1, 4, 5, 8):
        tile_rows = 1 if rows == 1 else 32
        lr = None if rows == 1 else rows  # the model's calls: the decode row has no live_rows
        act = make_act(device, act_cfg, k, rows, tile_rows, 0)
        for _ in range(3):  # re-lay, learn
            ttnn.deallocate(m2.linear(act, weight, live_rows=lr, **kw))

        def stock_call():
            ttnn.deallocate(ttnn.linear(act, weight, **kw))

        def mine_call():
            ttnn.deallocate(m2.linear(act, weight, live_rows=lr, **kw))

        row = dict(
            op=op,
            rows=rows,
            stock_us=round(traced_wall_us(device, stock_call, replays=200)[0], 2),
            stream2_us=round(traced_wall_us(device, mine_call, replays=200)[0], 2),
        )
        logger.info("TIMING " + json.dumps(row))
