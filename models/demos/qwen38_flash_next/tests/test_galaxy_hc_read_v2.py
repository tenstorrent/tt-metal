# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The merged hyper-connection read (QWEN38_HC_READ_V2, tt/fused/hc_read.py hc_read_v2, Task 137) on the Galaxy (8, 4),
at decode shapes (a mesh row's 4 users in one tile row), real Flash-Next dims, random weights.

The merged read runs the same LLK sequences on the same data in the same order as today's two programs (hc_read_a +
hc_read_b; host emulation tests/test_hc_read_v2.py), so every case is BIT FOR BIT against them:
- read: the attention and the MoE hyper-connections (forward_pre: x and gains) and the final mixer (mix: x);
- write: the boundary's fused_write stage in front (DecodeBoundary, y given: h', x, g'), with the MoE's bf16 and the
  GDN's fp32 block output (the fp32 y rounded to bf16 inside the program).
Each then captures the merged read in a trace and replays it on rewritten inputs (equal to the eager two programs), and
times both reads as N calls in one trace replayed REPLAYS times:

    HCV2_RESULT <case> us_v1=<two programs per call> us_v2=<merged read per call> bitwise=1

(a runbook greps it).
"""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import boundary_reference as bref
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection

TP_AXIS = 1
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)
TRACE_REGION_BYTES = 64 << 20
REFERENCE_PCC = 0.999  # the merged read vs the torch read (its sum order differs from the device's)
CALLS_PER_TRACE = 16  # reads captured in one timed trace
REPLAYS = 50
BLOCK_DTYPES = [ttnn.bfloat16, ttnn.float32]
BLOCK_IDS = ["moe_bf16", "gdn_fp32"]


def _result(case, **metrics):
    print("HCV2_RESULT " + case + " " + " ".join(f"{k}={v}" for k, v in metrics.items()), flush=True)


def _hc(mesh, cfg, seed, combine=True):
    module = ref.hyper_connection(cfg, seed=seed, combine=combine)
    hc = HyperConnection(
        mesh,
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_lowrank,
        ref.state_dict(module),
        eps=cfg.rms_norm_eps,
        combine=combine,
        fused=True,
    )
    return hc, module


def _residual(mesh, cfg, seed):
    rows, cols = mesh.shape
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    return (torch.randn(rows, cols, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)


def _rewrite(mesh, t, host, dtype=ttnn.bfloat16):
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, None))
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), t)


def _read(mesh, outputs):
    return [None if t is None else per_device(mesh, t) for t in outputs]


def _free(outputs):
    for t in outputs:
        if t is not None:
            ttnn.deallocate(t)


def _assert_equal(actual, expected, names, what):
    for name, a, b in zip(names, actual, expected):
        if a is None or b is None:
            assert a is None and b is None, f"{what} {name}: one side is None"
            continue
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{what} {name}: merged read vs two programs")


def _time_trace(mesh, call):
    """us per call: CALLS_PER_TRACE calls captured in one trace, replayed REPLAYS times (first replay untimed)."""
    _free(call())  # compile and warm the program cache outside the trace
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = [call() for _ in range(CALLS_PER_TRACE)]
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        start = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        elapsed = time.perf_counter() - start
    finally:
        ttnn.release_trace(mesh, trace_id)
    for out in outs:
        _free(out)
    return elapsed / (REPLAYS * CALLS_PER_TRACE) * 1e6


def _on(hc, merged):
    hc.read_v2 = merged
    return hc


# ================================================================================================= the read alone


def _read_call(hc, h, combine):
    if combine:
        return lambda: list(hc.forward_pre(h))
    return lambda: [hc.mix(h), None]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("case", ["attn", "mlp", "mixer"])
def test_the_merged_read_is_the_two_programs(mesh_device, case):
    """forward_pre (attention / MoE hyper-connection) or mix (final mixer) with hc_read_v2 vs without: bit for bit,
    traced replay on rewritten residuals equal to eager, and the timing line."""
    cfg = ref.text_config()
    combine = case != "mixer"
    seed = {"attn": 41, "mlp": 42, "mixer": 43}[case]
    hc, module = _hc(mesh_device, cfg, seed, combine)
    h_host = _residual(mesh_device, cfg, seed + 100)
    h_tt = to_rows(mesh_device, h_host[:, None])
    call = _read_call(hc, h_tt, combine)

    assert _on(hc, True).runs_read_v2(h_tt), "the merged read does not take the decode operands on this mesh"
    merged = _read(mesh_device, call())
    two = _read(mesh_device, _read_call(_on(hc, False), h_tt, combine)())
    _assert_equal(merged, two, ("x", "gains"), case)
    scale, w_di, w_up, lowrank, inject = bref.device_weights(module)
    x_ref = torch.stack(
        [
            bref.hc_read(h_host[r].float(), scale, w_di, w_up, cfg.hc_count, cfg.rms_norm_eps, lowrank, inject)[0]
            for r in range(h_host.shape[0])
        ]
    )
    assert_rows_match(merged[0], x_ref, REFERENCE_PCC, f"{case} x vs torch")

    # Traced replay of the merged read on rewritten residuals == the eager two programs.
    _on(hc, True)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for s in (1, 2):
            _rewrite(mesh_device, h_tt, _residual(mesh_device, cfg, seed + 200 + s)[:, None])
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            eager = _read_call(_on(hc, False), h_tt, combine)()
            _assert_equal(_read(mesh_device, traced), _read(mesh_device, eager), ("x", "gains"), f"{case} replay {s}")
            _free(eager)
            _on(hc, True)
    finally:
        ttnn.release_trace(mesh_device, trace_id)

    us_v1 = _time_trace(mesh_device, _read_call(_on(hc, False), h_tt, combine))
    us_v2 = _time_trace(mesh_device, _read_call(_on(hc, True), h_tt, combine))
    _result(case, us_v1=f"{us_v1:.1f}", us_v2=f"{us_v2:.1f}", bitwise=1)


# ======================================================================================= with the write stage


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("block_dtype", BLOCK_DTYPES, ids=BLOCK_IDS)
def test_the_merged_read_with_the_write_stage(mesh_device, block_dtype):
    """The boundary's fused_write stage (y given) into a merged read vs into programs A + B: h', x, g' bit for bit;
    traced replay on rewritten residual / y equal to eager; timing of the whole boundary call."""
    cfg = ref.text_config()
    write_hc, _ = _hc(mesh_device, cfg, seed=51)
    read_hc, _ = _hc(mesh_device, cfg, seed=52)
    h_tt = to_rows(mesh_device, _residual(mesh_device, cfg, 53)[:, None])
    y_host = torch.randn(mesh_device.shape[0], 1, mesh_device.shape[1], cfg.hidden_size)
    if block_dtype == ttnn.bfloat16:
        y_host = y_host.to(torch.bfloat16)
    y_tt = to_rows(mesh_device, y_host, dtype=block_dtype)
    _, gains_tt = write_hc.forward_pre(h_tt)
    boundary = bd.DecodeBoundary(mesh_device, bd.REDUCE, tp_axis=TP_AXIS, mode=bd.FUSED_WRITE)
    assert bd.fused_supports(h_tt, gains_tt, write_hc, read_hc)

    def call(merged):
        _on(read_hc, merged)
        return lambda: list(boundary(h_tt, gains_tt, write_hc, read_hc, y=y_tt))

    names = ("residual", "block input", "gains")
    case = f"write_{BLOCK_IDS[BLOCK_DTYPES.index(block_dtype)]}"
    _assert_equal(_read(mesh_device, call(True)()), _read(mesh_device, call(False)()), names, case)

    _on(read_hc, True)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = call(True)()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for s in (1, 2):
            _rewrite(mesh_device, h_tt, _residual(mesh_device, cfg, 54 + s)[:, None])
            y_new = torch.randn(y_host.shape, generator=torch.Generator().manual_seed(s))
            _rewrite(mesh_device, y_tt, y_new, block_dtype)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            eager = call(False)()
            _assert_equal(_read(mesh_device, traced), _read(mesh_device, eager), names, f"{case} replay {s}")
            _free(eager)
    finally:
        ttnn.release_trace(mesh_device, trace_id)

    us_v1 = _time_trace(mesh_device, call(False))
    us_v2 = _time_trace(mesh_device, call(True))
    _result(case, us_v1=f"{us_v1:.1f}", us_v2=f"{us_v2:.1f}", bitwise=1)
