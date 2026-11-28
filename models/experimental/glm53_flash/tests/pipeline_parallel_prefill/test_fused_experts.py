# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MoE layer through DeepSeek V4's fused routed-expert ops -- ``fused_experts`` (decode) and
``fused_experts_prefill`` (prefill), both on one copy of the experts -- against the sparse-matmul path, on one TP4 stage
with a real MoE layer's weights: same output (PCC per token), and the time of each.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

import ttnn

os.environ.setdefault("GLM_PP_FUSED_EXPERTS", "1")  # before ffn is imported
os.environ.setdefault("GLM_PP_FUSED_KEEP_SPARSE", "1")  # the sparse path is the reference

from models.experimental.glm53_flash.tests.test_kda_block import pcc
from models.experimental.glm53_flash.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill import ffn
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.common import TPContext, WeightLoader
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.weights import LayerSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir, shard_headers  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

LAYER = int(os.environ.get("GLM_FE_LAYER", 3))
TOKENS = int(os.environ.get("GLM_FE_TOKENS", 16))
ITERS = int(os.environ.get("GLM_FE_ITERS", 50))
PREFILL_T = [int(t) for t in os.environ.get("GLM_FE_PREFILL_T", "32,128,1024,2048").split(",")]
CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))


def _row0(ctx, y):
    return ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0, 0, 0]


def _traced_us(device, fn, x):
    fn(x)
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    fn(x)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    us = (time.perf_counter() - t0) / ITERS * 1e6
    ttnn.release_trace(device, tid)
    return us


@pytest.fixture(scope="module")
def layer(stage):
    ctx = TPContext(stage)
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    src = LayerSource(LAYER, SNAPSHOT, shard_headers(SNAPSHOT))
    t0 = time.perf_counter()
    moe = ffn.MoEEP(ctx, cfg, src, WeightLoader(ctx, CACHE, f"L{LAYER}"))
    print(f"MoE layer {LAYER} built in {time.perf_counter() - t0:.1f} s (fused layout included)")
    assert moe.fused is not None and moe.gate_up is not None
    return ctx, cfg, moe, moe.fused


def _rows(y, n):
    return ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0, 0, :n]


@pytest.mark.parametrize("t", PREFILL_T)
def test_fused_experts_prefill_matches_sparse(stage, layer, t):
    """A prefill chunk of t rows, the last 7 padding (valid 0; one real row at t = 32, an eager decode step): every
    real row matches the sparse path."""
    ctx, cfg, moe, fused = layer
    n_valid = 1 if t == 32 else t - 7
    torch.manual_seed(t)
    x = ttnn.from_torch(
        torch.randn(1, 1, t, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    valid = ctx.upload((torch.arange(t) < n_valid).float().reshape(1, 1, -1, 1), ttnn.float32)
    times = {}
    out = {}
    for name, f in (("sparse", None), ("fused", fused)):
        moe.fused = f
        out[name] = _rows(moe.forward(x, valid), t)  # warm-up / compile (padding rows too: shared expert only)
        best = float("inf")
        for _ in range(3):  # repeats: a program-cache hit must not hang (T = 32 once did)
            ttnn.synchronize_device(stage)
            t0 = time.perf_counter()
            y = moe.forward(x, valid)
            ttnn.synchronize_device(stage)
            best = min(best, time.perf_counter() - t0)
            ttnn.deallocate(y)
        times[name] = best * 1e3
    moe.fused = fused
    got, ref = out["fused"], out["sparse"]
    pad = float(pcc(got[n_valid:], ref[n_valid:]))  # no expert writes these: the op must zero their partials
    assert torch.isfinite(got).all() and pad > 0.999, pad
    got, ref = got[:n_valid], ref[:n_valid]
    per_row = torch.tensor([float(pcc(got[i], ref[i])) for i in range(n_valid)]).nan_to_num(-1.0)
    # Rows whose 8th and 9th biased scores tie exactly: the sparse path's ``choice >= kth`` mask then takes 9 experts,
    # the fused path (like HF's topk) 8, so those rows are not compared.
    _, choice = moe._route_scores(x, decode=False)
    ch = ttnn.to_torch(ttnn.get_device_tensors(choice)[0]).float()[0, 0, :n_valid, : moe.E]
    v = ch.topk(moe.top_k + 1, dim=-1).values
    tied = v[:, moe.top_k - 1] == v[:, moe.top_k]
    worst = float(per_row[~tied].min())
    print(
        f"prefill T={t}: fused vs sparse PCC all {float(pcc(got, ref)):.6f}, worst row {worst:.6f} "
        f"padding rows {pad:.6f} ({int(tied.sum())} tied rows skipped, worst of those {float(per_row[tied].min()) if tied.any() else 1.0:.4f}); "
        f"sparse {times['sparse']:.2f} ms, fused {times['fused']:.2f} ms"
    )
    assert worst > 0.999, worst


def test_fused_experts_decode_matches_sparse(stage, layer):
    ctx, cfg, moe, fused = layer

    torch.manual_seed(0)
    worst = 1.0
    for i in range(TOKENS):
        h = torch.zeros(1, 1, 32, cfg.hidden_size)
        h[0, 0, 0] = torch.randn(cfg.hidden_size)
        x = ttnn.from_torch(
            h,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=stage,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ctx.replicate(),
        )
        moe.fused = fused
        got = _row0(ctx, moe.decode_forward(x, None))
        moe.fused = None
        ref = _row0(ctx, moe.decode_forward(x, None))
        p = float(pcc(got, ref))
        worst = p if not p >= worst else worst  # NaN sticks
        print(f"token {i}: fused vs sparse PCC {p:.6f}")
    assert worst > 0.999, worst  # False for NaN

    x = ttnn.from_torch(
        torch.randn(1, 1, 32, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    if os.environ.get("GLM_FE_PROFILE"):
        # device kernel times: eager runs of each path, read out, then exit without closing the mesh (closing hangs
        # with the device profiler on). Run under ``python -m tracy -r --dump-device-data-mid-run``.
        for f in (None, fused, None, fused, None, fused):
            moe.fused = f
            moe.decode_forward(x, None)
            ttnn.synchronize_device(stage)
        ttnn.ReadDeviceProfiler(stage)
        if os.environ.get("GLM_FE_PROFILE") == "zones":
            # the op's own zones (a RISC keeps ~125): flush, then one fused step alone
            moe.fused = fused
            moe.decode_forward(x, None)
            ttnn.synchronize_device(stage)
            ttnn.ReadDeviceProfiler(stage)
        time.sleep(2)
        os._exit(0)
    moe.fused = None
    sparse_us = _traced_us(stage, lambda a: moe.decode_forward(a, None), x)
    moe.fused = fused
    fused_us = _traced_us(stage, lambda a: moe.decode_forward(a, None), x)
    print(
        f"MoE decode step (traced, incl. router, shared expert, all-reduce): sparse {sparse_us:.0f} us, "
        f"fused {fused_us:.0f} us"
    )
