# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill MoE through ``fused_experts_prefill`` against the grouped sparse-matmul path, on one TP4 stage with a
real MoE layer's weights: same output (PCC per row), padding rows zero, and the time of each.
"""

from __future__ import annotations

import os
import time

import pytest
import torch

import ttnn

os.environ.setdefault("GLM_PP_FUSED_EXPERTS", "1")  # before the MoE modules are imported
os.environ.setdefault("GLM_PP_FUSED_KEEP_SPARSE", "1")  # the sparse path is the reference

from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, build_moe_layer, pcc
from models.experimental.glm53.tt.prefill.moe import GLM53PrefillMoE

pytestmark = CHECKPOINT_SKIP

PREFILL_T = [int(t) for t in os.environ.get("GLM_FE_PREFILL_T", "32,128,1024,2048").split(",")]


@pytest.fixture(scope="module")
def moe_layer(stage):
    return build_moe_layer(stage, GLM53PrefillMoE)


def _rows(y, n):
    return ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()[0, 0, :n]


@pytest.mark.parametrize("t", PREFILL_T)
def test_fused_experts_prefill_matches_sparse(stage, moe_layer, t):
    """A prefill chunk of t rows, the last 7 padding (valid 0; one real row at t = 32, an eager decode step): every
    real row matches the sparse path."""
    ctx, cfg, moe, fused = moe_layer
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
