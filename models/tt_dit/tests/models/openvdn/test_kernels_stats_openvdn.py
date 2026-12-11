# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The fused frame-statistics kernel (stage 4: `kernels_openvdn.frame_statistics`) vs float64.

`A = sym(K^T diag(beta) K)` and `B = (V beta)^T K` per (frame, head), with K, V, beta bf16 and `V beta` rounded to
bf16 as the reference does; fp32 bars (PCC >= 0.99999, RMSE/std <= 0.5 %). The production per-device shape is 35
frames x 2 heads x 1008 tokens.

Run (one chip): pytest models/tt_dit/tests/models/openvdn/test_kernels_stats_openvdn.py -s --tb=short
"""

from __future__ import annotations

import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels
from models.tt_dit.models.transformers.openvdn import linear_ops_openvdn as ops
from models.tt_dit.models.transformers.openvdn import reference_openvdn as ref
from models.tt_dit.utils import tensor

FP32_PCC, FP32_RMSE = 0.99999, 0.005
HEAD_DIM = 128

# OPENVDN_STATS_PROFILE=<prefix>: run under the streaming profiler, ops and zone CSVs at <prefix>_ops.csv and
# <prefix>_zones.csv (set here, before the device opens, so the job's build does not see it).
if os.environ.get("OPENVDN_STATS_PROFILE"):
    _prefix = os.environ["OPENVDN_STATS_PROFILE"]
    os.environ["TT_METAL_STREAMING_PROFILER"] = "1"
    os.environ["TT_METAL_STREAMING_PROFILER_OPS_CSV"] = f"{_prefix}_ops.csv"
    os.environ["TT_METAL_STREAMING_PROFILER_ZONE_CSV"] = f"{_prefix}_zones.csv"
    # The paths are read once per process and every test's device close rewrites them: profile one test per run.


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a, b = expected.detach().flatten().double(), out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    rmse = ((a - b).pow(2).mean().sqrt() / cov[0, 0].sqrt()).item()
    return pcc, rmse


def _check(name: str, out: torch.Tensor, expected: torch.Tensor, **details) -> None:
    pcc, rmse = _metrics(out, expected)
    passed = not math.isnan(pcc) and pcc >= FP32_PCC and rmse <= FP32_RMSE
    logger.info(f"{name}: PCC {pcc:.8f} (>= {FP32_PCC}), RMSE/std {rmse:.2e} (<= {FP32_RMSE}) {details}")
    path = os.environ.get("OPENVDN_CHECKS")
    if path:
        with open(path, "a") as f:
            for metric, value, threshold in (("pcc", pcc, FP32_PCC), ("rel_rmse", rmse, FP32_RMSE)):
                f.write(json.dumps(dict(name=name, metric=metric, value=value, threshold=threshold, passed=passed, **details)) + "\n")
    assert passed, f"{name}: PCC {pcc:.8f} < {FP32_PCC} or RMSE/std {rmse:.2e} > {FP32_RMSE}"


def _inputs(f: int, h: int, s: int, kind: str, gen: torch.Generator):
    """SiLU + L2-normalised keys as the model makes them; "correlated" keys share a per-frame direction."""
    noise = torch.randn(f, h, s, HEAD_DIM, generator=gen)
    if kind == "correlated":
        raw = torch.randn(f, h, 1, HEAD_DIM, generator=gen) + 0.5 * noise
    elif kind == "strong":
        raw = 2.0 * torch.randn(f, h, 1, HEAD_DIM, generator=gen) + 0.1 * noise
    else:
        raw = noise
    x = torch.nn.functional.silu(raw)
    key = (x / x.norm(dim=-1, keepdim=True)).bfloat16()
    value = torch.randn(f, h, s, HEAD_DIM, generator=gen).bfloat16()
    beta = torch.sigmoid(torch.randn(f, h, s, generator=gen)).bfloat16()
    return key, value, beta


def _expected(key, value, beta):
    k = key.double()
    a = (k * beta.double().unsqueeze(-1)).transpose(-1, -2) @ k
    a = 0.5 * (a + a.transpose(-1, -2))
    vb = (value * beta.unsqueeze(-1)).double()  # bf16 product, as the reference
    return a, vb.transpose(-1, -2) @ k


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    ("frames", "heads", "tokens", "kind"),
    [(35, 2, 1008, "correlated"), (35, 2, 1008, "random"), (4, 2, 1008, "strong"), (1, 2, 77, "correlated")],
    ids=["prod_correlated", "prod_random", "strong", "text77"],
)
def test_frame_stats_kernel(mesh_device, frames, heads, tokens, kind):
    gen = torch.Generator().manual_seed(7)
    key, value, beta = _inputs(frames, heads, tokens, kind, gen)
    a_ref, b_ref = _expected(key, value, beta)

    k_tt = tensor.from_torch(key, device=mesh_device, dtype=ttnn.bfloat16)
    v_tt = tensor.from_torch(value, device=mesh_device, dtype=ttnn.bfloat16)
    beta_tt = tensor.from_torch(beta.unsqueeze(-1), device=mesh_device, dtype=ttnn.bfloat16)

    a, b = kernels.frame_statistics(k_tt, v_tt, beta_tt)  # compile
    ttnn.synchronize_device(mesh_device)
    a_out, b_out = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    tag = f"F{frames} H{heads} S{tokens} {kind}"
    assert bool((a_out == a_out.transpose(-1, -2)).all()), "A not symmetric"
    _check(f"frame_stats_kernel_A[{tag}]", a_out, a_ref, shape=tag)
    _check(f"frame_stats_kernel_B[{tag}]", b_out, b_ref, shape=tag)

    # The composite it replaces, against the same float64 reference (diagnostic).
    config = ops.compute_config(mesh_device)
    a_c, b_c = ops.frame_statistics(k_tt, v_tt, beta_tt, config=config)
    for name, out, exp in (("A", ttnn.to_torch(a_c), a_ref), ("B", ttnn.to_torch(b_c), b_ref)):
        pcc, rmse = _metrics(out, exp)
        logger.info(f"frame_stats composite_{name}[{tag}]: PCC {pcc:.8f}, RMSE/std {rmse:.2e}")
    a_r, b_r = ref.frame_statistics(key, value, beta)  # the reference's fp32 path
    for name, out, exp in (("A", a_r, a_ref), ("B", b_r, b_ref)):
        pcc, rmse = _metrics(out, exp)
        logger.info(f"frame_stats reference_fp32_{name}[{tag}]: PCC {pcc:.8f}, RMSE/std {rmse:.2e}")

    # Time per launch, back to back (device-bound when the queue stays full), kernel vs composite.
    a2, b2 = kernels.frame_statistics(k_tt, v_tt, beta_tt, row_mop=True)
    assert bool((ttnn.to_torch(a2).double() == a_out).all()) and bool((ttnn.to_torch(b2).double() == b_out).all()), (
        "row MOP differs"
    )
    # All cores, units split over cores with the cross-core reduction.
    a_s, b_s = kernels.frame_statistics(k_tt, v_tt, beta_tt, spread=True)
    _check(f"frame_stats_kernel_spread_A[{tag}]", ttnn.to_torch(a_s).double(), a_ref, shape=tag)
    _check(f"frame_stats_kernel_spread_B[{tag}]", ttnn.to_torch(b_s).double(), b_ref, shape=tag)

    # Timed in this order (the profiler's op list follows it). Measured on device (job 271737): reader on NoC 1
    # instead of 0: 231 vs 138 us; 4 row tiles per read barrier instead of 1: 152 vs 138 us.
    for name, fn in (
        ("kernel", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt)),
        ("composite", lambda: ops.frame_statistics(k_tt, v_tt, beta_tt, config=config)),
        ("kernel_spread", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt, spread=True)),
        ("kernel_chunk8", lambda: kernels.frame_statistics(k_tt, v_tt, beta_tt, chunk=8)),
    ):
        reps = 20
        ttnn.synchronize_device(mesh_device)
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(mesh_device)
        ms = (time.perf_counter() - start) * 1e3 / reps
        logger.info(f"frame_stats {name} [{tag}]: {ms:.3f} ms per launch ({reps} back to back)")


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(("frames", "head0"), [(35, 12), (8, 13)], ids=["prod_rows", "pad_head"])
def test_frame_stats_kernel_rows(mesh_device, frames, head0):
    """beta read in place from the branch's token rows `[1, 1, R, 14]` (frame f at row 512 + 1024 f, this device's
    heads from column head0); a head past the 14th gives zero statistics, as the padded composite does."""
    gen = torch.Generator().manual_seed(11)
    heads, tokens, slot, row0, all_heads = 2, 1008, 1024, 512, 14
    key, value, _ = _inputs(frames, heads, tokens, "correlated", gen)
    rows = torch.sigmoid(torch.randn(row0 + frames * slot + 256, all_heads, generator=gen)).bfloat16()
    beta = torch.zeros(frames, heads, tokens, dtype=torch.bfloat16)
    for h in range(heads):
        if head0 + h < all_heads:
            for f in range(frames):
                beta[f, h] = rows[row0 + f * slot : row0 + f * slot + tokens, head0 + h]
    a_ref, b_ref = _expected(key, value, beta)

    k_tt = tensor.from_torch(key, device=mesh_device, dtype=ttnn.bfloat16)
    v_tt = tensor.from_torch(value, device=mesh_device, dtype=ttnn.bfloat16)
    rows_tt = tensor.from_torch(rows.reshape(1, 1, *rows.shape), device=mesh_device, dtype=ttnn.bfloat16)
    a, b = kernels.frame_statistics(k_tt, v_tt, rows_tt, beta_rows=(row0, slot), head0=head0)
    a_out, b_out = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    tag = f"rows F{frames} head0 {head0}"
    if head0 + 1 >= all_heads:
        assert bool((a_out[:, 1] == 0).all()) and bool((b_out[:, 1] == 0).all()), "padded head not zero"
        a_out, b_out, a_ref, b_ref = a_out[:, :1], b_out[:, :1], a_ref[:, :1], b_ref[:, :1]
    _check(f"frame_stats_kernel_rows_A[{tag}]", a_out, a_ref, shape=tag)
    _check(f"frame_stats_kernel_rows_B[{tag}]", b_out, b_ref, shape=tag)

    reps = 20
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(reps):
        kernels.frame_statistics(k_tt, v_tt, rows_tt, beta_rows=(row0, slot), head0=head0)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"frame_stats kernel_rows [{tag}]: {(time.perf_counter() - start) * 1e3 / reps:.3f} ms per launch")
