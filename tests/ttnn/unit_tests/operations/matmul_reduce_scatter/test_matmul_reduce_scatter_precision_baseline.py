# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision baseline for matmul_reduce_scatter (verifier).

Per device (the worst device decides): PCC (comp_pcc), max / mean abs error (comp_allclose), relative RMS error
(RMS error / reference std, as eval/metrics.check_output) and the got/true ratio spread over the elements with a
non-negligible reference (the scale-bug detector: a mean shifted off 1.0 is a structural error, a spread centred on 1.0 is rounding).

Shapes: small, multi-tile, the perf-focus shape (one K-block, A call-resident), the perf-focus shape forced to 32
K-blocks, and a long-K shape (both on the fp32 spill / reload path). Linear over cluster_axis=1, scatter_dim=-1, 2 links.
"""

from __future__ import annotations

import pytest
import torch
import ttnn
from loguru import logger

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, group_size, quantize_like_device
from eval.golden_tests._ccl.topology import per_axis_fabric_config as fabric_config_for
from eval.golden_tests._ccl.topology import topology_feasible
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter, scatter_feasible
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as _pd


@pytest.fixture(scope="module", name="_fabric_mesh_cache")
def _module_fabric_mesh_cache():
    """Module-scoped (the acceptance file keeps its own session cache, and two open meshes cannot coexist): the
    directory conftest runs this module first, so its mesh is closed before the acceptance tests open theirs."""
    cache = mesh_fixtures.FabricMeshCache()
    yield cache
    cache.close()


mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

LINE = ttnn.Topology.Linear

# (A, W, K-block override). The two spill cases run the fp32 K-block spill / reload path: a natural long-K shape
# (A call-resident, kb chosen by the plan) and the perf-focus shape forced to 32 K-blocks (kb = 2) with a core
# extent smaller than the nominal slot, which exercises the spill-FIFO realignment.
SHAPES = [
    pytest.param((1, 1, 256, 512), (512, 512), None, id="small"),
    pytest.param((1, 1, 512, 1024), (1024, 2048), None, id="medium"),
    pytest.param((1, 1, 640, 2048), (2048, 7168), None, id="perf_focus"),
    pytest.param((1, 1, 640, 2048), (2048, 7168), 2, id="spill_32_kblocks"),
    pytest.param((1, 1, 640, 8448), (8448, 7168), None, id="long_k"),
]


def _metrics(got, exp):
    got, exp = got.float(), exp.float()
    _, pcc = comp_pcc(exp, got)
    _, allclose_msg = comp_allclose(exp, got)
    diff = (got - exp).abs()
    rel_rms = ((got - exp).pow(2).mean().sqrt() / exp.std()).item()
    mask = exp.abs() > 0.25 * exp.std()
    ratio = (got[mask] / exp[mask]).flatten()
    q = torch.quantile(
        ratio[torch.randperm(ratio.numel())[: min(ratio.numel(), 1 << 20)]], torch.tensor([0.05, 0.5, 0.95])
    )
    return {
        "pcc": float(pcc),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_rms": rel_rms,
        "ratio_p5": q[0].item(),
        "ratio_med": q[1].item(),
        "ratio_p95": q[2].item(),
        "ratio_mean": ratio.double().mean().item(),
        "allclose": allclose_msg,
    }


@pytest.mark.parametrize(
    "weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["w_bf16", "w_bf8b", "w_bf4b"]
)
@pytest.mark.parametrize("a_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["a_bf16", "a_bf8b"])
@pytest.mark.parametrize("a_shape,w_shape,kb", SHAPES)
def test_precision_baseline(a_shape, w_shape, kb, a_dtype, weight_dtype, mesh_device):
    _pd._PLAN_OVERRIDES.clear()
    try:
        _run(a_shape, w_shape, kb, a_dtype, weight_dtype, mesh_device)
    finally:
        _pd._PLAN_OVERRIDES.clear()


def _run(a_shape, w_shape, kb, a_dtype, weight_dtype, mesh_device):
    cluster_axis, scatter_dim = 1, -1
    why = topology_feasible(LINE, cluster_axis) or scatter_feasible(a_shape, w_shape, cluster_axis, scatter_dim)
    if why is not None:
        pytest.skip(why)
    if kb is not None:
        _pd._PLAN_OVERRIDES["kb"] = kb
    torch.manual_seed(1234)
    rows, cols = tuple(mesh_device.shape)
    a = quantize_like_device(torch.randn((rows, cols, *a_shape)).to(torch.bfloat16), a_dtype)
    w = quantize_like_device(
        (torch.randn((rows, cols, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16), weight_dtype
    )
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis, scatter_dim).float()

    ta = create_ttnn_input_tensor(a, mesh_device, dtype=a_dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(ta, tw, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=LINE, num_links=2)

    G = group_size(cluster_axis, (rows, cols))
    plan = _pd.make_plan(
        mesh_device,
        a_shape,
        w_shape,
        G=G,
        scatter_dim=scatter_dim,
        schedule=_pd.LINE,
        fidelity=ttnn.MathFidelity.HiFi2,
        a_dtype=a_dtype,
        w_dtype=weight_dtype,
    )
    worst = None
    for i, shard in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(i, cols)
        got = ttnn.to_torch(shard).float().reshape(expected[r, c].shape)
        m = _metrics(got, expected[r, c])
        if worst is None or m["rel_rms"] > worst["rel_rms"]:
            worst = {**m, "device": (r, c)}
    logger.info(
        f"PRECISION {a_shape}x{w_shape} a={a_dtype} w={weight_dtype} kb={plan.kb}/{plan.Kt} (K-blocks {plan.nkb}) worst dev "
        f"{worst['device']}: pcc={worst['pcc']:.6f} max_abs={worst['max_abs']:.4f} mean_abs={worst['mean_abs']:.5f} "
        f"rel_rms={worst['rel_rms']:.5f} ratio p5/med/p95={worst['ratio_p5']:.4f}/{worst['ratio_med']:.4f}/"
        f"{worst['ratio_p95']:.4f} mean={worst['ratio_mean']:.5f}"
    )
    tol_pcc, tol_rms = TOLERANCES[weight_dtype]
    assert worst["pcc"] >= tol_pcc, worst
    assert worst["rel_rms"] <= tol_rms, worst
    # Scale-bug detector. The reference is bf16-rounded like the output, so the median snaps to 1 or +-1 bf16 ulp
    # (2^-8); the mean is continuous. A structural error (e.g. a lossy fp32 reload per K-block) shifts it by
    # >1e-2 on these shapes; rounding (HiFi2 drops low mantissa bits of a bf16 weight) shifts it by ~1e-3.
    assert abs(worst["ratio_mean"] - 1.0) < 5e-3, f"systematic scale error: mean got/true {worst['ratio_mean']:.5f}"
