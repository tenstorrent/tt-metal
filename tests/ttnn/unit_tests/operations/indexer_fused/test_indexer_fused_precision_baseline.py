# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for indexer_fused: PCC, abs error, relative RMS, ULP p99 and the got/true ratio spread of q, the
head weights and the written cache rows, over every device and every chunk of the production schedule (system mesh,
Linear, sp_axis 0). Gated on PCC and relative RMS together (helpers.TOLERANCES)."""

import pytest
import torch
import ttnn

from eval.golden_tests.indexer_fused.helpers import NUM_LAYERS, IndexerCase, _tolerance_for, device_torch
from eval.golden_tests.indexer_fused.topology import system_mesh_shape
from eval.metrics import compute_metrics_torch
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.indexer_fused import indexer_fused
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import (
    DEEPSEEK,
    FABRIC_PARAMS,
    GLM,
    KIMI,
    _axes,
    _inputs,
)

SHAPES = [
    pytest.param(_inputs(128, KIMI), id="kimi_S128"),
    pytest.param(_inputs(640, KIMI), id="kimi_S640"),
    pytest.param(_inputs(640, DEEPSEEK), id="deepseek_S640_H64"),
    pytest.param(_inputs(2560, KIMI), id="kimi_S2560"),
]
ROPE_SHAPES = [
    pytest.param(_inputs(640, GLM), id="glm_S640"),
    pytest.param(_inputs(640, DEEPSEEK), id="deepseek_S640_H64"),
    pytest.param(_inputs(2560, KIMI), id="kimi_S2560"),
]
CASES = [pytest.param(p.values[0], "nope", id=f"{p.id}-nope") for p in SHAPES] + [
    pytest.param(p.values[0], "rope_hadamard", id=f"{p.id}-rope_hadamard") for p in ROPE_SHAPES
]


def _ratio_spread(actual, expected):
    keep = torch.isfinite(actual) & (expected.abs() > 1e-3 * expected.abs().max())
    r = (actual[keep] / expected[keep]).double()
    q = torch.quantile(r[: 1 << 24], torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return q[1].item(), (q[2] - q[0]).item()


def _measure(name, actual, expected, readback_dtype, fp32_dest_acc_en):
    _, pcc = comp_pcc(expected, actual)
    _, allclose = comp_allclose(actual, expected)
    max_abs = (actual - expected).abs().max().item()
    mean_abs = (actual - expected).abs().mean().item()
    m = compute_metrics_torch(actual, expected, readback_dtype=readback_dtype)
    med, spread = _ratio_spread(actual, expected)
    pcc_t, rms_t = _tolerance_for(ttnn.bfloat8_b if name != "weights" else ttnn.bfloat16, fp32_dest_acc_en)
    print(
        f"\nPRECISION {name:8s} pcc={pcc:.6f} max_abs={max_abs:.4f} mean_abs={mean_abs:.5f} rel_rms={m.rms:.5f} "
        f"ulp_p99={m.ulp_p99:.1f} ratio_median={med:.4f} ratio_p95-p5={spread:.4f} ({allclose}) "
        f"gate pcc>={pcc_t} rel_rms<={rms_t}"
    )
    assert pcc >= pcc_t and m.rms <= rms_t, f"{name}: pcc {pcc} rel_rms {m.rms}"


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric_2d_torus_xy"])
@pytest.mark.parametrize("mesh_device", [system_mesh_shape()], indirect=True, ids=["system_mesh"])
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat8_b, ttnn.bfloat16], ids=["w_bf8", "w_bf16"])
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
@pytest.mark.parametrize("inputs,variant", CASES)
def test_precision_baseline(inputs, variant, fp32_dest_acc_en, weight_dtype, mesh_device):
    axes = _axes(0, ttnn.Topology.Linear, 1, fp32_dest_acc_en, variant)
    axes["weight_dtype"] = weight_dtype
    case = IndexerCase(inputs, mesh_device=mesh_device, extras={"seed": 7}, op=indexer_fused, **axes)
    mesh_shape = tuple(mesh_device.shape)
    got = {"q": [], "weights": [], "cache": []}
    ref = {"q": [], "weights": [], "cache": []}
    b = case.slot * NUM_LAYERS + case.layer
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        q, w = case.call()
        q_ref, w_ref, writes = case.reference(chunk)
        for (r, c), t in device_torch(q, mesh_shape).items():
            got["q"].append(t.float().flatten())
            ref["q"].append(q_ref[r, c].float().flatten())
        for (r, c), t in device_torch(w, mesh_shape).items():
            got["weights"].append(t.float().flatten())
            ref["weights"].append(w_ref[r, c].float().flatten())
        cache = case.read_cache()
        for dev, (rows, vals) in writes.items():
            if rows.numel():
                got["cache"].append(cache[dev][b, 0, rows].float().flatten())
                ref["cache"].append(vals.float().flatten())
    for name, readback in (("q", torch.bfloat16), ("weights", torch.bfloat16), ("cache", torch.bfloat16)):
        _measure(name, torch.cat(got[name]), torch.cat(ref[name]), readback, fp32_dest_acc_en)
