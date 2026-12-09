# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision baseline for matmul_reduce_scatter on the 4-chip ring (1x4, FABRIC_2D_TORUS_XY): three production shapes,
PCC / max abs / mean abs / relative RMS per device (worst device reported) plus the got/expected ratio median and
spread. Prints the table (run with -s); gates only on the golden TOLERANCES."""

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose, comp_pcc

from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, create_ttnn_input_tensor, quantize_like_device
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

CASES = [
    (
        "deepseek_v3_o_proj",
        (1, 1, 640, 4096),
        (4096, 7168),
        -1,
        ttnn.bfloat8_b,
        ttnn.MathFidelity.HiFi2,
        ttnn.Topology.Ring,
    ),
    (
        "kimi_k3_kda_o_proj",
        (1, 1, 640, 3072),
        (3072, 7168),
        -1,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi3,
        ttnn.Topology.Linear,
    ),
    (
        "mimo_v26_flash_o_proj",
        (1, 1, 640, 2048),
        (2048, 4096),
        -2,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi4,
        ttnn.Topology.Ring,
    ),
]


@pytest.mark.parametrize("mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
@pytest.mark.parametrize("name,a_shape,w_shape,scatter_dim,dtype,fidelity,topology", CASES, ids=[c[0] for c in CASES])
def test_precision(
    mesh_shape, fabric_config, name, a_shape, w_shape, scatter_dim, dtype, fidelity, topology, mesh_device
):
    torch.manual_seed(42)
    G = 4
    a = quantize_like_device(torch.randn((1, G, *a_shape)).to(torch.bfloat16), dtype)
    w = quantize_like_device((torch.randn((1, G, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16), ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    total = sum(a[0, g].float().reshape(-1, a_shape[-1]) @ w[0, g].float() for g in range(G))
    blocks = torch.chunk(total, G, dim=scatter_dim)
    worst = None
    for c, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).float().reshape(blocks[c].shape)
        exp = blocks[c]
        _, pcc = comp_pcc(exp, got)
        _, allclose_msg = comp_allclose(exp, got)
        diff = (got - exp).abs()
        rel_rms = float((got - exp).pow(2).mean().sqrt() / exp.pow(2).mean().sqrt())
        mask = exp.abs() > exp.abs().mean()
        ratio = got[mask] / exp[mask]
        row = dict(
            dev=c,
            pcc=float(pcc),
            max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),
            rel_rms=rel_rms,
            ratio_median=float(ratio.median()),
            ratio_iqr=float(ratio.quantile(0.75) - ratio.quantile(0.25)),
        )
        if worst is None or row["pcc"] < worst["pcc"]:
            worst = row
    print(f"\nPRECISION {name}: " + " ".join(f"{k}={v:.6g}" for k, v in worst.items()))
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    assert worst["pcc"] >= pcc_min and worst["rel_rms"] <= rms_max
