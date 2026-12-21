# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on three production shapes (TP group on mesh axis 1): PCC (comp_pcc),
max / mean abs error (comp_allclose's measures), relative RMS, and the median / spread of got / true over elements
that are not near zero. Printed per device; the test asserts only the suite tolerance (helpers.TOLERANCES)."""

import pytest
import torch
import ttnn

from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_allclose, comp_pcc
from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES,
    create_ttnn_input_tensor,
    pytorch_matmul_reduce_scatter,
    quantize_like_device,
    random_stacked,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

CASES = [
    # (A shape, W shape, scatter_dim, activation dtype, fidelity, topology)
    ((1, 1, 640, 4096), (4096, 7168), -1, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, ttnn.Topology.Ring),
    ((1, 1, 640, 2048), (2048, 4096), -2, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, ttnn.Topology.Ring),
    ((1, 1, 640, 8448), (8448, 7168), -1, ttnn.bfloat16, ttnn.MathFidelity.HiFi2, ttnn.Topology.Linear),
]


@pytest.mark.parametrize("cluster_axis", [1])
@pytest.mark.parametrize(
    "a_shape,w_shape,scatter_dim,dtype,fidelity,topology",
    CASES,
    ids=[f"{c[0][-2]}x{c[0][-1]}x{c[1][-1]}-sd{c[2]}-{str(c[5]).split('.')[-1]}" for c in CASES],
)
def test_precision_baseline(a_shape, w_shape, scatter_dim, dtype, fidelity, topology, cluster_axis, mesh_device):
    a = quantize_like_device(random_stacked(mesh_device, a_shape, torch.bfloat16, seed=7), dtype)
    w = quantize_like_device(
        random_stacked(mesh_device, w_shape, torch.bfloat16, seed=8, scale=w_shape[0] ** -0.5), ttnn.bfloat8_b
    )
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), cluster_axis, scatter_dim)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    cols = tuple(mesh_device.shape)[1]
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).double()
        want = expected[0, idx % cols].double().reshape(got.shape)
        cmp_pcc = comp_pcc(want, got)
        cmp_close = comp_allclose(want, got)
        pcc_val = torch.corrcoef(torch.stack([want.flatten(), got.flatten()]))[0, 1].item()
        err = got - want
        rel_rms = (err.pow(2).mean().sqrt() / want.pow(2).mean().sqrt()).item()
        big = want.abs() > 0.1 * want.abs().max()
        ratio = (got[big] / want[big]).float()
        print(
            f"dev {idx}: pcc {pcc_val:.6f} max_abs {err.abs().max().item():.5f} mean_abs {err.abs().mean().item():.5f} "
            f"rel_rms {rel_rms:.5f} got/true median {ratio.median().item():.5f} "
            f"p05 {ratio.quantile(0.05).item():.5f} p95 {ratio.quantile(0.95).item():.5f}"
        )
        print("   comp_pcc:", cmp_pcc, " comp_allclose:", cmp_close)
        assert pcc_val >= pcc_min and rel_rms <= rms_max
