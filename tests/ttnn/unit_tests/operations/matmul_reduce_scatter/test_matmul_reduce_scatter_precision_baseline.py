# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter: 3 shapes on the (1, 4) FABRIC_2D line, against the fp32 torch sum of
the group's partials (bf16 A, bf8b W as quantized on device). Reports PCC, max abs, mean abs, relative RMS and the
got/true ratio (median, spread) per device; gates on helpers.TOLERANCES. The op is bit-exact with stock
linear(fp32) + reduce_scatter, so these numbers are stock's precision."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

HIFI4 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
SHAPES = [
    ((1, 1, 640, 1792), (1792, 5632), -1, ttnn.float32),
    ((1, 1, 640, 640), (640, 5632), -1, ttnn.bfloat16),
    ((1, 1, 2048, 2048), (2048, 4096), -2, ttnn.bfloat16),
]


@pytest.mark.parametrize("a_shape,w_shape,scatter_dim,out_dtype", SHAPES)
def test_precision_baseline(mesh_device, a_shape, w_shape, scatter_dim, out_dtype):
    rows, cols = tuple(mesh_device.shape)
    torch.manual_seed(42)
    a = torch.randn((rows, cols, *a_shape)).to(torch.bfloat16)
    w = quantize_like_device(
        (torch.randn((rows, cols, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16), ttnn.bfloat8_b
    )
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=scatter_dim,
        num_links=2,
        compute_kernel_config=HIFI4,
        output_dtype=out_dtype,
    )
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), 1, scatter_dim)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for i, t in enumerate(ttnn.get_device_tensors(out)):
        g = ttnn.to_torch(t).double().flatten()
        e = expected[i // cols, i % cols].double().flatten()
        pcc = torch.corrcoef(torch.stack([g, e]))[0, 1].item()
        err = (g - e).abs()
        rms = ((g - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
        mask = e.abs() > 1e-3 * e.abs().max()
        ratio = g[mask] / e[mask]
        print(
            f"{a_shape}x{w_shape} scatter {scatter_dim} out {out_dtype} device {i}: pcc {pcc:.7f} max_abs "
            f"{err.max().item():.3e} mean_abs {err.mean().item():.3e} rel_rms {rms:.3e} ratio median "
            f"{ratio.median().item():.6f} spread(p99-p1) {(ratio.quantile(0.99) - ratio.quantile(0.01)).item():.3e}"
        )
        assert pcc >= pcc_t and rms <= rms_t
