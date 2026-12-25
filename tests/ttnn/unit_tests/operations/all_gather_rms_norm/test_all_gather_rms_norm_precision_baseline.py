# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of all_gather_rms_norm (run with -s to see the table).

1. Against the fp32 torch reference: PCC, max / mean abs error, relative RMS, and the got/true ratio (median, spread)
   on 3 shapes (bf16 and fp32 inputs).
2. Against the stock path it replaces (ttnn.all_gather + ttnn.rms_norm, HiFi4 + fp32 DEST, eps 1e-5) on the perf-focus
   case: share of elements that differ and the max difference in bf16 ulps, next to how far each is from torch's fp32
   rms_norm rounded once to bf16.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.all_gather_rms_norm.helpers import (
    TOLERANCES,
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    pytorch_all_gather_rms_norm,
)
from ttnn.comparison import comp_pcc
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


_DEVICE_PARAMS = [
    {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": _router(),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
]
_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


def _cfg():
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


def _bf16_ulp_diff(a, b):
    """|a - b| in bf16 ulps (ordered-int distance of the bf16 bit patterns)."""

    def ordered(t):
        i = t.to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordered(a) - ordered(b)).abs()


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "shape,dtype",
    [((1, 1, 640, 1408), ttnn.bfloat16), ((1, 1, 32, 256), ttnn.float32), ((2, 2, 64, 64), ttnn.bfloat16)],
    ids=["640x1408-bf16", "32x256-fp32", "2x2x64x64-bf16"],
)
def test_precision_vs_torch(mesh_device, shape, dtype):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    W = cols * shape[-1]
    x = torch.randn((rows, cols, *shape), dtype=torch.float32).to(_TORCH[dtype])
    gamma = torch.randn((W,), dtype=torch.float32).to(_TORCH[dtype])
    expected = pytorch_all_gather_rms_norm(x, gamma, cluster_axis=1, epsilon=1e-5).float()
    exact = pytorch_all_gather_rms_norm(x.float(), gamma.float(), cluster_axis=1, epsilon=1e-5)
    out = all_gather_rms_norm(
        create_ttnn_input_tensor(x, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        cluster_axis=1,
        gamma=create_ttnn_gamma(gamma, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        epsilon=1e-5,
        num_links=2,
        compute_kernel_config=_cfg(),
    )
    pcc_tol, rms_tol = TOLERANCES[(dtype, True)]
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(dev).float()
        ref = exact[r, c]
        _, pcc = comp_pcc(ref, got)
        err = (got - ref).abs()
        rel_rms = float(torch.sqrt(((got - ref) ** 2).mean()) / torch.sqrt((ref**2).mean()))
        mask = ref.abs() > 1e-3
        ratio = got[mask] / ref[mask]
        print(
            f"PRECISION {shape} {dtype} dev{idx}: pcc {float(pcc):.7f} max_abs {float(err.max()):.3e} "
            f"mean_abs {float(err.mean()):.3e} rel_rms {rel_rms:.3e} ratio median {float(ratio.median()):.6f} "
            f"spread(p99-p1) {float(ratio.quantile(0.99) - ratio.quantile(0.01)):.3e} "
            f"vs once-rounded ref: diff share {float((got != expected[r, c]).float().mean()):.4f}"
        )
        assert float(pcc) >= pcc_tol and rel_rms <= rms_tol


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_vs_stock_perf_case(mesh_device):
    """The perf-focus call against stock ttnn.all_gather + ttnn.rms_norm (same input, same config)."""
    torch.manual_seed(0)
    M, Wl, G, eps = 640, 1408, 4, 1e-5
    W = G * Wl
    x = (torch.randn(1, G, 1, 1, M, Wl) * 0.7 + 0.05).bfloat16()
    gamma = (1.0 + 0.2 * torch.randn(W)).bfloat16()
    xt = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    gt = create_ttnn_gamma(gamma, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    gen = all_gather_rms_norm(xt, cluster_axis=1, gamma=gt, epsilon=eps, num_links=2, compute_kernel_config=_cfg())
    stock_cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    full = ttnn.all_gather(xt, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    stock = ttnn.rms_norm(
        full, weight=gt, epsilon=eps, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=stock_cfg
    )

    ref = pytorch_all_gather_rms_norm(x.float(), gamma.float(), cluster_axis=1, epsilon=eps)
    for idx, (g_dev, s_dev) in enumerate(zip(ttnn.get_device_tensors(gen), ttnn.get_device_tensors(stock))):
        g = ttnn.to_torch(g_dev).float()
        s = ttnn.to_torch(s_dev).float()
        once = ref[0, idx].to(torch.bfloat16).float()
        d_gs = _bf16_ulp_diff(g, s)
        d_so = _bf16_ulp_diff(s, once)
        d_go = _bf16_ulp_diff(g, once)
        rel_l2 = lambda a, b: float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))
        print(
            f"STOCK dev{idx}: gen vs stock: differ {float((d_gs > 0).float().mean()) * 100:.4f} % max {int(d_gs.max())} ulp"
            f" rel_l2 {rel_l2(g, s):.2e} | stock vs torch-once: differ {float((d_so > 0).float().mean()) * 100:.2f} %"
            f" max {int(d_so.max())} ulp rel_l2 {rel_l2(s, ref[0, idx]):.2e} | gen vs torch-once: differ"
            f" {float((d_go > 0).float().mean()) * 100:.2f} % max {int(d_go.max())} ulp rel_l2 {rel_l2(g, ref[0, idx]):.2e}"
        )
        assert int(d_gs.max()) <= 2, "the generated op drifted more than 2 bf16 ulps from stock"
