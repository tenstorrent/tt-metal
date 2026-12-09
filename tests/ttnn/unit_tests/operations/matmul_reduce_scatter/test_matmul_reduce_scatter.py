# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance test for matmul_reduce_scatter (frozen after the design commit: fix the op, never this test).

Two placements: the system mesh (2x2 here, G = 2 lines under FABRIC_2D, both mesh rows concurrently) and the 4-chip
ring opened as 1x4 under FABRIC_2D_TORUS_XY (Ring and Linear, G = 4). Shapes: one owner block of a single tile row,
multi-tile, non-square, rank-3 / rank-4 activations (leading dims 1), and two production shapes.
Gate: PCC and relative RMS from the golden suite's helpers.TOLERANCES (keyed by the weight dtype).
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.topology import system_mesh_shape
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

RING = ((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
SYSTEM = (system_mesh_shape(), ttnn.FabricConfig.FABRIC_2D)

# (A shape, W shape, scatter_dim, act dtype, fidelity)
SHAPES = [
    ((1, 1, 256, 64), (64, 256), -2, ttnn.bfloat16, ttnn.MathFidelity.HiFi2),  # single-tile-row owner blocks
    ((1, 1, 256, 512), (512, 1024), -1, ttnn.bfloat16, ttnn.MathFidelity.HiFi2),  # multi-tile
    ((1, 384, 288), (288, 640), -2, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi3),  # non-square, rank 3, bf8b act
    ((1, 1, 640, 1792), (1792, 1536), -1, ttnn.bfloat16, ttnn.MathFidelity.HiFi2),  # q_a_proj (production)
    ((640, 2048), (2048, 4096), -2, ttnn.bfloat16, ttnn.MathFidelity.HiFi4),  # MiMo o_proj (production), rank 2
]


def _reference(a, w, scatter_dim):
    """a: (C, *A_shape) per device along the group, w: (C, K, N). Returns per-device expected outputs."""
    G = a.shape[0]
    partial = torch.stack([a[g].float().reshape(-1, a.shape[-1]) @ w[g].float() for g in range(G)])
    total = partial.sum(0)
    blocks = torch.chunk(total, G, dim=scatter_dim)
    return blocks


def _pcc(x, y):
    x, y = x.flatten().double(), y.flatten().double()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm() + 1e-30))


def _params():
    out = []
    for (mesh_shape, cfg), topologies in (
        (SYSTEM, (ttnn.Topology.Linear,)),
        (RING, (ttnn.Topology.Ring, ttnn.Topology.Linear)),
    ):
        G = mesh_shape[1]
        for a_shape, w_shape, sdim, dt, fid in SHAPES:
            ext = a_shape[-2] if sdim == -2 else w_shape[-1]
            if ext % (32 * G):
                continue
            for topo in topologies:
                out.append(
                    pytest.param(
                        mesh_shape,
                        cfg,
                        a_shape,
                        w_shape,
                        sdim,
                        dt,
                        fid,
                        topo,
                        id=f"{mesh_shape[0]}x{mesh_shape[1]}-{topo}-{'x'.join(map(str, a_shape))}-"
                        f"{'x'.join(map(str, w_shape))}-d{sdim}-{dt}",
                    )
                )
    return out


@pytest.mark.parametrize("mesh_shape,fabric_config,a_shape,w_shape,scatter_dim,dtype,fidelity,topology", _params())
def test_matmul_reduce_scatter(
    mesh_shape, fabric_config, a_shape, w_shape, scatter_dim, dtype, fidelity, topology, mesh_device
):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    G = cols
    a = torch.randn((rows, cols, *a_shape)).to(torch.bfloat16)
    w = (torch.randn((rows, cols, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16)
    a = quantize_like_device(a, dtype)
    w = quantize_like_device(w, ttnn.bfloat8_b)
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
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    outs = ttnn.get_device_tensors(out)
    for r in range(rows):
        expected = _reference(a[r], w[r], scatter_dim)
        for c in range(cols):
            t = outs[r * cols + c]
            assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
            got = ttnn.to_torch(t).float()
            exp_shape = list(a_shape[:-1]) + [w_shape[-1]]
            exp_shape[scatter_dim] //= G
            assert list(got.shape) == exp_shape, f"device ({r},{c}) shape {list(got.shape)} != {exp_shape}"
            got = got.reshape(expected[c].shape)
            pcc = _pcc(got, expected[c])
            rel_rms = float((got - expected[c]).pow(2).mean().sqrt() / expected[c].pow(2).mean().sqrt())
            assert pcc >= pcc_min and rel_rms <= rms_max, f"device ({r},{c}): pcc {pcc:.5f} rel_rms {rel_rms:.4f}"
