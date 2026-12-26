# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Probe helpers for matmul_reduce_scatter (used from scripts/tt-probe.sh scripts; not a test module)."""

import time

import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache
from eval.golden_tests.matmul_reduce_scatter.helpers import pytorch_matmul_reduce_scatter

_CACHE = FabricMeshCache()


def mesh(shape=(1, 4), fabric=ttnn.FabricConfig.FABRIC_2D):
    return _CACHE.get(fabric, shape)


def close():
    _CACHE.close()


def inputs(m, a_shape, w_shape, weight_dtype=ttnn.bfloat8_b, seed=42, kind="randn"):
    rows, cols = tuple(m.shape)
    torch.manual_seed(seed)
    if kind == "randn":
        a = torch.randn((rows, cols, *a_shape)).to(torch.bfloat16)
        w = (torch.randn((rows, cols, *w_shape)) * w_shape[0] ** -0.5).to(torch.bfloat16)
    else:  # per-device constants
        a = torch.ones((rows, cols, *a_shape), dtype=torch.bfloat16)
        w = torch.stack(
            [
                torch.stack([torch.full(w_shape, (2.0 ** (r * cols + c)) / w_shape[0]) for c in range(cols)])
                for r in range(rows)
            ]
        ).to(torch.bfloat16)
    w = quantize_like_device(w, weight_dtype)
    ta = create_ttnn_input_tensor(a, m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, m, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    return a, w, ta, tw


def per_device(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def pcc_rms(g, e):
    a, b = g.flatten().double(), e.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rms = ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()
    return pcc, rms


def run(
    m,
    a_shape,
    w_shape,
    *,
    cluster_axis=1,
    scatter_dim=-1,
    num_links=2,
    weight_dtype=ttnn.bfloat8_b,
    seed=42,
    kind="randn",
    topology=ttnn.Topology.Linear,
    **kw,
):
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

    a, w, ta, tw = inputs(m, a_shape, w_shape, weight_dtype, seed, kind)
    t0 = time.time()
    out = matmul_reduce_scatter(
        ta, tw, cluster_axis=cluster_axis, scatter_dim=scatter_dim, num_links=num_links, topology=topology, **kw
    )
    got = per_device(out)
    print(f"op done in {time.time() - t0:.2f}s")
    exp = pytorch_matmul_reduce_scatter(a, w, cluster_axis, scatter_dim).float()
    rows, cols = tuple(m.shape)
    res = []
    for i, g in enumerate(got):
        e = exp[i // cols, i % cols]
        pcc, rms = pcc_rms(g, e)
        res.append((pcc, rms))
        print(
            f"device {i}: shape {tuple(g.shape)} pcc {pcc:.6f} rms {rms:.5f}  got[0,0..3] {g.flatten()[:4].tolist()} exp {e.flatten()[:4].tolist()}"
        )
    return out, got, exp, res


HIFI4 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def stock(m, ta, tw):
    cfg = ttnn.init_device_compute_kernel_config(m.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    part = ttnn.linear(ta, tw, dtype=ttnn.float32, compute_kernel_config=cfg)
    return part, ttnn.reduce_scatter(part, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)


def exact(m, a_shape, w_shape, seed=42, num_links=2, check_partial=False):
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

    _, _, ta, tw = inputs(m, a_shape, w_shape, ttnn.bfloat8_b, seed)
    part, ref = stock(m, ta, tw)
    ref = per_device(ref)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        num_links=num_links,
        compute_kernel_config=HIFI4,
        output_dtype=ttnn.float32,
    )
    got = per_device(out)
    tot = 0
    for i, (g, r) in enumerate(zip(got, ref)):
        diff = g.view(torch.int32) != r.view(torch.int32)
        n = int(diff.sum())
        tot += n
        md = (g - r).abs().max().item()
        print(f"device {i}: {n} / {r.numel()} differ, max abs diff {md:.3e}")
    return tot, got, ref, part
