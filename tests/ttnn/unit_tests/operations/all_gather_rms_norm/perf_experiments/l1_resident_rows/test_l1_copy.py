# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for all_gather_rms_norm (frozen once committed: fix the op, never this test).

Each device (r, c) of a 1 x 4 mesh holds x[r, c] (..., M, W_local); every device must return
rms_norm(concat_c x[r, c], (W,), gamma, eps), W = 4 * W_local. The mesh opens with FABRIC_2D_TORUS_XY and the
production router payload (14 KiB + 64 B), as the golden suite does; the box has no wrap link, so Linear only.

test_bit_exact_vs_stock: the run's hard requirement — on the perf-focus case the output equals stock
ttnn.all_gather + ttnn.rms_norm bit for bit on every chip, for three seeds.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.all_gather_rms_norm.helpers import (
    TOLERANCES,
    check_output,
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    gathered_shape,
    pytorch_all_gather_rms_norm,
    random_gamma,
    random_stacked,
)
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from _load import load

all_gather_rms_norm = load().all_gather_rms_norm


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

# (per-device shape, dtype, gamma (None | (dtype, layout)), num_links, epsilon)
CASES = [
    ((1, 1, 32, 32), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 1, 1e-6),  # single tile per device
    ((1, 1, 64, 128), ttnn.bfloat16, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 2, 1e-6),  # multi-tile, RM sticks gamma
    ((1, 1, 32, 256), ttnn.float32, (ttnn.float32, ttnn.TILE_LAYOUT), 2, 1e-5),  # non-square, fp32
    ((2, 2, 64, 64), ttnn.bfloat16, None, 2, 1e-6),  # multi-batch, no gamma
    ((128, 256), ttnn.bfloat16, (ttnn.float32, ttnn.TILE_LAYOUT), 2, 1e-6),  # rank 2, mixed gamma dtype
    ((1, 64, 96), ttnn.bfloat16, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 1, 1e-6),  # rank 3, W_local % 128 != 0
    ((1, 1, 640, 1408), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2, 1e-5),  # perf-focus case
    # l1_resident_rows domain cases
    (
        (1, 1, 4096, 256),
        ttnn.bfloat16,
        (ttnn.bfloat16, ttnn.TILE_LAYOUT),
        2,
        1e-5,
    ),  # Mt=128 > workers: rows_per_stats 2
    ((1, 1, 64, 4352), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2, 1e-5),  # row 1.11 MB > budget: streaming
    ((1, 1, 32, 2048), ttnn.float32, (ttnn.float32, ttnn.TILE_LAYOUT), 2, 1e-5),  # fp32 row = 1 MiB: at the budget
    ((1, 1, 7168, 512), ttnn.bfloat16, None, 2, 1e-5),  # Mt=224, rows_per_stats 2-3, GWt 64
]


def _cfg():
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "shape,dtype,gamma_spec,num_links,epsilon",
    CASES,
    ids=[f"{'x'.join(map(str, c[0]))}-{c[1]}-{'nogamma' if c[2] is None else c[2][1]}-L{c[3]}" for c in CASES],
)
def test_all_gather_rms_norm(mesh_device, shape, dtype, gamma_spec, num_links, epsilon):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    G = cols
    x = torch.randn((rows, cols, *shape), dtype=torch.float32).to(_TORCH[dtype])
    out_shape = gathered_shape(shape, G)

    gamma = None
    ttnn_gamma = None
    if gamma_spec is not None:
        g_dtype, g_layout = gamma_spec
        gamma = torch.randn((out_shape[-1],), dtype=torch.float32).to(_TORCH[g_dtype])
        ttnn_gamma = create_ttnn_gamma(gamma, mesh_device, dtype=g_dtype, layout=g_layout)

    expected = pytorch_all_gather_rms_norm(x, gamma, cluster_axis=1, epsilon=epsilon)
    ttnn_x = create_ttnn_input_tensor(x, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)

    def call():
        return all_gather_rms_norm(
            ttnn_x,
            cluster_axis=1,
            gamma=ttnn_gamma,
            epsilon=epsilon,
            topology=ttnn.Topology.Linear,
            num_links=num_links,
            compute_kernel_config=_cfg(),
        )

    out = call()
    pcc, rms = TOLERANCES[(dtype, True)]
    check_output(
        out,
        expected,
        shape=out_shape,
        dtype=dtype,
        fp32_dest_acc_en=True,
        expected_layout=ttnn.TILE_LAYOUT,
        group=G,
        pcc_target=pcc,
        rms_target=rms,
    )
    # A second call (program cache hit, persistent semaphores / scratch) must be identical.
    out2 = call()
    for a, b in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(out2)):
        assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)), "second call differs from the first"


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bit_exact_vs_stock(mesh_device, seed):
    """Perf-focus case: identical (0 differing elements on every chip) to ttnn.all_gather + ttnn.rms_norm."""
    shape, eps = (1, 1, 640, 1408), 1e-5
    G = tuple(mesh_device.shape)[1]
    W = G * shape[-1]
    x = random_stacked(mesh_device, shape, torch.bfloat16, seed=seed)
    gamma = random_gamma(W, torch.bfloat16, seed=seed + 1)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(gamma, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    stock_cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    full = ttnn.all_gather(tx, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Linear)
    stock = ttnn.rms_norm(full, epsilon=eps, weight=tg, compute_kernel_config=stock_cfg)

    out = all_gather_rms_norm(
        tx,
        cluster_axis=1,
        gamma=tg,
        epsilon=eps,
        topology=ttnn.Topology.Linear,
        num_links=2,
        compute_kernel_config=_cfg(),
    )
    diffs = []
    for a, b in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(stock)):
        ta, tb = ttnn.to_torch(a), ttnn.to_torch(b)
        assert ta.shape == tb.shape
        diffs.append(int((ta.view(torch.int16) != tb.view(torch.int16)).sum()))
    print(f"seed {seed}: differing elements per chip vs stock: {diffs}")
    assert all(d == 0 for d in diffs), f"not bit-exact with stock: {diffs} differing elements per chip"
