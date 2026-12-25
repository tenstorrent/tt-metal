# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for all_gather_rms_norm (frozen once committed: fix the op, never this test).

Each device (r, c) of a 1 x 4 mesh holds x[r, c] (..., M, W_local); every device must return
rms_norm(concat_c x[r, c], (W,), gamma, eps), W = 4 * W_local. The mesh opens with FABRIC_2D_TORUS_XY and the
production router payload (14 KiB + 64 B), as the golden suite does; the box has no wrap link, so Linear only.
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
)
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}

# (per-device shape, dtype, gamma (None | (dtype, layout)), num_links, epsilon)
CASES = [
    ((1, 1, 32, 32), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 1, 1e-6),  # single tile per device
    ((1, 1, 64, 128), ttnn.bfloat16, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 2, 1e-6),  # multi-tile, RM sticks gamma
    ((1, 1, 32, 256), ttnn.float32, (ttnn.float32, ttnn.TILE_LAYOUT), 2, 1e-5),  # non-square, fp32
    ((2, 2, 64, 64), ttnn.bfloat16, None, 2, 1e-6),  # multi-batch, no gamma
    ((128, 256), ttnn.bfloat16, (ttnn.float32, ttnn.TILE_LAYOUT), 2, 1e-6),  # rank 2, mixed gamma dtype
    ((1, 64, 96), ttnn.bfloat16, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 1, 1e-6),  # rank 3
    ((1, 1, 640, 1408), ttnn.bfloat16, (ttnn.bfloat16, ttnn.TILE_LAYOUT), 2, 1e-5),  # perf-focus case
]


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "fabric_router_config": _router(),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        }
    ],
    indirect=True,
)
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

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False

    out = all_gather_rms_norm(
        ttnn_x,
        cluster_axis=1,
        gamma=ttnn_gamma,
        epsilon=epsilon,
        topology=ttnn.Topology.Linear,
        num_links=num_links,
        compute_kernel_config=cfg,
    )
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
    out2 = all_gather_rms_norm(
        ttnn_x,
        cluster_axis=1,
        gamma=ttnn_gamma,
        epsilon=epsilon,
        topology=ttnn.Topology.Linear,
        num_links=num_links,
        compute_kernel_config=cfg,
    )
    for a, b in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(out2)):
        assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)), "second call differs from the first"
