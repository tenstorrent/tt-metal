# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""stats_chain_fast: bit-exactness of the experiment copy vs stock ttnn.all_gather + ttnn.rms_norm beyond the focus
seeds: adversarial rows (tiny values whose squares are fp32 denormals or underflow, bf16 denormal inputs, zeros and
-0, huge values whose squares overflow), fp32 input, no gamma, other widths (group tails)."""
import os as _os
import sys as _sys

import pytest
import torch
import ttnn

from eval.golden_tests.all_gather_rms_norm.helpers import create_ttnn_gamma, create_ttnn_input_tensor, random_gamma

_sys.path.insert(0, _os.path.dirname(__file__))
from _scf_load import load  # noqa: E402

all_gather_rms_norm = load().all_gather_rms_norm
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm as real_op  # noqa: E402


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
_T = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


def _data(shape, G, kind, seed):
    torch.manual_seed(seed)
    x = torch.randn((1, G, *shape), dtype=torch.float32)
    if kind == "adversarial":
        M = shape[-2]
        bands = [
            3e-20,  # squares ~1e-39: fp32 denormal
            1e-20,  # squares ~1e-40
            1e-25,  # squares underflow
            6e-39,  # bf16 denormal inputs
            0.0,  # zeros (and -0 below)
            1e19,  # squares ~1e38: the sum overflows
            1e-19,  # mixed below
        ]
        for i, s in enumerate(bands):
            r0 = (i * 32) % M
            x[..., r0 : r0 + 32, :] = x[..., r0 : r0 + 32, :] * s
        if M > 7 * 32:
            x[..., 7 * 32 : 8 * 32, ::2] *= 1e-20  # half the columns tiny, half normal
        x[..., 4 * 32 % M : 4 * 32 % M + 32, 1::2] = -0.0
    return x


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "shape,dtype,gamma_dtype,kind",
    [
        ((1, 1, 640, 1408), ttnn.bfloat16, ttnn.bfloat16, "adversarial"),
        ((1, 1, 640, 1408), ttnn.bfloat16, None, "randn"),
        ((1, 1, 256, 1408), ttnn.float32, ttnn.float32, "randn"),
        ((1, 1, 256, 1408), ttnn.float32, ttnn.float32, "adversarial"),
        ((1, 1, 64, 96), ttnn.bfloat16, ttnn.bfloat16, "randn"),  # GWt = 12: group tails
        ((1, 1, 32, 32), ttnn.bfloat16, None, "randn"),  # GWt = 4: one block
        ((1, 1, 64, 2304), ttnn.bfloat16, ttnn.bfloat16, "randn"),  # GWt = 288
    ],
    ids=lambda v: str(v).replace(" ", ""),
)
def test_scf_bit_exact(mesh_device, shape, dtype, gamma_dtype, kind):
    eps = 1e-5
    G = tuple(mesh_device.shape)[1]
    W = G * shape[-1]
    x = _data(shape, G, kind, 7).to(_T[dtype])
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tg = None
    if gamma_dtype is not None:
        tg = create_ttnn_gamma(
            random_gamma(W, _T[gamma_dtype], seed=8), mesh_device, dtype=gamma_dtype, layout=ttnn.TILE_LAYOUT
        )
    stock_cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    full = ttnn.all_gather(tx, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Linear)
    stock = ttnn.rms_norm(full, epsilon=eps, weight=tg, compute_kernel_config=stock_cfg)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    out = all_gather_rms_norm(
        tx, cluster_axis=1, gamma=tg, epsilon=eps, topology=ttnn.Topology.Linear, num_links=2, compute_kernel_config=cfg
    )
    ref = real_op(
        tx, cluster_axis=1, gamma=tg, epsilon=eps, topology=ttnn.Topology.Linear, num_links=2, compute_kernel_config=cfg
    )
    iv = torch.int32 if dtype == ttnn.float32 else torch.int16
    diffs, rdiffs, odiffs, nonfinite = [], [], [], 0
    for a, b, c in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(stock), ttnn.get_device_tensors(ref)):
        ta, tb, tc = ttnn.to_torch(a), ttnn.to_torch(b), ttnn.to_torch(c)
        nonfinite += int((~torch.isfinite(tb)).sum())
        diffs.append(int((ta.view(iv) != tb.view(iv)).sum()))
        rdiffs.append(int((ta.view(iv) != tc.view(iv)).sum()))
        odiffs.append(int((tc.view(iv) != tb.view(iv)).sum()))
    print(
        f"{kind} {shape} {dtype} gamma={gamma_dtype}: copy vs real op {rdiffs}, copy vs stock {diffs}, "
        f"real op vs stock {odiffs}, stock non-finite {nonfinite}"
    )
    # the experiment's criterion: the copy changes no bit of the op's output
    assert all(d == 0 for d in rdiffs), f"copy differs from the real op: {rdiffs}"
