# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT gather_first: correctness probe (bit-exact vs the live op, cross-chip identity, PCC / rel RMS vs torch)
and a zone-profile driver for the op copy agrn_gf. Shape / config by env: AGRN_PROBE_H, AGRN_PROBE_W, AGRN_PROBE_FP32,
AGRN_PROBE_NORM (layer_norm | rms_norm)."""

import os

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.all_gather_rms_norm.test_all_gather_rms_norm import (
    DEVICE_PARAMS,
    _skip_if_unrunnable,
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    gathered_shape,
)
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm as base_op
from ttnn.operations.all_gather_rms_norm.perf_experiments.gather_first.agrn_gf import all_gather_rms_norm as gf_op


def _setup(mesh_device):
    from eval.golden_tests.all_gather_rms_norm.helpers import pytorch_all_gather_rms_norm, random_gamma, random_stacked

    shape = (1, 1, int(os.environ.get("AGRN_PROBE_H", 640)), int(os.environ.get("AGRN_PROBE_W", 32)))
    norm = os.environ.get("AGRN_PROBE_NORM", "layer_norm")
    G = tuple(mesh_device.shape)[1]
    W = gathered_shape(shape, G)[-1]
    x = random_stacked(mesh_device, shape, torch.bfloat16, seed=0, row_offset_scale=2.0 if norm == "layer_norm" else 0)
    g = random_gamma(W, torch.bfloat16, seed=1)
    b = random_gamma(W, torch.bfloat16, seed=2) if norm == "layer_norm" else None
    expected = pytorch_all_gather_rms_norm(x, g, 1, 1e-6, norm_type=norm, beta=b)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tb = create_ttnn_gamma(b, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) if b is not None else None
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = os.environ.get("AGRN_PROBE_FP32") == "1"
    kw = dict(
        cluster_axis=1, epsilon=1e-6, topology=ttnn.Topology.Ring, num_links=2, gamma=tg, compute_kernel_config=cfg
    )
    if norm == "layer_norm":
        kw.update(beta=tb, norm_type="layer_norm")
    return tx, kw, expected, G


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_gf_bitexact(mesh_device):
    from eval.golden_tests.all_gather_rms_norm.helpers import _pcc_rel_rms

    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    tx, kw, expected, G = _setup(mesh_device)
    ref = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(base_op(tx, **kw))]
    for call in range(int(os.environ.get("AGRN_PROBE_CALLS", 3))):
        out = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(gf_op(tx, **kw))]
        for i, o in enumerate(out):
            e = expected[0, i]
            pcc, rms = _pcc_rel_rms(o.float().reshape(e.shape), e.float())
            same_base = torch.equal(o, ref[i])
            same_chip0 = torch.equal(o, out[0])
            nd = int((o != ref[i]).sum())
            print(
                f"AGRN_GF call {call} device {i}: pcc={pcc:.6f} rel_rms={rms:.5f} bitexact_vs_base={same_base} "
                f"(diff elems {nd}) same_as_chip0={same_chip0}"
            )
        assert all(torch.equal(o, out[0]) for o in out), "outputs differ across chips"


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_gf_zones(mesh_device):
    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    tx, kw, _, _ = _setup(mesh_device)
    op = base_op if os.environ.get("AGRN_EXP_OP") == "base" else gf_op
    for _ in range(int(os.environ.get("AGRN_PROBE_CALLS", 3))):
        op(tx, **kw)
        ttnn.synchronize_device(mesh_device)
