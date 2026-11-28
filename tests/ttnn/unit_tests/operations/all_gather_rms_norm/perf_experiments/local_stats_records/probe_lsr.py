# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Profiling helper (Refinement 2): run the focus case a few times without checking the output, synchronizing between
calls, so a device profile of a steady call can be taken with zones and read with zone_timeline.py:

    AGRN_PROFILE_ZONES=1 scripts/run_safe_pytest.sh --profile <this file>
    python tests/ttnn/unit_tests/operations/all_gather_rms_norm/zone_timeline.py

Knobs (AGRN_<NAME>, all_gather_rms_norm_program_descriptor._knob) apply as usual. Correctness lives in
test_all_gather_rms_norm.py; this file asserts nothing."""

import os

import pytest
import ttnn

if os.environ.get("AGRN_EXP_OP", "lsr") == "base":
    from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm  # noqa
else:
    from ttnn.operations.all_gather_rms_norm.perf_experiments.local_stats_records.agrn_lsr import (
        all_gather_rms_norm,
    )  # noqa
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.test_all_gather_rms_norm import (
    DEVICE_PARAMS,
    _make_inputs,
    _make_weight,
    _skip_if_unrunnable,
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    gathered_shape,
)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_perf_probe_focus(mesh_device):
    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    shape = (1, 1, int(os.environ.get("AGRN_PROBE_H", 640)), int(os.environ.get("AGRN_PROBE_W", 384)))
    G = tuple(mesh_device.shape)[1]
    x = _make_inputs(mesh_device, shape, ttnn.bfloat16, layer_norm=False)
    g = _make_weight(gathered_shape(shape, G)[-1], ttnn.bfloat16, seed=43)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    for _ in range(int(os.environ.get("AGRN_PROBE_CALLS", 3))):
        all_gather_rms_norm(tx, cluster_axis=1, epsilon=1e-6, topology=ttnn.Topology.Ring, num_links=2, gamma=tg)
        ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_perf_probe_ln(mesh_device):
    """The LN perf case (640 x 32 per chip, gamma + beta, ring, 2 links) — Refinement 4 zone timelines."""
    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    shape = (1, 1, int(os.environ.get("AGRN_PROBE_H", 640)), int(os.environ.get("AGRN_PROBE_W", 32)))
    G = tuple(mesh_device.shape)[1]
    x = _make_inputs(mesh_device, shape, ttnn.bfloat16, layer_norm=True)
    W = gathered_shape(shape, G)[-1]
    g = _make_weight(W, ttnn.bfloat16, seed=43)
    b = _make_weight(W, ttnn.bfloat16, seed=44)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tb = create_ttnn_gamma(b, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    for _ in range(int(os.environ.get("AGRN_PROBE_CALLS", 3))):
        all_gather_rms_norm(
            tx,
            cluster_axis=1,
            epsilon=1e-6,
            topology=ttnn.Topology.Ring,
            num_links=2,
            gamma=tg,
            beta=tb,
            norm_type="layer_norm",
        )
        ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_perf_probe_ln_dest16(mesh_device):
    """The reiterate target 73e2c368790d: LN 640 x 32 per chip, TILE gamma + beta, 16-bit DEST (HiFi2), ring, 2 links."""
    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    shape = (1, 1, int(os.environ.get("AGRN_PROBE_H", 640)), int(os.environ.get("AGRN_PROBE_W", 32)))
    G = tuple(mesh_device.shape)[1]
    x = _make_inputs(mesh_device, shape, ttnn.bfloat16, layer_norm=True)
    W = gathered_shape(shape, G)[-1]
    g = _make_weight(W, ttnn.bfloat16, seed=43)
    b = _make_weight(W, ttnn.bfloat16, seed=44)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tb = create_ttnn_gamma(b, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = False
    for _ in range(int(os.environ.get("AGRN_PROBE_CALLS", 3))):
        all_gather_rms_norm(
            tx,
            cluster_axis=1,
            epsilon=1e-6,
            topology=ttnn.Topology.Ring,
            num_links=2,
            gamma=tg,
            beta=tb,
            norm_type="layer_norm",
            compute_kernel_config=cfg,
        )
        ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
def test_accuracy_ln_dest16(mesh_device):
    """Prints per-device PCC / relative RMS of the reiterate target config (LN 640 x 32, TILE gamma + beta, 16-bit DEST,
    HiFi2) against the torch reference, with the ln row offset of the golden suite; asserts nothing (accuracy record).
    """
    from eval.golden_tests.all_gather_rms_norm.helpers import (
        _pcc_rel_rms,
        pytorch_all_gather_rms_norm,
        random_gamma,
        random_stacked,
    )
    import torch

    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    shape = (1, 1, 640, 32)
    G = tuple(mesh_device.shape)[1]
    W = gathered_shape(shape, G)[-1]
    x = random_stacked(mesh_device, shape, torch.bfloat16, seed=0, row_offset_scale=2.0)
    g = random_gamma(W, torch.bfloat16, seed=1)
    b = random_gamma(W, torch.bfloat16, seed=2)
    expected = pytorch_all_gather_rms_norm(x, g, 1, 1e-6, norm_type="layer_norm", beta=b)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tb = create_ttnn_gamma(b, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = False
    out = all_gather_rms_norm(
        tx,
        cluster_axis=1,
        epsilon=1e-6,
        topology=ttnn.Topology.Ring,
        num_links=2,
        gamma=tg,
        beta=tb,
        norm_type="layer_norm",
        compute_kernel_config=cfg,
    )
    outs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
    exp = [expected[0, c] for c in range(G)]  # stacked (1, G, *gathered shape); device order = mesh column
    for i, (o, e) in enumerate(zip(outs, exp)):
        pcc, rms = _pcc_rel_rms(o.float().reshape(e.shape), e.float())
        print(f"AGRN_ACC device {i}: pcc={pcc:.6f} rel_rms={rms:.5f}")
