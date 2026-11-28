# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""own_handoff stress check: N back-to-back calls (no sync between them) of direct-staging configs; every call's
output must equal the first call's bit for bit, and the first must match torch within the op's tolerance. A NoC
ordering race (an increment landing before its page) shows up as a call whose output differs.

Run with the experiment's kernel dir:
    PYTHONPATH=<dir>/plugin AGRN_KDIR=<dir>/k_all3 scripts/run_safe_pytest.sh <dir>/test_handoff_stress.py \
        -p agrn_kdir_oh
"""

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
from eval.golden_tests.all_gather_rms_norm.helpers import (
    _pcc_rel_rms,
    pytorch_all_gather_rms_norm,
    random_gamma,
    random_stacked,
)
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm

CASES = [
    # (shape, norm, fp32_dest, gamma layout, beta)
    pytest.param((1, 1, 640, 32), "layer_norm", False, ttnn.TILE_LAYOUT, True, id="ln640x32_dest16_target"),
    pytest.param((1, 1, 32, 512), "rms_norm", True, ttnn.ROW_MAJOR_LAYOUT, False, id="rms32x512_fp32"),
    pytest.param((1, 1, 32, 1280), "layer_norm", False, ttnn.ROW_MAJOR_LAYOUT, True, id="ln32x1280_dest16"),
]


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 4), id="1x4")], indirect=True)
@pytest.mark.parametrize("shape,norm,fp32_dest,glayout,with_beta", CASES)
def test_handoff_stress(mesh_device, shape, norm, fp32_dest, glayout, with_beta):
    _skip_if_unrunnable(mesh_device, 1, ttnn.Topology.Ring)
    n_calls = int(os.environ.get("OH_STRESS_CALLS", 300))
    G = tuple(mesh_device.shape)[1]
    W = gathered_shape(shape, G)[-1]
    x = random_stacked(mesh_device, shape, torch.bfloat16, seed=0, row_offset_scale=2.0)
    g = random_gamma(W, torch.bfloat16, seed=1)
    b = random_gamma(W, torch.bfloat16, seed=2) if with_beta else None
    expected = pytorch_all_gather_rms_norm(x, g, 1, 1e-6, norm_type=norm, beta=b)
    tx = create_ttnn_input_tensor(x, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tg = create_ttnn_gamma(g, mesh_device, dtype=ttnn.bfloat16, layout=glayout)
    tb = create_ttnn_gamma(b, mesh_device, dtype=ttnn.bfloat16, layout=glayout) if with_beta else None
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2 if not fp32_dest else ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = fp32_dest
    kw = dict(cluster_axis=1, epsilon=1e-6, topology=ttnn.Topology.Ring, num_links=2, gamma=tg, norm_type=norm)
    if with_beta:
        kw["beta"] = tb
    outs = [all_gather_rms_norm(tx, compute_kernel_config=cfg, **kw) for _ in range(n_calls)]
    ttnn.synchronize_device(mesh_device)
    host = [[ttnn.to_torch(t) for t in ttnn.get_device_tensors(o)] for o in outs]
    ref = host[0]
    for i, (o, e) in enumerate(zip(ref, [expected[0, c] for c in range(G)])):
        pcc, rms = _pcc_rel_rms(o.float().reshape(e.shape), e.float())
        print(f"OH_STRESS {norm} {shape} device {i}: pcc={pcc:.6f} rel_rms={rms:.5f}")
        assert pcc > 0.999, f"device {i} pcc {pcc}"
    bad = [k for k in range(1, n_calls) if any(not torch.equal(host[k][d], ref[d]) for d in range(G))]
    print(f"OH_STRESS {norm} {shape}: {n_calls} calls, {len(bad)} differ from call 0: {bad[:10]}")
    assert not bad
