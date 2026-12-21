# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Determinism check (perf rounds): 5 back-to-back calls on the same inputs must give bit-identical outputs on every
chip, and match the golden tolerance. Guards the transport / handoff changes (perf 1: landing cores, ready masks)."""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.matmul_reduce_scatter.test_matmul_reduce_scatter import (
    FABRIC, MESH, _call, _check_randn, _per_device, _randn_inputs,
)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_deterministic_repeats(mesh_device, mesh_shape, fabric_config):
    a, w, ta, tw = _randn_inputs(mesh_device, seed=7)
    outs = [_call(ta, tw) for _ in range(5)]
    ttnn.synchronize_device(mesh_device)
    _check_randn(outs[-1], a, w)
    ref = _per_device(outs[0])
    for o in outs[1:]:
        got = _per_device(o)
        for r, g in zip(ref, got):
            assert torch.equal(r, g), "non-deterministic output across calls"
