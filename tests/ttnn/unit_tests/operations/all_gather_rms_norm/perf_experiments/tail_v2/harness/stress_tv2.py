# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT tail_v2: back-to-back calls of the perf loose cases on the op copy agrn_tv2; every AGRN_STRESS_CHECK-th
output checked against the golden (AGRN_STRESS_CALLS calls per case)."""

import os

import pytest

from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from eval.golden_tests.all_gather_rms_norm.test_golden import _loose_cases
from ttnn.operations.all_gather_rms_norm.perf_experiments.tail_v2.agrn_tv2 import all_gather_rms_norm as op


@pytest.mark.parametrize("inputs,axes,extras", _loose_cases())
def test_stress(inputs, axes, extras, mesh_device):
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, extras=extras, op=op, **axes)
    n = int(os.environ.get("AGRN_STRESS_CALLS", 200))
    every = int(os.environ.get("AGRN_STRESS_CHECK", 10))
    for i in range(n):
        out = call()
        if (i + 1) % every == 0:
            check(out)
