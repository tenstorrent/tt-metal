# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT comb_norm_chain: golden-suite cells run on the op copy agrn_cnc (correctness only).
AGRN_CELLS: ';'-separated regexes, all must match the cell id. AGRN_CELL_EVERY=n keeps every n-th selected cell."""

import os
import re

import pytest

from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from eval.golden_tests.all_gather_rms_norm.test_golden import _loose_cases, _parametrize_cases
from ttnn.operations.all_gather_rms_norm.perf_experiments.comb_norm_chain.agrn_cnc import all_gather_rms_norm as op


def _cells():
    pats = [re.compile(p) for p in os.environ.get("AGRN_CELLS", "").split(";") if p]
    sel = [c for c in _parametrize_cases() if all(p.search(c.id) for p in pats)]
    every = int(os.environ.get("AGRN_CELL_EVERY", "1"))
    return sel[int(os.environ.get("AGRN_CELL_OFFSET", "0")) :: every]


@pytest.mark.parametrize("inputs,axes", _cells())
def test_cnc_op(inputs, axes, mesh_device):
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, op=op, **axes)
    check(call())


@pytest.mark.parametrize("inputs,axes,extras", _loose_cases())
def test_cnc_op_loose(inputs, axes, extras, mesh_device):
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, extras=extras, op=op, **axes)
    check(call())
