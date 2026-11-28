# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT local_stats_records: worst (device, slice) PCC / rel RMS of the live op vs the copy agrn_lsr on loose
cases (AGRN_PREC_CASES: comma-separated ledger case ids, default the focus 73e2c368790d). Prints, asserts the check."""
import os

import pytest

import eval.golden_tests.all_gather_rms_norm.helpers as H
from eval.golden_tests.all_gather_rms_norm.test_golden import _loose_cases
from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm as base_op
from ttnn.operations.all_gather_rms_norm.perf_experiments.local_stats_records.agrn_lsr import (
    all_gather_rms_norm as lsr_op,
)

_IDS = os.environ.get("AGRN_PREC_CASES", "73e2c368790d").split(",")
_orig = H._pcc_rel_rms


@pytest.mark.parametrize("inputs,axes,extras", [c for c in _loose_cases() if c.values[2].get("case_id") in _IDS])
@pytest.mark.parametrize("which", ["base", "lsr"])
def test_prec(inputs, axes, extras, which, mesh_device):
    seen = []

    def rec(a, e):
        r = _orig(a, e)
        seen.append(r)
        return r

    H._pcc_rel_rms = rec
    try:
        call, check = H.prepare_all_gather_rms_norm(
            inputs, mesh_device=mesh_device, extras=extras, op=base_op if which == "base" else lsr_op, **axes
        )
        check(call())
    finally:
        H._pcc_rel_rms = _orig
    print(
        f"\nPREC {which} {extras.get('case_id')}: worst pcc {min(p for p, _ in seen):.6f} worst rel_rms "
        f"{max(r for _, r in seen):.6f}"
    )
