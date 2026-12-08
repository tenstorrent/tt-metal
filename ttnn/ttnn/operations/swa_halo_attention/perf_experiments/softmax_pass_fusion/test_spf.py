# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""softmax_pass_fusion bench: the op COPY in ./op on the perf-focus chunk (LOOSE_CASES[0] = GOLDEN_CHUNK).
Variant = SWA_SPF env var (comma list of compute defines SPF_<NAME>). Call 0 is correctness-gated (PCC + ring via
helpers.check_call, prints the metrics); calls 1..N_CALLS are the perf calls (run with run_safe_pytest.sh --profile
--no-py-zones, analyze with ../_coordinator/analyze.py)."""

import os

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.helpers import Case, call, check_call
from eval.metrics import Tolerance
from ttnn.operations.swa_halo_attention.perf_experiments.softmax_pass_fusion.op import swa_halo_attention

N_CALLS = 5

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_spf(mesh_device):
    case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    before = case.ring()
    expected = case.expected(before)
    out = call(swa_halo_attention, case)
    m = check_call(out, case, before, expected, mesh_device=mesh_device, tolerance=Tolerance(pcc=0.99999))
    print(f"SPF_VARIANT={os.environ.get('SWA_SPF', '')!r} METRICS {m}")
    ttnn.deallocate(out)
    for _ in range(N_CALLS):
        out = call(swa_halo_attention, case)
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh_device)
