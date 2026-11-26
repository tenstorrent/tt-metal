"""Refinement 5: env-gated device-perf probe over the golden cases (by case id).

Run under `scripts/run_safe_pytest.sh --profile` with CONV2D_NHWC_PERF_PROBE=1, e.g.
`...::test_perf_probe[conv2d-002]` (or several ids in one session). Every case goes through the
golden runner (same tensors, placement, tolerances), so a probe run is also a correctness check
when run without --profile.
"""

import os

import pytest

from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

_AXES = (
    "dtype",
    "weight_dtype",
    "output_dtype",
    "layout",
    "output_layout",
    "memory_layout",
    "fp32_dest_acc_en",
    "bias_mode",
    "padding_mode",
    "activation",
)
_BY_ID = {c["extras"]["case_id"]: c for c in LOOSE_CASES}


@pytest.mark.skipif(not os.environ.get("CONV2D_NHWC_PERF_PROBE"), reason="perf probe (CONV2D_NHWC_PERF_PROBE=1)")
@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_perf_probe(device, case_id):
    case = _BY_ID[case_id]
    run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
