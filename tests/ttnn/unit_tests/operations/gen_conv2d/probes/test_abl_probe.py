"""Ablation probe: runs a golden case through the golden runner, swallowing the (expected) accuracy failure
so the profiler report is still produced. Not a correctness test."""
import pytest
from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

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


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_abl(device, case_id):
    case = _BY_ID[case_id]
    try:
        run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    except Exception as e:  # noqa: BLE001
        print("ABL accuracy failure (expected under ablation):", type(e).__name__)
