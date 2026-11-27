"""fill_overread bake-off: run a private copy of conv2d_nhwc (fo_op/) through the golden runner.

FO_VARIANT=<subdir of fo_op/kernels> selects a kernel set (empty = the HEAD copy in fo_op/kernels).
Same tensors, placement and tolerances as the golden suite (eval run_conv2d_nhwc, monkeypatched op).
Optional FO_DUMP=<path>: save the output tensor (torch) for bit-identity checks across variants.

  CHIP=2 ./measure.sh conv2d-009
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fo_op  # noqa: E402
import eval.golden_tests.conv2d_nhwc.helpers as H  # noqa: E402
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES  # noqa: E402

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
def test_fill_overread(device, case_id, monkeypatch):
    import torch

    captured = {}

    def op(*a, **k):
        out = fo_op.conv2d_nhwc(*a, **k)
        captured["out"] = out
        return out

    monkeypatch.setattr(H, "conv2d_nhwc", op)
    torch.manual_seed(1234)  # same tensors for every variant (bit-identity check)
    case = _BY_ID[case_id]
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    dump = os.environ.get("FO_DUMP")
    if dump:
        import ttnn

        torch.save(ttnn.to_torch(captured["out"]), f"{dump}_{case_id}.pt")
