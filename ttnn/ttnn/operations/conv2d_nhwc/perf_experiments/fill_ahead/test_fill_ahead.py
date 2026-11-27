"""fill_ahead bake-off: run a private copy of conv2d_nhwc (fa_op/) through the golden runner.

Variant: FA_VARIANT=base (fa_op/kernels/base = the op's current kernels) or cand (fa_op/kernels,
fill-ahead reader); FA_DEFINES=FA_POS=<k> picks where the next unit's fill is issued (-1: right
after this unit's fill; k >= 0: after K-block min(k, num_k_blocks - 1) is pushed).
Same tensors, placement and tolerances as the golden suite (eval run_conv2d_nhwc, monkeypatched op).
Optional FA_DUMP=<path>: save the output tensor (torch) for bit-identity checks across variants.

  CHIP=1 FA_VARIANT=cand scripts/run_safe_pytest.sh [--profile] \
      ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_ahead/test_fill_ahead.py -k conv2d-009
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fa_op  # noqa: E402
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
def test_fill_ahead(device, case_id, monkeypatch):
    import torch

    captured = {}

    def op(*a, **k):
        out = fa_op.conv2d_nhwc(*a, **k)
        captured["out"] = out
        return out

    monkeypatch.setattr(H, "conv2d_nhwc", op)
    torch.manual_seed(1234)  # same tensors for every variant (bit-identity check)
    case = _BY_ID[case_id]
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    dump = os.environ.get("FA_DUMP")
    if dump:
        import ttnn

        torch.save(ttnn.to_torch(captured["out"]), f"{dump}_{case_id}.pt")
