"""shard_local probe: golden runner with the perf_experiments/shard_local descriptor copy swapped in
(SL_HEAD=1 keeps the op's own descriptor). Correctness via the golden check_output (metrics printed)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import ttnn  # noqa: F401
import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401
from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
import eval.golden_tests.gen_conv2d.helpers as _h
from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

_orig_check = _h.check_output


def _check(*a, **k):
    m = _orig_check(*a, **k)
    print(f"SL_METRICS {m}")
    return m


_h.check_output = _check

_NAME = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
if not os.environ.get("SL_HEAD"):
    _root = Path(__file__).resolve().parents[7]
    _path = _root / "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/gen_conv2d_program_descriptor.py"
    _spec = importlib.util.spec_from_file_location(_NAME, _path)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = _mod
    _spec.loader.exec_module(_mod)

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


def _variant(base, cid, **kw):
    c = dict(_BY_ID[base])
    c["extras"] = dict(c["extras"], case_id=cid)
    c.update(kw)
    return c


# Domain-sweep variants of the focus regime (TILE HEIGHT_SHARDED window, >= 3 units per core).
import ttnn as _t  # noqa: E402

_X = [
    _variant("conv2d-009", "x-009-c32", inputs=((1, 256, 512, 32), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)),
    _variant("conv2d-009", "x-009-h512", inputs=((1, 512, 512, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)),
    _variant("conv2d-009", "x-009-bf16", dtype=_t.bfloat16, output_dtype=_t.bfloat16),
    _variant("conv2d-009", "x-009-reflect", padding_mode="reflect"),
    _variant("conv2d-009", "x-009-bias", bias_mode="with_bias"),
    _variant("conv2d-009", "x-009-w256", inputs=((1, 256, 256, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)),
]
for _c in _X:
    _BY_ID[_c["extras"]["case_id"]] = _c


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_sl(device, case_id):
    case = _BY_ID[case_id]
    try:
        run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    except Exception as e:  # noqa: BLE001
        if not os.environ.get("SL_ABL"):
            raise
        print("SL ablation: expected accuracy failure", type(e).__name__)
