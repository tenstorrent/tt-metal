"""centre_tap probe: golden runner with the perf_experiments/centre_tap descriptor copy swapped in.
Env: CT=1 centre-tap candidate (0: the copy behaves as HEAD), CT_RS=1 force rowstream (bypass the
_rowstream_carved_out carve-out). Prints CT_METRICS (PCC / rel-RMS) and CT_HASH (sha1 of the output bytes)."""
import hashlib
import os
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

import ttnn
import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401
from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
import eval.golden_tests.gen_conv2d.helpers as _h
from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

_orig_check = _h.check_output


def _check(out, *a, **k):
    t = ttnn.to_torch(out).float().contiguous()
    print(f"CT_HASH {hashlib.sha1(t.numpy().tobytes()).hexdigest()}")
    try:
        m = _orig_check(out, *a, **k)
    except Exception as e:  # ablation runs (CT_ABL) are wrong on purpose: keep the profile
        if not os.environ.get("CT_ABL"):
            raise
        m = f"ABLATION {type(e).__name__}"
    print(f"CT_METRICS {m}")
    return m


_h.check_output = _check

_NAME = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
_root = Path(__file__).resolve().parents[7]
_path = _root / "ttnn/ttnn/operations/gen_conv2d/perf_experiments/centre_tap/gen_conv2d_program_descriptor.py"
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


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_ct(device, case_id):
    torch.manual_seed(0)
    case = _BY_ID[case_id]
    run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
