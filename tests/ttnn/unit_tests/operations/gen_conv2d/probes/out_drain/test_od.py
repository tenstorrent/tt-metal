"""out_drain probe: golden runner with the perf_experiments/out_drain descriptor copy swapped in.
OD_HEAD=1 keeps the op's own descriptor (baseline). OD_VARIANT selects the copy's drain variant.
test_bitexact runs both descriptors on identical inputs and asserts bit-identical outputs."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

import ttnn
import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401
from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

_NAME = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as _head  # noqa: E402

_root = Path(__file__).resolve().parents[7]
_path = _root / "ttnn/ttnn/operations/gen_conv2d/perf_experiments/out_drain/gen_conv2d_program_descriptor.py"
_spec = importlib.util.spec_from_file_location(_NAME + "_od", _path)
_mine = importlib.util.module_from_spec(_spec)
sys.modules[_NAME + "_od"] = _mine
_spec.loader.exec_module(_mine)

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


def _run(case, device, mod):
    sys.modules[_NAME] = mod
    run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_od(device, case_id):
    _run(_BY_ID[case_id], device, _head if os.environ.get("OD_HEAD") else _mine)


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_bitexact(device, case_id):
    case = _BY_ID[case_id]
    outs = []
    orig = ttnn.generic_op

    def cap(io, desc):
        r = orig(io, desc)
        outs.append(ttnn.to_torch(r).float().clone() if r.layout == ttnn.TILE_LAYOUT or True else None)
        return r

    ttnn.generic_op = cap
    try:
        for mod in (_head, _mine):
            torch.manual_seed(1234)
            _run(case, device, mod)
    finally:
        ttnn.generic_op = orig
        sys.modules[_NAME] = _head
    assert len(outs) == 2, len(outs)
    a, b = outs
    assert a.shape == b.shape
    diff = (a != b) & ~(torch.isnan(a) & torch.isnan(b))
    print(f"OD_BITEXACT {case_id} variant={os.environ.get('OD_VARIANT')} mismatches={int(diff.sum())} of {a.numel()}")
    assert int(diff.sum()) == 0
