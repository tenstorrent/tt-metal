"""Refinement 6: rm_page_runs work-split sweep on small aligned ROW_MAJOR copies (profiling aid; run under --profile).
Each test: native x2, then g6 x2 at the knob setting."""
import importlib

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

from .test_model_call_forms import BF16, DRAM, I32, L1, RM, _bits, _input

_op = importlib.import_module("ttnn.operations.gen_reshape.gen_reshape")

FORMS = [
    ("l1-bf16-7x96", (7, 96), BF16, L1, (14, 48)),
    ("l1-bf16-64x64", (64, 64), BF16, L1, (32, 128)),
    ("l1-int32-16", (16,), I32, L1, (4, 4)),
    ("l1-fp32-32x32", (32, 32), ttnn.float32, L1, (16, 64)),
    ("dram-bf16-32x64", (32, 64), BF16, DRAM, (64, 32)),
    ("dram-bf16-128x512", (128, 512), BF16, DRAM, (256, 256)),
]
SETTINGS = {
    "default": {},
    "b256": {"RM_PAGE_RUNS_MIN_CORE_BYTES": 256},
    "b512": {"RM_PAGE_RUNS_MIN_CORE_BYTES": 512},
    "b1024": {"RM_PAGE_RUNS_MIN_CORE_BYTES": 1024},
    "b2048": {"RM_PAGE_RUNS_MIN_CORE_BYTES": 2048},
}


@pytest.mark.parametrize("knobs", SETTINGS.values(), ids=SETTINGS.keys())
@pytest.mark.parametrize("form", FORMS, ids=[f[0] for f in FORMS])
def test_core_sweep(device, form, knobs, monkeypatch):
    for name, value in knobs.items():
        monkeypatch.setattr(_op, name, value)
    _, in_shape, dtype, placement, shape = form
    x = _input(device, in_shape, dtype, RM, placement)
    refs = [ttnn.reshape(x, list(shape)) for _ in range(2)]
    gots = [gen_reshape(x, list(shape)) for _ in range(2)]
    for got in gots:
        assert torch.equal(_bits(got), _bits(refs[0]))
