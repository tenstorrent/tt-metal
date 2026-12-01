"""fill_loop perf experiment probes: `base` = the real op's descriptor (HEAD), `cand` = the copy in
ttnn/ttnn/operations/gen_conv2d/perf_experiments/fill_loop/. test_perf runs the golden runner (PCC gate);
test_bitident runs both on the same seeded inputs and requires bit-identical outputs."""
import importlib
import sys

import pytest
import torch
import ttnn

from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
import eval.golden_tests.gen_conv2d.helpers as H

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
_KEY = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
_BASE = importlib.import_module(_KEY)
_CAND = importlib.import_module("ttnn.operations.gen_conv2d.perf_experiments.fill_loop.gen_conv2d_program_descriptor")


def _install(variant):
    sys.modules[_KEY] = _CAND if variant == "cand" else _BASE


def _run(device, case_id, variant):
    _install(variant)
    try:
        case = _BY_ID[case_id]
        H.run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    finally:
        sys.modules[_KEY] = _BASE


@pytest.mark.parametrize("variant", ["base", "cand"])
@pytest.mark.parametrize("case_id", sorted(_BY_ID))
def test_perf(device, case_id, variant):
    _run(device, case_id, variant)


@pytest.mark.parametrize("case_id", sorted(_BY_ID))
def test_bitident(device, case_id, monkeypatch):
    outs = {}
    orig = H.check_output

    def grab(out, expected, **kw):
        outs[cur] = ttnn.to_torch(out).float().clone()
        return orig(out, expected, **kw)

    monkeypatch.setattr(H, "check_output", grab)
    for cur in ("base", "cand"):
        torch.manual_seed(1234)
        _run(device, case_id, cur)
    print(
        "BITIDENT", case_id, tuple(outs["base"].shape), float(outs["base"].abs().sum()), float(outs["cand"].abs().sum())
    )
    assert torch.equal(outs["base"], outs["cand"]), (outs["base"] - outs["cand"]).abs().max()
