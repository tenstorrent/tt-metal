# Correctness only: the suite's adversarial LOOSE_CASES (special values, poisoned padding) through the
# suite's own runner and bit-exact check, with the op swapped for a variant copy (SP_VARIANT_DIR, default
# v3). Same swap mechanism as generated/meta/g6_concat/bench/bench_cases.py (BENCH_OP_DIR).
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import ttnn  # noqa: F401
from eval import golden_harness as HARNESS
from eval.golden_tests.g6_concat import feature_spec as SPEC
from eval.golden_tests.g6_concat import helpers as HELPERS
import ttnn.operations.g6_concat as OP_PACKAGE

HERE = Path(__file__).resolve().parent
VARIANT_DIR = HERE / os.environ.get("SP_VARIANT_DIR", "v3") / "g6_concat"


def _load_variant():
    name = "sp_variant_g6_concat"
    spec = importlib.util.spec_from_file_location(
        name, VARIANT_DIR / "__init__.py", submodule_search_locations=[str(VARIANT_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VARIANT = _load_variant()
ROWS = HARNESS.parametrize_loose_cases(
    list(SPEC.LOOSE_CASES),
    OP_PACKAGE.INPUT_TAGGERS,
    OP_PACKAGE.SUPPORTED,
    OP_PACKAGE.EXCLUSIONS,
    getattr(SPEC, "INVALID", []),
    shape_id=lambda _inputs: "x",
)
# 5..9: special values (bf16, fp32), poisoned padding (Qwen 109, Qwen 89 row_gather, Qwen 157 L1 in).
PICKED = [pytest.param(*ROWS[i].values, id=f"L{i}") for i in range(5, 10)]

pytestmark = [pytest.mark.use_module_device]


@pytest.mark.parametrize("inputs,axes,extras", PICKED)
def test_variant_loose(inputs, axes, extras, device, monkeypatch):
    calls = []

    def variant_op(*args, **kwargs):
        calls.append(1)
        return VARIANT.g6_concat(*args, **kwargs)

    monkeypatch.setattr(HELPERS, "g6_concat", variant_op)
    HELPERS.run_g6_concat(inputs, device=device, extras=extras, **axes)
    assert calls, "the runner never called the variant"
