"""fast_row_issue correctness sweep: every LOOSE_CASES entry and every INPUTS scenario (suite pins) of
the g6_embedding golden suite, one launch each, through the suite's runner and its bit-exact check,
with the op's kernels redirected to FRI_DIR/kernels and the reader variant FRI_VARIANT. Run from
generated/meta/g6_embedding/fast_row_issue/ (copied there by c.sh)."""
import os
from pathlib import Path

import pytest

import ttnn
import ttnn.operations.g6_embedding as OP_PACKAGE
import ttnn.operations.g6_embedding.g6_embedding_program_descriptor as _desc
from eval import golden_harness as HARNESS
from eval.golden_tests.g6_embedding import feature_spec as SPEC
from eval.golden_tests.g6_embedding import helpers as HELPERS

_desc.KERNEL_DIR = Path(os.environ["FRI_DIR"]).resolve() / "kernels"
_desc.ZONE_DEFINES = list(_desc.ZONE_DEFINES) + [("FRI_VARIANT", os.environ.get("FRI_VARIANT", "0"))]

_loose = list(SPEC.LOOSE_CASES)
_entries = _loose + [{"inputs": s, **dict(SPEC._PINS)} for s in SPEC.INPUTS]
_ids = [f"L{i}" for i in range(len(_loose))] + [f"I{i}" for i in range(len(SPEC.INPUTS))]
_rows = HARNESS.parametrize_loose_cases(
    _entries,
    OP_PACKAGE.INPUT_TAGGERS,
    OP_PACKAGE.SUPPORTED,
    OP_PACKAGE.EXCLUSIONS,
    getattr(SPEC, "INVALID", []),
    shape_id=lambda _i: "c",
)
_params = [pytest.param(*row.values, marks=row.marks, id=cid) for cid, row in zip(_ids, _rows)]

pytestmark = [pytest.mark.use_module_device]


@pytest.mark.parametrize("inputs,axes,extras", _params)
def test_correct(inputs, axes, extras, device):
    HELPERS.run_g6_embedding(inputs, device=device, extras=extras, **axes)
