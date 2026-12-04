# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Point the op's entry point at dyn_claim_v2's descriptor for a test session, without touching the op's files.

The MODULE ttnn.operations.aten_typecast.aten_typecast is taken from sys.modules (the package re-exports the function
under the same name, so `import ... as m` would bind the function and the patch would silently do nothing); its
create_program_descriptor, looked up at call time by aten_typecast(), is replaced. CALLS counts the descriptors built
and their regimes, so a test file can assert the patch is in effect.

DCV2_GOLDEN=rec (default): the recommendation (pool only in the grouped regime);
DCV2_GOLDEN=dyn: the pool engaged in every regime (grouped and contiguous).
"""

import importlib
import os

import pytest

import dcv2_bench

_op_mod = importlib.import_module("ttnn.operations.aten_typecast.aten_typecast")
assert hasattr(_op_mod, "create_program_descriptor"), "expected the op MODULE"
MODE = os.environ.get("DCV2_GOLDEN", "rec")
KNOBS = {"rec": dcv2_bench.RECOMMENDED_KNOBS, "dyn": dcv2_bench.DEFAULT_KNOBS}[MODE]
CALLS = {"n": 0, "regimes": {}}


def _dcv2_descriptor(x, out, recipe):
    CALLS["n"] += 1
    regime = dcv2_bench.layout(x, out, **KNOBS)[3]
    CALLS["regimes"][regime] = CALLS["regimes"].get(regime, 0) + 1
    desc = dcv2_bench.create_program_descriptor(x, out, recipe, **KNOBS)
    assert all("dcv2_" in str(k.kernel_source) for k in desc.kernels)
    return desc


_op_mod.create_program_descriptor = _dcv2_descriptor


@pytest.fixture(autouse=True, scope="module")
def assert_dcv2_used():
    """Module-scoped: some tests (contract violations, refused pairs) raise before any descriptor is built."""
    before = CALLS["n"]
    yield
    assert CALLS["n"] > before, "the op ran without the dcv2 descriptor (monkeypatch not in effect)"
    print(f"\nDCV2_GOLDEN mode={MODE} descriptor calls={CALLS['n'] - before} regimes={CALLS['regimes']}")
