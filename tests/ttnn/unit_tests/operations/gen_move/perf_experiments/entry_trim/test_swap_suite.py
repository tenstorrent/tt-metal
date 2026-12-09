"""The op's own unit suites (ttnn_calls, acceptance, precision baseline) run against a variant
(ET_VARIANT=v3 by default) instead of the real gen_move: the package attributes are swapped before
the suites import them. Run: scripts/run_safe_pytest.sh --run-all <this file>"""
import importlib.util, os, pathlib, sys

import ttnn.operations.gen_move as PKG

_HERE = pathlib.Path(__file__).parent
_SUITES = _HERE.parent.parent
_name = os.environ.get("ET_VARIANT", "v3")


def _load(full, path):
    spec = importlib.util.spec_from_file_location(full, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[full] = m
    spec.loader.exec_module(m)
    return m


V = sys.modules.get(f"ttnn.operations.gen_move._et_{_name}") or _load(
    f"ttnn.operations.gen_move._et_{_name}", _HERE / f"gen_move_{_name}.py"
)
for attr in ("gen_move", "last_plan", "validate", "SUPPORTED", "EXCLUSIONS", "INPUT_TAGGERS", "core_roles"):
    setattr(PKG, attr, getattr(V, attr))

for suite in ("test_gen_move_ttnn_calls", "test_gen_move", "test_gen_move_precision_baseline"):
    m = _load(f"_et_suite_{suite}", _SUITES / f"{suite}.py")
    assert m.gen_move is V.gen_move, suite
    for k, v in vars(m).items():
        if k.startswith("test_") and callable(v):
            globals()[f"test_{suite[14:] or 'acc'}__{k[5:]}"] = v
