"""Install a gen_move.py source (the candidate, or HEAD's own file for a symmetric baseline) INTO the
real module ttnn.operations.gen_move.gen_move, exactly as if the file had been replaced, and point
every alias (package re-exports, the golden suite's axes wrapper) at the new objects.

    which = "cand" -> ttnn/ttnn/operations/gen_move/perf_experiments/spec_check/candidate_gen_move.py
    which = "head" -> ttnn/ttnn/operations/gen_move/gen_move.py (re-executed the same way)
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
SRC = {
    "cand": ROOT / "ttnn/ttnn/operations/gen_move/perf_experiments/spec_check/candidate_gen_move.py",
    "head": ROOT / "ttnn/ttnn/operations/gen_move/gen_move.py",
}
NAMES = ("gen_move", "validate", "SUPPORTED", "EXCLUSIONS", "INPUT_TAGGERS", "PROPERTIES", "last_plan", "core_roles")


def install(which):
    pkg = importlib.import_module("ttnn.operations.gen_move")
    G = sys.modules["ttnn.operations.gen_move.gen_move"]
    real = str(SRC["head"])
    code = compile(SRC[which].read_text(), real, "exec")
    exec(code, G.__dict__)
    for n in NAMES:
        setattr(pkg, n, G.__dict__[n])
    axes = sys.modules.get("eval.golden_tests.gen_move.axes")
    if axes is not None:
        axes._raw = G.gen_move
        axes.INPUT_TAGGERS = G.INPUT_TAGGERS
    return G
