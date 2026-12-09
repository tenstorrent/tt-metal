"""The operator's bench of record (generated/meta/gen_move/bench/bench_cases.py) with gen_move.py
re-executed from SPEC_SRC=head|cand before the bench loads (BENCH_IMPL=gen) - or stock (BENCH_IMPL=stock).
Run: SPEC_SRC=cand BENCH_CASES=c1_half scripts/run_safe_pytest.sh <this file> -s"""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import cand  # noqa: E402

cand.install(os.environ.get("SPEC_SRC", "head"))
_B = cand.ROOT / "generated/meta/gen_move/bench/bench_cases.py"
_spec = importlib.util.spec_from_file_location("bench_cases_spec_check", _B)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_bench = _mod.test_bench
pytestmark = _mod.pytestmark
