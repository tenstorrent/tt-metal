# r1_reader_shares_writes A/B: several g6_to_layout variants on one bench case in one process / profiler session,
# each through generated/meta/g6_to_layout/bench/bench_cases.py::test_bench (same inputs, seed, runner, check).
#   G6_VARIANTS  JSON list: {"name", "pd" (abs path, default the op's), "knobs" {CONST: value}}
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "g6_bench_cases", ROOT / "generated/meta/g6_to_layout/bench/bench_cases.py"
)
bench = importlib.util.module_from_spec(_spec)
_wanted = os.environ.get("BENCH_CASES", "")
os.environ["BENCH_CASES"] = "Q2040"  # the bench parametrizes its own test at import
_spec.loader.exec_module(bench)
os.environ["BENCH_CASES"] = _wanted
bench.CASES.setdefault("Q2026", "input:2026")  # [8,1,2560], not in the shared bench
ttnn = bench.ttnn
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as op_pd

VARIANTS = json.loads(os.environ.get("G6_VARIANTS", '[{"name": "op"}]'))


def _load_pd(path, name):
    module_name = f"g6_variant_pd_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _apply(variant, m):
    pd = _load_pd(variant["pd"], variant["name"]) if variant.get("pd") else op_pd
    for key, value in variant.get("knobs", {}).items():
        assert hasattr(pd, key), key
        m.setattr(pd, key, value)
    m.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    m.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(bench.TIMEOUT_S)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", bench._selected_cases())
def test_ab(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    for variant in VARIANTS:
        with monkeypatch.context() as m:
            _apply(variant, m)
            print(f"\nAB_VARIANT {variant['name']}", flush=True)
            bench.test_bench(case_id, loose_index, inputs, axes, extras, notes, device, m)
            plans = list(op_mod._PLAN_CACHE.values())
            if plans:
                p = plans[-1]
                print(
                    f"AB_PLAN {variant['name']} regime={p.regime} cores={p.num_cores} block={p.block_rows_tiles}x{p.block_cols_tiles}",
                    flush=True,
                )
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
