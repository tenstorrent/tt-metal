# live_rows_untilize copy of the Perf 2 A/B bench (tests/ttnn/unit_tests/operations/g6_to_layout/probes/
# test_probe_p2_ab.py) with one addition: G6_STOCK_FIRST=1 runs stock before the variants, the order of
# bench_cases.py's BENCH_FORM=ab BENCH_IMPL=both (the lead's A/B harness). Driver: ab.sh next to this file
# (run with --import-mode=prepend: a test file under ttnn/ttnn otherwise imports ttnn twice).
# Several g6_to_layout variants and stock ttnn.to_layout on one production scenario,
# in one process and one profiler session, each checked by the golden suite's own gate.
#
# It is generated/meta/g6_to_layout/bench/bench_cases.py (same case ids, same inputs, same seed, same
# runner, same launches) with the op's launches repeated once per variant.
#
#   G6_VARIANTS  JSON list of variants, run in order, e.g.
#                '[{"name":"base"},
#                  {"name":"cand","pd":"<abs path>/g6_to_layout_program_descriptor.py","knobs":{"PIPELINE_BLOCKS_PER_CORE":64}}]'
#                  pd     a variant program descriptor module (its own KERNEL_DIR); default: the op's own.
#                  knobs  module-level constants of that program descriptor to override for this variant.
#                  env    environment variables set while this variant runs (restored afterwards).
#                Default: one variant, the op as it is.
#   G6_STOCK     1 (default): stock ttnn.to_layout after the variants; 0: variants only.
#   G6_ALLOW_FAIL 1: a variant whose result fails the suite's check (an ablation moves wrong data) prints
#                AB_CHECK_FAILED and the next variant still runs; its launches are already timed.
#   BENCH_CASES, BENCH_LAUNCHES, BENCH_KEEP, BENCH_TIMEOUT: as bench_cases.py (one case per process).
#
# Driver: ttnn/ttnn/operations/g6_to_layout/perf_experiments/p2_coordinator/ab.sh. Run (from the tt-metal root, slot root exported):
#   G6_VARIANTS='[...]' BENCH_CASES=c304 TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
#       tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_probe_p2_ab.py::test_ab
#   python3 .claude/skills/tooling/scripts/ops_csv.py summary <csv> --block <BENCH_LAUNCHES> --skip-first 1
# Blocks come out in run order: variant 1 .. variant n, then stock. Or use ab.sh, which prints one line per block.
import importlib.util
import json
import os
import random
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "g6_bench_cases", ROOT / "generated/meta/g6_to_layout/bench/bench_cases.py"
)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

torch = bench.torch
ttnn = bench.ttnn
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as op_pd

VARIANTS = json.loads(os.environ.get("G6_VARIANTS", '[{"name": "op"}]'))
STOCK = os.environ.get("G6_STOCK", "1") == "1"
STOCK_FIRST = os.environ.get("G6_STOCK_FIRST", "0") == "1"
ALLOW_FAIL = os.environ.get("G6_ALLOW_FAIL", "0") == "1"


def _load_pd(path, name):
    module_name = f"g6_variant_pd_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve their module through sys.modules.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _apply(variant, monkeypatch):
    pd = _load_pd(variant["pd"], variant["name"]) if variant.get("pd") else op_pd
    for key, value in variant.get("knobs", {}).items():
        assert hasattr(pd, key), f"variant {variant['name']}: no knob {key} in {pd.__file__}"
        monkeypatch.setattr(pd, key, value)
    for key, value in variant.get("env", {}).items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(bench.TIMEOUT_S)]


def _cases():
    """bench_cases.py's selection, or with G6_SYN one synthetic scenario: a feature_spec._case(...) expression
    over the spec's names (BF16, BF8B, TILE, RM, DRAM, L1, L1_INTERLEAVED, BLOCK_SHARDED, HEIGHT_SHARDED,
    _shard), e.g. G6_SYN='_case("s1", "syn", (1, 4, 1, 2048), BF8B, TILE, L1, RM, memory_config=L1_INTERLEAVED)'.
    Its case id is the scenario's "case"."""
    text = os.environ.get("G6_SYN")
    if not text:
        return bench._selected_cases()
    scenario = eval(text, vars(bench.SPEC))  # noqa: S307 - a bench knob typed by the operator
    (row,) = bench.HARNESS.parametrize_cases(
        bench.SPEC.TARGET,
        [(scenario,)],
        bench.OP_PACKAGE.INPUT_TAGGERS,
        bench.OP_PACKAGE.SUPPORTED,
        bench.OP_PACKAGE.EXCLUSIONS,
        getattr(bench.SPEC, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    inputs, axes = row.values
    case_id = str(scenario["case"])
    return [pytest.param(case_id, case_id, inputs, axes, None, [], id=case_id)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _cases())
def test_ab(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    print(
        f"\nBENCH_CASE case={case_id} variants={[v['name'] for v in VARIANTS]} stock={STOCK} inputs={inputs}",
        flush=True,
    )
    op_itself = getattr(bench.HELPERS, bench.OP_CALLABLE)

    def run_stock():
        torch.manual_seed(seed)
        random.seed(seed)
        print("AB_VARIANT stock", flush=True)
        bench._bench_one("stock", bench._stock_to_layout, case_id, inputs, axes, extras, device, monkeypatch)

    if STOCK and STOCK_FIRST:
        run_stock()
    for variant in VARIANTS:
        with monkeypatch.context() as m:
            _apply(variant, m)
            torch.manual_seed(seed)
            random.seed(seed)
            print(f"AB_VARIANT {variant['name']}", flush=True)
            try:
                bench._bench_one("new", op_itself, case_id, inputs, axes, extras, device, m)
            except (Exception, pytest.fail.Exception) as err:
                if not ALLOW_FAIL:
                    raise
                print(f"AB_CHECK_FAILED {variant['name']}: {' '.join(str(err).split())[:200]}", flush=True)
            plan_keys = list(op_mod._PLAN_CACHE.values())
            if plan_keys:
                plan = plan_keys[-1]
                print(
                    f"AB_PLAN {variant['name']} regime={plan.regime} cores={plan.num_cores} "
                    f"block={plan.block_rows_tiles}x{plan.block_cols_tiles}",
                    flush=True,
                )
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
    if STOCK and not STOCK_FIRST:
        run_stock()
