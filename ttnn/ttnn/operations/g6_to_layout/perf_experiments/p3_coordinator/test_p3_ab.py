# Perf 3 coordinator A/B bench (copy of bf8b_dm_decode/test_dm_ab.py; pd may be a path under perf_experiments/): stock ttnn.to_layout and g6_to_layout variants on one scenario, in one
# process and one profiler session, each result checked by the golden suite's own gate (exact bits).
#
# It is generated/meta/g6_to_layout/bench/bench_cases.py (same runner, same launches, same A/B form with
# BENCH_FORM=ab: a softmax marker before and after every launch, no synchronize) with the op's launches
# repeated once per variant. Default order: stock first (the lead's A/B order), then the variants.
#
#   DM_CASE      production id (c20, c48, ...) or a synthetic bf8b scenario as JSON:
#                {"shape": [1,1,4,256], "layout": "BLOCK"|"HEIGHT"|"INTERLEAVED", "grid": [[[0,0],[7,0]]],
#                 "shard": [32,32], "out": "L1"|"DRAM"}   (input in L1; out: interleaved output buffer)
#   DM_VARIANTS  JSON list, run in order: {"name": .., "pd": "op" | "dm" (default dm), "knobs": {..}}
#                pd op = the op's own program descriptor and kernels; dm = dm_program_descriptor.py here.
#   DM_STOCK     first (default) | last | none
#   DM_EXTRAS    JSON extras for the runner (e.g. {"input_gen":"bf16_specials","seed":1234,"gate":"exact"})
#   BENCH_FORM (sync | ab), BENCH_LAUNCHES: as bench_cases.py.
# Driver: ab.sh here (one process per call, CSV -> one line per block).
import importlib.util
import json
import os
import random
import sys
import zlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
_spec = importlib.util.spec_from_file_location(
    "g6_bench_cases", ROOT / "generated/meta/g6_to_layout/bench/bench_cases.py"
)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

ttnn = bench.ttnn
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as op_pd

SPEC, HELPERS, HARNESS, OP_PACKAGE = bench.SPEC, bench.HELPERS, bench.HARNESS, bench.OP_PACKAGE

CASE = os.environ.get("DM_CASE", "c20")
VARIANTS = json.loads(os.environ.get("DM_VARIANTS", '[{"name": "base", "pd": "op"}]'))
STOCK = os.environ.get("DM_STOCK", "first")
EXTRAS = json.loads(os.environ.get("DM_EXTRAS", "null"))
# 1: a variant whose result fails the gate (an ablation) prints AB_CHECK_FAILED; its launches are already timed.
ALLOW_FAIL = os.environ.get("DM_ALLOW_FAIL", "0") == "1"

_PDS = {}


def _load_pd(kind):
    if kind == "op":
        return op_pd
    if kind not in _PDS:
        # "dm": the bf8b_dm_decode descriptor; anything else: a descriptor path relative to perf_experiments/.
        name = f"g6_p3_variant_pd_{len(_PDS)}"
        path = HERE.parent / "bf8b_dm_decode" / "dm_program_descriptor.py" if kind == "dm" else HERE.parent / kind
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _PDS[kind] = module
    return _PDS[kind]


def _scenario(case):
    if case.startswith("c"):
        production = {f"c{entry[0]['case']}": entry for entry in SPEC.INPUTS}
        return production[case]
    s = json.loads(case)
    layouts = {
        "BLOCK": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        "HEIGHT": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "INTERLEAVED": ttnn.TensorMemoryLayout.INTERLEAVED,
    }
    layout = layouts[s.get("layout", "BLOCK")]
    shard_spec = None
    if layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        grid = [tuple(tuple(xy) for xy in rng) for rng in s["grid"]]
        shard_spec = SPEC._shard(grid, tuple(s["shard"]))
    out = s.get("out", "L1")
    memory_config = ttnn.L1_MEMORY_CONFIG if out == "L1" else ttnn.DRAM_MEMORY_CONFIG
    scenario = SPEC._case(
        "synthetic",
        "dm_decode",
        tuple(s["shape"]),
        ttnn.bfloat8_b,
        ttnn.TILE_LAYOUT,
        ttnn.BufferType.L1,
        ttnn.ROW_MAJOR_LAYOUT,
        memory_config=memory_config,
        memory_layout=layout,
        shard_spec=shard_spec,
    )
    return (scenario,)


def _row(case):
    entry = _scenario(case)
    (row,) = HARNESS.parametrize_cases(
        SPEC.TARGET,
        [entry],
        OP_PACKAGE.INPUT_TAGGERS,
        OP_PACKAGE.SUPPORTED,
        OP_PACKAGE.EXCLUSIONS,
        getattr(SPEC, "INVALID", []),
        shape_id=lambda _inputs: "dm",
    )
    inputs, axes = row.values
    return inputs, axes


def _apply(variant, monkeypatch):
    pd = _load_pd(variant.get("pd", "dm"))
    for key, value in variant.get("knobs", {}).items():
        assert hasattr(pd, key), f"variant {variant['name']}: no knob {key} in {pd.__file__}"
        monkeypatch.setattr(pd, key, value)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(bench.TIMEOUT_S)]


def test_dm_ab(device, monkeypatch):
    inputs, axes = _row(CASE)
    seed = zlib.crc32(CASE.encode()) & 0x7FFFFFFF
    print(
        f"\nDM_CASE case={CASE} form={bench.FORM} launches={bench.LAUNCHES} stock={STOCK} "
        f"variants={[v['name'] for v in VARIANTS]} extras={EXTRAS} inputs={inputs}",
        flush=True,
    )
    op_itself = getattr(HELPERS, bench.OP_CALLABLE)

    def run_stock():
        torch.manual_seed(seed)
        random.seed(seed)
        print("AB_VARIANT stock", flush=True)
        bench._bench_one("stock", bench._stock_to_layout, CASE, inputs, axes, EXTRAS, device, monkeypatch)

    if STOCK == "first":
        run_stock()
    for variant in VARIANTS:
        with monkeypatch.context() as m:
            _apply(variant, m)
            torch.manual_seed(seed)
            random.seed(seed)
            print(f"AB_VARIANT {variant['name']}", flush=True)
            try:
                bench._bench_one("new", op_itself, CASE, inputs, axes, EXTRAS, device, m)
            except (Exception, pytest.fail.Exception) as err:
                if not ALLOW_FAIL:
                    raise
                print(f"AB_CHECK_FAILED {variant['name']}: {' '.join(str(err).split())[:200]}", flush=True)
            for plan in list(op_mod._PLAN_CACHE.values())[-1:]:
                print(
                    f"AB_PLAN {variant['name']} regime={plan.regime} cores={plan.num_cores} "
                    f"block={plan.block_rows_tiles}x{plan.block_cols_tiles} "
                    f"dm_decode={getattr(plan, 'dm_decode', False)} live_datums_max={getattr(plan, 'live_datums_max', None)} "
                    f"cb_bytes={plan.cb_bytes}",
                    flush=True,
                )
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
    if STOCK == "last":
        run_stock()
