# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""to_tile_live_face_rows A/B: several writer modes of row_major_to_tile in one process / profiler session.

Each variant goes through generated/meta/g6_to_layout/bench/bench_cases.py::test_bench (same case ids, inputs,
seed, runner and the golden suite's exact check on launch 1), with g6_to_layout's program descriptor swapped
for ltf_program_descriptor.py and its WRITE_MODE set.

Padding guard: the candidates leave the output's tile padding unwritten, so a launch-1 output landing on a
buffer an earlier variant filled could hide a missing live write. Before launch 1 of every variant, a
NaN-filled TILE tensor of the output's padded size is allocated and freed in the output's buffer type; the
output is then allocated on those bytes (AB_POISON prints whether the addresses matched).

    LTF_VARIANTS  space-separated: op | m0 | m1 | m2 (writer mode of ltf_program_descriptor.py)
    G6_SYN        one synthetic scenario (feature_spec._case(...) expression) instead of BENCH_CASES
Run with --import-mode=prepend from the tt-metal root (ab.sh).
"""
import importlib.util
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

HERE = Path(__file__).resolve().parent
VARIANTS = os.environ.get("LTF_VARIANTS", "op m1 m2").split()


def _load_pd():
    name = "ltf_variant_pd"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "ltf_program_descriptor.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _apply(variant, m):
    pd = op_pd
    if variant == "grad":
        # The op's own program descriptor on graduate/ (the op's kernels + the recommended writer).
        m.setattr(pd, "KERNEL_DIR", HERE / "graduate")
    elif variant != "op":
        pd = _load_pd()
        # m<mode>[_<split>]: split "none" (no NoC swap), "xy" (checkerboard), "x", or "a-b" (band west-east)
        mode, _, split = variant[1:].partition("_")
        m.setattr(pd, "WRITE_MODE", int(mode))
        if split:
            band = None if split == "none" else (tuple(int(v) for v in split.split("-")) if "-" in split else split)
            m.setattr(pd, "NOC_SPLIT_BAND_TILE_WRITES", band)
    m.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    m.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


def _cases():
    text = os.environ.get("G6_SYN")
    if not text:
        return bench._selected_cases()
    scenario = eval(text, vars(bench.SPEC))  # noqa: S307 - bench knob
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


def _poisoning(real_op, device, name):
    state = {"first": True}

    def call(x, target_layout, **kwargs):
        if state["first"]:
            state["first"] = False
            shape = list(x.shape)
            padded = shape[:-2] + [-(-shape[-2] // 32) * 32, -(-shape[-1] // 32) * 32]
            mc = kwargs.get("memory_config") or x.memory_config()
            poison = ttnn.from_torch(
                torch.full(padded, float("nan"), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=mc,
            )
            addr = poison.buffer_address()
            ttnn.deallocate(poison)
            out = real_op(x, target_layout, **kwargs)
            print(
                f"AB_POISON {name} poison_addr={addr} out_addr={out.buffer_address()} same={addr == out.buffer_address()}",
                flush=True,
            )
            return out
        return real_op(x, target_layout, **kwargs)

    return call


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _cases())
def test_ab(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    for variant in VARIANTS:
        with monkeypatch.context() as m:
            _apply(variant, m)
            m.setattr(
                bench.HELPERS, bench.OP_CALLABLE, _poisoning(getattr(bench.HELPERS, bench.OP_CALLABLE), device, variant)
            )
            print(f"\nAB_VARIANT {variant}", flush=True)
            bench.test_bench(case_id, loose_index, inputs, axes, extras, notes, device, m)
            plans = list(op_mod._PLAN_CACHE.values())
            if plans:
                p = plans[-1]
                print(
                    f"AB_PLAN {variant} regime={p.regime} cores={p.num_cores} block={p.block_rows_tiles}x{p.block_cols_tiles}",
                    flush=True,
                )
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
