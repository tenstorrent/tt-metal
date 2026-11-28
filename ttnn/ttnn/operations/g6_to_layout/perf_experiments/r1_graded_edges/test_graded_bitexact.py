# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""r1_graded_edges: every bf16 bit pattern through R1 with the graded walk + live untilize.

The op's own all-patterns shapes are 1-2 tiles per core, where the graded walk is a no-op. These shapes
make it act: a head ramp, tail halving, a column-cut nominal block whose width is not a multiple of 8
(live sub-blocks of 3), whole-row multi-row nominal blocks cut to fewer rows, ragged H and W.
Run: scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout

op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
PD_PATH = Path(__file__).parent / "g6_to_layout_program_descriptor.py"
KNOBS = {"GRADE_HEAD_TILES": 8, "GRADE_HEAD_RAMP": 2, "GRADE_TAIL_TILES": 16, "GRADE_TAIL_MODE": 2, "UNTILIZE_LIVE": 1}


def _load_pd():
    spec = importlib.util.spec_from_file_location("g6_graded_pd", PD_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["g6_graded_pd"] = module
    spec.loader.exec_module(module)
    return module


SHAPES = [
    # (shape, expected nominal block rows x cols on the 11x10 grid)
    pytest.param((4, 1024, 2560), id="wide-80-head-tail"),  # 1x80: head 8,16,32,64; halving; sub-blocks of 8
    pytest.param((3, 1000, 2500), id="ragged-colcut-69"),  # 1x69 column blocks, sub-blocks of 3
    pytest.param((64, 64, 384), id="row12-head"),  # 1x12 rows, head 8, sub-blocks of 6
    pytest.param((128, 2000, 100), id="ragged-multirow-5x4"),  # 5x4 whole rows: head 2/4 rows, halving
]
MEMORY = [pytest.param(ttnn.DRAM_MEMORY_CONFIG, id="dram"), pytest.param(ttnn.L1_MEMORY_CONFIG, id="l1")]


def _all_patterns(shape, seed):
    numel = 1
    for d in shape:
        numel *= d
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.arange(-0x8000, 0x8000, dtype=torch.int32)
    extra = torch.randint(-0x8000, 0x8000, (numel - patterns.numel(),), generator=generator, dtype=torch.int32)
    bits = torch.cat([patterns, extra])[torch.randperm(numel, generator=generator)]
    return bits.to(torch.int16).view(torch.bfloat16).reshape(shape)


@pytest.mark.parametrize("memory_config", MEMORY)
@pytest.mark.parametrize("shape", SHAPES)
def test_graded_all_bf16_patterns(device, shape, memory_config, monkeypatch):
    if memory_config == ttnn.L1_MEMORY_CONFIG and shape != (64, 64, 384):
        pytest.skip("L1 only for the small shape")
    pd = _load_pd()
    for key, value in KNOBS.items():
        monkeypatch.setattr(pd, key, value)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    x = _all_patterns(shape, seed=sum(shape))
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    out = g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
    plan = list(op_mod._PLAN_CACHE.values())[-1]
    print(f"PLAN {shape} regime={plan.regime} block={plan.block_rows_tiles}x{plan.block_cols_tiles}")
    assert plan.regime == "staged_reorder"
    got = ttnn.to_torch(out).reshape(shape)
    mismatches = int((got.view(torch.int16) != x.view(torch.int16)).sum())
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    assert mismatches == 0, f"{mismatches} of {x.numel()} bf16 patterns changed"
