# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""r1_block_sweep correctness gate: the recommended R1 schedule (r1_block_sweep_program_descriptor.py,
one tile-row per block, rows wider than the column cap cut into equal column blocks) moves every
bf16 pattern bit-identically. Each shape holds all 65536 patterns in a random order, as
tests/ttnn/unit_tests/operations/g6_to_layout/test_g6_to_layout_all_bf16_patterns.py does; the shapes
add the new block shapes: full-height images cut into 1x16 / 1x8 column blocks, ragged W inside a
column block, and a core of >= R1_LARGE_CORE_TILES tiles (cap 8).

Run (from the tt-metal root; this file sits inside the ttnn package tree, so pytest.ini's importlib mode
would import ttnn twice): scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend
Measured 2026-11-28, Blackhole p150b: 10 passed (bit-exact).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout

op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
_PD_PATH = Path(__file__).resolve().parent / "r1_block_sweep_program_descriptor.py"
_spec = importlib.util.spec_from_file_location("r1_block_sweep_pd", _PD_PATH)
rec = importlib.util.module_from_spec(_spec)
sys.modules["r1_block_sweep_pd"] = rec
_spec.loader.exec_module(rec)

DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
CASES = [
    # shape, memory, expected R1 block (rows, cols) on the 110-core grid (the op's block in the comment)
    pytest.param((1, 512, 1000, 70), DRAM, (1, 3), id="ragged-narrow-tall"),  # op 10x3
    pytest.param((1, 128, 1000, 64), DRAM, (1, 2), id="ragged-h-w64"),  # op 3x2
    pytest.param((1, 64, 250, 250), DRAM, (1, 8), id="ragged-8cols-dram"),  # op 1x8
    pytest.param((1, 64, 250, 250), L1, (1, 8), id="ragged-8cols-l1"),
    pytest.param((4, 300, 2533), DRAM, (1, 16), id="ragged-wide-cap16-dram"),  # op 1x30
    pytest.param((4, 300, 2533), L1, (1, 16), id="ragged-wide-cap16-l1"),
    pytest.param((1, 1024, 2560), DRAM, (1, 16), id="c2036-shape"),  # op 1x24
    pytest.param((8, 2790, 2533), DRAM, (1, 8), id="ragged-wide-cap8-512-tiles-per-core"),  # op 1x80
    pytest.param((16, 1, 4100), DRAM, (1, 8), id="h1-multi-image"),  # op 1x8
    pytest.param((2, 40, 1000), DRAM, (1, 2), id="ragged-few-tiles"),  # op 1x2
]


def _all_patterns(shape, seed):
    numel = 1
    for d in shape:
        numel *= d
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.arange(-0x8000, 0x8000, dtype=torch.int32)
    if numel >= patterns.numel():
        extra = torch.randint(-0x8000, 0x8000, (numel - patterns.numel(),), generator=generator, dtype=torch.int32)
        bits = torch.cat([patterns, extra])[torch.randperm(numel, generator=generator)]
    else:
        bits = patterns[torch.randperm(patterns.numel(), generator=generator)[:numel]]
    return bits.to(torch.int16).view(torch.bfloat16).reshape(shape)


@pytest.mark.parametrize("shape,memory_config,block", CASES)
def test_r1_block_sweep_exact(device, shape, memory_config, block, monkeypatch):
    monkeypatch.setattr(op_mod, "compute_plan", rec.compute_plan)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", rec.G6ToLayoutProgram)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    try:
        x = _all_patterns(shape, seed=sum(shape))
        tt_x = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )
        out = g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
        (plan,) = op_mod._PLAN_CACHE.values()
        print(f"\nR1BS_PLAN shape={shape} regime={plan.regime} block={plan.block_rows_tiles}x{plan.block_cols_tiles}")
        assert plan.regime == rec.STAGED_REORDER
        assert (plan.block_rows_tiles, plan.block_cols_tiles) == block
        got = ttnn.to_torch(out).reshape(shape)
        mismatches = int((got.view(torch.int16) != x.view(torch.int16)).sum())
        assert mismatches == 0, f"{mismatches} of {x.numel()} bf16 values changed"
    finally:
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
