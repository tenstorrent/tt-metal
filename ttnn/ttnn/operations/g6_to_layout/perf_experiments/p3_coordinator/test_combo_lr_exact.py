# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""live_rows_untilize: the op's exactness tests, run on the variant program descriptor of this folder.

The op's own tests (tests/ttnn/unit_tests/operations/g6_to_layout/): every bf16 pattern TILE -> ROW_MAJOR
(test_g6_to_layout_all_bf16_patterns.py, tile-to-rm only) and the bfloat8_b cases bit for bit against
the host rendering (test_g6_to_layout_bf8b_sharded.py), plus extra partial-tile-row shapes. The op module's
G6ToLayoutProgram / compute_plan are swapped for lr_program_descriptor.py's with the knobs named in $LR_KNOBS
(comma list of rows, faces, once, fast) set True, or with LR_KNOBS=graduate the graduate/ kernel folder.

Run from the tt-metal root (prepend import mode: a test file under ttnn/ttnn otherwise imports ttnn twice):
    LR_KNOBS=rows,once scripts/run_safe_pytest.sh --run-all \\
        ttnn/ttnn/operations/g6_to_layout/perf_experiments/live_rows_untilize/test_lr_exact.py --import-mode=prepend
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TESTS = ROOT / "tests/ttnn/unit_tests/operations/g6_to_layout"
KNOBS = [k.strip() for k in os.environ.get("LR_KNOBS", "rows").split(",") if k.strip()]

# The module, not the function the package re-exports under the same name.
op_mod = importlib.import_module("ttnn.operations.g6_to_layout.g6_to_layout")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LR_DIR = HERE.parent / "live_rows_untilize"
lr_pd = _load(LR_DIR / "lr_program_descriptor.py", "lr_variant_pd")
_patterns = _load(TESTS / "test_g6_to_layout_all_bf16_patterns.py", "lr_all_bf16_patterns")
_bf8b = _load(TESTS / "test_g6_to_layout_bf8b_sharded.py", "lr_bf8b_sharded")

pytestmark = pytest.mark.use_module_device


@pytest.fixture(autouse=True)
def _variant(monkeypatch):
    for knob in KNOBS:
        if knob == "graduate":
            monkeypatch.setattr(lr_pd, "KERNEL_SUBDIR", str(HERE / "combo" / "kernels"))
        else:
            monkeypatch.setattr(lr_pd, f"LIVE_{knob.upper()}", True)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", lr_pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", lr_pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    yield
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


@pytest.mark.parametrize("memory_config", _patterns.MEMORY)
@pytest.mark.parametrize("shape", _patterns.SHAPES)
def test_all_bf16_patterns_tile_to_rm(device, shape, memory_config):
    _patterns.test_all_bf16_patterns(device, shape, memory_config, ttnn.TILE_LAYOUT, "staged_reorder")


@pytest.mark.parametrize("case", _bf8b.CASES, ids=_bf8b._case_id)
def test_bf8b_to_row_major(device, case):
    _bf8b.test_bf8b_to_row_major(device, case)


@pytest.mark.parametrize("case", [_bf8b.CASES[0], _bf8b.CASES[2], _bf8b.CASES[3]], ids=_bf8b._case_id)
def test_bf8b_special_bit_patterns(device, case):
    _bf8b.test_bf8b_special_bit_patterns(device, case)


# Partial tile-rows in every live-row count class (1, <= 8, <= 16, > 16) and every compute branch:
# K = 1 (helper path replaced), bank runs with column-span blocks (K = 2 / 4 programs) and full-row bank-run
# blocks with a partial tile-row (H = 40: K = 8 pairs a full tile-row with an 8-row one; H = 56 / 63).
BF16_SHAPES = [
    (1, 1, 131072),  # c293: 4096 tiles, one live row, K = 1
    (16, 1, 2560),  # c1993
    (8, 1, 2560),  # c2026
    (1, 512),  # c269
    (1, 256),  # c288: K = 2 program, column-span blocks
    (1, 196),  # c290
    (1, 185),  # c309
    (3, 5, 300),  # 5 live rows, K = 1 (W % 32 != 0)
    (2, 13, 256),  # 13 live rows, K = 2
    (4, 40, 64),  # 8 live rows in tile-row 1, K = 8 full-row blocks (pairs)
    (2, 56, 128),  # 24 live rows, K = 4 full-row blocks
    (6, 63, 32),  # 31 live rows, K = 8
    (5, 20, 1024),  # 20 live rows, K = 1, block-based sub-blocks
    (64, 1, 64),  # H = 1, K = 8 program, full-row blocks of one tile-row (K = 4 groups)
    # Whole-row splits (>= 110 tile-rows, H >= 32) of DRAM bank-run programs:
    (64, 40, 64),  # K = 8 pairs: a 32-row tile-row and an 8-row one
    (64, 56, 128),  # K = 4: 24 live rows
    (60, 63, 32),  # K = 8 pairs: 32 + 31 live rows
]


@pytest.mark.parametrize("memory_config", _patterns.MEMORY)
@pytest.mark.parametrize("shape", BF16_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_bf16_partial_rows(device, shape, memory_config):
    numel = 1
    for d in shape:
        numel *= d
    generator = torch.Generator().manual_seed(numel)
    x = torch.randint(-0x8000, 0x8000, (numel,), generator=generator, dtype=torch.int32)
    x = x.to(torch.int16).view(torch.bfloat16).reshape(shape)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    out = op_mod.g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
    got = ttnn.to_torch(out).reshape(shape)
    mismatches = int((got.view(torch.int16) != x.view(torch.int16)).sum())
    assert mismatches == 0, f"{mismatches} of {x.numel()} bf16 values changed"


# bfloat8_b, interleaved (R3) and sharded (R4), with partial tile-rows: one and several tiles per block.
BF8B_CASES = [
    ((1, 1, 1, 256), None),
    ((1, 4, 1, 2048), None),
    ((2, 3, 7, 256), None),
    ((1, 2, 20, 96), None),
    ((1, 3, 45, 64), None),
    ((1, 1, 1, 256), ("block", [((0, 0), (3, 0))], (32, 64))),
    ((1, 1, 13, 512), ("block", [((0, 0), (1, 0))], (32, 256))),
    ((1, 8, 17, 128), ("height", [((0, 0), (3, 1))], (32, 128))),
]


def _bf8b_case_id(case):
    shape, shard = case
    return "x".join(map(str, shape)) + ("-" + shard[0] if shard else "-interleaved")


@pytest.mark.parametrize("case", BF8B_CASES, ids=_bf8b_case_id)
def test_bf8b_partial_rows(device, case):
    shape, shard = case
    # randn with -0.0, subnormals, +-inf and NaN at ~1 % of the positions (the op test's generator).
    x = _bf8b._with_specials(shape)
    if shard is None:
        memory_config = ttnn.L1_MEMORY_CONFIG
    else:
        kind, ranges, shard_shape = shard
        layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED if kind == "block" else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        memory_config = _bf8b._sharded(layout, ranges, shard_shape)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    expected = _bf8b._host_bf8_rendering(x)
    out = op_mod.g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    got = ttnn.to_torch(out).reshape(shape)
    mismatches = int((got.view(torch.int16) != expected.view(torch.int16)).sum())
    assert mismatches == 0, f"{mismatches} of {x.numel()} values differ from the host rendering"
