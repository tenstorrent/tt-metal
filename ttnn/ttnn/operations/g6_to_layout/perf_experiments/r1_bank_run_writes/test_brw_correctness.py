# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""r1_bank_run_writes correctness gate: the variant program descriptor (brw_program_descriptor.py, its own
kernels/) must give bit-identical output to the input on every bf16 pattern, for the regimes and
geometries that share the R1 writer: aligned, ragged H (partial tile-rows, images not a multiple of 32
or 8 rows), ragged W (aligned-page slack), multi-image, partial head/tail spans (few tiles per core),
column-span blocks, H < 32, L1 output (bank runs off), bf8b R3 (bank runs off).

Run: scripts/run_safe_pytest.sh --run-all ttnn/ttnn/operations/g6_to_layout/perf_experiments/r1_bank_run_writes/test_brw_correctness.py --import-mode=prepend
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout, select_plan

# The package exports a function of the module's name, so take the module from sys.modules.
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

HERE = Path(__file__).resolve().parent


def _load_pd():
    name = "brw_pd_under_test"
    spec = importlib.util.spec_from_file_location(name, HERE / "brw_program_descriptor.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pd = _load_pd()

SHAPES = [
    pytest.param((1, 64, 2048, 128), id="c304-like-256B"),
    pytest.param((1, 256, 256), id="aligned-512B"),
    pytest.param((4, 128, 160), id="4-images-320B"),
    pytest.param((3, 97, 233), id="ragged-h-and-w"),
    pytest.param((2, 40, 1000), id="ragged-h-wide"),
    pytest.param((5, 72, 128), id="h72-multi-image"),
    pytest.param((7, 37, 64), id="few-tiles-per-core"),
    pytest.param((16, 1, 4100), id="h1-multi-image"),
    pytest.param((2, 64, 5120), id="5120B-rows"),
    pytest.param((1, 32, 131072 // 8), id="column-span-blocks"),
    # Several full-row tile-rows per core, so the bank-run path meets ragged geometry:
    pytest.param((64, 203, 233), id="runs-ragged-h11-w233"),
    pytest.param((128, 72, 128), id="runs-h72"),
    pytest.param((500, 20, 64), id="runs-h20-short-images"),
    pytest.param((32, 400, 1000), id="runs-2000B-h400"),
    pytest.param((8, 1024, 2560), id="runs-5120B-c2020-like"),
    # Multi-tile-row blocks (K = 8 pairs, odd leftovers, partial tile-rows inside a block):
    pytest.param((1, 64, 1024, 64), id="pairs-128B-c283-like"),
    pytest.param((600, 203, 64), id="pairs-128B-h203"),
    pytest.param((1500, 72, 128), id="pairs-256B-h72"),
    pytest.param((2000, 20, 64), id="pairs-h20-never-full"),
]


def _bits(shape, seed):
    """Every bf16 pattern at least once when the tensor is big enough, else random patterns."""
    numel = 1
    for d in shape:
        numel *= d
    generator = torch.Generator().manual_seed(seed)
    if numel >= 1 << 16:
        patterns = torch.arange(-0x8000, 0x8000, dtype=torch.int32)
        extra = torch.randint(-0x8000, 0x8000, (numel - patterns.numel(),), generator=generator, dtype=torch.int32)
        bits = torch.cat([patterns, extra])[torch.randperm(numel, generator=generator)]
    else:
        bits = torch.randint(-0x8000, 0x8000, (numel,), generator=generator, dtype=torch.int32)
    return bits.to(torch.int16).view(torch.bfloat16).reshape(shape)


@pytest.fixture
def variant(monkeypatch):
    def apply(run_slots, rotate=False):
        monkeypatch.setattr(pd, "BANK_RUN_SLOTS", run_slots)
        monkeypatch.setattr(pd, "BANK_RUN_ROTATE", rotate)
        # Coverage: runs on every row width, not only where they pay.
        monkeypatch.setattr(pd, "BANK_RUN_MAX_BYTES", 1 << 30)
        monkeypatch.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
        monkeypatch.setattr(op_mod, "compute_plan", pd.compute_plan)
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()

    yield apply
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


@pytest.mark.parametrize("run_slots,rotate", [(8, True), (4, False), (2, True)], ids=["8r", "4", "2r"])
@pytest.mark.parametrize(
    "memory_config", [pytest.param(ttnn.DRAM_MEMORY_CONFIG, id="dram"), pytest.param(ttnn.L1_MEMORY_CONFIG, id="l1")]
)
@pytest.mark.parametrize("shape", SHAPES)
def test_bf16_bit_exact(device, variant, shape, memory_config, run_slots, rotate):
    if memory_config == ttnn.L1_MEMORY_CONFIG and (run_slots != 8 or shape[-1] * shape[-2] * shape[0] > 1 << 22):
        pytest.skip("L1 output: bank runs off; one K and small shapes are enough")
    variant(run_slots, rotate)
    x = _bits(shape, seed=sum(shape))
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    plan = select_plan(tt_x, ttnn.ROW_MAJOR_LAYOUT)
    assert plan["regime"] == "staged_reorder"
    out = g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
    program = next(iter(op_mod._PROGRAM_CACHE.values()))
    print(
        f"BRW shape={shape} block={plan['block_rows_tiles']}x{plan['block_cols_tiles']} run_slots={program.run_slots}"
    )
    if memory_config == ttnn.DRAM_MEMORY_CONFIG:
        assert program.run_slots == run_slots
    got = ttnn.to_torch(out).reshape(shape)
    mismatches = int((got.view(torch.int16) != x.view(torch.int16)).sum())
    assert mismatches == 0, f"{mismatches} of {x.numel()} bf16 values changed"


@pytest.mark.parametrize("shape", [(1, 128, 256), (3, 40, 96)])
def test_bf8b_unchanged(device, variant, shape):
    """R3 shares the writer and the compute kernel; bank runs stay off there."""
    variant(4)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(tt_x).to(torch.bfloat16)
    out = g6_to_layout(tt_x, ttnn.ROW_MAJOR_LAYOUT)
    program = next(iter(op_mod._PROGRAM_CACHE.values()))
    assert program.run_slots == 1
    got = ttnn.to_torch(out).reshape(shape)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16).reshape(shape))
