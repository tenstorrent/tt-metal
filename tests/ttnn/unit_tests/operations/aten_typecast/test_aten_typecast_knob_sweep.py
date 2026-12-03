# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Knob sweep for aten_typecast's blocking knobs (perf driver; opt-in).

Runs the op with the program-descriptor module's single-source knobs (MIN_TILES_PER_CORE, MIN_BLOCKS_PER_CORE,
BLOCK_TILES_CAP, BUFFER_DEPTH_BLOCKS, BANK_STAGGER, BANK_AFFINITY, RANGE_ORDER, AFFINITY_ROWS) overridden per case, and checks the result exactly, so every knob setting is also a correctness
check of its block path (multi-block cores, cb_depth_blocks = 2, ragged final blocks).

Opt-in: set ATEN_TYPECAST_KNOB_SWEEP=1, and run under `scripts/run_safe_pytest.sh --profile` to read device kernel
time per case from the ops_perf_results CSV (one GenericOpDeviceOperation row per case, in parametrize order).
"""

import os

import pytest
import torch
import ttnn

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from ttnn.operations.aten_typecast import aten_typecast

pytestmark = pytest.mark.skipif(
    os.environ.get("ATEN_TYPECAST_KNOB_SWEEP") != "1", reason="opt-in perf sweep: set ATEN_TYPECAST_KNOB_SWEEP=1"
)

_TORCH = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int32": torch.int32}
_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}

SHAPES = [
    pytest.param((1, 128, 3072), id="prefill_3072"),
    pytest.param((1, 128, 1024), id="prefill_1024"),
]
DIRECTIONS = [("bfloat16", "float32"), ("float32", "bfloat16")]

# Each case overrides some of the module's single-source knobs; unnamed knobs keep their module value. The first case
# is the shipped setting. Knobs: MIN_TILES_PER_CORE, MIN_BLOCKS_PER_CORE, BLOCK_TILES_CAP, BUFFER_DEPTH_BLOCKS,
# BANK_STAGGER, BANK_AFFINITY, RANGE_ORDER, AFFINITY_ROWS (see aten_typecast_program_descriptor.py).
KNOBS = [
    {},
    {"BANK_AFFINITY": False},
    {"BANK_STAGGER": False},
    {"MIN_BLOCKS_PER_CORE": 1},  # one block per core at <= 4 tiles per core: no in-core overlap
    {"MIN_BLOCKS_PER_CORE": 2},
    {"MIN_TILES_PER_CORE": 1},  # spread over the most cores: lower device time at 128 tiles, more dispatch per call
    {"MIN_TILES_PER_CORE": 8},
]


# Large tensors (> 32 tiles per core on the full grid): the block (<= the DEST group) sets the pipeline grain,
# BUFFER_DEPTH_BLOCKS the CB depth and with it the reader's blocks in flight.
LARGE_SHAPES = [pytest.param((1, 1, 2048, 2048), id="large_4096_tiles")]
LARGE_KNOBS = [
    {},
    {"RANGE_ORDER": "page"},  # contiguous ranges (the R3 split): every range touches every DRAM bank
    {"RANGE_ORDER": "dram_column"},  # a range cycles over one DRAM column's banks
    {"AFFINITY_ROWS": True},  # bank-major ranges placed by route length (rows and columns)
    {"BANK_AFFINITY": False},  # bank-major ranges on the row-major core order
    {"RANGE_ORDER": "page", "BANK_AFFINITY": False},
    {"BLOCK_TILES_CAP": 2},
    {"BLOCK_TILES_CAP": 2, "BUFFER_DEPTH_BLOCKS": 8},
    {"BLOCK_TILES_CAP": 1, "BUFFER_DEPTH_BLOCKS": 8},
    {"BUFFER_DEPTH_BLOCKS": 2},
    {"BUFFER_DEPTH_BLOCKS": 8},
]


def _run(device, monkeypatch, shape, src, dst, knobs):
    for name, value in knobs.items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)
    torch.manual_seed(0)
    if src == "int32":
        x = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    else:
        x = (torch.randn(shape, dtype=torch.float32) * (1000 if dst == "int32" else 1)).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(shape), x.to(_TORCH[dst]))


def _knob_id(k):
    return "-".join(f"{name}={value}" for name, value in k.items()) or "shipped"


@pytest.mark.parametrize("knobs", KNOBS, ids=[_knob_id(k) for k in KNOBS])
@pytest.mark.parametrize("src,dst", DIRECTIONS, ids=[f"{s}-{d}" for s, d in DIRECTIONS])
@pytest.mark.parametrize("shape", SHAPES)
def test_aten_typecast_knob_sweep(device, monkeypatch, shape, src, dst, knobs):
    _run(device, monkeypatch, shape, src, dst, knobs)


@pytest.mark.parametrize("knobs", LARGE_KNOBS, ids=[_knob_id(k) for k in LARGE_KNOBS])
@pytest.mark.parametrize("src,dst", DIRECTIONS, ids=[f"{s}-{d}" for s, d in DIRECTIONS])
@pytest.mark.parametrize("shape", LARGE_SHAPES)
def test_aten_typecast_knob_sweep_large(device, monkeypatch, shape, src, dst, knobs):
    _run(device, monkeypatch, shape, src, dst, knobs)


# The work split (RANGE_ORDER: contiguous, DRAM-column-major or bank-major ranges) across page-size ratios and recipe families at the large shape: the
# bank-major gate is chosen from these (write-heavy, read-heavy and equal-page pairs).
LARGE_PAIRS = [
    ("bfloat16", "float32"),  # copy, writes 2x reads
    ("float32", "bfloat16"),  # rne_bf16, reads 2x writes
    ("float32", "float32"),  # copy, equal pages
    ("bfloat16", "bfloat16"),  # copy, equal (small) pages
    ("int32", "int32"),  # copy, equal pages
    ("bfloat16", "int32"),  # trunc, writes 2x reads
    ("int32", "bfloat16"),  # i2f + rne_bf16, reads 2x writes
    ("float32", "int32"),  # trunc, equal pages
]
SPLIT_KNOBS = [{}, {"RANGE_ORDER": "page"}, {"RANGE_ORDER": "dram_column"}]


@pytest.mark.parametrize("knobs", SPLIT_KNOBS, ids=[_knob_id(k) for k in SPLIT_KNOBS])
@pytest.mark.parametrize("src,dst", LARGE_PAIRS, ids=[f"{s}-{d}" for s, d in LARGE_PAIRS])
@pytest.mark.parametrize("shape", LARGE_SHAPES)
def test_aten_typecast_knob_sweep_split(device, monkeypatch, shape, src, dst, knobs):
    _run(device, monkeypatch, shape, src, dst, knobs)


# The multi-block regime's lower edge and the long prefill cast: RANGE_ORDER applies once tiles_per_core exceeds the
# bank group (4 on a Blackhole p150b), i.e. from ~440 tiles on a 110-core grid.
REGIME_SHAPES = [
    pytest.param((1, 1, 768, 1024), id="tiles_768"),  # 7 tiles per core
    pytest.param((1, 1, 1024, 1024), id="tiles_1024"),  # 10 tiles per core
    pytest.param((1, 2048, 3072), id="prefill_6144"),  # 56 tiles per core
]
REGIME_PAIRS = [("bfloat16", "float32"), ("float32", "bfloat16"), ("float32", "float32")]


@pytest.mark.parametrize("knobs", SPLIT_KNOBS[:2], ids=[_knob_id(k) for k in SPLIT_KNOBS[:2]])
@pytest.mark.parametrize("src,dst", REGIME_PAIRS, ids=[f"{s}-{d}" for s, d in REGIME_PAIRS])
@pytest.mark.parametrize("shape", REGIME_SHAPES)
def test_aten_typecast_knob_sweep_regime(device, monkeypatch, shape, src, dst, knobs):
    _run(device, monkeypatch, shape, src, dst, knobs)
