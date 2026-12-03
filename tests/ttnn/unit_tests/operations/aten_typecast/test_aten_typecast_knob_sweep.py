# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Knob sweep for aten_typecast's blocking knobs (perf driver; opt-in).

Runs the op with the program-descriptor module's single-source knobs (MIN_TILES_PER_CORE, BLOCK_TILES_CAP,
BUFFER_DEPTH_BLOCKS) overridden per case, and checks the result exactly, so every knob setting is also a correctness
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

_TORCH = {"float32": torch.float32, "bfloat16": torch.bfloat16}
_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}

SHAPES = [
    pytest.param((1, 128, 3072), id="prefill_3072"),
    pytest.param((1, 128, 1024), id="prefill_1024"),
]
DIRECTIONS = [("bfloat16", "float32"), ("float32", "bfloat16")]
# (MIN_TILES_PER_CORE, BLOCK_TILES_CAP, BUFFER_DEPTH_BLOCKS); the first is the Phase 0 setting
KNOBS = [
    (1, 32, 2),
    (1, 2, 2),
    (1, 1, 2),
    (2, 32, 2),
    (4, 32, 2),
    (8, 32, 2),
    (4, 1, 2),
    (8, 2, 2),
]


# Large tensors (> 32 tiles per core on the full grid): BLOCK_TILES_CAP sets the pipeline grain and
# BUFFER_DEPTH_BLOCKS the CB depth.
LARGE_SHAPES = [pytest.param((1, 1, 2048, 2048), id="large_4096_tiles")]
LARGE_KNOBS = [
    (1, 32, 2),
    (1, 8, 2),
    (1, 16, 2),
    (1, 64, 2),
    (1, 8, 3),
    (1, 16, 3),
]


def _run(device, monkeypatch, shape, src, dst, knobs):
    min_tiles, cap, depth = knobs
    monkeypatch.setattr(pd, "MIN_TILES_PER_CORE", min_tiles)
    monkeypatch.setattr(pd, "BLOCK_TILES_CAP", cap)
    monkeypatch.setattr(pd, "BUFFER_DEPTH_BLOCKS", depth)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(shape), x.to(_TORCH[dst]))


def _knob_id(k):
    return f"min{k[0]}-cap{k[1]}-depth{k[2]}"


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
