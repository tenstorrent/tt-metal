# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Correctness gate of the r5_l1_noc_rule variant (its program descriptor + kernels in this dir).

    D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_l1_noc_rule
    scripts/run_safe_pytest.sh --run-all $D/test_r5_l1_noc_rule.py --rootdir $D
(--rootdir: under the repo root, importlib mode would import this dir's parents as ttnn.ttnn.* and
register every ttnn op twice; the device fixture is this file's own.)

1. Every bf16 pattern RM -> TILE (row_major_to_tile) under the rule (L1 shapes on both branches:
   single-NoC "off" and the pipelined checkerboard) and with the pipelined reader forced on every
   to-tile program (L1 and DRAM): bit identity on all 65536 patterns.
2. packer_tilize (bf8b out) from an L1 source on the pipelined reader (conditioning runs on the
   in-flight block's stage): bit-identical to the op's own output (the op's barrier-per-block reader),
   on data with all-ones mantissas and ragged W.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout, select_plan

HERE = Path(__file__).resolve().parent
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]


def _load_pd():
    spec = importlib.util.spec_from_file_location("g6_r5_l1_noc_rule_pd", HERE / "g6_to_layout_program_descriptor.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["g6_r5_l1_noc_rule_pd"] = module
    spec.loader.exec_module(module)
    return module


PD = _load_pd()


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    yield dev
    ttnn.close_device(dev)


def _use_variant(monkeypatch, knobs):
    for key, value in knobs.items():
        assert hasattr(PD, key), key
        monkeypatch.setattr(PD, key, value)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", PD.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", PD.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


RULE = {}
FORCED_PIPELINE = {
    "R5_L1_NOC_RULE": False,
    "ROW_READ_BLOCKS_IN_FLIGHT": 2,
    "ROW_STAGE_DEPTH": 3,
    "ROW_READ_PACE_BY_BYTES": True,
    "ROW_READ_BURST_ROWS": 64,
    "PIPELINED_L1_ROW_READ_GRID_BYTES_PER_CYCLE": 600,
}

SHAPES = [
    pytest.param((1, 256, 256), id="aligned-256x256"),
    pytest.param((4, 128, 160), id="aligned-4-images"),
    pytest.param((3, 97, 233), id="ragged-h-and-w"),
    pytest.param((2, 40, 1000), id="ragged-h-wide"),
    pytest.param((16, 1, 4100), id="h1-multi-image"),
    pytest.param((1, 128, 256, 128), id="c49"),
    pytest.param((1, 64, 128, 256), id="c30"),
]
MEMORY = [
    pytest.param(ttnn.DRAM_MEMORY_CONFIG, id="dram"),
    pytest.param(ttnn.L1_MEMORY_CONFIG, id="l1"),
]


def _all_patterns(shape, seed):
    numel = 1
    for d in shape:
        numel *= d
    assert numel >= 1 << 16
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.arange(-0x8000, 0x8000, dtype=torch.int32)
    extra = torch.randint(-0x8000, 0x8000, (numel - patterns.numel(),), generator=generator, dtype=torch.int32)
    bits = torch.cat([patterns, extra])[torch.randperm(numel, generator=generator)]
    return bits.to(torch.int16).view(torch.bfloat16).reshape(shape)


@pytest.mark.parametrize("variant", [pytest.param(RULE, id="rule"), pytest.param(FORCED_PIPELINE, id="pipelined")])
@pytest.mark.parametrize("memory_config", MEMORY)
@pytest.mark.parametrize("shape", SHAPES)
def test_all_bf16_patterns_rm_to_tile(device, monkeypatch, shape, memory_config, variant):
    _use_variant(monkeypatch, variant)
    x = _all_patterns(shape, seed=sum(shape))
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    assert select_plan(tt_x, ttnn.TILE_LAYOUT)["regime"] == "row_major_to_tile"
    out = g6_to_layout(tt_x, ttnn.TILE_LAYOUT)
    got = ttnn.to_torch(out).reshape(shape)
    mismatches = int((got.view(torch.int16) != x.view(torch.int16)).sum())
    assert mismatches == 0, f"{mismatches} of {x.numel()} bf16 patterns changed"


def _bf8b_input(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=generator) * 4
    bits = x.to(torch.bfloat16).view(torch.int16)
    # Every 7th datum gets an all-ones mantissa (the packer-rounding case the reader conditions).
    flat = bits.reshape(-1)
    flat[::7] = flat[::7] | 0x007F
    return flat.reshape(shape).view(torch.bfloat16)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 64, 128, 256), id="c30-shape"),
        pytest.param((1, 128, 256, 128), id="c49-shape"),
        pytest.param((3, 97, 233), id="ragged"),
        pytest.param((1, 32, 128, 200), id="ragged-w"),
    ],
)
def test_bf8b_out_l1_pipelined_matches_op(device, monkeypatch, shape):
    x = _bf8b_input(shape, seed=sum(shape))

    def run():
        tt_x = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        out = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        return ttnn.to_torch(out).reshape(shape)

    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    reference = run()
    for variant in (RULE, FORCED_PIPELINE):
        with monkeypatch.context() as m:
            _use_variant(m, variant)
            got = run()
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
        mismatches = int((got.view(torch.int16) != reference.view(torch.int16)).sum())
        assert mismatches == 0, f"{mismatches} bf8b-out values differ from the op's"
