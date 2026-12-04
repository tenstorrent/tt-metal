# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ROW_MAJOR -> TILE row reads (to_tile_reads in the program descriptor): every bf16 pattern comes out
bit-identical under each read schedule — the host's rule, the two-block transaction-id reader with
fair-share pacing forced on every L1 source, and the one-block single-NoC reader forced on every L1
source — and the bf8b output of the forced schedules equals the rule's.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
import ttnn

import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd
from ttnn.operations.g6_to_layout import g6_to_layout, select_plan

op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

# L1_SINGLE_NOC_ROW_BYTES 0: every L1 source takes the two-block reader; 1 << 30: none does.
SCHEDULES = {"rule": None, "two_blocks": 0, "single_noc": 1 << 30}

SHAPES = [
    pytest.param((1, 256, 256), id="aligned-256x256"),
    pytest.param((4, 128, 160), id="aligned-4-images"),
    pytest.param((3, 97, 233), id="ragged-h-and-w"),
    pytest.param((2, 40, 1000), id="ragged-h-wide"),
    pytest.param((16, 1, 4100), id="h1-multi-image"),
    pytest.param((1, 128, 256, 128), id="c49"),
    pytest.param((1, 64, 128, 256), id="c30"),
]


@pytest.fixture
def schedule(monkeypatch):
    def apply(name):
        if SCHEDULES[name] is not None:
            monkeypatch.setattr(pd, "L1_SINGLE_NOC_ROW_BYTES", SCHEDULES[name])
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()

    yield apply
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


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


@pytest.mark.parametrize("name", list(SCHEDULES))
@pytest.mark.parametrize(
    "memory_config", [pytest.param(ttnn.DRAM_MEMORY_CONFIG, id="dram"), pytest.param(ttnn.L1_MEMORY_CONFIG, id="l1")]
)
@pytest.mark.parametrize("shape", SHAPES)
def test_all_bf16_patterns_rm_to_tile(device, schedule, shape, memory_config, name):
    if memory_config == ttnn.DRAM_MEMORY_CONFIG and name != "rule":
        pytest.skip("the forced schedules only change L1 sources")
    schedule(name)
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
def test_bf8b_out_l1_schedules_match(device, schedule, shape):
    x = _bf8b_input(shape, seed=sum(shape))

    def run():
        tt_x = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        out = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        return ttnn.to_torch(out).reshape(shape)

    schedule("rule")
    reference = run()
    for name in ("two_blocks", "single_noc"):
        schedule(name)
        got = run()
        mismatches = int((got.view(torch.int16) != reference.view(torch.int16)).sum())
        assert mismatches == 0, f"{name}: {mismatches} bf8b-out values differ from the rule's"
