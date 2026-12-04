# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 11: a bfloat8_b TILE pad with a nonzero value runs three g6_pad programs (cast to bfloat16, the
bfloat16 pad, cast back) -- the count ttnn's test_pad_with_program_cache expects -- each cached once and hit by
every later call. value == 0 and the bf8b_round_trip = 0 knob keep the single direct program."""

import sys

import pytest
import torch
import ttnn

from ttnn.operations.g6_pad import g6_pad as _g6_pad_fn

g6 = sys.modules[_g6_pad_fn.__module__]

CASES = [
    # (shape, padding, value, memory_config)
    ([16, 3, 224, 224], ((0, 1), (0, 32), (0, 32)), 1, ttnn.DRAM_MEMORY_CONFIG),  # ttnn's program-cache test
    ([1, 1, 45, 70], ((0, 0), (0, 0), (0, 30), (0, 30)), 2.5, ttnn.DRAM_MEMORY_CONFIG),  # partly padded faces
    ([2, 3, 64, 96], ((0, 1), (0, 0), (0, 5), (0, 40)), -3.0, ttnn.L1_MEMORY_CONFIG),
    ([1, 1, 18, 13], ((0, 4), (0, 4)), 3.0, ttnn.DRAM_MEMORY_CONFIG),  # rank 2 (bf16 view in the middle)
]


def _ref(x_q, padding, value):
    pad = []
    for lo, hi in reversed(padding):
        pad += [lo, hi]
    return torch.nn.functional.pad(x_q, pad, value=value)


@pytest.mark.parametrize("round_trip", [1, 0])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "x".join(map(str, c[0])))
def test_g6_pad_bf8b_round_trip(device, case, round_trip, monkeypatch):
    monkeypatch.setattr(g6, "KNOBS", {**g6.KNOBS, "bf8b_round_trip": round_trip})
    shape, padding, value, mc = case
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(shape), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    ref = _ref(ttnn.to_torch(x).float(), padding, value)
    device.clear_program_cache()
    for i in range(2):
        out = g6.g6_pad(x, padding, value)
        assert out.dtype == ttnn.bfloat8_b and out.layout == ttnn.TILE_LAYOUT
        got = ttnn.to_torch(out).float()
        assert got.shape == ref.shape
        # Exact wherever no face row mixes data and pad; mixed face rows are re-quantised to a shared exponent.
        torch.testing.assert_close(got, ref, rtol=0.05, atol=0.05)
        expected = 3 if round_trip else 1
        assert device.num_program_cache_entries() == expected, f"call {i}"
    if round_trip and shape == [16, 3, 224, 224]:
        assert torch.equal(got, ref)  # tile-aligned pad: the round trip is lossless


def test_g6_pad_bf8b_value0_single_program(device):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn([16, 3, 224, 224]), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    device.clear_program_cache()
    g6.g6_pad(x, ((0, 1), (0, 32), (0, 32)), 0)
    assert device.num_program_cache_entries() == 1
