# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE host checks (CPU only): the gather kernel's torch golden == the host packing of the S1U path; the unit plan covers the tokens."""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_pack import LocalRoutedGather as G
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import moe as pm


@pytest.mark.parametrize("t,lo", [(128, 0), (512, 128), (2048, 192)])
def test_golden_matches_host_packing(t, lo):
    g = torch.Generator().manual_seed(t)
    idx = torch.stack([torch.randperm(256, generator=g)[:8] for _ in range(t)])
    rows, counts, offsets, ri, w = G.golden(idx, torch.rand(t, 8), list(range(lo, lo + 64)), 256)
    p = pm.pack_unified(idx, lo)
    assert torch.equal(counts[lo : lo + 64], p["counts"])
    assert torch.equal(offsets[lo : lo + 64][p["counts"] > 0], p["offsets"][p["counts"] > 0])
    loc = (idx - lo >= 0) & (idx - lo < 64)
    assert torch.equal(ri[loc], p["rowpos"][loc]) and bool((ri[~loc] == G.SKIP_ROW).all())
    assert all(p["row_token"][r] == tok for r, tok in rows.items())  # same expert-major order, tokens ascending
    assert G.capacity(t, 8, 64) >= p["spare"]  # the static buffer bound holds


def test_plan_units_cover_the_tokens():
    for t in (32, 512, 8192):
        n, starts, counts = G.plan_units(t, 130)
        assert sum(counts) == t // 32 and n <= 64 and starts[-1] + counts[-1] == t // 32
