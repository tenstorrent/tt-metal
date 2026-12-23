# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost DSV41_PH_PREP: attention.TtWindowCache.carry_ids_at's per-ring cache returns the same values as computing them, for
random block owners and starts (below WINDOW too). Real ttnn import, no device."""

import random

import pytest
import torch


class _Ring:
    BLOCKS = 6

    def __init__(self, own):
        self.own = list(own)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_carry_ids_cache(monkeypatch, seed):
    from models.demos.deepseek_v41_flash_d_p.tt import attention as A

    r = random.Random(seed)

    class _W:
        geo = type("G", (), {"tp": 8, "sp": 4})()

        def __init__(self, ring):
            self.ring = ring

        def _carry_ring(self, start):
            return self.ring

    ring = _Ring([None] * 6)
    w = _W(ring)
    for _ in range(200):
        ring.own = [r.choice([None] + list(range(32))) for _ in range(6)]
        s = r.choice([r.randrange(0, 200), r.randrange(128, 1 << 20)])
        monkeypatch.setenv("DSV41_PH_PREP", "0")
        a = A.TtWindowCache.carry_ids_at(w, s) if hasattr(A, "TtWindowCache") else None
        monkeypatch.setenv("DSV41_PH_PREP", "1")
        b = A.TtWindowCache.carry_ids_at(w, s) if hasattr(A, "TtWindowCache") else None
        b2 = A.TtWindowCache.carry_ids_at(w, s) if hasattr(A, "TtWindowCache") else None
        assert a is not None and torch.equal(a, b) and torch.equal(a, b2)
