# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P5 T5: the boot checks replay the chunk planner over prompt lengths; above 32768 they sample (the all-n replay is O(n^2 / 4096): ~2 min of CPU at 1M for plan_chunks alone)."""
import time

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter

BUCKETS = "128,256,512,1024,2048,4096"


def test_small_tiers_stay_exhaustive():
    assert list(adapter.boot_lengths(16000)) == list(range(1, 16000))
    assert list(adapter.boot_lengths(32768)) == list(range(1, 32768))


@pytest.mark.parametrize("mml", [131072, 1048576])
def test_large_tiers_sample_every_tail_class_of_the_edge_chunks(mml):
    ns = set(adapter.boot_lengths(mml))
    last = (mml - 1) // 4096
    assert mml - 1 in ns and 1 in ns and max(ns) == mml - 1 and min(ns) >= 1
    for k in (0, 1, 2, 3, last - 1, last):  # the first chunks (bucket starts) and the last two (slot end)
        for r in (1, 127, 128, 129, 3711, 3712, 3713, 4095):
            if 0 < k * 4096 + r < mml:
                assert k * 4096 + r in ns, (k, r)
    assert len(ns) < 5000


def test_the_sampled_check_is_fast_at_1m_and_still_catches_a_slot_overrun(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    t = time.perf_counter()
    adapter.check_width_buckets(1048576)  # a multiple of 4096: the six base widths hold every tail (T4)
    assert time.perf_counter() - t < 20
    # 43136 = 10 * 4096 + 2176 is sampled (above 32768) and not a multiple of 4096: the tail 2175 pads to 4096 and ends past the slot (43264 rows): the sampled lengths must refuse it like the all-n replay
    with pytest.raises(ValueError, match="does not fit"):  # allow-pytest.raises: no fixture needed
        adapter.check_width_buckets(43136)
