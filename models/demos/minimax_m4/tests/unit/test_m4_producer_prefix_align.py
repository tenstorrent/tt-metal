# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the reference producer resumes multi-turn requests at the previous ISL rounded down to
_PREFIX_ALIGN (PREFILL_PRODUCER_PREFIX_ALIGN; 128 for MiniMax-M4), so turn-2 starts are 128-aligned and mostly not
chunk-aligned (drives design_128_aligned_starts.md device gate step 2 from the producer)."""

import pytest

from models.demos.common.prefill.runners import prefill_producer as producer

C = 1024


@pytest.mark.parametrize("align", [32, 128])
def test_multi_turn_starts_follow_prefix_align(monkeypatch, align):
    monkeypatch.setattr(producer, "CHUNK_SIZE", C)
    monkeypatch.setattr(producer, "MAX_SEQ_LEN", 64 * C)
    monkeypatch.setattr(producer, "SP_FACTOR", 8)
    monkeypatch.setattr(producer, "MTP_LEVELS", 0)
    monkeypatch.setattr(producer, "FORWARD_CHUNKS", 1)
    monkeypatch.setattr(producer, "_PREFIX_ALIGN", align)
    cfg = producer.ProducerConfig(
        num_users=2,
        chunks_min=1,
        chunks_max=3,
        max_requests=40,
        duration_s=float("inf"),
        p_gap=0.0,
        p_burst=0.0,
        gap_ms=(200.0, 2000.0),
        mid_chunk_end_prob=1.0,
        seed=1,
        verify=False,
        pcc_threshold=0.9,
        multi_turn_prob=1.0,
    )
    pushes = []
    producer.run_schedule(cfg, push_fn=lambda p: pushes.extend(p) or 0.0, now_fn=lambda: 0.0, sleep_fn=lambda s: 0)
    resumed = [p.actual_start for p in pushes if p.chunk_idx == 0 and p.actual_start > 0]
    assert resumed, "no multi-turn resumes scheduled"
    assert all(s % align == 0 for s in resumed), resumed
    assert any(s % C for s in resumed), f"every resume chunk-aligned: {resumed}"
    if align == 128:
        assert all(s % C % 128 == 0 for s in resumed)
