# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: ``prefill.draft_hook_chunk.DraftChunkHook`` (K-S F-4) = the one-shot hook's ring, but valid after EVERY chunk (the prefix-cache record snapshot of ``on_chunk`` sees DLEN == the chunk end).
Fake drafter / chunks of tests/test_draft_carry_no_device.py.  Run from the repo root:
  PYTHONPATH=. TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> python_env/bin/python -m pytest --noconftest -p no:cacheprovider -q models/demos/blackhole/qwen4_35b_a3b/tests/test_draft_chunk_hook_host.py"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_draft_carry_no_device as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import draft_hook as dh  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook_chunk import DraftChunkHook  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import Binding, ChunkInputs  # noqa: E402

H = t.H


def mk(dr):
    return DraftChunkHook(dr, read_all=lambda t_: t_, to_device=lambda x: x, log=lambda s: None)


def run(hook, dr, user, n, start=0, w=128, rows=None):
    """The three hook calls per chunk, then 'on_chunk' (the record snapshot): returns [(chunk_end, DLEN seen by the snapshot, sorted ring positions)]."""
    seen, b = [], Binding("r", user, 0, 0)
    for ch in t._chunks(n, w):
        if ch.start < start:
            continue
        hook.begin(ChunkInputs(ch, np.zeros(ch.n_pad, np.int64), None), b)
        for k, li in enumerate((20, 24, 28, 32, 36)):
            blk = torch.zeros(1, 1, ch.n_pad, H, dtype=torch.bfloat16)
            blk[0, 0, : ch.n_real] = rows[k, ch.start : ch.end]
            hook.a(li, blk)
        hook.b(36, None)
        hook.end_chunk()
        seen.append((ch.end, int(dr.dlen[user]), sorted(dr.ring[user])))
    return seen


@pytest.mark.parametrize("w", [128, 1024, 4096])
def test_every_chunk_end_leaves_dlen_at_the_chunk_end_with_the_trailing_window(w):
    dr, n = t.FakeDrafter(), 9000
    dr.start_lane(0, 0)
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    seen = run(mk(dr), dr, 0, n, w=w, rows=rows)
    for end, dlen, pos in seen:
        f = max(0, end - 2048)
        assert dlen == end and pos[-1] == end - 1 and pos[0] <= f, (
            w,
            end,
            dlen,
        )  # the visible window [end - 2048, end) is there
        assert pos == list(range(pos[0], end))  # no hole inside what the ring holds (the fake ring never evicts)
    f = n - 2048
    assert all(torch.equal(dr.ring[0][p], rows[:, p]) for p in range(f, n))


def test_final_ring_equals_the_one_shot_hook_in_the_visible_window():
    n = 5000
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    a, b = t.FakeDrafter(), t.FakeDrafter()
    a.start_lane(1, 0), b.start_lane(1, 0)
    run(mk(a), a, 1, n, w=512, rows=rows)
    t._run(t.mk(b), 1, n, w=512, rows=rows)
    f = n - 2048
    assert a.dlen[1] == b.dlen[1] == n
    assert all(torch.equal(a.ring[1][p], b.ring[1][p]) for p in range(f, n))


def test_a_mid_prompt_record_restore_continues_from_the_snapshot():
    """The prefix cache's use: snapshot after chunk 3, a new request restores it into another lane and prefills the rest: its ring equals the cold request's in the window."""
    n, w = 3000, 512
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    dr = t.FakeDrafter()
    dr.start_lane(0, 0)
    snap = {}
    hook, b = mk(dr), Binding("r", 0, 0, 0)
    for ch in t._chunks(n, w):
        hook.begin(ChunkInputs(ch, np.zeros(ch.n_pad, np.int64), None), b)
        for k, li in enumerate((20, 24, 28, 32, 36)):
            blk = torch.zeros(1, 1, ch.n_pad, H, dtype=torch.bfloat16)
            blk[0, 0, : ch.n_real] = rows[k, ch.start : ch.end]
            hook.a(li, blk)
        hook.end_chunk()
        if ch.end == 1536:
            rec = dr.alloc_record()
            dr.snapshot_lane(0, into=rec)
            snap = rec
    assert snap.dlen == 1536
    dr.restore_lane(2, snap)
    run(mk(dr), dr, 2, n, start=1536, w=w, rows=rows)
    assert not any(e[0] == "cold" and e[1] == 2 for e in dr.log)  # the restored lane never cold-starts
    assert dr.dlen[2] == n and all(torch.equal(dr.ring[2][p], dr.ring[0][p]) for p in range(n - 2048, n))


def test_off_path_the_base_hook_is_untouched():
    assert dh.DraftPrefillHook.end_chunk is not DraftChunkHook.end_chunk
    assert not hasattr(dh.DraftPrefillHook, "set_targets")  # tail-only lives in the chunk subclass only


@pytest.mark.parametrize("w", [128, 512, 4096])
def test_tail_only_ring_equals_full_fill_at_every_target(w, monkeypatch):
    """QWEN4_DRAFT_HOOK_TAIL_ONLY=1 + targets (record positions + n): at each target the visible window [t - 2048, t) and DLEN equal the true rows (the every-chunk fill's content, tests above); skipped chunks do no tap read."""
    monkeypatch.setenv("QWEN4_DRAFT_HOOK_TAIL_ONLY", "1")
    n, targets = 20000, [4096, 12288, 20000]
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    tail = t.FakeDrafter()
    tail.start_lane(0, 0)
    hk = mk(tail)
    hk.set_targets(0, targets)
    reads = []
    orig = hk.read_all
    hk.read_all = lambda x: (reads.append(1), orig(x))[1]
    seen = {}
    b = Binding("r", 0, 0, 0)
    for ch in t._chunks(n, w):
        hk.begin(ChunkInputs(ch, np.zeros(ch.n_pad, np.int64), None), b)
        for k, li in enumerate((20, 24, 28, 32, 36)):
            blk = torch.zeros(1, 1, ch.n_pad, H, dtype=torch.bfloat16)
            blk[0, 0, : ch.n_real] = rows[k, ch.start : ch.end]
            hk.a(li, blk)
        hk.end_chunk()
        if ch.end in targets:
            seen[ch.end] = (
                int(tail.dlen[0]),
                all(torch.equal(tail.ring[0][p], rows[:, p]) for p in range(max(0, ch.end - 2048), ch.end)),
            )
    assert set(seen) == set(targets)
    for e in targets:
        assert seen[e] == (
            e,
            True,
        )  # DLEN == target, window rows == the true tap rows (= what the every-chunk fill leaves, test above)
    nchunks = len(list(t._chunks(n, w)))
    assert len(reads) < 5 * nchunks  # something was skipped
