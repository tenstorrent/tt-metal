# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-348 (S2 window 7: n = 4097 killed the server): the sparse QSA prefill chunk's ``kv_len`` (``qsa_prefill.sparse_kvl``) against the preconditions of ``indexer_score_dsa`` / ``topk_large_indices``.
CPU, no device (mock cluster env, ``--confcutdir=tests``):

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> python -m pytest --confcutdir=tests -q <this file>

* the OLD formula ``ceil32((p0 + t) // 4)`` violates ``chunk_start < kv_len * ratio`` for exactly n = 4097, 4098, 4099 of every n <= 8191 the planner can emit (chunk 4096, buckets off or on);
* the new one passes every (p0, t) the planner emits for n = 1 .. 8191, buckets off / on, and every other chunk size (multiples of 128 up to 8192), and equals the old one everywhere else;
* the real query rows of the corner chunk select the same blocks over kv_len 1056 as over the natural 1024 (the extra columns are causal -inf).
"""

from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d

CTX = 8192 + d.DECODE_WINDOW  # the serving pool: max_model_len 8192 + the 128-row decode window
BUCKETS = "128,256,512,1024,2048,4096"
RATIO, TILE = 4, 32
OLD = lambda p0, t: qp._ceil((p0 + t) // RATIO, TILE)  # noqa: E731  (the formula before D-348)


def _old_violates(p0: int, t: int) -> bool:
    """The op rule the old formula broke (chunk_start < kv_len * ratio), only where the sparse regime runs."""
    return p0 + t > qp.DENSE_CTX and (p0 - p0 % TILE) >= OLD(p0, t) * RATIO


def _planner_chunks(n: int, chunk: int = 4096):
    return [(c.start, c.n_real) for c in d.plan_chunks(n, chunk, CTX)]


@pytest.mark.parametrize("buckets", ["", BUCKETS])
def test_old_formula_fails_exactly_4097_to_4099(monkeypatch, buckets):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", buckets)
    bad = [n for n in range(1, 8192) if any(_old_violates(p0, t) for p0, t in _planner_chunks(n))]
    assert bad == [4097, 4098, 4099]  # window 7: "FATAL at n = 4097"; the same corner as predicted in D-348


@pytest.mark.parametrize("buckets", ["", BUCKETS])
def test_planner_chunks_all_pass_with_the_fix(monkeypatch, buckets):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", buckets)
    seen = set()
    for n in range(1, 8192):
        for p0, t in _planner_chunks(n):
            seen.add((p0, t))
            assert qp.chunk_violation(p0, t, CTX) is None, (n, p0, t, qp.chunk_violation(p0, t, CTX))
    assert (4096, 1) in seen and (4096, 3) in seen and (0, 4096) in seen and (4096, 4095) in seen


def test_every_chunk_size_and_every_128_aligned_start_passes():
    """Any ``chunk`` the planner accepts (multiples of 128 up to 8192) starts its chunks at multiples of 128: all (p0, t), 1 <= t, p0 + t <= 8191."""
    for p0 in range(0, 8192, 128):
        for t in range(1, 8192 - p0):
            assert qp.chunk_violation(p0, t, CTX) is None, (p0, t)


def test_every_p0_small_t_and_every_32_aligned_start_passes():
    """Not only the planner's starts: every p0 with t = 1..40 (the corner lives at p0 % 32 + t <= 3), and every 32-aligned p0 with every t."""
    for p0 in range(0, 8191):
        for t in range(1, min(41, 8192 - p0)):
            assert qp.chunk_violation(p0, t, CTX) is None, (p0, t)
    for p0 in range(0, 8192, 32):
        for t in range(1, 8192 - p0):
            assert qp.chunk_violation(p0, t, CTX) is None, (p0, t)


def test_the_fix_changes_nothing_outside_the_corner():
    """new == old on every sparse-regime chunk (the only place kv_len is used) except the corner the old one broke: (p0 % 32) + t <= 3 with chunk_start % 128 == 0 (the new kv_len is then one tile larger)."""
    for p0 in range(0, 8191):
        for t in range(max(1, qp.DENSE_CTX + 1 - p0), min(8192 - p0, 300)):
            corner = (p0 - p0 % TILE) % 128 == 0 and p0 % TILE + t <= 3
            new, old = qp.sparse_kvl(p0, t), OLD(p0, t)
            assert (new != old) == corner == _old_violates(p0, t), (p0, t, new, old)
            if corner:
                assert new == old + TILE
    assert (
        qp.sparse_kvl(4096, 1) == qp.sparse_kvl(4096, 3) == 1056 == qp.sparse_kvl(4096, 4)
    )  # the n = 4100 configuration that already ran on silicon


def test_corner_selection_is_unchanged_by_the_extra_rows():
    """Host model of the device semantics: key row j is visible to the query at position pq iff j < (pq + 1) // 4 (``causal_partial_tile``), the extra columns are -inf for every real row of the corner chunk,
    and topk over kv_len 1056 picks the same 512 blocks as over the natural 1024 (>= 512 finite rows exist)."""
    g = torch.Generator().manual_seed(0)
    p0, nat, new = 4096, 1024, qp.sparse_kvl(4096, 3)
    assert new == 1056
    for t in (1, 2, 3):
        pq = p0 + torch.arange(t)
        j = torch.arange(new).reshape(1, -1)
        visible = j < ((pq + 1) // RATIO).reshape(-1, 1)
        assert int(visible.sum(1).min()) == int(visible.sum(1).max()) == nat >= 512  # 1024 finite rows >= topk
        assert visible[:, nat:].sum() == 0  # the extra columns are all masked for the real rows
        score = torch.randn(t, new, generator=g).masked_fill(~visible, float("-inf"))
        wide = torch.topk(score, 512, dim=1).indices.sort(dim=1).values
        natural = torch.topk(score[:, :nat], 512, dim=1).indices.sort(dim=1).values
        assert torch.equal(wide, natural)
        assert bool(
            torch.isfinite(torch.gather(score, 1, wide)).all()
        )  # no -inf pick (no 0xFFFFFFFF sentinel) in the real rows


def test_chunk_violation_catches_the_old_formula(monkeypatch):
    """Mutant: with the pre-D-348 kv_len the check names the exact op rule for n = 4097 .. 4099 and passes n = 4100."""
    monkeypatch.setattr(qp, "sparse_kvl", lambda p0, t, ratio=4: OLD(p0, t))
    for t in (1, 2, 3):
        assert "nothing would be scored" in qp.chunk_violation(4096, t, CTX)
    assert qp.chunk_violation(4096, 4, CTX) is None
    assert qp.chunk_violation(0, 4096, CTX) is None


def test_other_preconditions_are_reported():
    assert "exceed the pool" in qp.chunk_violation(8192, 200, CTX)  # past ctx - 1
    assert qp.chunk_violation(0, 2051, CTX) is None  # dense regime: no indexer
    assert "do not fit" in qp.chunk_violation(0, 4096, 16384 + 128)  # block_rows >= 4096 columns
    assert "k 640" in qp.chunk_violation(0, 2052, 2200, topk=640)  # topk wider than the 582-column score row
    assert "needs >= 576" in qp.chunk_violation(0, 2052, 2200, topk=576)  # fewer compressed rows (544) than topk


CPP = (
    Path(__file__).resolve().parents[5]
    / "ttnn/cpp/ttnn/operations/experimental/indexer_score/device/indexer_score_device_operation.cpp"
)


@pytest.mark.skipif(not CPP.is_file(), reason="C++ sources not in this checkout")
def test_the_replayed_op_rule_is_still_the_cpp_rule():
    src = CPP.read_text()
    assert "attrs.chunk_start_idx < static_cast<uint64_t>(kv_len) * attrs.key_compression_ratio" in src
    assert "attrs.chunk_start_idx % tt::constants::TILE_WIDTH == 0" in src
    assert "kv_len % tt::constants::TILE_WIDTH == 0" in src
