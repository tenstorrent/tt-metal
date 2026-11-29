# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefix caching on the host: the snapshot index (tt/prefix_cache.py) and the prefill passes of a resume."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel, prefill_passes
from models.demos.qwen38_flash_next.tt.prefix_cache import ALIGN, END_MIN, STRIDE, PrefixSnapshotIndex, common_prefix

CHIP = (2, 1)


def _tokens(n, seed=0):
    return (torch.arange(n) * 7 + seed) % 997 + 1


def _prefill(index, tokens, cached=0, chip=CHIP):
    """What Qwen38FlashNextModel.prefill_slots does with the index -> the plan it ran."""
    plan = index.plan(chip, tokens, cached)
    index.begin(chip, tokens)
    if plan.resume:
        index.use(chip, plan.resume)
    for q, kinds in plan.saves.items():
        index.allocate(chip, q, kinds)
    index.commit(chip, tokens)
    return plan


def _positions(index, chip=CHIP):
    return sorted(e.position for e in index.entries[chip] if e is not None)


def test_common_prefix():
    a = torch.tensor([1, 2, 3, 4])
    assert common_prefix(a, torch.tensor([1, 2, 9])) == 2
    assert common_prefix(a, a[:3]) == 3
    assert common_prefix(a, torch.tensor([5])) == 0
    assert common_prefix(a, torch.tensor([], dtype=torch.long)) == 0


def test_a_new_chip_prefills_from_zero_and_saves_strides_and_the_end():
    index = PrefixSnapshotIndex(8, 4, 8)
    plan = _prefill(index, _tokens(2 * STRIDE + 300), cached=5 * ALIGN)  # vLLM's hit is not on this chip
    assert plan.resume == 0 and plan.held == 0
    assert plan.saves == {STRIDE: {"stride"}, 2 * STRIDE: {"stride"}, (2 * STRIDE + 300) // ALIGN * ALIGN: {"end"}}


def test_a_short_prompt_saves_no_end_snapshot():
    index = PrefixSnapshotIndex(8, 4, 8)
    assert _prefill(index, _tokens(END_MIN - 1)).saves == {}


def test_resume_takes_the_latest_snapshot_within_the_hit_and_learns_the_hit():
    index = PrefixSnapshotIndex(8, 4, 8)
    _prefill(index, _tokens(3 * STRIDE))
    hit = 2 * STRIDE + 3 * ALIGN
    plan = index.plan(CHIP, _tokens(hit + 1000), hit)
    assert plan.resume == 2 * STRIDE and plan.held == hit + 1000
    assert plan.saves[hit] == {"learn"}


def test_resume_leaves_tokens_to_compute():
    """A hit of the whole prompt (vLLM never reports it, but the chip may hold it) still recomputes MIN_RECOMPUTE
    tokens: the snapshot at the prompt's end is not usable for the same prompt."""
    index = PrefixSnapshotIndex(8, 4, 8)
    tokens = _tokens(2 * STRIDE)
    _prefill(index, tokens)
    assert index.plan(CHIP, tokens, 2 * STRIDE).resume == STRIDE


def test_resume_never_passes_what_the_chip_holds():
    index = PrefixSnapshotIndex(8, 4, 8)
    _prefill(index, _tokens(3 * STRIDE))
    other = torch.cat([_tokens(STRIDE + 10), _tokens(2 * STRIDE, seed=5)])  # shares STRIDE + 10 tokens
    plan = index.plan(CHIP, other, 2 * STRIDE)  # vLLM claims more
    assert plan.held == STRIDE + 10 and plan.resume == STRIDE


def test_a_prefill_of_other_tokens_drops_the_entries_past_the_shared_prefix():
    index = PrefixSnapshotIndex(8, 4, 8)
    _prefill(index, _tokens(4 * STRIDE))
    assert _positions(index) == [STRIDE, 2 * STRIDE, 3 * STRIDE, 4 * STRIDE]
    other = torch.cat([_tokens(2 * STRIDE + 50), _tokens(100, seed=3)])
    _prefill(index, other)
    # The first prompt's entries up to the shared prefix stay; the new prompt adds its own end.
    assert _positions(index) == [STRIDE, 2 * STRIDE, other.numel() // ALIGN * ALIGN]
    assert index.tokens[CHIP].tolist() == other.tolist()


def test_a_prefill_that_fails_leaves_only_the_shared_prefix_held():
    index = PrefixSnapshotIndex(8, 4, 8)
    old = _tokens(4 * STRIDE)
    _prefill(index, old)
    other = torch.cat([old[: 2 * STRIDE + 50], _tokens(100, seed=3)])
    index.begin(
        CHIP, other
    )  # its passes overwrite the KV / QSA rows from 2 * STRIDE + 50 on, then it fails (no commit)
    assert index.held(CHIP, old) == 2 * STRIDE + 50  # the old prompt's rows past the shared prefix are not trusted
    assert _positions(index) == [STRIDE, 2 * STRIDE]


def test_an_existing_snapshot_of_the_same_tokens_is_not_saved_again():
    index = PrefixSnapshotIndex(8, 4, 8)
    tokens = _tokens(2 * STRIDE + 500)
    _prefill(index, tokens)
    again = torch.cat([tokens[: 2 * STRIDE + 256], _tokens(STRIDE, seed=1)])
    plan = index.plan(CHIP, again, 2 * STRIDE + 256)
    assert plan.resume == 2 * STRIDE
    assert set(plan.saves) == {2 * STRIDE + 256, 3 * STRIDE, again.numel() // ALIGN * ALIGN}


def test_eviction_takes_stride_entries_first_least_recently_used():
    index = PrefixSnapshotIndex(8, 4, 3)
    for q, kind in ((STRIDE, "stride"), (2 * STRIDE, "learn"), (3 * STRIDE, "stride")):
        index.allocate(CHIP, q, {kind})
    index.allocate(CHIP, 4 * STRIDE, {"stride"})
    assert _positions(index) == [2 * STRIDE, 3 * STRIDE, 4 * STRIDE]
    index.allocate(CHIP, 5 * STRIDE, {"learn"})
    assert _positions(index) == [2 * STRIDE, 4 * STRIDE, 5 * STRIDE]


def test_protected_entries_stay_while_they_are_at_most_half_the_pool():
    index = PrefixSnapshotIndex(8, 4, 4)
    index.allocate(CHIP, STRIDE, {"end"})
    index.allocate(CHIP, 2 * STRIDE, {"learn"})
    for _ in range(2):  # resumed twice: protected
        index.use(CHIP, 2 * STRIDE)
    index.allocate(CHIP, 3 * STRIDE, {"end"})
    index.allocate(CHIP, 4 * STRIDE, {"stride"})
    # Three protected entries in a pool of 4: only the two most recently used keep their protection.
    index.allocate(CHIP, 5 * STRIDE, {"stride"})  # takes the stride entry
    assert _positions(index) == [STRIDE, 2 * STRIDE, 3 * STRIDE, 5 * STRIDE]
    index.allocate(CHIP, 6 * STRIDE, {"stride"})  # takes the stride entry again
    index.allocate(CHIP, 7 * STRIDE, {"learn"})  # a stride entry first
    assert _positions(index) == [STRIDE, 2 * STRIDE, 3 * STRIDE, 7 * STRIDE]
    index.allocate(CHIP, 8 * STRIDE, {"learn"})  # no stride left: the unshielded end entry (STRIDE, used first)
    assert _positions(index) == [2 * STRIDE, 3 * STRIDE, 7 * STRIDE, 8 * STRIDE]


def test_a_snapshot_is_valid_only_once_its_save_completes():
    index = PrefixSnapshotIndex(8, 4, 1)
    index.allocate(CHIP, STRIDE, {"stride"})
    i = index.reserve(CHIP, 2 * STRIDE)  # the only entry: its STRIDE snapshot is being overwritten
    # A save that fails part way never completes: neither the old snapshot nor the new one can be resumed from.
    assert index.find(CHIP, STRIDE) is None and index.find(CHIP, 2 * STRIDE) is None
    index.complete(CHIP, i, 2 * STRIDE, {"stride"})
    assert index.find(CHIP, 2 * STRIDE) == i


def test_chips_are_independent():
    index = PrefixSnapshotIndex(8, 4, 4)
    tokens = _tokens(2 * STRIDE)
    _prefill(index, tokens, chip=(0, 0))
    assert index.plan((0, 1), tokens, STRIDE).resume == 0
    assert index.plan((0, 0), tokens, STRIDE).resume == STRIDE


def test_clear_forgets_everything():
    index = PrefixSnapshotIndex(8, 4, 4)
    _prefill(index, _tokens(2 * STRIDE))
    index.clear()
    assert index.tokens == {} and _positions(index) == []


def test_positions_follow_the_alignment():
    """With the model's prefill_chunk as the alignment, the learned hit and the end round down to it."""
    index = PrefixSnapshotIndex(8, 4, 8, align=1024)
    _prefill(index, _tokens(STRIDE + 3000))
    assert _positions(index) == [STRIDE, STRIDE + 2048]
    plan = index.plan(CHIP, _tokens(STRIDE + 5000), STRIDE + 2900)
    assert plan.resume == STRIDE + 2048 and plan.saves == {STRIDE + 4096: {"end"}}
    plan = index.plan(CHIP, _tokens(STRIDE + 3000), STRIDE + 1500)  # the hit rounds down to STRIDE + 1024
    assert plan.resume == STRIDE and plan.saves == {STRIDE + 1024: {"learn"}}


def test_an_alignment_off_the_stride_is_refused(expect_error):
    with expect_error(AssertionError, "the stride snapshots would not be on it"):
        PrefixSnapshotIndex(8, 4, 8, align=3 * ALIGN)


def test_overwritten_forgets_every_chip_but_keeps_the_counters():
    index = PrefixSnapshotIndex(8, 4, 4)
    _prefill(index, _tokens(2 * STRIDE), chip=(0, 0))
    _prefill(index, _tokens(2 * STRIDE), chip=(5, 3))
    index.record(256, 10)
    index.overwritten()
    assert index.tokens == {}
    assert all(e is None for entries in index.entries.values() for e in entries)
    assert (index.resumed_tokens, index.recomputed_tokens) == (256, 10)
    assert index.plan((0, 0), _tokens(2 * STRIDE), STRIDE).resume == 0


def _passes(start, total, prefill_chunk=1024):
    model = object.__new__(Qwen38FlashNextModel)
    model.prefill_chunk = prefill_chunk
    return model._slot_passes(start, total)


@pytest.mark.parametrize(
    "start, total, expected",
    [
        (0, 2500, [(0, 1024), (1024, 1024), (2048, 512)]),  # as before prefix caching
        (0, 1024, [(0, 1024)]),
        (0, 100, [(0, PREFILL_CHUNK)]),
        (1024, 2500, [(1024, 1024), (2048, 512)]),  # a resume runs the passes of a prefill from 0 from there on
        (2048, 2051, [(2048, PREFILL_CHUNK)]),
    ],
)
def test_slot_passes(start, total, expected):
    assert _passes(start, total) == expected
    assert set(expected) <= set(prefill_passes(total, 1024))  # warmed for serving: no new program variant


def test_a_resume_off_the_prefill_chunk_is_refused(expect_error):
    with expect_error(AssertionError, "pass start 1280, not a multiple of 1024"):
        _passes(1280, 2500)


def test_recent_names_the_deepest_valid_snapshot_used_within_the_window():
    index = PrefixSnapshotIndex(rows=1, cols=3, size=4, align=128)
    clock = [100.0]
    index.now = lambda: clock[0]
    tokens = torch.arange(3 * 1024)
    for chip in ((0, 0), (0, 1), (0, 2)):
        index.commit(chip, tokens)
    index.allocate((0, 0), 1024, {"stride"})
    index.allocate((0, 0), 2048, {"stride"})
    index.allocate((0, 1), 1024, {"stride"})
    clock[0] = 150.0
    index.allocate((0, 2), 2048, {"end"})
    assert index.recent(60) == {(0, 0): 2048, (0, 1): 1024, (0, 2): 2048}
    clock[0] = 170.0  # chips 0 and 1 saved 70 s ago
    assert index.recent(60) == {(0, 2): 2048}
    index.use((0, 1), 1024)  # resumed from: recent again
    assert index.recent(60, exclude={(0, 2)}) == {(0, 1): 1024}
    index.commit((0, 2), tokens[:1500])  # the chip's KV now holds less: the entry at 2048 is not valid
    assert index.recent(60) == {(0, 1): 1024}


def _kept_index():
    """Chips (0, 0) and (0, 1) hold a prompt with snapshots at 1024 and 2048; a keep decision preserved both."""
    index = PrefixSnapshotIndex(rows=1, cols=3, size=4, align=128)
    tokens = torch.arange(3 * 1024)
    for chip in ((0, 0), (0, 1)):
        index.commit(chip, tokens)
        index.allocate(chip, 1024, {"stride"})
        index.allocate(chip, 2048, {"stride"})
    index.keep({(0, 0): 2048, (0, 1): 2048}, extra_s=1.5)
    return index, tokens


def test_keep_counts_the_kept_tokens_and_the_estimated_cost():
    index, _ = _kept_index()
    index.keep({(0, 0): 1024}, extra_s=0.3)
    k = index.keeps
    assert (k.decisions, k.kept_tokens, k.extra_s, k.reuses, k.reused_tokens) == (2, 5120, 1.8, 0, 0)
    assert str(k) == (
        "2 keeps, 5120 snapshot tokens kept, +1.8 s estimated, 0 resumes from them (0 tokens); 0 resumed anyway"
    )


def test_a_resume_that_was_faster_anyway_is_counted_apart():
    """Nenad's review: when the resume beats the split anyway the snapshots survive without the policy; such a
    request is counted apart, keeps nothing, and later resumes from those snapshots are not credited to keeping."""
    index = PrefixSnapshotIndex(rows=1, cols=3, size=4, align=128)
    tokens = torch.arange(3 * 1024)
    index.commit((0, 0), tokens)
    index.allocate((0, 0), 2048, {"stride"})
    index.resumed_anyway()
    index.use((0, 0), 2048)
    k = index.keeps
    assert (k.decisions, k.free, k.reuses) == (0, 1, 0) and index.kept == {}


def test_a_later_resume_from_a_kept_snapshot_counts_as_reuse():
    """Whether keeping paid: a later request resumes from what the keep preserved (each resume counts)."""
    index, _ = _kept_index()
    index.use((0, 0), 2048)
    index.use((0, 1), 1024)
    index.use((0, 1), 2048)
    assert (index.keeps.reuses, index.keeps.reused_tokens) == (3, 5120)


def _kept_positions(index):
    """{chip: positions of the entries a keep preserved that are still in the index}."""
    out = {}
    for chip, gens in index.kept.items():
        out[chip] = sorted(e.position for e in index.entries[chip] if e is not None and e.gen in gens)
    return out


def test_a_snapshot_saved_since_at_a_kept_position_is_not_a_reuse():
    """Nenad's review: the keep is tracked by entry, not by depth. An entry replaced after the keep (here the one at
    1024, saved again for another prompt) has a new gen, so resuming from it is not credited to the keep, even though
    it is no deeper than what was kept; the untouched entry at 2048 on the other chip still is."""
    index, _ = _kept_index()
    i = index.reserve((0, 0), 1024)
    index.complete((0, 0), i, 1024, {"stride"})
    index.use((0, 0), 1024)
    assert index.keeps.reuses == 0
    index.use((0, 1), 2048)
    assert (index.keeps.reuses, index.keeps.reused_tokens) == (1, 2048)


def test_a_kept_snapshot_overwritten_before_any_reuse_counts_nothing():
    """A prefill of another prompt on a kept chip drops the kept snapshots past the shared prefix, and a row split drops
    all of them: a later resume from a snapshot saved since is not a reuse of the keep."""
    index, tokens = _kept_index()
    other = torch.cat([tokens[:1024], torch.full((2048,), 7)])
    index.begin((0, 0), other)  # shares the first 1024 tokens: the kept snapshot at 2048 is gone, 1024 stays
    assert _kept_positions(index) == {(0, 0): [1024], (0, 1): [1024, 2048]}
    index.allocate((0, 0), 2048, {"stride"})  # the new prompt's own snapshot
    index.use((0, 0), 2048)
    assert index.keeps.reuses == 0
    index.overwritten()
    assert index.kept == {}
