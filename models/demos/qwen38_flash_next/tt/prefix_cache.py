# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefix caching for one user per chip: which GDN / PLE state snapshots each chip holds, and where a prompt resumes.

A request that vLLM reports as a prefix-cache hit of `cached` tokens lands on the chip whose KV holds them
(vllm-tt-plugin's row-local KV cache). The attention KV and the QSA block cache of those positions are still on the
chip (they are only overwritten by writes), but the GDN recurrent state, its conv carry and the PLE conv history at
that position are not: they moved on with the earlier user. A prompt therefore resumes at the largest position of
which the chip keeps a snapshot of that state (taken during an earlier prefill), recomputing the tokens from there.

Resume and snapshot positions are multiples of `align`, the model's prefill_chunk: a resumed prefill then runs the
same passes (start, n) as one from 0, every one of them warmed before the decode traces are captured
(Qwen38FlashNextModel.warm_up_prefill); a pass starting elsewhere would be a program variant the warm-up never ran.

The device side of a snapshot (every GDN layer's recurrent state and conv carry, every PLE layer's conv history) is
a fixed pool of `size` entries per chip, allocated with the model (before any decode trace is captured: a tensor
allocated after a capture can sit where a replay writes). This module keeps the host side: per chip, the prompt tokens
its KV holds and the position, kind and use of each entry, and it plans each prefill (where it resumes, which
positions it saves).

Where a prefill saves (after the scheme of upstream's GdnPrefixStateCache):
- "learn": the vLLM hit itself (rounded down to align), when no entry is there yet: the next request with the same
  prefix resumes exactly where vLLM's hit ends instead of at an earlier snapshot.
- "stride": every STRIDE tokens, so the first repeat of a long prefix resumes close to its end.
- "end": the last align position of a prompt of at least END_MIN tokens (a multi-turn conversation continues it).
Eviction: a free entry first, then stride entries, then learn entries, least recently used first; end entries and
entries resumed from at least twice are protected while they are at most half the pool.

An entry is valid while the chip's KV still holds its tokens: a prefill of other tokens drops the entries past the
prefix the two prompts share (and past the new prompt, whose decode writes there).
"""

import time
from dataclasses import dataclass, field

import torch

# The finest resume / save alignment: whole QSA tiles (the indexer's chunk start must be a multiple of
# compress_ratio * 32). The model uses its prefill_chunk, a multiple of it.
ALIGN = 128
# A resumed prefill recomputes at least this many tokens (the last token's logits, and a full GDN conv window).
MIN_RECOMPUTE = 3
STRIDE = 8192
END_MIN = 8192

KIND_RANK = {"stride": 0, "learn": 1, "end": 2}


def common_prefix(a, b):
    """Leading tokens a and b (1-D tensors) share."""
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0
    diff = (a[:n] != b[:n]).nonzero()
    return n if diff.numel() == 0 else int(diff[0])


@dataclass
class KeepStats:
    """What keeping other chips' snapshots (no row split, use_row_split) cost and gave, since the index was cleared:
    whether it pays is reused_tokens (prefill a resume skipped) against extra_s (time the keeping requests lost).

    Only a keep that changed the path counts: a request whose resume was estimated faster than the split anyway
    resumes either way, and the other chips' snapshots survive without the policy (``free``, counted apart, their
    later reuse not attributed to keeping)."""

    decisions: int = 0  # requests that resumed instead of a faster row split, to keep other chips' snapshots
    kept_tokens: int = 0  # the kept snapshots' depth, summed over the chips of each decision
    extra_s: float = 0.0  # estimated seconds those requests lost against the split
    reuses: int = 0  # later resumes from a kept snapshot (before its chip's KV was overwritten)
    reused_tokens: int = 0  # the tokens those resumes skipped
    free: int = 0  # requests that resumed anyway (faster than the split) while other chips held recent snapshots

    def __str__(self):
        return (
            f"{self.decisions} keeps, {self.kept_tokens} snapshot tokens kept, +{self.extra_s:.1f} s estimated, "
            f"{self.reuses} resumes from them ({self.reused_tokens} tokens); {self.free} resumed anyway"
        )


@dataclass
class Entry:
    position: int
    kinds: set
    hits: int = 0
    last_use: int = 0
    used_at: float = 0.0  # PrefixSnapshotIndex.now() when it was saved, resumed from, or its chip's request finished
    gen: int = 0  # unique per saved snapshot (PrefixSnapshotIndex.complete): tells a kept entry from its replacement

    @property
    def protected(self):
        return "end" in self.kinds or self.hits >= 2


@dataclass
class ResumePlan:
    """Where one prompt resumes (0: a full prefill) and the positions its prefill saves, ascending. cached: vLLM's hit
    (tokens it does not compute), held: the prompt's leading tokens the chip's KV holds."""

    resume: int
    saves: dict = field(default_factory=dict)  # {position: kinds}
    cached: int = 0
    held: int = 0

    @property
    def positions(self):
        return sorted(self.saves)


def plan_resume(index, chip, tokens, cached):
    """ResumePlan of a new user's prompt `tokens` on `chip` (vLLM has `cached` of its tokens): index.plan, or from 0
    without an index (no prefix snapshots)."""
    if index is None:
        return ResumePlan(0, cached=int(cached))
    return index.plan(chip, tokens, cached)


class PrefixSnapshotIndex:
    """Host bookkeeping of the snapshot pool: `size` entries per chip (rows x cols); positions are multiples of
    `align` (a multiple of ALIGN)."""

    def __init__(self, rows, cols, size, align=ALIGN):
        assert size > 0, f"snapshot pool of {size} entries"
        assert align > 0 and align % ALIGN == 0, f"align {align} is not a multiple of {ALIGN}"
        assert STRIDE % align == 0 and END_MIN >= align, f"align {align}: the stride snapshots would not be on it"
        self.rows, self.cols, self.size, self.align = rows, cols, size, align
        self.now = time.monotonic  # the clock of Entry.used_at (tests replace it)
        self.clear()

    def clear(self):
        """Forget everything (the KV and state were reset)."""
        self.tokens = {}  # (r, c) -> int32 [L]: the prompt whose KV the chip holds
        self.entries = {(r, c): [None] * self.size for r in range(self.rows) for c in range(self.cols)}
        self.clock = 0
        self.resumed_tokens = self.recomputed_tokens = 0
        self.keeps = KeepStats()
        # {chip: the gens of the entries a keep decision preserved there}: a later resume from one of those very
        # entries is a reuse of what the keep saved (use); an entry saved since, evicted or replaced has another gen.
        self.kept = {}
        self.gen = 0

    def _tick(self):
        self.clock += 1
        return self.clock

    def held(self, chip, tokens):
        """Leading tokens of `tokens` the chip's KV holds."""
        old = self.tokens.get(chip)
        return 0 if old is None else min(common_prefix(old, tokens), old.numel())

    def _valid(self, chip, held):
        return [(i, e) for i, e in enumerate(self.entries[chip]) if e is not None and e.position <= held]

    def find(self, chip, position):
        """Index of the chip's entry at `position`, or None."""
        for i, e in enumerate(self.entries[chip]):
            if e is not None and e.position == position:
                return i
        return None

    def plan(self, chip, tokens, cached):
        """ResumePlan of a prompt `tokens` (1-D) on `chip`, of which vLLM has `cached` tokens."""
        tokens = torch.as_tensor(tokens).flatten()
        n = tokens.numel()
        held = self.held(chip, tokens)
        limit = min(int(cached), held, n - MIN_RECOMPUTE) // self.align * self.align
        positions = [e.position for _, e in self._valid(chip, held) if e.position <= limit]
        resume = max(positions, default=0)
        saves = {}

        def save(p, kind):
            # A valid entry already there stays valid (it holds these tokens): no new save.
            if resume < p <= n and not (p <= held and self.find(chip, p) is not None):
                saves.setdefault(p, set()).add(kind)

        if cached > 0 and limit > 0:
            save(limit, "learn")
        for p in range(STRIDE, n + 1, STRIDE):
            save(p, "stride")
        if n >= END_MIN:
            save(n // self.align * self.align, "end")
        return ResumePlan(resume, dict(sorted(saves.items())), int(cached), held)

    def overwritten(self):
        """Every chip's KV was overwritten (a row-split prefill writes every chip's attention caches): no chip holds a
        prompt, and no snapshot is valid. The counters stay."""
        self.tokens = {}
        self.entries = {chip: [None] * self.size for chip in self.entries}
        self.kept.clear()

    def begin(self, chip, tokens):
        """A prefill of `tokens` on the chip starts: from here on its KV / QSA rows past the shared prefix are being
        overwritten, so the chip is known to hold only that prefix (until commit) and the entries past it are dropped.
        A prefill that fails part way then leaves nothing that claims the overwritten rows."""
        tokens = torch.as_tensor(tokens).flatten()
        keep = min(self.held(chip, tokens), tokens.numel())
        self.entries[chip] = [e if e is not None and e.position <= keep else None for e in self.entries[chip]]
        if chip in self.tokens:
            self.tokens[chip] = self.tokens[chip][:keep]
        if chip in self.kept:  # the kept snapshots past the shared prefix are gone
            self.kept[chip] &= {e.gen for e in self.entries[chip] if e is not None}
            if not self.kept[chip]:
                del self.kept[chip]

    def use(self, chip, position):
        """The prefill resumes from the chip's entry at `position` -> its index."""
        i = self.find(chip, position)
        assert i is not None, f"chip {chip}: no snapshot at {position}"
        e = self.entries[chip][i]
        e.hits += 1
        e.last_use = self._tick()
        e.used_at = self.now()
        if e.gen in self.kept.get(chip, ()):
            self.keeps.reuses += 1
            self.keeps.reused_tokens += position
        return i

    def reserve(self, chip, position):
        """The entry a snapshot at `position` is written into (the one at that position, else a free or evicted one)
        -> its index. It is invalid from here on (its old snapshot is being overwritten) until complete(): a save that
        fails part way leaves no entry a later prefill could resume from."""
        slots = self.entries[chip]
        i = self.find(chip, position)
        if i is None:
            i = self._victim(chip)
        slots[i] = None
        return i

    def complete(self, chip, i, position, kinds):
        """Entry i of the chip holds the snapshot at `position`: every layer wrote its state there."""
        self.gen += 1
        self.entries[chip][i] = Entry(position, set(kinds), last_use=self._tick(), used_at=self.now(), gen=self.gen)

    def allocate(self, chip, position, kinds):
        """reserve + complete at once, for bookkeeping without device state to write (tests) -> the index."""
        i = self.reserve(chip, position)
        self.complete(chip, i, position, kinds)
        return i

    def _victim(self, chip):
        slots = self.entries[chip]
        for i, e in enumerate(slots):
            if e is None:
                return i
        # Protected entries keep their protection only while they are at most half the pool (the most recent ones).
        protected = sorted((i for i, e in enumerate(slots) if e.protected), key=lambda i: -slots[i].last_use)
        shielded = set(protected[: self.size // 2])

        def rank(i):
            e = slots[i]
            if i in shielded:
                return (len(KIND_RANK), e.last_use)
            # Unshielded, an end entry goes with the learn entries.
            return (max((KIND_RANK[k] for k in e.kinds - {"end"}), default=KIND_RANK["learn"]), e.last_use)

        return min(range(len(slots)), key=rank)

    def touch(self, chip):
        """The chip's request finished now: its entries count as used now (recent)."""
        now = self.now()
        for e in self.entries[chip]:
            if e is not None:
                e.used_at = now

    def recent(self, within, exclude=()):
        """{chip: the deepest valid snapshot position used (Entry.used_at) in the last `within` seconds}, the chips
        in `exclude` left out: what a row split, which overwrites every chip's KV, would throw away that is likely to
        be resumed again (Qwen38FlashNextForCausalLM.use_row_split)."""
        now = self.now()
        out = {}
        for chip in self.entries:
            if chip in exclude or chip not in self.tokens:
                continue
            held = int(self.tokens[chip].numel())
            q = max((e.position for _, e in self._valid(chip, held) if now - e.used_at <= within), default=0)
            if q:
                out[chip] = q
        return out

    def age(self, chip, position):
        """Seconds since the chip's entry at `position` was last used (Entry.used_at), None without one."""
        i = self.find(chip, position)
        return None if i is None else self.now() - self.entries[chip][i].used_at

    def keep(self, recent, extra_s):
        """A request resumed instead of a faster row split to keep `recent` ({chip: deepest snapshot position}, what
        recent() returned), estimated extra_s seconds slower than the split for it. Later resumes from those
        snapshots count as their reuse (use)."""
        self.keeps.decisions += 1
        self.keeps.kept_tokens += sum(recent.values())
        self.keeps.extra_s += max(0.0, float(extra_s))
        for chip in recent:
            # The split would have overwritten every valid snapshot of the chip: those are what the keep preserved.
            held = int(self.tokens[chip].numel()) if chip in self.tokens else 0
            self.kept.setdefault(chip, set()).update(e.gen for _, e in self._valid(chip, held))

    def resumed_anyway(self):
        """A request resumed because the resume was faster than the split, while other chips held recent snapshots:
        they survive, but not because of keeping (counted, no reuse attributed)."""
        self.keeps.free += 1

    def commit(self, chip, tokens):
        """The prefill of `tokens` on the chip finished: its KV holds them (its decode writes past them)."""
        self.tokens[chip] = torch.as_tensor(tokens).flatten().to(torch.int32).clone()

    def record(self, resumed, recomputed):
        self.resumed_tokens += int(resumed)
        self.recomputed_tokens += int(recomputed)
