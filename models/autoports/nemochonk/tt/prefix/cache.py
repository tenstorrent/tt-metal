# SPDX-License-Identifier: Apache-2.0
"""Bounded model-owned state paired with vLLM's block-aligned automatic prefix cache."""

import array
import weakref
from collections import OrderedDict, deque

from ..cache_size import BLOCK, prefix_boundary


class History:
    """Model-thread record of consumed tokens for a single request.

    A sample readback can complete after compaction or even lane reuse.
    The callback fills only that sample's cell. A forced input replaces
    the expectation for this position without mutating a shared slot.
    """

    def __init__(self, prompt):
        self.ids = array.array("i")
        self.ids.frombytes(prompt.int().contiguous().numpy().tobytes())
        self.waiting = deque()
        self.next_sample = None
        self.pending = None

    def append(self, position, token, sampled):
        if len(self.ids) + len(self.waiting) != position:
            raise RuntimeError("Missing prefix token history")
        cell = self.next_sample if token is None else [token]
        if cell is None:
            raise RuntimeError("Resident token has no producer")
        self.waiting.append(cell)
        self.next_sample = [None] if sampled else None
        return self.next_sample

    def drain(self):
        while self.waiting and self.waiting[0][0] is not None:
            self.ids.append(self.waiting.popleft()[0])


class PrefixCache:
    """The scheduler, vLLM TT runner and this model share the UniProc EngineCore."""

    def __init__(self, store, *, tail=False, generated=False, retire=False, consumed=False):
        if consumed and (generated or retire):
            raise ValueError("Cannot combine consumed prompt eviction with generated snapshots or pin retirement")
        self.consumed = consumed
        self.store = store
        self.tail = tail
        self.generated = generated
        self.retire = retire
        self.retired = 0
        self.contested = set()
        self.histories = {}
        self.generated_saved = self.deferred_dropped = 0
        self.free = list(range(store.capacity))
        self.slots = OrderedDict()
        self.latest = {}
        self.anchors = {}
        self.secondary = set()
        # Keep all scheduled hits pinned, even while waiting for KV
        # capacity. Cancelled requests disappear automatically.
        self.pins = weakref.WeakKeyDictionary()
        self.restores = self.reused = self.saved = self.skipped = 0

    def clip(self, ids, limit):
        """Choose only an exact token prefix and never extend vLLM's actual KV hit."""
        if not self.slots:
            return 0
        limit = min(limit, len(ids) - 1)
        candidates = [key for key in self.slots if len(key) <= 4 * limit]
        if not candidates:
            return 0
        raw = array.array("i", ids[: max(map(len, candidates)) // 4]).tobytes()
        for key in sorted(candidates, key=len, reverse=True):
            if raw.startswith(key):
                slot = self.slots[key]
                if self.retire:
                    readers = [owner for owner, pinned in self.pins.items() if pinned == slot]
                try:
                    self.pins[ids] = slot
                except TypeError:
                    # Without a weak-referenceable request owner we cannot
                    # safely pin a pending hit. Let vLLM budget a cold prefill.
                    return 0
                if self.retire:
                    # Forget contention only at a fresh first reader.
                    # Cancellation can leave a single owner whose request
                    # cannot be identified from the restore lane alone.
                    if not readers:
                        self.contested.discard(slot)
                    elif any(owner is not ids for owner in readers):
                        self.contested.add(slot)
                self.slots.move_to_end(key)
                return len(key) // 4
        return 0

    def restore(self, lane, prefix):
        key = prefix.int().contiguous().numpy().tobytes()
        if not key or key not in self.slots:
            # Rewriting vLLM's shared KV pages is never a safe recovery.
            raise RuntimeError("Cannot restore recurrent state for this cached token prefix")
        slot = self.slots[key]
        self.store.copy(lane, slot, save=False)
        if self.consumed:
            # Prefer the previous turn over a still-unused prompt when a
            # future save needs an unpinned victim. This never drops a pin,
            # even for a lone reader, and does not change hit eligibility.
            self.secondary.add(key)
        if self.generated or (self.retire and slot not in self.contested):
            # UniProc submits the restore synchronously on CQ0 before
            # another request can be scheduled. A single owner is the
            # unique reader. With multiple pins the runner cannot identify
            # which request owns this lane, so retain them all.
            readers = [ids for ids, pinned in self.pins.items() if pinned == slot]
            if len(readers) == 1:
                del self.pins[readers[0]]
                if self.retire:
                    self.retired += 1
                self.secondary.discard(key)
                self.latest[lane] = key
        self.slots.move_to_end(key)
        self.restores += 1
        self.reused += len(prefix)

    def boundary(self, end, final):
        return prefix_boundary(end, final, self.tail)

    def _reserve(self, lane):
        """A reserved slot is invisible to hits until the copy has an exact key."""
        pinned = set(self.pins.values())
        owner = self.latest.get(lane)
        if owner in self.slots and self.slots[owner] not in pinned:
            victim = owner
        elif self.free:
            return self.free.pop()
        else:
            # First reclaim consumed prompts or anchors superseded by
            # a generated state. Fall back to our own prompt, then LRU.
            available = [key for key, slot in self.slots.items() if slot not in pinned]
            if not available:
                self.skipped += 1
                return None
            anchor = self.anchors.get(lane)
            victim = next((key for key in available if key in self.secondary), None)
            if victim is None:
                victim = anchor if anchor in available else available[0]
        # Purge stale ownership even when another user restored or
        # republished an identical key.
        self.secondary.discard(victim)
        for owners in (self.latest, self.anchors):
            for other in list(owners):
                if owners[other] == victim:
                    del owners[other]
        return self.slots.pop(victim)

    def _publish(self, lane, slot, key):
        if key in self.slots:
            self.slots.move_to_end(key)
            self.free.append(slot)
            return False
        anchor = self.anchors.pop(lane, None)
        if anchor is not None:
            self.secondary.add(anchor)
        self.slots[key] = slot
        self.latest[lane] = key
        self.saved += 1
        return True

    def save(self, lane, tokens, *, source=None):
        assert len(tokens) > 0 and len(tokens) % BLOCK == 0
        key = tokens.int().contiguous().numpy().tobytes()
        if key in self.slots:
            self.slots.move_to_end(key)
            return
        slot = self._reserve(lane)
        if slot is not None:
            self.store.copy(lane if source is None else source, slot, save=True)
            self._publish(lane, slot, key)

    def begin(self, lane, prompt):
        # A prompt anchor and one rolling generated page per live user
        # can coexist. At capacity, ordinary unpinned LRU entries yield.
        anchor = self.latest.get(lane)
        self.release(lane)
        if anchor is not None:
            self.anchors[lane] = anchor
        self.histories[lane] = History(prompt)

    def _settle(self, lane, history):
        history.drain()
        if history.pending is None:
            return
        slot, end = history.pending
        if len(history.ids) >= end:
            self.generated_saved += self._publish(lane, slot, history.ids[:end].tobytes())
            history.pending = None

    def consume(self, lane, position, token, sampled):
        history = self.histories.get(lane)
        if history is None:
            # An intermediate prefill followed by teacher forcing has no
            # final prompt record. Its saved prompt remains usable.
            return None
        cell = history.append(position, token, sampled)
        self._settle(lane, history)
        end = position + 1
        if end % BLOCK == 0:
            # A missing readback never authorizes a speculative cache key.
            if history.pending is not None:
                self.skipped += 1
                return cell
            slot = self._reserve(lane)
            if slot is not None:
                self.store.copy(lane, slot, save=True)
                history.pending = (slot, end)
                self._settle(lane, history)
        return cell

    def release(self, lane):
        history = self.histories.pop(lane, None)
        if history is not None:
            self._settle(lane, history)
            if history.pending is not None:
                self.free.append(history.pending[0])
                self.deferred_dropped += 1
        self.latest.pop(lane, None)
        self.anchors.pop(lane, None)
