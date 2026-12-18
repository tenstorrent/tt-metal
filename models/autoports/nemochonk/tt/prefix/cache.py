# SPDX-License-Identifier: Apache-2.0
"""Bounded model-owned state paired with vLLM's block-aligned automatic prefix cache."""

import array
import weakref
from collections import OrderedDict


class PrefixCache:
    """The scheduler, vLLM TT runner and this model share the UniProc EngineCore."""

    def __init__(self, store):
        self.store = store
        self.free = list(range(store.capacity))
        self.slots = OrderedDict()
        self.latest = {}
        # Pin a scheduled hit even while waiting for KV capacity, until its
        # vLLM Request dies. Cancelled requests disappear automatically.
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
                try:
                    self.pins[ids] = self.slots[key]
                except TypeError:
                    # Without a weak-referenceable request owner we cannot
                    # safely pin a pending hit. Let vLLM budget a cold prefill.
                    return 0
                self.slots.move_to_end(key)
                return len(key) // 4
        return 0

    def restore(self, lane, prefix):
        key = prefix.int().contiguous().numpy().tobytes()
        if not key or key not in self.slots:
            # Rewriting vLLM's shared KV pages is never a safe recovery.
            raise RuntimeError("Cannot restore recurrent state for this cached token prefix")
        self.store.copy(lane, self.slots[key], save=False)
        self.slots.move_to_end(key)
        self.restores += 1
        self.reused += len(prefix)

    def save(self, lane, tokens):
        assert len(tokens) > 0 and len(tokens) % 32 == 0
        key = tokens.int().contiguous().numpy().tobytes()
        if key in self.slots:
            self.slots.move_to_end(key)
            # A duplicate shares the snapshot but never owns its replacement.
            return
        pinned = set(self.pins.values())
        owner = self.latest.get(lane)
        if owner in self.slots and self.slots[owner] not in pinned:
            slot = self.slots.pop(owner)
        elif self.free:
            slot = self.free.pop()
        else:
            oldest = next((k for k, v in self.slots.items() if v not in pinned), None)
            if oldest is None:
                self.skipped += 1
                return
            slot = self.slots.pop(oldest)
        self.store.copy(lane, slot, save=True)
        self.slots[key] = slot
        self.latest[lane] = key
        self.saved += 1

    def release(self, lane):
        # Leave this turn in the LRU. A future turn may land on any lane.
        self.latest.pop(lane, None)
