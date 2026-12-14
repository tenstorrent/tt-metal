# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-side prefill slot pool with LRU prefix retention (reports/1m/prefill_plan.md section 3d; t4 2026-12-14:
fewer prefill slots than decode users, each at full 1M depth).

A slot keeps the KV of the last request prefilled into it. A new request reuses the slot whose retained tokens share
the longest prefix with it, matched in whole chunks through a chained hash (chunk k's key covers tokens [0, (k+1)C)),
and resumes at that chunk boundary (long_context.resume_start). With no match, it takes the least recently used
idle slot and starts at 0. Busy slots (a request mid-prefill) are never evicted. When every slot is busy, acquire
returns None and the caller waits (Serving: wait, do not fail).

The pool only decides (slot, start). The scheduler sends chunks from `start` and calls release() with the tokens it
prefilled when the request is done, or invalidate() if the request failed mid-way (its slot's rows are then unknown).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field

import torch


def chunk_keys(tokens, chunk_size: int) -> list[bytes]:
    """Chained digests of the whole chunks of `tokens`: key k identifies tokens [0, (k+1) * chunk_size)."""
    t = torch.as_tensor(tokens, dtype=torch.int32).contiguous().numpy()
    keys, h = [], b""
    for k in range(len(t) // chunk_size):
        h = hashlib.blake2b(h + t[k * chunk_size : (k + 1) * chunk_size].tobytes(), digest_size=16).digest()
        keys.append(h)
    return keys


@dataclass
class _Slot:
    keys: list = field(default_factory=list)  # chunk keys of the retained prefix
    busy: bool = False


class PrefixSlots:
    def __init__(self, num_slots: int, chunk_size: int):
        if num_slots < 1 or chunk_size < 1:
            raise ValueError(f"need num_slots >= 1 and chunk_size >= 1 (got {num_slots}, {chunk_size})")
        self.chunk_size = chunk_size
        self._slots: OrderedDict[int, _Slot] = OrderedDict((i, _Slot()) for i in range(num_slots))  # LRU first

    def acquire(self, tokens) -> tuple[int, int] | None:
        """(slot, start) for a request with these prompt tokens, or None when every slot is busy. start is a chunk
        boundary below len(tokens): at least the final (possibly partial) chunk is always recomputed, so the request
        still produces its last-position output."""
        n = len(tokens)
        if n < 1:
            raise ValueError("empty prompt")
        want = chunk_keys(tokens, self.chunk_size)
        cap = (n - 1) // self.chunk_size  # chunks that may be reused: keep the one holding the last token
        best, best_len = None, 0
        for sid, s in self._slots.items():
            if s.busy:
                continue
            m = 0
            for a, b in zip(s.keys, want[:cap]):
                if a != b:
                    break
                m += 1
            if m > best_len or best is None and m == best_len:  # ties: the LRU-first idle slot
                best, best_len = sid, m
        if best is None:
            return None
        if best_len == 0:  # no reuse: evict the least recently used idle slot (first idle in LRU order)
            best = next(sid for sid, s in self._slots.items() if not s.busy)
        s = self._slots[best]
        s.busy = True
        s.keys = s.keys[:best_len]  # rows past the resume point are about to be overwritten
        self._slots.move_to_end(best)
        return best, best_len * self.chunk_size

    def release(self, slot: int, tokens) -> None:
        """The request in `slot` finished prefilling `tokens` (its full prompt): retain them, mark it most recent."""
        s = self._slots[slot]
        if not s.busy:
            raise ValueError(f"slot {slot} released while idle")
        s.keys, s.busy = chunk_keys(tokens, self.chunk_size), False
        self._slots.move_to_end(slot)

    def invalidate(self, slot: int) -> None:
        """The request in `slot` failed: drop its retained prefix and free it (least recent, reused first)."""
        s = self._slots[slot]
        s.keys, s.busy = [], False
        self._slots.move_to_end(slot, last=False)

    def retained_tokens(self, slot: int) -> int:
        return len(self._slots[slot].keys) * self.chunk_size
