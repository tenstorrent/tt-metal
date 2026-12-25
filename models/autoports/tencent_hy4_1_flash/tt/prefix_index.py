# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Which token prefixes have a sliding-window snapshot, and the cap this puts on vLLM's prefix hits. Host only."""

import array
import hashlib
from collections import OrderedDict

import numpy as np


class BlockHashes:
    """Chained digest of a growing token sequence at every block edge."""

    def __init__(self, block):
        self.block, self.digests, self._h = block, [], hashlib.blake2b(digest_size=16)

    def extend(self, ids: np.ndarray):
        """`ids` is the sequence from position 0 (int32); only complete new blocks are hashed."""
        for i in range(len(self.digests), len(ids) // self.block):
            self._h.update(ids[i * self.block : (i + 1) * self.block].tobytes())
            self.digests.append(self._h.copy().digest())

    def at(self, pos):
        return self.digests[pos // self.block - 1]


def _ids(token_ids, n):
    raw = getattr(token_ids, "_x", token_ids)  # vLLM's ConstantList
    return np.frombuffer(array.array("i", raw[:n]), dtype=np.int32)


class PrefixIndex:
    """LRU of snapshot entries keyed by prefix digest.

    `clip` promises an entry to the scheduler; a promised entry is not evicted until `take` redeems it or
    PROMISE_STEPS model calls pass (the request was aborted while waiting).
    """

    PROMISE_STEPS = 256

    def __init__(self, block, entries):
        self.block = block
        self.free = list(range(entries))[::-1]
        self.lru = OrderedDict()  # digest -> (entry, pos)
        self.promised = {}  # digest -> step
        self.step = 0
        self._requests = OrderedDict()  # id(token_ids) -> (token_ids, BlockHashes)
        self._last_clip = {}
        self.count = dict(saved=0, evicted=0, skipped=0, loaded=0, clips=0, clip_tokens_lost=0, hits_dropped=0)

    def tick(self):
        self.step += 1

    def clip(self, token_ids, n):
        key = id(token_ids)
        held = self._requests.pop(key, None) or (token_ids, BlockHashes(self.block))
        self._requests[key] = held  # holds the object, so the id stays unique
        while len(self._requests) > 17:  # 16 users and one waiting
            self._last_clip.pop(self._requests.popitem(last=False)[0], None)
        if len(held[1].digests) * self.block < n:
            held[1].extend(_ids(token_ids, n))
        for m in range(n // self.block * self.block, 0, -self.block):
            digest = held[1].at(m)
            if digest in self.lru:
                self.lru.move_to_end(digest)
                self.promised[digest] = self.step
                break
        else:
            m = 0
        if m < n and self._last_clip.get(key) != (n, m):  # once per request, not per scheduling attempt
            self._last_clip[key] = (n, m)
            self.count["clips"] += 1
            self.count["clip_tokens_lost"] += n - m
            self.count["hits_dropped"] += m == 0
        return m

    def known(self, digest):
        if digest in self.lru:
            self.lru.move_to_end(digest)
            return True
        return False

    def reserve(self, digest, pos):
        """Entry to save into, or None when every entry is promised."""
        if self.free:
            entry = self.free.pop()
        else:
            for old in self.lru:
                if self.step - self.promised.get(old, -self.PROMISE_STEPS) >= self.PROMISE_STEPS:
                    break
            else:
                self.count["skipped"] += 1
                return None
            entry, _ = self.lru.pop(old)
            self.promised.pop(old, None)
            self.count["evicted"] += 1
        self.lru[digest] = (entry, pos)
        self.count["saved"] += 1
        return entry

    def take(self, digest, pos):
        if digest not in self.lru:
            raise RuntimeError(f"prefix hit of {pos} tokens has no window snapshot; prefix_hit_clip must cap it")
        entry, saved_pos = self.lru[digest]
        if saved_pos != pos:
            raise RuntimeError(f"snapshot was saved at {saved_pos}, the hit is at {pos}")
        self.lru.move_to_end(digest)
        self.promised.pop(digest, None)
        self.count["loaded"] += 1
        return entry
