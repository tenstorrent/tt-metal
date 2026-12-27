# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Match attention cache hits to exact, aligned Mamba snapshots."""

import os
from collections import OrderedDict
from itertools import pairwise
from threading import RLock
from weakref import WeakKeyDictionary

import numpy as np
import torch


def isolated_page():
    """Keep independent page arithmetic out of all shareable prefixes."""
    mode = os.getenv("CASCADE_ISOLATED_PAGE", "0")
    if mode not in ("0", "1"):
        raise ValueError("Expected CASCADE_ISOLATED_PAGE=0 or 1")
    return mode == "1"


def padded_table(table):
    """Stage one fresh CPU buffer per upload, including all unused guard columns."""
    # A parallel torch.zeros wakes the host thread pool between requests.
    # Clear the same storage on the caller's thread before the active copy.
    padded = torch.empty(16, 8192, dtype=torch.int32, device="cpu")
    padded.numpy().fill(0)
    padded[: table.shape[0], : table.shape[1]] = table
    return padded


class PromptCache:
    """Hold one prompt boundary per turn, indexed by exact int32 token bytes.

    vLLM's attention block table remains authoritative. It can evict blocks
    independently of the model. Its clip hook supplies the maximum surviving
    prefix length and only a matching recurrent state can make that a hit.
    """

    def __init__(self, capacity, slots, block=128):
        if slots <= 0 or block != 128:
            raise ValueError("Cascade expects 128-token cache blocks and at least one snapshot slot")
        self.block = block
        # Physical slot 0 is immutable. Active rows occupy [1,capacity], with
        # one additional slot reserved for trace preparation.
        self.free = list(range(capacity + 2, capacity + 2 + slots))
        self.saved = OrderedDict()
        self.live = [None] * capacity
        self.original_lengths = [None] * capacity
        self.claims = WeakKeyDictionary()
        self.lock = RLock()
        self.saves = self.hits = self.tokens = 0

    def _match(self, token_ids, available):
        if not self.saved or available < self.block:
            return None
        prefix = np.asarray(token_ids[:available], dtype=np.int32).tobytes()
        for key in sorted(self.saved, key=len, reverse=True):
            if prefix.startswith(key):
                self.saved.move_to_end(key)
                return key
        return None

    def clip(self, token_ids, available):
        """The longest snapshot covered by the current attention hit."""
        with self.lock:
            key = self._match(token_ids, available)
            return len(key) // 4 if key else 0

    def claim(self, token_ids, available):
        """Pin a scheduled hit, including a request waiting for device dispatch.

        The pinned plugin passes request.all_token_ids, a ConstantList owned
        by that request. Its identity survives retries and its weak key
        disappears on request teardown, including cancellation. Never hold
        a request or its generated history alive for the cache.
        """
        with self.lock:
            key = self._match(token_ids, available)
            if key is None:
                self.claims.pop(token_ids, None)
                return 0
            self.claims[token_ids] = key
            return len(key) // 4

    def _reserve(self, key, restore):
        if self.free:
            return self.free.pop()
        pinned = set(self.claims.values())
        keys = list(self.saved)
        eligible = [k for k in keys if k not in pinned and self.saved[k] != restore]
        if not eligible:
            # A saturated cache may skip a save. It must still honour
            # every previously clipped attention hit.
            return 0
        # Any key with a strict extension is immediately followed by
        # such an extension in byte order. Recompute this relation so an
        # evicted child can never leave a parent permanently disfavoured.
        ordered = sorted([*keys, key])
        ancestors = {a for a, b in pairwise(ordered) if b.startswith(a)}
        # Give the most recent batch a grace period, even for direct calls
        # that have no scheduler-owned token list. Prefer the least recently
        # touched internal node, then the oldest eligible key.
        candidates = ancestors.difference(keys[-len(self.live) :])
        victim = next((k for k in eligible if k in candidates), eligible[0])
        return self.saved.pop(victim)

    def prefill(self, prompt, history, original, pos, end, prior_end, slot, table, readout=None):
        # Match token bytes, including when an occupied row was recycled at
        # exactly the same position. A continuation keeps its active state.
        encoded = np.asarray(history[:end], dtype=np.int32).tobytes()
        restore = save = save_at = 0
        isolated = getattr(prompt, "isolated", False)
        origin = original
        with self.lock:
            if pos:
                key = encoded[: 4 * pos]
                if prior_end != pos or self.live[slot] != key:
                    if key not in self.saved:
                        raise RuntimeError(f"No Mamba snapshot for {pos}-token attention hit")
                    restore = self.saved[key]
                    self.saved.move_to_end(key)
                    self.hits += 1
                    self.tokens += pos
                elif isolated:
                    # Continuing an existing input stream can extend a
                    # private live state. Only a new prefill or a real
                    # snapshot restore establishes a fresh origin.
                    origin = self.original_lengths[slot]
            # The final input token must run to produce the first output.
            # Snapshot once per prompt and never save generated history.
            boundary = ((original - 1) // self.block) * self.block
            if origin == original and pos < boundary <= end:
                key = encoded[: 4 * boundary]
                if key in self.saved:
                    self.saved.move_to_end(key)
                else:
                    save = self._reserve(key, restore)
                    if save:
                        save_at = boundary

        kwargs = {} if readout is None else {"project": readout[0], "readout": readout[1]}
        if isolated:
            # A first chunk of exactly 128 tokens can still be part of
            # a longer prompt, even without an immediate snapshot save.
            kwargs["original_length"] = original
        logits = prompt.prefill(
            history[pos:end], pos, slot, table, restore=restore, save=save, save_at=save_at, **kwargs
        )
        with self.lock:
            self.live[slot] = encoded
            self.original_lengths[slot] = origin
            if save:
                self.saved[key] = save
                self.saves += 1
        return logits

    def stats(self):
        return {"saves": self.saves, "hits": self.hits, "restored_tokens": self.tokens}
