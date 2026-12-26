# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Match attention cache hits to exact, aligned Mamba snapshots."""

from collections import OrderedDict
from threading import RLock

import numpy as np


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
        self.lock = RLock()
        self.saves = self.hits = self.tokens = 0

    def clip(self, token_ids, available):
        """The longest snapshot covered by the current attention hit."""
        with self.lock:
            if not self.saved or available < self.block:
                return 0
            prefix = np.asarray(token_ids[:available], dtype=np.int32).tobytes()
            for key in sorted(self.saved, key=len, reverse=True):
                if prefix.startswith(key):
                    self.saved.move_to_end(key)
                    return len(key) // 4
            return 0

    def prefill(self, prompt, history, original, pos, end, prior_end, slot, table, readout=None):
        # Match token bytes, including when an occupied row was recycled at
        # exactly the same position. A continuation keeps its active state.
        encoded = np.asarray(history[:end], dtype=np.int32).tobytes()
        restore = save = save_at = 0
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
            # The final input token must run to produce the first output.
            # Snapshot once per prompt and never save generated history.
            boundary = ((original - 1) // self.block) * self.block
            if pos < boundary <= end:
                key = encoded[: 4 * boundary]
                if key in self.saved:
                    self.saved.move_to_end(key)
                else:
                    save = self.free.pop() if self.free else self.saved.popitem(last=False)[1]
                    save_at = boundary

        kwargs = {} if readout is None else {"project": readout[0], "readout": readout[1]}
        logits = prompt.prefill(
            history[pos:end], pos, slot, table, restore=restore, save=save, save_at=save_at, **kwargs
        )
        with self.lock:
            self.live[slot] = encoded
            if save:
                self.saved[key] = save
                self.saves += 1
        return logits

    def stats(self):
        return {"saves": self.saves, "hits": self.hits, "restored_tokens": self.tokens}
