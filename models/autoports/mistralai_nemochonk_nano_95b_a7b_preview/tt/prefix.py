"""Prefix caching for the hybrid model: vLLM caches the MQA KV blocks; the GDP state is restored from snapshots.

- Snapshot points: the last block boundary at or before each prompt's end (the final prefill chunk is split there),
  so a later turn that extends this prompt (agentic sessions) hits at least up to that boundary.
- vllm_tt_plugin.prefix_hit_clip(token_ids, n) -> the longest snapshotted m <= n (registered at cache allocation).
- A prefill row with start_pos > 0 is either the continuation of a chunked prefill in the same slot (the slot's
  record says it ends at start_pos over the same tokens) or a prefix hit (the snapshot of tokens[:start_pos] is
  restored into the slot first; if it was evicted after the clip, the state is recomputed from position 0).
  Anything else is a defect and raises.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from .snapshots import GdpSnapshots, chain_hashes

RECOMPUTE_CHUNK = 8192  # tokens per prefill_row call when a snapshot miss rebuilds the GDP state


def _digest(token_ids, n):
    return hashlib.blake2b(np.asarray(token_ids[:n], dtype=np.int64).tobytes(), digest_size=16).digest()


class PrefixCache:
    def __init__(self, gen, block: int, capacity: int):
        self.gen = gen
        self.block = block
        self.snaps = GdpSnapshots(gen.mesh, gen.model.caches["gdp"], capacity, block)
        self.rec = {}  # slot -> (end, digest of tokens[:end])
        self.stats = {"hits": 0, "continuations": 0, "fresh": 0}

    def clip(self, token_ids, n):
        return self.snaps.clip(list(token_ids), int(n))

    def prepare_rows(self, tokens, starts, ends, origs, slots, page_table):
        """Restore hit state, run the snapshot-split pieces of final chunks; returns the new starts."""
        self.gen.release_traces_if_needed()
        new_starts = list(starts)
        for i, slot in enumerate(slots):
            st, en = starts[i], ends[i]
            ids = tokens[i, :en]
            if st > 0:
                r = self.rec.get(slot)
                if r is not None and r[0] == st and r[1] == _digest(ids.tolist(), st):
                    self.stats["continuations"] += 1
                else:
                    if st % self.block:
                        raise RuntimeError(f"prefill row starts at {st} in slot {slot}: neither a continuation nor "
                                           f"a block-aligned prefix hit")
                    key = chain_hashes(ids.tolist(), self.block, st)[-1]
                    if self.snaps.restore(key, slot):
                        self.stats["hits"] += 1
                    else:
                        # the clipped snapshot was evicted before this prefill ran (every pool entry promised at
                        # once; see GdpSnapshots.pinned): rebuild the slot's GDP state from position 0 in chunks.
                        # This rewrites the row's MQA KV for [0, st) with recomputed values of the same tokens.
                        self.stats["miss_recomputed"] = self.stats.get("miss_recomputed", 0) + 1
                        print(f"[nemochonk] prefix hit at {st} in slot {slot}: snapshot evicted, recomputing", flush=True)
                        pt = torch.as_tensor(page_table[i])
                        for s0 in range(0, st, RECOMPUTE_CHUNK):
                            self.gen.model.prefill_row(ids[:min(st, s0 + RECOMPUTE_CHUNK)], s0, slot, pt,
                                                       want_hidden=False)
            else:
                self.stats["fresh"] += 1
            # final chunk: snapshot at the last block boundary inside (st, en]
            if en >= origs[i]:
                b = (en // self.block) * self.block
                if b > st:
                    if b < en:
                        self.gen.model.prefill_row(ids[:b], st, slot, torch.as_tensor(page_table[i]),
                                                   want_hidden=False)
                        new_starts[i] = b
                    key = chain_hashes(ids.tolist(), self.block, b)[-1]
                    if b == en:
                        # the row ends on the boundary: snapshot after the row runs
                        self._pending = getattr(self, "_pending", []) + [(key, slot)]
                    else:
                        self.snaps.save(key, slot)
        return new_starts

    def after_rows(self, tokens, ends, slots):
        for key, slot in getattr(self, "_pending", []):
            self.snaps.save(key, slot)
        self._pending = []
        for i, slot in enumerate(slots):
            self.rec[slot] = (ends[i], _digest(tokens[i, : ends[i]].tolist(), ends[i]))

    def release(self, slot):
        self.rec.pop(slot, None)

    def remap(self, perm):
        old = dict(self.rec)
        self.rec = {}
        for i, p in enumerate(perm):
            if int(p) in old:
                self.rec[i] = old[int(p)]

    def moved(self, moves):
        """{old: new} after the plugin committed a move (device state already gathered)."""
        old = dict(self.rec)
        for o, n in moves.items():
            if int(o) in old:
                self.rec[int(n)] = old[int(o)]
                if int(o) not in moves.values():
                    self.rec.pop(int(o), None)
