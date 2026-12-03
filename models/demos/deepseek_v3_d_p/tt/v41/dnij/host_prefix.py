# SPDX-License-Identifier: Apache-2.0
"""Experimental dnij H2-only retention: each full encoder chunk is an independent restore unit."""

import os

import torch

import ttnn
from models.demos.common.prefill.prefix_reuse import DEFAULT_CHAIN_SEED, ChunkStore, chain_hash


class HostPrefix:
    @classmethod
    def configured(cls, rt):
        mb = int(os.environ.get("DNIJ_HOST_PREFIX_MIB", "0"))
        if mb == 0:
            return None
        if mb < 0 or rt.windows != "every" or rt.export != "on" or rt.skip_mode != "exact":
            raise ValueError("host prefix needs positive MiB, exact, DNIJ_EXPORT=on, DNIJ_EXPORT_WINDOWS=every")
        return cls(rt, mb << 20)

    def __init__(self, rt, budget):
        self.rt, self.budget = rt, budget
        self.kv = None
        self.stamp = 0
        self.reused = {}
        self.chain = {}
        self.capture = None
        self.failed = set()
        self.active_end = {}

    def bind(self, kv):
        # Identity is the live runtime + allocation, not a path or a guessed model name. No persistent/shared cache.
        if self.kv is not kv:
            self.kv = kv
            self.chain.clear()
            self.reused.clear()
            self.failed.clear()
            self.active_end.clear()
            self.store = ChunkStore(self.budget, tip_budget_bytes=0, tag="dnij-host-prefix")

    def source(self, layer, kind, rows):
        if self.capture is not None:
            self.capture[layer, kind] = ttnn.to_torch(ttnn.get_device_tensors(rows)[0]).clone()

    def abort(self, slot):
        self.failed.add(slot)
        self.chain.pop(slot, None)
        self.reused.pop(slot, None)
        # A late synchronize failure must not expose an entry admitted by this chunk.
        self.store = ChunkStore(self.budget, tip_budget_bytes=0, tag="dnij-host-prefix")

    def run(self, inp, kv, slot, start, end, last, burst_last):
        rt = self.rt
        self.bind(kv)
        if start == 0:
            self.stamp += 1
            self.chain[slot] = (0, DEFAULT_CHAIN_SEED, self.stamp)
            self.reused[slot] = 0
            self.failed.discard(slot)
        elif slot in self.failed:
            raise RuntimeError("partial prefix operation: restart request at zero")
        elif self.active_end.get(slot) != start:
            self.reused[slot] = 0
            self.chain.pop(slot, None)
        if burst_last is False:
            self.active_end[slot] = end
        else:
            self.active_end.pop(slot, None)
        prev = self.chain.pop(slot, None)
        # Never skip a decoder-cone, ragged, unmarked or pin-producing chunk. The pin is a different working carry.
        eligible = (
            prev
            and prev[0] == start
            and last is False
            and burst_last is False
            and end - start == rt.chunk_size
            and rt.chunk_size >= 192
            and not end % 128
            and end < rt.max_seq_len - rt.chunk_size
        )
        if not eligible:
            rt._compute(inp, kv, slot, start, end, last, burst_last)
            return False
        _, parent, stamp = prev
        ids = rt.inner._host_ids(inp, start, end)[: end - start].to(torch.int32).contiguous()
        if ids.numel() != end - start:
            raise ValueError("incomplete host token IDs")
        h = chain_hash(parent, ids)
        entry = self.store.get(h)
        if entry is not None and (entry.parent != parent or entry.start != start or not torch.equal(entry.tokens, ids)):
            # Hash collision or corrupt metadata. Compute without admitting descendants.
            rt._compute(inp, kv, slot, start, end, last, burst_last)
            return False
        hit = entry is not None and self.reused.get(slot) == start
        try:
            if hit:
                self._restore(kv, slot, start, end, ids, self.store.rows(entry))
                self.store.touch(h, stamp)
                self.reused[slot] = end
            else:
                self.capture = {} if entry is None and self.store.no_chunks is None else None
                rt._compute(inp, kv, slot, start, end, last, burst_last)
                if self.capture is not None:
                    st = rt.inner.state(kv.their, slot)
                    parts = [self.capture[i, k] for i in rt.sources for k in ("ckv", "key")]
                    for i in rt.layer_ids:
                        if i not in rt.decoder_set:
                            c = st.window[i]
                            if c.snap_missing is not None or not c.ring.holds(end - 192, end):
                                return False  # cannot vouch for a complete private carry
                            parts.append(c._ring_natural(end - 192, end))
                    self.store.put(h, parent, start, end, ids, parts, stamp)
            self.chain[slot] = (end, h, stamp)
            return hit
        finally:
            self.capture = None

    def _restore(self, kv, slot, start, end, ids, parts):
        from .runtime import _Chunk

        rt = self.rt
        st = rt.inner.state(kv.their, slot)
        rt.model.state = st
        if start == 0:
            kv.export.zero_slot(slot)
            rt._dec_from[slot] = None
            rt.model._req = 0
        rt._install_taps(st, slot)
        # Re-run the writers from the unquantized natural-order rows. This repopulates private slabs, index scoring
        # copies, mirrors and the public export, including its CP2 transform. No readback of lossy exported keys.
        pieces = iter(parts)
        rt._ctx = ctx = _Chunk(slot, start, end, kv.export)
        try:
            for i in rt.sources:
                for cache in (st.compress[i].ckv, st.compress[i].index_k):
                    up = ttnn.from_torch(
                        next(pieces),
                        device=rt.mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(rt.mesh_device),
                    )
                    try:
                        cache.write(up, start, end)
                    finally:
                        ttnn.deallocate(up)
            rt._check_entries(ctx)
        finally:
            rt._ctx = None
            for t in ctx.pending.values():
                if t.is_allocated():
                    ttnn.deallocate(t)
        for i in rt.layer_ids:
            c = st.window[i]
            if i in rt.decoder_set:
                c.skip(start, end)
            else:
                c.truncate(None)
                c.load_host(next(pieces), end - 192)
        # Contiguous hits start at zero. Each hit replaces its range of history before deriving the engram tails.
        previous = st.history[:start] if start else ids[:0]
        st.load_tokens(torch.cat((previous, ids)).long())
        rt._export_windows(st, slot, end, True, False, kv.export)
