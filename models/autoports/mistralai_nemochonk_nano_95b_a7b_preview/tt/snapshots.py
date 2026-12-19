"""GDP recurrent-state snapshots for prefix caching (vLLM sees only the MQA KV; the model restores GDP state itself).

A snapshot = the conv window + recurrent state of one slot for every GDP block at a block-aligned position, kept in
a preallocated device pool (allocated before trace capture: persistent tensors allocated after capture could be
overwritten by a trace's intermediates). Keys are a hash chain over 128-token blocks (as vLLM hashes its blocks), so
`clip(token_ids, n)` finds the longest snapshotted prefix m <= n.
Per snapshot per chip: 32 blocks x (3 x 4224 bf16 + 6 x 128 x 64 fp32) = 7.1 MB.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import OrderedDict

import numpy as np

import ttnn


def chain_hashes(token_ids, block: int, upto: int):
    """[h_1 .. h_k] for k = upto // block: h_i covers tokens [0, i*block)."""
    arr = np.asarray(token_ids[: (upto // block) * block], dtype=np.int64)
    out, h = [], b""
    for i in range(len(arr) // block):
        h = hashlib.blake2b(h + arr[i * block:(i + 1) * block].tobytes(), digest_size=16).digest()
        out.append(h)
    return out


# Copies through gdp/rtcopy.EntryCopy (one compiled program for every slot / pool index) instead of ttnn.slice +
# slice_write (one program per (slot, index) pair, compiled at request time). Opt-in until job gdp_rt's EntryCopy
# check passes on device.
RTCOPY = os.environ.get("NEMOCHONK_SNAP_RTCOPY", "1") != "0"  # default since warmcheck / served_warm
PIN_S = float(os.environ.get("NEMOCHONK_SNAP_PIN_S", "300"))  # a clipped key outlives saves for this long


class GdpSnapshots:
    def __init__(self, mesh, gdp_states: dict, capacity: int, block: int):
        self.mesh = mesh
        self.states = gdp_states
        self.block = block
        self.capacity = capacity
        self.pool = {}
        for b, st in gdp_states.items():
            conv = ttnn.zeros((capacity,) + tuple(st.conv.shape)[1:], dtype=st.conv.dtype, layout=st.conv.layout,
                              device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rec = ttnn.zeros((capacity,) + tuple(st.rec.shape)[1:], dtype=st.rec.dtype, layout=st.rec.layout,
                             device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.pool[b] = (conv, rec)
        self.lru: OrderedDict[bytes, int] = OrderedDict()  # key -> pool index
        self.free = list(range(capacity))
        # keys a clip promised to vLLM's scheduler (key -> time of the last promise): save() evicts them last, since
        # the prefill that restores them can run steps after the clip (async scheduling: rc_served3's swe100 died on
        # "prefix hit at 8192 without a GDP snapshot" when other rows' saves evicted a clipped key in between)
        self.pinned: dict[bytes, float] = {}
        self.stats = {"saved": 0, "restored": 0, "evicted": 0, "evicted_pinned": 0}

    def _copy(self, src, s_idx, dst, d_idx):
        if RTCOPY:
            from .gdp.rtcopy import entry_copy

            entry_copy(self.mesh)(src, s_idx, dst, d_idx)
            return
        shp = tuple(src.shape)
        lo = (s_idx,) + (0,) * (len(shp) - 1)
        hi = (s_idx + 1,) + shp[1:]
        tmp = ttnn.slice(src, lo, hi)
        ttnn.experimental.slice_write(tmp, dst, (d_idx,) + (0,) * (len(shp) - 1), (d_idx + 1,) + shp[1:],
                                      (1,) * len(shp))
        ttnn.deallocate(tmp)

    def save(self, key: bytes, slot: int):
        if key in self.lru:
            self.lru.move_to_end(key)
            idx = self.lru[key]
        else:
            if not self.free:
                now = time.monotonic()
                victim = next((k for k in self.lru if now - self.pinned.get(k, -PIN_S) >= PIN_S), None)
                if victim is None:  # every entry promised within PIN_S: evict the oldest anyway (restore recomputes)
                    victim = next(iter(self.lru))
                    self.stats["evicted_pinned"] += 1
                idx = self.lru.pop(victim)
                self.pinned.pop(victim, None)
                self.stats["evicted"] += 1
            else:
                idx = self.free.pop()
            self.lru[key] = idx
        for b, st in self.states.items():
            conv, rec = self.pool[b]
            self._copy(st.conv, slot, conv, idx)
            self._copy(st.rec, slot, rec, idx)
        self.stats["saved"] += 1

    def restore(self, key: bytes, slot: int) -> bool:
        idx = self.lru.get(key)
        if idx is None:
            return False
        self.lru.move_to_end(key)
        self.pinned.pop(key, None)
        for b, st in self.states.items():
            conv, rec = self.pool[b]
            self._copy(conv, idx, st.conv, slot)
            self._copy(rec, idx, st.rec, slot)
        self.stats["restored"] += 1
        return True

    def clip(self, token_ids, n: int) -> int:
        """Longest m <= n (multiple of the block) with a snapshot of tokens[:m]; 0 if none."""
        hs = chain_hashes(token_ids, self.block, n)
        for k in range(len(hs), 0, -1):
            if hs[k - 1] in self.lru:
                self.lru.move_to_end(hs[k - 1])
                self.pinned[hs[k - 1]] = time.monotonic()
                return k * self.block
        return 0
