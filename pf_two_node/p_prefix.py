"""P-side prefix cache: key / lookup / slot store / eviction (pure Python + numpy, no ttnn; CPU-testable).

Design: dsv4-logs/program/pf_bringup/PLAN_P_PREFIX_CACHE.md (pfpc, 2026-11-28). A resident P slot holds the served history rows [0, cap), the window ring + decoder carry at ``cap`` and the ids [0, cap)
of one earlier request. It is valid at exactly ONE position (its cap): a later request can resume from it iff its prompt starts with the stored ids and the exact-mode last chunk can start at or after
``cap`` (``last_start(end) >= cap``, resume_c [M pf2P]: bit-exact vs a cold run on the same chunk grid).

Key: chain hash over blocks of ``block`` (= D's cap_align, 512) tokens: ``h_j = H(h_{j-1}, ids[block*(j-1) : block*j])``; ``chain[j]`` covers ``ids[: block*(j+1)]``.
"""

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

BLOCK = 512
CHUNK = 5120
LAST_ROWS = 2688  # exact: rows the last chunk re-runs through the decoder layers (model.last_rows, 20 x 127 + 128 + 20)
EXACT_ROWS = 2668  # exact: cap - 2668 (model.exact_rows)


def chain_hashes(ids, block=BLOCK, salt=b""):
    """-> list of 8-byte digests, one per FULL block; ``out[j]`` identifies ids[: block * (j + 1)]. ``salt`` separates models / checkpoints / cache salts."""
    a = np.ascontiguousarray(np.asarray(ids).astype("<u4", copy=False))
    h = hashlib.blake2b(salt, digest_size=8).digest()
    out = []
    for j in range(a.size // block):
        h = hashlib.blake2b(h + a[j * block : (j + 1) * block].tobytes(), digest_size=8).digest()
        out.append(h)
    return out


def key_at(chain, cap, block=BLOCK):
    """chain hash identifying ids[:cap] (cap a positive multiple of ``block``), else None"""
    if cap <= 0 or cap % block or cap // block > len(chain):
        return None
    return chain[cap // block - 1]


def snapshot_cap(end):
    return int(end) // 64 * 64


def last_start_exact(end, request_start=0):
    """TtDS41Model.last_start for DECODER_SKIP=exact, SKIP_TAIL_START=cap (branch e9d1913 tt/model.py:1613-1630): the latest 32-aligned start of the request's last chunk ending at ``end``"""
    end = int(end)
    lim = min(end - LAST_ROWS, snapshot_cap(end) - EXACT_ROWS)
    return max(int(request_start), 0, lim // 32 * 32)


def plan_end(n, align=0):
    """(end, cap) of a request of n prompt tokens: end = n - 1 rounded down to ``align`` (D's tail must start on its grid), cap = the 64-multiple the snapshot is written at"""
    end = n - 1
    if align:
        end = end // align * align
    return end, snapshot_cap(end)


def chunk_plan(base, end, last_start, chunk=CHUNK):
    """[(lo, hi, last)] of a request that starts at ``base`` (0 = cold, else resumed from a resident slot) and ends at ``end``: the chunks below ``last_start`` on the chunk grid starting at ``base``, then the exact last chunk"""
    return [(lo, min(lo + chunk, last_start), False) for lo in range(base, last_start, chunk)] + [(last_start, end, True)]


@dataclass
class Entry:
    slot: int
    cap: int
    key: bytes
    ids: np.ndarray
    t: float
    pins: int = 0
    hits: int = 0


@dataclass
class Decision:
    slot: int
    base: int  # 0 = cold
    mode: str  # "resume" | "cold"
    end: int
    cap: int
    last_start: int
    chunks: list = field(default_factory=list)
    evicted: list = field(default_factory=list)  # keys of resident prefixes this request destroys (cold slot victim)
    reason: str = ""


class ResidentStore:
    """K resident slots, one prefix each. Not thread safe by itself: the serve loop (one request at a time on the mesh) is the only writer."""

    def __init__(self, nslot, max_seq, block=BLOCK, chunk=CHUNK, salt=b"", clock=time.monotonic, enabled=True):
        self.enabled = bool(enabled)  # False: slots are still assigned LRU but nothing is ever resumed (v1 behaviour)
        self.n, self.max_seq, self.block, self.chunk, self.salt, self.clock = int(nslot), int(max_seq), int(block), int(chunk), salt, clock
        self.slots = [None] * self.n  # Entry | None (a slot being rewritten is None while pinned, see ``busy``)
        self.busy = set()  # slots with a request in flight (pinned, not registered)
        self.stats = OrderedDict(requests=0, resumed=0, cold=0, evictions=0, unservable=0, no_free_slot=0, floor=0, mismatch=0)

    # ---- queries -----------------------------------------------------------------------------------------------------------------------
    def servable(self, n, align=0):
        """can a request of n tokens run at all (v2 rule: the last chunk must fit max_seq, a chunk <= ``chunk`` rows, end >= block)"""
        end, cap = plan_end(n, align)
        if end < self.block:
            return False, "too_short"
        ls = last_start_exact(end)
        if ls + self.chunk > self.max_seq or end - ls > self.chunk:
            return False, "over_max_seq"
        return True, ""

    def lookup(self, ids, end, chain=None):
        """-> (slot, base, why_not): the resident slot with the LONGEST stored prefix that the request can resume from. ``why_not`` counts the reason when no slot qualifies ("" if there is a hit or no entries)"""
        ids = np.asarray(ids)
        cap = snapshot_cap(end)
        ls = last_start_exact(end)
        chain = chain_hashes(ids[:end], self.block, self.salt) if chain is None else chain
        best, why = None, ""
        for e in self.slots if self.enabled else ():
            if e is None or e.cap <= 0 or e.cap % self.block or e.cap >= cap:
                continue
            k = key_at(chain, e.cap, self.block)
            if k is None or k != e.key:
                why = why or "mismatch"
                continue
            if e.cap > ls:
                why = "floor"  # the exact last chunk would start below the resident prefix (delta < ~3,072)
                continue
            if not np.array_equal(ids[: e.cap], e.ids):  # hash collision guard
                why = why or "mismatch"
                continue
            if best is None or e.cap > best.cap:
                best = e
        return (best.slot, best.cap, "") if best is not None else (None, 0, why)

    def peek(self, ids, n, align=0):
        """what ``begin`` would do, without side effects: -> (base, reason)"""
        ok, why = self.servable(n, align)
        if not ok:
            return 0, why
        end, _ = plan_end(n, align)
        slot, base, w = self.lookup(ids, end)
        return base, ("resume" if base else (w or "cold"))

    # ---- a request ---------------------------------------------------------------------------------------------------------------------
    def begin(self, ids, n, align=0):
        """choose the slot for a request of n tokens (``ids`` = at least ids[:end]) and pin it. -> Decision | None (None: unservable, or every slot busy)"""
        ok, why = self.servable(n, align)
        self.stats["requests"] += 1
        if not ok:
            self.stats["unservable"] += 1
            return None
        end, cap = plan_end(n, align)
        ls = last_start_exact(end)
        slot, base, why = self.lookup(ids, end)
        evicted = []
        if slot is not None:
            e = self.slots[slot]
            e.hits += 1
            self.stats["resumed"] += 1
            mode = "resume"
        else:
            slot = self._victim()
            if slot is None:
                self.stats["no_free_slot"] += 1
                return None
            if self.slots[slot] is not None:
                evicted.append(self.slots[slot].key)
                self.stats["evictions"] += 1
            self.stats["cold"] += 1
            if why in ("floor", "mismatch"):
                self.stats[why] += 1
            mode = "cold"
        self.slots[slot] = None  # being overwritten: not matchable while in flight
        self.busy.add(slot)
        return Decision(slot, base, mode, end, cap, ls, chunk_plan(base, end, ls, self.chunk), evicted, why)

    def commit(self, d, ids):
        """the request's chunks are all dispatched: the slot now holds ids[:cap] (the device state is final in dispatch order). A resumed request rewrote its own slot (extension in place). A cold request that fell
        into another slot because of the floor leaves the older, shorter prefix of the conversation in its slot: it may still serve a later turn whose delta is large enough, and LRU evicts it first."""
        ids = np.asarray(ids)
        chain = chain_hashes(ids[: d.cap], self.block, self.salt)
        key = key_at(chain, d.cap, self.block)
        self.busy.discard(d.slot)
        if key is None:  # cap not a block multiple (align 0): not cacheable
            return None
        self.slots[d.slot] = Entry(d.slot, d.cap, key, np.array(ids[: d.cap], dtype=np.uint32), self.clock())
        return self.slots[d.slot]

    def abort(self, d):
        """the request failed before its state was final: the slot's contents are undefined"""
        self.busy.discard(d.slot)
        self.slots[d.slot] = None

    # ---- eviction ----------------------------------------------------------------------------------------------------------------------
    def _victim(self):
        """a free slot, else the least recently used one that is not in flight (None if all are)"""
        free = [i for i in range(self.n) if self.slots[i] is None and i not in self.busy]
        if free:
            return free[0]
        cand = [i for i in range(self.n) if i not in self.busy and self.slots[i] is not None and not self.slots[i].pins]
        return min(cand, key=lambda i: self.slots[i].t) if cand else None

    def release_key(self, key):
        """D hint: the conversation with this prefix key is over (or compacted): free its slot first"""
        for i, e in enumerate(self.slots):
            if e is not None and e.key == key and not e.pins and i not in self.busy:
                self.slots[i] = None
                return True
        return False

    def summary(self):
        return [dict(slot=e.slot, cap=e.cap, key=e.key.hex(), age_s=round(self.clock() - e.t, 3), hits=e.hits) for e in self.slots if e is not None]


class PMirror:
    """D-side mirror of P's store for routing: same K and LRU, updated from REQ_BEGIN (``resumed_from``, ``evicted``). Exact while P has one D client and runs the same policy; ``reset`` on a new P epoch."""

    def __init__(self, nslot, max_seq, block=BLOCK, salt=b"", p_tps=48000.0, resume_overhead_s=0.12):
        self.n, self.max_seq, self.block, self.salt = int(nslot), int(max_seq), int(block), salt
        self.p_tps, self.resume_overhead_s = p_tps, resume_overhead_s
        self.caps = OrderedDict()  # key -> cap, LRU order (oldest first)
        self.epoch = None

    def reset(self, epoch):
        if epoch != self.epoch:
            self.caps.clear()
            self.epoch = epoch

    def predict(self, ids, n, align=0):
        """-> (base, p_seconds): the resume base P would use (0 = cold) and the P compute time the router should charge"""
        end, cap = plan_end(n, align)
        chain = chain_hashes(ids[:end], self.block, self.salt)
        ls = last_start_exact(end)
        base = 0
        for k, c in self.caps.items():
            if c < cap and c <= ls and key_at(chain, c, self.block) == k and c > base:
                base = c
        return base, self.p_seconds(end, base)

    def p_seconds(self, end, base):
        return end / self.p_tps if not base else self.resume_overhead_s + (end - base) / self.p_tps

    def note_served(self, ids, cap, resumed_from=0, evicted=()):
        """after REQ_BEGIN: P now holds ids[:cap] (the resumed slot's old key is rewritten in place, evicted keys are gone)"""
        chain = chain_hashes(ids[:cap], self.block, self.salt)
        for k in evicted:
            self.caps.pop(k, None)
        if resumed_from:  # the resumed slot was rewritten in place: its old prefix is gone
            self.caps.pop(key_at(chain, resumed_from, self.block), None)
        key = key_at(chain, cap, self.block)
        if key is not None:
            self.caps.pop(key, None)
            self.caps[key] = cap
            while len(self.caps) > self.n:
                self.caps.popitem(last=False)
