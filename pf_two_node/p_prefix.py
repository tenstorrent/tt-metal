"""P-side prefix cache: key / lookup / slot store / eviction (pure Python + numpy, no ttnn; CPU-testable).

Design: dsv4-logs/program/pf_bringup/PLAN_P_PREFIX_CACHE.md (pfpc, 2026-11-28). A resident P slot holds the served history rows [0, cap), the window ring + decoder carry at ``cap`` and the ids [0, cap)
of one earlier request. It is valid at exactly ONE position (its cap): a later request can resume from it iff its prompt starts with the stored ids and the exact-mode last chunk can start at or after
``cap`` (``last_start(end) >= cap``, resume_c [M pf2P]: bit-exact vs a cold run on the same chunk grid).

Key: chain hash over blocks of ``block`` (= D's cap_align, 512) tokens: ``h_j = H(h_{j-1}, ids[block*(j-1) : block*j])``; ``chain[j]`` covers ``ids[: block*(j+1)]``.
"""

import hashlib
import os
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


def plan_end_zc(n):
    """P_ZC (zero-conversion restore, D runs no tail): P computes the WHOLE prompt: end = cap = n (no 512 / 64 rounding)."""
    return int(n), int(n)


def chunk_plan(base, end, last_start, chunk=CHUNK, kind="resume"):
    """[(lo, hi, last)] of a request that starts at ``base`` (0 = cold, else resumed from a resident slot) and ends at ``end``: the chunks below ``last_start`` on the chunk grid starting at ``base``, then the exact last chunk.
    kind "cont": ONE chunk (base, end, True) (the decoder runs on it; requires end - base <= chunk)."""
    if kind == "same":
        return []
    if kind == "cont":
        return [(base, end, True)]
    return [(lo, min(lo + chunk, last_start), False) for lo in range(base, last_start, chunk)] + [(last_start, end, True)]


SMALL_MODES = ("off", "cont", "ckpt", "both")  # both: small deltas continue from the cap (cont, no recompute), divergences restart at a ring checkpoint (ckpt)


def resume_option(cap_e, ckpt_pos, end, ls, small, chunk, max_seq, cap=None, zc=False):
    """how a request ending at ``end`` (exact last chunk start ``ls``) can use a resident prefix of length ``cap_e`` (and an optional ring checkpoint at ``ckpt_pos``): -> (base, kind) | None.
    resume: cap_e <= ls (deployed v2 rule, bit-exact vs same grid [M resume_c]). cont (small deltas, needs device test T2): continue from cap_e with the decoder layers ON as ONE last chunk (the decoder rings at cap_e are valid:
    the previous last chunk wrote them); ckpt (fallback): restart at the checkpoint position p <= ls, recompute layers 0-19 over [p, ls) and the exact tail."""
    if cap is not None and cap_e == cap:
        return cap_e, "same"  # the prompt ends where the resident prefix ends: nothing to compute, the slot (rows + ring at cap) is the answer
    if zc and cap_e % 32:  # P_ZC: the slot's state ends at an arbitrary n; a chunk can only start on the 32 grid
        if os.environ.get("P_ZC_FLOOR32", "1") == "1" and cap_e >= 32:
            # pfrate 12-01 (P fixed cost: 220 of 234 2k-8k requests restarted at a ring checkpoint = recomputed the previous exact tail): continue / resume at floor32(cap_e).
            # Rows below it are final (causal); rows [floor32, cap_e) are recomputed with the same ids; the window rings hold [cap_e - 192, cap_e), which covers [floor32 - 128, floor32).
            cap_e = cap_e // 32 * 32
        else:
            return (ckpt_pos, "ckpt") if small in ("ckpt", "both") and 0 <= ckpt_pos <= ls else None
    if cap_e <= ls:
        return cap_e, "resume"
    if small in ("cont", "both") and end - cap_e <= chunk and cap_e + chunk <= max_seq:
        return cap_e, "cont"
    if small in ("ckpt", "both") and 0 <= ckpt_pos <= ls:
        return ckpt_pos, "ckpt"
    return None


@dataclass
class Entry:
    slot: int
    cap: int
    key: bytes
    ids: np.ndarray
    t: float
    pins: int = 0
    hits: int = 0
    ckpt_pos: int = -1  # position of the NEWEST stored ring checkpoint (layers 0-19 window rows [pos-128, pos), host), -1: none
    ckpt: object = None
    ckpts: dict = field(default_factory=dict)  # position -> host ring checkpoint (P_CKPT_MULTI: one per turn's last-chunk start + grid positions); ckpt_pos / ckpt mirror the newest

    def __post_init__(self):
        if self.ckpt_pos >= 0 and self.ckpt_pos not in self.ckpts:
            self.ckpts[self.ckpt_pos] = self.ckpt

    def set_ckpts(self, d):
        self.ckpts = dict(d)
        self.ckpt_pos = max(self.ckpts) if self.ckpts else -1
        self.ckpt = self.ckpts.get(self.ckpt_pos)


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
    kind: str = "cold"  # cold | xconv (copy the shared prefix [0, base) from a donor slot, then ckpt-style restart) | resume (base <= last_start: the established plan) | cont (continue from the cap, decoder on) | ckpt (reload the ring checkpoint at base, recompute)
    resumed_cap: int = 0  # cap of the resident entry this request rewrote in place (0: cold)
    keep: tuple = (-1, None)  # kind == same: the entry's checkpoint, carried over to the rewritten entry
    load_ckpt: object = None  # kind == ckpt | xconv: the host ring checkpoint to load at ``base``
    keep_ckpts: dict = field(default_factory=dict)  # checkpoints of the resumed / donor entry that stay valid for the rewritten entry
    donor_slot: int = -1  # kind == xconv: the slot whose rows [0, base) + ring checkpoint are copied into ``slot`` (the donor stays resident)
    lcp: tuple = (0, 0)  # (pfrate 12-01) a COLD request: (the longest prefix it shares with any resident entry, capped at LCP_PROBE; the largest checkpoint <= it that xconv could restart at) - what cross-conversation reuse left
    move: bool = False  # kind == move (P_SLOTS_SMALL two slot classes, pfrate 12-01): an xconv-style copy of the conversation's OWN entry from a slot too small for the grown prompt into a larger one; the donor is freed at commit


LCP_PROBE = int(os.environ.get("P_LCP_PROBE", "131072"))  # (cold-request probe length: bounded host cost, ~ entries x probe compares)


class ResidentStore:
    """K resident slots, one prefix each. Not thread safe by itself: the serve loop (one request at a time on the mesh) is the only writer."""

    def __init__(self, nslot, max_seq, block=BLOCK, chunk=CHUNK, salt=b"", clock=time.monotonic, enabled=True, small="off", allow_same=True, multi=False, xconv=False, grid_max=0, ckpt_max=64, xconv_min=CHUNK, evict_w=0.0, zc=False, slot_caps=None):
        self.evict_w = float(evict_w)  # 0 = LRU
        # (pfrate 12-01, P_SLOTS_SMALL: two slot classes) per-slot capacity in positions; default every slot max_seq. A request runs only in a slot it fits (fits()); a resident conversation whose
        # new prompt outgrows its slot MOVES (kind 'move': copy [0, base) + ring checkpoint into a larger slot, recompute from base, free the old slot)
        self.caps = [int(x) for x in slot_caps] if slot_caps is not None else [int(max_seq)] * int(nslot)
        assert len(self.caps) == int(nslot) and max(self.caps) == int(max_seq), (len(self.caps), nslot, max(self.caps), max_seq)
        self.cap_small = min(self.caps)
        self.zc = bool(zc)  # P_ZC: requests end at n exactly (plan_end_zc); entries hold caps that are not block multiples (keyed by the block floor + an exact ids compare)
        self.multi, self.xconv, self.grid_max, self.ckpt_max, self.xconv_min = bool(multi), bool(xconv), int(grid_max), int(ckpt_max), int(xconv_min)  # new levers (off): checkpoint per turn / cross-conversation prefix / grid checkpoints below grid_max
        self.allow_same = bool(allow_same)  # 'same' (prompt ends at the resident cap, zero compute) needs the snapshot read path of the nosync ack mode
        assert small in SMALL_MODES, small
        self.small = small  # delta < floor: off (cold), cont, ckpt
        self.enabled = bool(enabled)  # False: slots are still assigned LRU but nothing is ever resumed (v1 behaviour)
        self.n, self.max_seq, self.block, self.chunk, self.salt, self.clock = int(nslot), int(max_seq), int(block), int(chunk), salt, clock
        self.slots = [None] * self.n  # Entry | None (a slot being rewritten is None while pinned, see ``busy``)
        self.busy = set()  # slots with a request in flight (pinned, not registered)
        self.stats = OrderedDict(requests=0, resumed=0, cont=0, ckpt=0, same=0, xconv=0, move=0, cold=0, evictions=0, unservable=0, no_free_slot=0, floor=0, mismatch=0)

    def fits(self, slot, end):
        """can a request ending at ``end`` run in ``slot``: its exact last chunk (padded to ``chunk`` rows) and ``end`` inside the slot's capacity (the rule ``servable`` applies to max_seq)"""
        c = self.caps[slot]
        return end <= c and last_start_exact(end) + self.chunk <= c

    # ---- queries -----------------------------------------------------------------------------------------------------------------------
    def servable(self, n, align=0):
        """can a request of n tokens run at all (v2 rule: the last chunk must fit max_seq, a chunk <= ``chunk`` rows, end >= block)"""
        end, cap = plan_end_zc(n) if self.zc else plan_end(n, align)
        if end < (1 if self.zc else self.block):  # (pfrate 11-30, user: every prefill on P: the no-tail store serves any N >= 1 in one padded chunk; such an entry < block is never a resume point)
            return False, "too_short"
        ls = last_start_exact(end)
        if ls + self.chunk > self.max_seq or end - ls > self.chunk:
            return False, "over_max_seq"
        return True, ""

    @staticmethod
    def _lcp(ids, other):
        """length of the common prefix of two id arrays"""
        n = min(len(ids), len(other))
        if n == 0:
            return 0
        ne = np.flatnonzero(np.asarray(ids[:n]) != np.asarray(other[:n]))
        return int(ne[0]) if ne.size else n

    def lookup(self, ids, end, chain=None):
        """-> (slot, base, why_not, kind): the resident slot the request can resume from (longest usable prefix; ``base`` is the position the new request starts at). ``why_not`` names the reason when none qualifies.
        kind xconv (levers xconv): the prompt shares a prefix with an entry that is NOT its own conversation (the common divergence point is far below the entry's cap): restart at a checkpoint of the donor, which stays resident."""
        ids = np.asarray(ids)
        cap = int(end) if self.zc else snapshot_cap(end)
        ls = last_start_exact(end)
        chain = chain_hashes(ids[:end], self.block, self.salt) if chain is None else chain
        best, why = None, ""
        for e in self.slots if self.enabled else ():
            if e is None or e.cap <= 0 or (e.cap % self.block if not self.zc else e.cap < self.block):
                continue
            k = key_at(chain, e.cap // self.block * self.block if self.zc else e.cap, self.block) if e.cap <= cap else None
            if not self.fits(e.slot, end):  # (two slot classes: the prompt outgrew this slot -> its own entry can only be MOVED to a larger slot: copy [0, q) + the ring checkpoint at q, recompute [q, end))
                if k is not None and k == e.key and np.array_equal(ids[: e.cap], e.ids):
                    q_ = [q for q in e.ckpts if 0 < q <= min(ls, e.cap)]
                    if q_:
                        key_ = (max(q_), e.cap)
                        if best is None or key_ > best[3]:
                            best = (e, max(q_), "move", key_)
                    else:
                        why = why or "outgrown"
                continue
            if k is not None and k == e.key and np.array_equal(ids[: e.cap], e.ids):  # (the array_equal is the hash collision guard)
                if e.pins:  # a pinned base (seed) slot is never rewritten in place: only copied from
                    cand = [q for q in e.ckpts if q <= ls and q >= self.xconv_min]
                    if not (self.xconv and cand):
                        continue
                    key_ = (max(cand), e.cap)
                    if best is None or key_ > best[3]:
                        best = (e, max(cand), "xconv", key_)
                    continue
                opt = resume_option(e.cap, -1, end, ls, self.small, self.chunk, self.caps[e.slot], cap if self.allow_same else None, zc=self.zc)
                if opt is None and self.small in ("ckpt", "both"):
                    cand = [q for q in e.ckpts if q <= ls]
                    opt = (max(cand), "ckpt") if cand else None
                if opt is None:
                    why = "floor"  # the exact last chunk would start below the resident prefix (delta < ~3,072)
                    continue
            elif self.small in ("ckpt", "both") and e.ckpts:
                lcp = self._lcp(ids[:end], e.ids)
                cand = [q for q in e.ckpts if q <= min(lcp, ls)]
                if not cand:
                    why = why or "mismatch"
                    continue
                opt = (max(cand), "ckpt")
                if e.pins or lcp < e.cap - 3 * LAST_ROWS:  # diverged far below the cap: a DIFFERENT conversation's prefix (or a deep compaction): never rewrite that slot in place
                    if self.xconv and opt[0] >= self.xconv_min:
                        opt = (opt[0], "xconv")  # copy the shared prefix into another slot, the donor stays resident
                    else:
                        why = why or "mismatch"
                        continue
            else:
                why = why or "mismatch"
                continue
            key_ = (opt[0], e.cap)
            if best is None or key_ > best[3]:
                best = (e, opt[0], opt[1], key_)
        return (best[0].slot, best[1], "", best[2]) if best is not None else (None, 0, why, "cold")

    def peek(self, ids, n, align=0):
        """what ``begin`` would do, without side effects: -> (base, reason)"""
        ok, why = self.servable(n, align)
        if not ok:
            return 0, why
        end, _ = plan_end_zc(n) if self.zc else plan_end(n, align)
        slot, base, w, kind = self.lookup(ids, end)
        return base, (kind if base else (w or "cold"))

    # ---- a request ---------------------------------------------------------------------------------------------------------------------
    def begin(self, ids, n, align=0):
        """choose the slot for a request of n tokens (``ids`` = at least ids[:end]) and pin it. -> Decision | None (None: unservable, or every slot busy)"""
        ok, why = self.servable(n, align)
        self.stats["requests"] += 1
        if not ok:
            self.stats["unservable"] += 1
            return None
        end, cap = plan_end_zc(n) if self.zc else plan_end(n, align)
        ls = last_start_exact(end)
        slot, base, why, kind = self.lookup(ids, end)
        evicted = []
        load, rcap, keep, keep_ck, donor = None, 0, (-1, None), {}, -1
        if slot is not None:
            e = self.slots[slot]
            e.hits += 1
            self.stats["resumed"] += 1
            if kind in ("cont", "ckpt", "same", "xconv", "move"):
                self.stats[kind] += 1
            load, rcap = (e.ckpts.get(base) if kind in ("ckpt", "xconv", "move") else None), e.cap
            keep = (e.ckpt_pos, e.ckpt) if kind == "same" else keep
            keep_ck = {q: o for q, o in e.ckpts.items() if (q <= base if kind in ("ckpt", "xconv", "move") else True)}
            mode = "resume"
            if kind in ("xconv", "move"):  # xconv: the donor stays resident; move: the donor (the conversation's own, outgrown slot) is freed at commit. Either way: another slot + copy rows [0, base) + the ring checkpoint
                donor = slot
                self.busy.add(donor)
                slot = self._victim(end)
                if slot is None:  # no other slot to take: rewrite the donor in place (ckpt restart) unless it is a pinned base or too small
                    self.busy.discard(donor)
                    if self.slots[donor].pins or kind == "move" or not self.fits(donor, end):
                        self.stats["no_free_slot"] += 1
                        return None
                    slot, donor, kind = donor, -1, "ckpt"
                else:
                    if self.slots[slot] is not None:
                        evicted.append(self.slots[slot].key)
                        self.stats["evictions"] += 1
                    rcap = 0
        else:
            slot = self._victim(end)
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
            if LCP_PROBE > 0:  # what a cross-conversation restart could have saved (measurement for the xconv lever): the longest shared prefix with any resident entry and its best checkpoint
                ids_ = np.asarray(ids)[: min(end, LCP_PROBE)]
                best_l, best_q = 0, 0
                for e2 in self.slots:
                    if e2 is None:
                        continue
                    l2 = self._lcp(ids_, e2.ids[: len(ids_)])
                    q2 = max([q for q in e2.ckpts if q <= min(l2, ls)] or [0])
                    if (l2, q2) > (best_l, best_q):
                        best_l, best_q = l2, q2
                lcp_ = (best_l, best_q)
                if best_l:
                    self.stats["cold_shared_tokens"] = self.stats.get("cold_shared_tokens", 0) + best_l
                    self.stats["cold_shared_ckpt_tokens"] = self.stats.get("cold_shared_ckpt_tokens", 0) + best_q
        self.slots[slot] = None  # being overwritten: not matchable while in flight
        self.busy.add(slot)
        lcp_ = locals().get("lcp_", (0, 0))
        return Decision(slot, base, mode, end, cap, ls, chunk_plan(base, end, ls, self.chunk, kind if base and kind not in ("xconv", "move") else "resume"), evicted, why, kind if base else "cold", rcap, keep, load, keep_ck, donor, lcp_, kind == "move")

    def commit(self, d, ids, ckpt=None, ckpt_pos=None, extra=None):
        """the request's chunks are all dispatched: the slot now holds ids[:cap] (the device state is final in dispatch order). A resumed request rewrote its own slot (extension in place). A cold request that fell
        into another slot because of the floor leaves the older, shorter prefix of the conversation in its slot: it may still serve a later turn whose delta is large enough, and LRU evicts it first."""
        ids = np.asarray(ids)
        chain = chain_hashes(ids[: d.cap], self.block, self.salt)
        key = key_at(chain, d.cap // self.block * self.block if self.zc else d.cap, self.block)
        self.busy.discard(d.slot)
        if key is None:  # cap not a block multiple (align 0): not cacheable
            return None
        e = Entry(d.slot, d.cap, key, np.array(ids[: d.cap], dtype=np.uint32), self.clock())
        cks = dict(d.keep_ckpts) if self.multi or d.kind == "same" else {}
        if extra:  # grid checkpoints captured while the chunks ran
            cks.update(extra)
        if ckpt is not None:  # ring checkpoint taken before the request's last chunk (position d.last_start): the next small-delta turn restarts there
            cks[d.last_start if ckpt_pos is None else int(ckpt_pos)] = ckpt  # the position the last chunk really started at (P_PLAN=tailfit moves it below last_start)
        if len(cks) > self.ckpt_max:  # keep the grid region and the newest ones
            keep_pos = set(q for q in cks if q <= self.grid_max)
            rest = sorted((q for q in cks if q not in keep_pos), reverse=True)[: max(0, self.ckpt_max - len(keep_pos))]
            cks = {q: cks[q] for q in sorted(keep_pos | set(rest))}
        e.set_ckpts(cks)
        if d.donor_slot >= 0:
            self.busy.discard(d.donor_slot)
            if d.move:  # the conversation now lives in the larger slot: the outgrown one is free (its rows are simply overwritten later)
                self.slots[d.donor_slot] = None
        self.slots[d.slot] = e
        return self.slots[d.slot]

    def find_ckpt(self, ids, lo):
        """a resident ring checkpoint at position ``lo`` whose entry's ids[:lo] equal this request's ids[:lo] (the window rows [lo-128, lo) depend on the tokens before lo only, so the host ring is identical): reuse it instead of
        syncing the device and reading 20 layers' rings (P_GRID_REUSE; measured +150 ms per chunk for the grid positions). None when no resident entry shares the prefix."""
        ids = np.asarray(ids)
        for e in self.slots:
            if e is None:
                continue
            ck = e.ckpts.get(lo)
            if ck is not None and len(e.ids) >= lo and len(ids) >= lo and np.array_equal(e.ids[:lo], ids[:lo]):
                return ck
        return None

    def flush(self):
        """drop every resident conversation that is not in flight (pf2X 11-30 drain rule, from pf_m b2fd5be8fb1fe052), keeping pinned seed bases (P_SEED_IDS):
        the slots become empty (cold for the next request); the device rows are simply overwritten later. -> number of slots emptied."""
        n = 0
        for i in range(self.n):
            e = self.slots[i]
            if e is not None and i not in self.busy and not getattr(e, "pins", 0):
                self.slots[i] = None
                n += 1
        self.stats["flushed"] = self.stats.get("flushed", 0) + n
        return n

    def resident(self):
        return sum(1 for x in self.slots if x is not None)

    def abort(self, d):
        """the request failed before its state was final: the slot's contents are undefined"""
        self.busy.discard(d.slot)
        if d.donor_slot >= 0:
            self.busy.discard(d.donor_slot)
        self.slots[d.slot] = None

    # ---- eviction ----------------------------------------------------------------------------------------------------------------------
    def _victim(self, end=None):
        """a slot for a request ending at ``end`` (None: any): among the slots it fits, a free one, else the least recently used one not in flight (None if none).
        Two slot classes (P_SLOTS_SMALL): a request that fits a small slot takes a free small slot, else a free large one, else evicts among the small ones, else a large one;
        a request that needs a large slot only ever takes a large one. One class: the old rule."""
        ok = [i for i in range(self.n) if end is None or self.fits(i, end)]
        groups = [[i for i in ok if self.caps[i] == self.cap_small], [i for i in ok if self.caps[i] != self.cap_small]] if self.cap_small != self.max_seq else [ok]
        for g in groups:  # a free slot first (small class first): using an empty slot never costs a resident prefix
            free = [i for i in g if self.slots[i] is None and i not in self.busy]
            if free:
                return free[0]
        for g in groups:
            cand = [i for i in g if i not in self.busy and self.slots[i] is not None and not self.slots[i].pins]
            if cand:
                if self.evict_w:  # cost-aware: a slot that is expensive to rebuild (large cap) is kept longer: victim = oldest after adding evict_w time units per million cached tokens
                    return min(cand, key=lambda i: self.slots[i].t + self.evict_w * self.slots[i].cap / 1e6)
                return min(cand, key=lambda i: self.slots[i].t)
        return None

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
    """D-side mirror of P's store for routing: same K, LRU and small-delta mode, updated from REQ_BEGIN (``resumed_cap``, ``evicted``). Exact while P has one D client and runs the same policy; ``reset`` on a new P epoch."""

    def __init__(self, nslot, max_seq, block=BLOCK, salt=b"", p_tps=48000.0, resume_overhead_s=0.12, small="off", chunk=CHUNK):
        self.n, self.max_seq, self.block, self.salt, self.small, self.chunk = int(nslot), int(max_seq), int(block), salt, small, int(chunk)
        self.p_tps, self.resume_overhead_s = p_tps, resume_overhead_s
        self.caps = OrderedDict()  # key -> (cap, ckpt_pos), LRU order (oldest first)
        self.epoch = None

    def reset(self, epoch):
        if epoch != self.epoch:
            self.caps.clear()
            self.epoch = epoch

    def predict(self, ids, n, align=0):
        """-> (base, p_seconds): the start position P would use (0 = cold) and the P compute time the router should charge"""
        end, cap = plan_end_zc(n) if getattr(self, "zc", False) else plan_end(n, align)
        chain = chain_hashes(ids[:end], self.block, self.salt)
        ls = last_start_exact(end)
        best = None
        for k, (c, cp) in self.caps.items():
            if c <= cap and key_at(chain, c, self.block) == k:
                opt = resume_option(c, cp, end, ls, self.small, self.chunk, self.max_seq, cap)
                if opt is not None and (best is None or (c, opt[0]) > best[0]):
                    best = ((c, opt[0]), opt[0])
        base = best[1] if best else 0
        return base, self.p_seconds(end, base)

    def p_seconds(self, end, base):
        return end / self.p_tps if not base else self.resume_overhead_s + (end - base) / self.p_tps

    def note_served(self, ids, cap, resumed_cap=0, evicted=()):
        """after REQ_BEGIN: P now holds ids[:cap] (the resumed entry was rewritten in place, evicted keys are gone)"""
        chain = chain_hashes(ids[:cap], self.block, self.salt)
        for k in evicted:
            self.caps.pop(k, None)
        if resumed_cap:
            self.caps.pop(key_at(chain, resumed_cap, self.block), None)
        key = key_at(chain, cap, self.block)
        if key is not None:
            self.caps.pop(key, None)
            self.caps[key] = (cap, last_start_exact(cap) if self.small == "ckpt" else -1)
            while len(self.caps) > self.n:
                self.caps.popitem(last=False)
