# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of Strata S4-1 (vllm_rows RESIDENT_ANSWER_CACHE): a finished request leaves a prefix-cache entry
through its answer — its state snapshotted as it crossed each boundary (plain launches; inside a verify's commit for a
spec user: the row that holds it), the KV read from the pool at the finish past the entry its KV came from — and the
next turn, whose prompt carries the answer, restores through it.

The fakes (test_vllm_rows_fake's FakeModel; a fake PP with load_prefix / run_from; test_adaptive_fake's spec build with
the verify rows' ring / slot bookkeeping) hold each slot's consumed tokens as its "state": a boundary state taken a step
early or late, an entry whose KV is not its tokens', a restore into the wrong blocks, all fail their checks. Small
blocks (16 tokens) keep the sequences short."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm_tt_plugin.spec_decode")

import qwen36_resident.tests.test_adaptive_fake as AF
import qwen36_resident.tests.test_vllm_rows_fake as F
from qwen36_resident import vllm_adaptive as A
from qwen36_resident import vllm_rows as VR
from qwen36_resident.prefix_cache import PrefixCache
from qwen36_resident.vllm_rows import BLOCK, CHUNK_UNIT

BLK = 16  # (the prefix cache's / answer cache's block in these tests)
V = F.V


class AnswerModel(F.FakeModel):
    """FakeModel + snapshot_state / entry_from"""

    entries = 0

    def snapshot_state(self, s):
        h = self.hist[s]
        assert h is not None and self.conv_ok[s], f"state snapshot of slot {s} without a state"
        return dict(hist=list(h), kv=None, n_tokens=len(h), device=True)

    def entry_from(self, state_host, table, n_tokens, parent=None):
        assert state_host["host"], "entry from a host state"
        h = list(state_host["hist"])
        assert len(h) == n_tokens, f"the boundary state consumed {len(h)} tokens, the entry is at {n_tokens}"
        kv, start = [], 0
        if parent is not None and 0 < parent["n_tokens"] <= n_tokens:
            pn = parent["n_tokens"]
            assert list(parent["hist"]) == h[:pn], "the parent entry is not a prefix of the state"
            kv, start = list(parent["kv"]), pn
            self.parent_tokens = getattr(self, "parent_tokens", 0) + pn
        owners = set()
        for q in range(start, n_tokens):
            got = self.pool.get((table[q // BLOCK], q % BLOCK))
            assert got is not None and got[1] == h[q], f"KV at {q} through the entry's table is {got}, want {h[q]}"
            owners.add(got[0])
            kv.append(h[q])
        assert len(owners) <= 1, f"the entry's KV pages belong to several slots {owners}"
        AnswerModel.entries += 1
        self.read_tokens = getattr(self, "read_tokens", 0) + n_tokens - start
        return dict(hist=h, kv=kv, n_tokens=n_tokens, host=True)


class PrefixPP(F.FakePP):
    """FakePP + PPPrefill.load_prefix / run_from (a prefix-cache hit resumes the pipeline from the slot's restored
    state); a handoff may come at any length (a boundary on the way)"""

    prefix_hist = True  # (PPPrefill: load_prefix takes the restored snapshot's conv history row)

    def load_prefix(self, model, h, slot=None, block_table=None, hist=None):
        m = self.model
        if hist is not None:  # (다-3: the snapshot just restored into the slot — its history is the slot's)
            assert list(hist) == list(m.hist[slot]), f"load_prefix: the given history is not slot {slot}'s"
            self.hists_given = getattr(self, "hists_given", 0) + 1
        hist = m.hist[slot]
        assert hist is not None and len(hist) == h, f"load_prefix({h}) but slot {slot} consumed {len(hist or [])}"
        for q in range(h):
            got = m.pool.get((block_table[q // BLOCK], q % BLOCK))
            assert got == (slot, hist[q]), f"load_prefix: KV at {q} is {got}, want {(slot, hist[q])}"
        self.ids, self.done, self.chunk, self.prompt_spans = list(hist), False, None, 0

    def run_from(self, ids, h, chunk=None, drain=True):
        ids = [int(t) for t in ids]
        assert len(self.ids) == h and ids[:h] == self.ids, "run_from past a prefix the pipeline does not hold"
        self.ids, self.chunk, self.done = ids, chunk, drain

    def handoff(self, model, n_tokens, block_table=None, slot=None, from_tokens=0):
        assert self.done and len(self.ids) == n_tokens, (self.done, len(self.ids), n_tokens)
        assert isinstance(model, F.Contract) and model._obj is self.model, "handoff into another model"
        m = self.model
        m.hist[slot], m.conv_ok[slot] = list(self.ids), True
        m.tables[slot] = list(block_table)
        F.handoff_kv(m, self.ids, n_tokens, block_table, slot, from_tokens)
        self.skipped = getattr(self, "skipped", 0) + min(from_tokens, n_tokens)
        self.handoffs.append((n_tokens, self.chunk, self.prompt_spans))


class RingSpec(AF.FakeSpec):
    """the fake spec session with the verify rows' (ring, slot) bookkeeping of ResidentDFlashRows / SpecRowsSession
    (start: ring 1, slot 0; a verify after a commit of a: ring + 1 + a, slot + a) and the KV its commits write to the
    pool (the spec build shares the plain build's pool)"""

    def __init__(self, ae):
        super().__init__()
        U = A.SPEC_USERS
        self.ae, self.last, self.committed, self.base = ae, [None] * U, [1] * U, [None] * U

    def start_many(self, items, prefilled=()):
        out = super().start_many(items, prefilled)
        for u, _, _ in items:
            self.ae.spec.ring[u], self.ae.spec.slot[u], self.last[u] = 1, 0, None
        return out

    def verify(self, tokens, positions, active):
        e = self.ae.spec
        for u, a in enumerate(active):
            if a and not self.started[u]:
                acc = self.committed[u] - 1
                e.ring[u], e.slot[u] = e.ring[u] + 1 + acc, (e.slot[u] + acc) % 4
        g = super().verify(tokens, positions, active)
        for u, a in enumerate(active):
            if a:
                self.last[u], self.base[u] = int(positions[u]), list(self.seq[u])
        return g

    def propose(self, anchors, positions, accepted, active):
        for u, a in enumerate(active):
            if a and not self.started[u] and self.pending[u] is not None:
                c = int(accepted[u])
                self.committed[u] = c
                j, table, pool = self.ae.owner[u], self.ae.spec_tables[u], self.ae._pf.pool
                n = len(self.seq[u])
                for k, t in enumerate(self.pending[u][:c]):
                    pool[(table[(n + k) // BLOCK], (n + k) % BLOCK)] = (j, int(t))
        return super().propose(anchors, positions, accepted, active)


class RingSpecModel(AF.FakeSpecModel):
    def __init__(self, spec, e):
        super().__init__(spec)
        self.e, self.snaps = e, []

    def vrows_snapshot(self, u, ring, slot):
        s, e = self.spec, self.e
        if s.started[u]:
            assert (ring, slot) == (e.ring[u], e.slot[u]), ((ring, slot), (e.ring[u], e.slot[u]))
            hist = list(s.seq[u])
        else:
            j = ring - e.ring[u] - 1
            assert 0 <= j < 4 and slot == (e.slot[u] + j) % 4, (u, ring, slot, e.ring[u], e.slot[u])
            hist = s.base[u] + [int(t) for t in s.pending[u][: j + 1]]
        self.snaps.append((u, len(hist)))
        return dict(hist=hist, kv=None, n_tokens=len(hist), device=True)


def make(monkeypatch, spec=False):
    monkeypatch.setattr(VR, "ANSWER_BLOCK", BLK)
    monkeypatch.setattr(A, "ANSWER_BLOCK", BLK)
    monkeypatch.setattr(VR, "PREFIX_CACHE_STEP", 0)
    m, pf0 = AF.make(monkeypatch)
    pf = AnswerModel(AF.B, sample=True)
    pf.launch_rows = AF.B
    pf.row_order = lambda: list(range(AF.B))
    pp = PrefixPP(CHUNK_UNIT, pf)
    view = F.Contract(pf, F.SWAP_API + ("launch_rows", "snapshot_state", "entry_from"))
    pp_view = F.Contract(pp, F.PP_API + ("load_prefix", "run_from", "prefix_hist"))
    m.ae = AF.FakeAE(pf, view, pp)
    m.ae.owner, m.ae.R = {}, 4
    if spec:
        e = m.ae.spec
        e.ring, e.slot = [0] * A.SPEC_USERS, [0] * A.SPEC_USERS
        m.ae.sess = RingSpec(m.ae)
        e.m = RingSpecModel(m.ae.sess, e)
        old = m.ae.move_to_spec

        def move_to_spec(j, u, table, tokens):
            old(j, u, table, tokens)
            e.ring[u], e.slot[u], m.ae.owner[u] = 0, 0, j
            m.ae.spec_tables[u] = list(table)

        m.ae.move_to_spec = move_to_spec
    m.sess = m.ae.sess
    m.ae.plain_tables = m.tables
    m.engine = A._PlainRowsEngine(view, pp_view, torch.eye(V), V, V, AF.B, CHUNK_UNIT, None)
    m.engine.prefix_cache = PrefixCache(1 << 40, block=BLK)
    m.engine.answer = True
    return m, pf


def _turn(run, row, prompt, steps, plain=False):
    run.arrive([row], [prompt])
    if plain:  # (an idle server's prefill sets SPEC: plain users only from here, PLAIN_HOLD keeps it)
        run.m.mode = "PLAIN"
    for _ in range(steps):
        run.step()
    run.check()
    return list(run.req[row]["tokens"])


def test_plain_answer_entry(monkeypatch):
    """plain launches: boundary states at 48 and 64 as the answer decodes; the finish's entry at 64 takes the prompt's
    entry (32) KV pieces and reads only 32 .. 64 from the pool; the next turn hits 64 and decodes the greedy chain"""
    m, pf = make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    toks = _turn(run, 0, prompt, 30, plain=True)
    assert not m.spec_of
    eng, pc = m.engine, m.engine.prefix_cache
    assert pc.peek(prompt + [0]) == 32, "the prompt's boundary stored at its prefill"
    assert eng.cross[m.slots.res_of[0]][0] == 64 and eng.answer_stats["crossings"] == 2, eng.answer_stats
    run.finish(0)
    assert eng.answer_stats["entries"] == 1 and pf.read_tokens == 32 and pf.parent_tokens == 32, eng.answer_stats
    assert not eng.cross and not eng.entry_of
    # the next turn: the answer carried back + a question
    turn2 = toks[:-1] + [(5 * i + 1) % V for i in range(9)]
    restores = pf.restores
    _turn(run, 0, turn2, 6, plain=True)
    assert pf.restores == restores + 1 and pc.stats["hit_tokens"] >= 64, pc.stats
    r = m.slots.res_of[0]
    assert eng.entry_of[r][0] == 64, "the slot's KV is the answer entry's below 64 (the next finish's parent)"


@pytest.mark.parametrize("prompt_len", [40, 47], ids=["boundary-in-a-commit", "near-the-prompt"])
def test_spec_answer_entry(monkeypatch, prompt_len):
    """spec users: a boundary inside a verify's commit is snapshotted from the row that holds it (the fake checks the
    row's (ring, slot) and that its state consumed exactly the boundary's tokens), the entry and the next turn's hit
    as for plain users"""
    m, pf = make(monkeypatch, spec=True)
    monkeypatch.setattr(A, "PAY_MIN", 10**6)
    rings = []
    m.ae.spec.ring_part = lambda u, hb: rings.append((u, hb)) or dict(s0=max(0, hb - 2048) // 64 * 64, hb=hb, ring=[])
    run = AF.Runner(m)
    prompt = [(11 * i + 5) % V for i in range(prompt_len)]
    toks = _turn(run, 0, prompt, 24)
    r = m.slots.res_of[0]
    assert r in m.spec_of, "promoted into the spec build"
    eng = m.engine
    snaps = m.ae.spec.m.snaps
    assert snaps and all(n % BLK == 0 for _, n in snaps), snaps
    B = eng.cross[r][0]
    assert B == (len(toks) - 2) // BLK * BLK or B == (len(toks) - 1) // BLK * BLK, (B, len(toks))
    run.finish(0)
    assert eng.answer_stats["entries"] == 1, eng.answer_stats
    # (S4-1b: a boundary crossed at a propose keeps the drafter ring read after that propose's extension)
    assert rings and rings[-1][1] == B, (rings, B)
    _, entry = eng.prefix_cache.lookup(toks[: B + 1])
    assert [p["hb"] for p in entry["taps"]] == [B], entry.get("taps")
    turn2 = toks[:-1] + [(3 * i + 2) % V for i in range(7)]
    restores = pf.restores
    _turn(run, 0, turn2, 8)
    assert pf.restores == restores + 1 and eng.prefix_cache.stats["hit_tokens"] >= B, eng.prefix_cache.stats


def test_no_entry_on_preemption_or_without_a_boundary(monkeypatch):
    """a preempted request leaves no answer entry (its swap store entry restores it); an answer that crossed no
    boundary past the prompt's entry leaves none either"""
    m, pf = make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    run = AF.Runner(m)
    toks = _turn(run, 0, [(7 * i + 3) % V for i in range(40)], 30, plain=True)
    run.req.pop(0)
    m.preempt_request(0, token_ids=toks)
    assert m.engine.answer_stats["entries"] == 0 and not m.engine.cross
    _turn(run, 0, [(2 * i + 9) % V for i in range(35)], 5, plain=True)  # (35 .. 40: no boundary past 32)
    run.finish(0)
    assert m.engine.answer_stats["entries"] == 0


def test_no_boundary_states_past_the_live_limit(monkeypatch):
    """past RESIDENT_ANSWER_MAX_LIVE live users no boundary state is taken (their cost at 32 users), so no entry"""
    m, pf = make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    monkeypatch.setattr(VR, "ANSWER_MAX_LIVE", 0)
    run = AF.Runner(m)
    _turn(run, 0, [(7 * i + 3) % V for i in range(40)], 30, plain=True)
    assert m.engine.answer_stats["crossings"] == 0 and not m.engine.cross
    run.finish(0)
    assert m.engine.answer_stats["entries"] == 0


@pytest.mark.parametrize("while_spec", [False, True], ids=["plain-user", "spec-user"])
def test_host_share_swap_and_next_entry(monkeypatch, while_spec):
    """Strata (나), RESIDENT_HOST_SHARE: a preempted user's swap entry takes the KV of the prefix entry its slot holds
    (32: the fake checks the pool still agrees with it) and reads only the positions past it; the replay restores the
    swap entry, which becomes the slot's parent; the next turn's entry past its hit takes the hit's KV — the tokens
    stay the reference's throughout"""
    from qwen36_resident.prefix_cache import SwapStore

    m, pf = make(monkeypatch, spec=while_spec)
    monkeypatch.setattr(VR, "HOST_SHARE", True)
    if while_spec:
        monkeypatch.setattr(A, "PAY_MIN", 10**6)
        m.ae.spec.ring_part = lambda u, hb: dict(s0=max(0, hb - 2048) // 64 * 64, hb=hb, ring=[])
    else:
        monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    eng = m.engine
    eng.answer = False  # (only the prompts' entries and the swap's)
    sw = eng.swap = SwapStore(1 << 40)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    run.arrive([0], [prompt])
    if not while_spec:
        m.mode = "PLAIN"
    for _ in range(10):
        run.step()
    r = m.slots.res_of[0]
    assert (r in m.spec_of) is while_spec and eng.entry_of[r][0] == 32, (m.spec_of, eng.entry_of)
    tokens = list(run.req[0]["tokens"])
    run.req.pop(0)
    par, read = getattr(pf, "snap_parent_tokens", 0), getattr(pf, "snap_read_tokens", 0)
    m.preempt_request(0, token_ids=tokens)
    assert sw.stats["inserts"] == 1, sw.stats
    q = len(next(iter(sw._entries.values()))[0])
    assert q > 32 and pf.snap_parent_tokens - par == 32 and pf.snap_read_tokens - read == q - 32, (q, pf.__dict__)
    lg = m.prefill_forward(torch.tensor([tokens]), torch.tensor([run.table(0)]), None, [len(tokens)], empty_slots=[0])
    assert sw.stats["hits"] == 1, sw.stats
    r = m.slots.res_of[0]
    assert eng.entry_of[r][0] == q, "the restored swap entry is the slot's parent"
    run.req[0] = dict(prompt=list(tokens), tokens=tokens + [int(lg[0, 0].argmax())], drafts=[], acc=1)
    for _ in range(4):
        run.step()
    run.req[0]["prompt"] = list(prompt)  # (the reference from the original prompt)
    run.check()
    toks = list(run.req[0]["tokens"])
    run.finish(0)
    # the next turn: a hit at 32 (the prompt's entry), its new boundary stored on the hit's KV
    turn2 = toks[:-1] + [(5 * i + 1) % V for i in range(9)]
    par = pf.snap_parent_tokens
    _turn(run, 0, turn2, 4, plain=not while_spec)
    H2 = (len(turn2) - 1) // BLK * BLK
    assert H2 > 32 and eng.prefix_cache.peek(turn2 + [0]) == H2, (H2, eng.prefix_cache.peek(turn2 + [0]))
    assert pf.snap_parent_tokens - par == 32, "the new entry took the hit's KV pieces"


def test_host_tier_wiring(monkeypatch):
    """RESIDENT_HOST_GB: the engine puts its prefix cache and swap store under one HostTier (prefix entries given up
    first), each store's budget the tier's (their own GB only turn them on: 1.5 GB here, past and below theirs)"""
    monkeypatch.setattr(VR, "PREFIX_CACHE_GB", 2.0)
    monkeypatch.setattr(VR, "SWAP_GB", 3.0)
    monkeypatch.setattr(VR, "HOST_GB", 1.5)
    m, pf = make(monkeypatch)
    eng = A._PlainRowsEngine(m.engine.model, m.engine.pp, torch.eye(V), V, V, AF.B, CHUNK_UNIT, None)
    t = eng.tier
    assert t is not None and t.stores == [eng.prefix_cache, eng.swap]
    assert eng.prefix_cache.budget == eng.swap.budget == t.budget == int(1.5e9)
    monkeypatch.setattr(VR, "HOST_GB", 4.0)  # (past both stores' own GB: the tier's still)
    eng = A._PlainRowsEngine(m.engine.model, m.engine.pp, torch.eye(V), V, V, AF.B, CHUNK_UNIT, None)
    assert eng.prefix_cache.budget == eng.swap.budget == eng.tier.budget == int(4e9)
    assert eng.tier_line().startswith("host tier: total 0.0 / "), eng.tier_line()


def test_host_tier_reserve_before_build(monkeypatch):
    """RESIDENT_HOST_GB: room for an entry is made before its snapshot is built (the model's snapshot_nbytes): whenever
    a slot's state is snapshotted the tier already holds the entry's bytes within its budget; an entry larger than the
    budget is not built at all"""
    from qwen36_resident.prefix_cache import HostTier

    m, pf = make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    eng = m.engine
    eng.answer = False  # (the prompts' entries only)
    nb = VR._host_bytes(dict(hist=[1], kv=[1], n_tokens=1, host=True))  # (a fake entry's bytes: 1 a part)
    size = [nb]
    pf.snapshot_nbytes = lambda n_tokens=0, parent=None: size[0]
    eng.model = F.Contract(pf, F.SWAP_API + ("launch_rows", "snapshot_state", "entry_from", "snapshot_nbytes"))
    tier = eng.tier = HostTier(2 * nb + 1)
    tier.attach(eng.prefix_cache)
    eng.prefix_cache.budget = tier.budget
    seen, snap = [], pf.snapshot_slot

    def checked(*a, **k):
        seen.append(tier.bytes)
        assert tier.bytes + nb <= tier.budget, f"snapshot with {tier.bytes} of {tier.budget} bytes held"
        return snap(*a, **k)

    pf.snapshot_slot = checked
    run = AF.Runner(m)
    for i in range(4):  # (four distinct prompts, each storing its boundary 32: the tier holds two)
        _turn(run, i, [(7 * j + 3 + 5 * i) % V for j in range(40)], 3, plain=True)
    assert len(seen) == 4 and len(eng.prefix_cache) == 2 and tier.bytes == 2 * nb, (seen, tier.bytes)
    assert tier.stats["evictions"] + eng.prefix_cache.stats["evictions"] == 2
    size[0] = tier.budget + 1  # (an entry past the budget: refused before its snapshot, the entries kept)
    _turn(run, 4, [(11 * j + 1) % V for j in range(40)], 3, plain=True)
    assert len(seen) == 4 and len(eng.prefix_cache) == 2, seen
