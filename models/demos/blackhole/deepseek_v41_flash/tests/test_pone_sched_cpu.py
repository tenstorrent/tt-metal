# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): the P-only prefill driver (tt/pone_driver.py) and the request lifecycle around it (relpf/pone/PLAN.md Ph5, I2-I4).

* chunk plan: legal sizes only, a short suffix uses the smallest size that fits;
* PLifecycle: every legal transition, every illegal one raises;
* PPrefill.run: a non-final step returns with its chunks in flight (no read), a final step syncs and reads the first token, the in-flight bound, at most one P chunk per step;
* abort in every state: the host plan goes, pages + the APC binding go back (refcounts to 0 on the REAL block index, tt/apc_paged.BlockIndex), committed blocks stay published;
* preempt / resume: the request resumes from its own published blocks and starts a new life at the hit;
* a seeded lifecycle fuzz over the real block index (arrivals, reservations, pieces, preempts, aborts, finishes) with the index's own invariant check after every event;
* the adapter hook (pone_driver.prefill_forward) on a fake adapter: request-id continuations, the tracker's parked positions, release_request -> abort.

Run: python -m pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_pone_sched_cpu.py (torch + numpy, no ttnn).
"""

import random
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS

C = 5120
SIZES = (1024, 2048, 3072, 4096, 5120)


def _cap(**kw):
    base = dict(step_tokens=C, sizes=SIZES, step_users=1, inflight=2)
    base.update(kw)
    return PD.PCapacity(**base)


# ---- chunk plan / capabilities ---------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "start,end,want",
    [
        (0, 5120, [(0, 5120, 5120)]),
        (0, 300, [(0, 300, 1024)]),  # a short suffix: the smallest size that fits
        (4096, 4196, [(4096, 4196, 1024)]),
        (512, 2600, [(512, 2600, 3072)]),  # (2088 tokens: 2560 is not legal, 3072 is)
        (0, 12000, [(0, 5120, 5120), (5120, 10240, 5120), (10240, 12000, 2048)]),
    ],
)
def test_plan_chunks(start, end, want):
    assert [tuple(c) for c in PD.plan_chunks(start, end, SIZES)] == want


class _FakeRouterConfig:
    max_packet_payload_size_bytes = 0


def _fake_ttnn(monkeypatch):
    """a stand-in ttnn module for fabric_capability (the CPU tests never import ttnn)"""
    import sys

    fake = SimpleNamespace(_ttnn=SimpleNamespace(fabric=SimpleNamespace(FabricRouterConfig=_FakeRouterConfig)))
    monkeypatch.setitem(sys.modules, "ttnn", fake)


def test_fabric_capability(monkeypatch):
    _fake_ttnn(monkeypatch)
    monkeypatch.delenv("BRINGUP_FABRIC_PAYLOAD", raising=False)
    rc = PD.fabric_capability()["fabric_config"]["router_config"]
    assert rc.max_packet_payload_size_bytes == 5184
    monkeypatch.setenv("BRINGUP_FABRIC_PAYLOAD", "5152")
    assert PD.fabric_capability()["fabric_config"]["router_config"].max_packet_payload_size_bytes == 5152
    monkeypatch.setenv("BRINGUP_FABRIC_PAYLOAD", "4096")
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test with --noconftest
        PD.fabric_capability()
    monkeypatch.setenv("DSV41_PONE_FABRIC", "0")
    assert PD.fabric_capability() == {}


def test_legal_sizes_and_capabilities(monkeypatch):
    _fake_ttnn(monkeypatch)
    monkeypatch.delenv("BRINGUP_FABRIC_PAYLOAD", raising=False)
    assert PD.legal_sizes(5120) == SIZES
    monkeypatch.setenv("DSV41_PONE_SIZES", "2048,5120")
    assert PD.legal_sizes(5120) == (2048, 5120)
    monkeypatch.setenv("DSV41_PONE_SIZES", "2560,5120")
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test with --noconftest
        PD.legal_sizes(5120)
    monkeypatch.delenv("DSV41_PONE_SIZES")
    caps = PD.plugin_capabilities(512, _cap())
    assert caps["prefill_step_tokens"] == C and caps["prefill_step_requests"] == 1 and caps["max_partial_prefills"] == 0
    assert caps["prefill_request_ids"] and caps["prefill_lookahead"] and caps["prefill_first_step_tokens"] == 0
    assert caps["fabric_config"]["router_config"].max_packet_payload_size_bytes == 5184
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test with --noconftest
        PD.plugin_capabilities(512, _cap(step_tokens=4864, sizes=(4864,)))


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("DSV41_PONE", raising=False)
    assert not PD.enabled()
    assert PD.build(SimpleNamespace(m=SimpleNamespace())) is None


def test_build_forces_protect_partial_off(monkeypatch):
    """DSV41_PROTECT_PARTIAL caps the free users of a row at rel7's prefill slots (APC hit reservations): P mode turns it and its live file off"""
    from models.demos.blackhole.deepseek_v41_flash.tt.prefill_waves import protect_partial_on

    monkeypatch.setenv("DSV41_PONE", "1")
    monkeypatch.setenv("DSV41_PROTECT_PARTIAL", "1")
    monkeypatch.setenv("DSV41_PROTECT_PARTIAL_FILE", "/nonexistent/protect")
    pp = PD.build(SimpleNamespace(m=SimpleNamespace()))
    assert isinstance(pp.backend, PD.NoBackend) and not protect_partial_on()
    assert pp.capacity().step_users == 1 and pp.capacity().inflight == 2 and pp.capacity().step_tokens == C


# ---- lifecycle --------------------------------------------------------------------------------------------------------------------------------------------------------


def test_lifecycle_legal_path_and_illegal_transitions():
    lc = PD.PLifecycle()
    lc.bind(3, "r", 0, 9000)
    assert lc.state(3) == PD.BOUND and lc.position(3) == 0 and lc.user_of("r") == 3
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.bind(3, "x", 0, 10)  # double bind
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.enqueue(3, 512, 5120, False)  # does not start at the user's position
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.enqueue(3, 0, 9000, False)  # ends the sequence but not final
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.decoding(3)  # no final piece yet
    lc.enqueue(3, 0, 5120, False)
    assert lc.state(3) == PD.PREFILL and lc.position(3) == 5120
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.enqueue(3, 5120, 8000, True)  # final before the end
    lc.enqueue(3, 5120, 9000, True)
    assert lc.state(3) == PD.FINAL
    lc.decoding(3)
    assert lc.state(3) == PD.DECODE and lc.position(3) is None
    lc.check()
    assert lc.abort(3) == PD.DECODE and lc.state(3) == PD.FREE and lc.user_of("r") is None
    assert lc.abort(3) == PD.FREE  # idempotent
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.bind(4, "y", 100, 100)  # start outside the sequence


# ---- the driver on a fake backend -------------------------------------------------------------------------------------------------------------------------------------


class FakeBackend:
    """records the device calls; ``inflight`` = chunks enqueued and not waited for (a sync clears them)"""

    def __init__(self):
        self.calls, self.inflight, self.max_inflight, self.ev = [], set(), 0, 0

    def begin(self, user, rid, start, total, nocommit):
        self.calls.append(("begin", user, rid, start, total))

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        self.ev += 1
        self.inflight.add(self.ev)
        self.max_inflight = max(self.max_inflight, len(self.inflight))
        self.calls.append(("chunk", user, lo, hi, size, final))
        return self.ev

    def wait(self, ev):
        self.inflight.discard(ev)
        self.calls.append(("wait", ev))

    def first(self, users, want_logits):
        self.inflight.clear()
        self.calls.append(("first", tuple(users)))
        return {u: (100 + u, torch.ones(4) if want_logits else None) for u in users}

    def drop(self, user):
        self.calls.append(("drop", user))

    def kinds(self):
        return [c[0] for c in self.calls]


def _tok(n, seed=0):
    return torch.arange(seed, seed + n, dtype=torch.long) % 1000 + 5


def test_non_final_step_returns_in_flight_and_final_step_syncs():
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap())
    t = _tok(12000)
    out = pp.run([(2, t, 0, 5120)], {2: 12000}, {2: False}, {2: "a"})
    assert out == {2: (0, None)} and "first" not in be.kinds() and be.inflight  # (no read: the chunk is in flight)
    out = pp.run([(2, t, 5120, 10240)], {2: 12000}, {2: False}, {2: "a"})
    assert out == {2: (0, None)} and pp.stats["early_returns"] == 2
    out = pp.run([(2, t, 10240, 12000)], {2: 12000}, {2: True}, {2: "a"})
    assert out[2][0] == 102 and be.kinds()[-1] == "first" and pp.lc.state(2) == PD.DECODE
    chunks = [c for c in be.calls if c[0] == "chunk"]
    assert [(c[2], c[3], c[4]) for c in chunks] == [(0, 5120, 5120), (5120, 10240, 5120), (10240, 12000, 2048)]
    assert pp.stats["max_step_chunks"] == 1 and pp.stats["max_step_tokens"] <= C  # one P chunk per step


def test_inflight_bound():
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap(inflight=2))
    t = _tok(40000)
    for k in range(6):
        pp.run([(0, t, k * C, (k + 1) * C)], {0: 40000}, {0: False}, {0: "r"})
    assert be.max_inflight == 2 and pp.stats["inflight_waits"] == 4


def test_a_mismatched_piece_raises():
    pp = PD.PPrefill(FakeBackend(), _cap())
    t = _tok(9000)
    pp.run([(1, t, 0, 5120)], {1: 9000}, {1: False}, {1: "a"})
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        pp.run([(1, t, 6144, 9000)], {1: 9000}, {1: True}, {1: "a"})


def test_a_user_reused_without_release_is_dropped_loudly():
    logs = []
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap(), log=logs.append)
    t = _tok(9000)
    pp.run([(1, t, 0, 5120)], {1: 9000}, {1: False}, {1: "a"})
    pp.run([(1, t, 0, 1000)], {1: 1000}, {1: True}, {1: "b"})
    assert logs and "still held request a" in logs[0] and pp.lc.user_of("a") is None and pp.lc.state(1) == PD.DECODE


@pytest.mark.parametrize("state", [PD.BOUND, PD.PREFILL, PD.FINAL, PD.DECODE])
def test_abort_in_every_state(state):
    released = []
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap(), release_user=released.append)
    t = _tok(9000)
    lc = pp.lc
    lc.bind(5, "r", 0, 9000)
    if state in (PD.PREFILL, PD.FINAL, PD.DECODE):
        lc.enqueue(5, 0, 5120, False)
    if state in (PD.FINAL, PD.DECODE):
        lc.enqueue(5, 5120, 9000, True)
    if state == PD.DECODE:
        lc.decoding(5)
    assert pp.abort(5) == state
    assert lc.state(5) == PD.FREE and released == [5] and ("drop", 5) in be.calls
    pp.run([(5, t, 0, 3000)], {5: 3000}, {5: True}, {5: "r2"})  # the user is free for the next request
    assert lc.state(5) == PD.DECODE


def test_no_backend_fails_loudly():
    pp = PD.PPrefill(PD.NoBackend(), _cap())
    with pytest.raises(NotImplementedError):  # allow-pytest.raises: CPU test with --noconftest
        pp.run([(0, _tok(100), 0, 100)], {0: 100}, {0: True}, {0: "r"})


# ---- the real APC block index behind a fake backend ---------------------------------------------------------------------------------------------------------------------

ROWS, U, GRID = 2, 2, AP.CHUNK


class IndexBackend(FakeBackend):
    """``begin`` binds the request in the REAL block index (a hit: the planned reservation; a miss: a fresh binding), ``chunk`` grows the user's page table and publishes every
    512-block that ends inside the chunk (what the apc track's commit after each P chunk does), ``release`` = ``PagedApc.drop_user`` (index release of the user and its request).
    """

    def __init__(self, idx):
        super().__init__()
        self.idx, self.rid, self.nocommit = idx, {}, set()

    def begin(self, user, rid, start, total, nocommit):
        super().begin(user, rid, start, total, nocommit)
        plan = self.idx.bind(rid, start, user=user, prompt_len=total)
        if plan is None:
            raise AssertionError(f"bind of {rid} at {start} on user {user} failed")
        self.rid[user] = rid
        if nocommit:
            self.nocommit.add(user)

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        ev = super().chunk(user, tokens, lo, hi, size, final, vis, want_logits)
        rid = self.rid[user]
        total = int(tokens.shape[0])
        self.idx.page_table(rid, hi)
        if user not in self.nocommit:
            for end in range((lo // GRID + 1) * GRID, hi + 1, GRID):
                cp = self.idx.begin_chunk(rid, end - GRID, end, tokens.numpy(), total)
                if cp is not None:
                    self.idx.finish_chunk(cp)
        return ev

    def release(self, user):
        self.idx.release_user(user)
        rid = self.rid.pop(user, None)
        if rid is not None:
            self.idx.release(rid)
        self.nocommit.discard(user)


def _index(pages=4096):
    return AP.BlockIndex(
        rows=ROWS, users_per_row=U, pages_per_row=pages, halo_a=64, halo_b=32, key_slots=1024, zone=2560, ttl_s=1e9
    )


def _drained(idx):
    """every reference is back: no request, no reservation, no busy user, every live block unreferenced, every page / slot accounted (BlockIndex.check)"""
    idx.check()
    assert not idx._reqs and not idx._reserved and not idx._busy
    for row in idx._rows:
        for blk in row.lru.values():
            assert blk.refs == 0 and blk.halo_pins == 0, (blk.id, blk.refs, blk.halo_pins)
        assert not row.pending


def test_abort_returns_refcounts_to_zero_and_keeps_committed_blocks_published():
    idx = _index()
    be = IndexBackend(idx)
    pp = PD.PPrefill(be, _cap(), release_user=be.release)
    t = _tok(12000, seed=7)
    pp.run([(0, t, 0, 5120)], {0: 12000}, {0: False}, {0: "a"})
    pp.run([(0, t, 5120, 10240)], {0: 12000}, {0: False}, {0: "a"})
    # a second request with the same prompt is pre-admitted on the published prefix (scheduler thread: plan_hit pins it and reserves a free user)
    plan = idx.plan_hit("b", t.numpy(), 12000, max_hit=12000)
    assert plan.hit_tokens == 10240 and plan.user >= 0
    idx.cancel("b")  # aborted while waiting (prefix_hooks.cancel_model_hit)
    assert pp.abort(0) == PD.PREFILL  # aborted mid-prefill with chunks in flight
    _drained(idx)
    assert idx.peek(t.numpy(), 12000)[0] == 10240  # committed blocks stay published


def test_preempted_request_resumes_from_its_own_blocks():
    idx = _index()
    be = IndexBackend(idx)
    pp = PD.PPrefill(be, _cap(), release_user=be.release)
    t = _tok(14000, seed=3)
    pp.run([(1, t, 0, 5120)], {1: 14000}, {1: False}, {1: "a"})
    pp.run([(1, t, 5120, 10240)], {1: 14000}, {1: False}, {1: "a"})
    assert pp.abort(1) == PD.PREFILL  # preempted (release_request)
    plan = idx.plan_hit("a", t.numpy(), 14000, max_hit=14000)  # the scheduler re-plans the preempted request
    assert plan.hit_tokens == 10240
    u = plan.user
    out = pp.run([(u, t, 10240, 14000)], {u: 14000}, {u: True}, {u: "a"})  # a new life at the hit: one chunk, final
    assert out[u][0] == 100 + u and pp.lc.life(u).start == 10240 and pp.lc.state(u) == PD.DECODE
    assert [c for c in be.calls if c[0] == "begin"][-1] == ("begin", u, "a", 10240, 14000)
    pp.abort(u)
    _drained(idx)


def test_image_requests_never_commit():
    idx = _index()
    be = IndexBackend(idx)
    pp = PD.PPrefill(be, _cap(), release_user=be.release)
    t = _tok(6000, seed=9)
    pp.run([(2, t, 0, 5120)], {2: 6000}, {2: False}, {2: "img"}, vis={2: object()})
    assert idx.stats()["commits"] == 0 and pp.lc.life(2).nocommit
    pp.abort(2)
    _drained(idx)


@pytest.mark.parametrize("seed", range(12))
def test_lifecycle_fuzz_on_the_real_index(seed):
    """random arrivals / reservations / one P chunk per step (rr over the pending prompts) / preempts / aborts / finishes. After every event: the index's invariants, the lifecycle's,
    and the agreement of the two (a bound P user is the index's busy user of the same request). At the end everything is released: refcounts 0, no reservation, no busy user.
    """
    rng = random.Random(seed)
    idx = AP.BlockIndex(
        rows=ROWS, users_per_row=U, pages_per_row=8192, halo_a=512, halo_b=64, key_slots=2048, zone=2560, ttl_s=1e9
    )  # (no eviction: resumes are exact)
    be = IndexBackend(idx)
    pp = PD.PPrefill(be, _cap(inflight=rng.choice([1, 2, 3])), release_user=be.release)
    prompts = [_tok(rng.choice([700, 3000, 5120, 9000, 15000, 21000, 31000]), seed=rng.randrange(4)) for _ in range(6)]
    users = list(range(ROWS * U))
    reqs = {}  # rid -> dict(tokens, n, user, pos, state: waiting / prefill / decode)
    nid = 0
    seen = dict(hits=0, misses=0, preempts=0, resumed_hits=0, aborts=0, finishes=0, abort_waiting=0)

    def free_users():
        held = {r["user"] for r in reqs.values() if r["user"] is not None}
        return [u for u in users if u not in held and u not in idx.reserved_all()]

    def check():
        idx.check()
        pp.lc.check()
        for rid, r in reqs.items():
            if r["state"] in ("prefill", "decode"):
                assert pp.lc.user_of(rid) == r["user"], (rid, r["user"], pp.lc.user_of(rid))
                assert idx._busy.get(r["user"]) == rid
        for u in users:
            if pp.lc.state(u) != PD.FREE:
                assert idx._busy.get(u) == pp.lc.life(u).rid

    def victim():
        """a request to preempt / abort: one part-way through its prefill when there is one (60 %), else any"""
        mid = [rid for rid, r in reqs.items() if r["state"] == "prefill"]
        return rng.choice(mid) if mid and rng.random() < 0.6 else rng.choice(list(reqs))

    def release(rid, why):
        r = reqs.pop(rid)
        if r["user"] is not None:
            pp.abort(r["user"])
        else:
            idx.cancel(rid)  # (waiting: the reservation goes back, prefix_hooks.cancel_model_hit)
        return r

    for _ in range(300):
        ev = rng.random()
        if ev < 0.25 and len(reqs) < 10:  # arrival
            nid += 1
            t = rng.choice(prompts)
            reqs[f"r{nid}"] = dict(tokens=t, n=int(t.shape[0]), user=None, pos=0, state="waiting", plan=None)
        elif ev < 0.6:  # one prefill step: rr over the prompts in prefill, else admit the oldest waiting one
            pending = [rid for rid, r in reqs.items() if r["state"] == "prefill"]
            waiting = [rid for rid, r in reqs.items() if r["state"] == "waiting"]
            rid = None
            if waiting and (not pending or rng.random() < 0.5) and free_users():
                rid = waiting[0]
                r = reqs[rid]
                # scheduler thread: the pre-admission (a hit pins its blocks and reserves a free user of the row that holds them; a miss reserves nothing)
                plan = idx.plan_hit(rid, r["tokens"].numpy(), r["n"], max_hit=r["n"])
                seen["hits" if plan.hit_tokens > 0 else "misses"] += 1
                seen["resumed_hits"] += int(plan.hit_tokens > 0 and r.get("preempted", False))
                if plan.hit_tokens > 0:
                    assert plan.user in users and plan.user in idx.reserved_all()
                    if rng.random() < 0.15:  # aborted while it waits with its reservation
                        seen["abort_waiting"] += 1
                        release(rid, "abort-waiting")
                        check()
                        continue
                r["user"] = plan.user if plan.hit_tokens > 0 else free_users()[0]
                r["pos"], r["state"] = plan.hit_tokens, "prefill"
            elif pending:
                rid = pending[0]
                reqs[rid] = reqs.pop(rid)  # (to the back: rr)
            if rid is not None:
                r = reqs[rid]
                e = min(r["pos"] + C, r["n"])
                fin = e == r["n"]
                out = pp.run(
                    [(r["user"], r["tokens"], r["pos"], e)], {r["user"]: r["n"]}, {r["user"]: fin}, {r["user"]: rid}
                )
                r["pos"] = e
                if fin:
                    assert out[r["user"]][0] == 100 + r["user"]
                    r["state"] = "decode"
                else:
                    assert out[r["user"]] == (0, None)
        elif (
            ev < 0.72 and reqs
        ):  # preempt a running request: released, back to waiting (vLLM resets it to 0; the next plan_hit finds its own blocks)
            rid = victim()
            r = reqs[rid]
            if r["state"] != "waiting":
                committed = r["pos"] // GRID * GRID
                release(rid, "preempt")
                seen["preempts"] += 1
                reqs[rid] = dict(
                    tokens=r["tokens"], n=r["n"], user=None, pos=0, state="waiting", plan=None, preempted=True
                )
                if committed >= GRID:
                    hit = idx.peek(r["tokens"].numpy(), r["n"], max_hit=r["n"])[0]
                    assert hit >= min(committed, (r["n"] - idx.margin) // GRID * GRID), (
                        rid,
                        hit,
                        committed,
                    )  # its own blocks are still published
        elif ev < 0.86 and reqs:  # abort (any state)
            seen["aborts"] += 1
            release(victim(), "abort")
        elif reqs:  # a decoding request finishes
            done = [rid for rid, r in reqs.items() if r["state"] == "decode"]
            if done:
                seen["finishes"] += 1
                release(rng.choice(done), "finish")
        check()
    for rid in list(reqs):
        release(rid, "end")
    check()
    _drained(idx)
    assert all(pp.lc.state(u) == PD.FREE for u in users) and not pp.lc.by_rid
    print(
        f"fuzz seed {seed}: {seen}, steps {pp.stats['steps']}, chunks {pp.stats['chunks']}, commits {idx.stats()['commits']}, lifecycle {pp.lc.counts}"
    )
    assert pp.stats["steps"] > 10 and seen["hits"] + seen["misses"] > 3 and pp.stats["max_step_chunks"] == 1


# ---- the adapter hook (pone_driver.prefill_forward) on a fake adapter -------------------------------------------------------------------------------------------------------


class FakeAdapter:
    """the fields of generator_vllm.DeepseekV41ForCausalLM that pone_driver.prefill_forward reads, with the real SlotTable / TokenBook / PrefillTracker"""

    def __init__(self, n=4, B=8):
        self.max_num_seqs, self.B, self.U = n, B, B // 4
        self.slots = VS.SlotTable(n, B)
        self.book = VS.TokenBook(B, 40000)
        self.inprog = VS.PrefillTracker()
        self.released = []
        self.m = SimpleNamespace(release_user=self.released.append, U=self.U)
        self.paged = None
        self.spec = None
        self.gens, self.timing, self._calls = {}, {}, {"prefill": 0}
        self.rng = torch.Generator().manual_seed(0)
        self.be = FakeBackend()
        self.pp = PD.PPrefill(self.be, _cap())

    _mm_row = staticmethod(lambda mm, i: (None, None))
    _mm_spans = staticmethod(lambda mm, i: [])
    _mm_salt = staticmethod(lambda mm, i: None)

    def _gen_for(self, p):
        return self.gens.get(p, self.rng)

    def release_request(self, slot):  # (generator_vllm.release_request's pone part + the page release after it)
        p = self.slots.release(int(slot))
        if p is not None:
            self.pp.abort(p)
            self.m.release_user(p)
            self.book.clear(p)
            self.inprog.drop(p)


def _call(a, rows):
    """one plugin prefill call: rows = [(slot, rid, tokens, start, end)]"""
    L = max(int(t.shape[0]) for _, _, t, _, _ in rows)
    toks = torch.zeros(len(rows), L, dtype=torch.long)
    for i, (_, _, t, _, _) in enumerate(rows):
        toks[i, : t.shape[0]] = t
    return PD.prefill_forward(
        a,
        toks,
        [e for *_, e in rows],
        [s for s, *_ in rows],
        torch.tensor([st for _, _, _, st, _ in rows]),
        True,
        None,
        None,
        [e == int(t.shape[0]) for _, _, t, _, e in rows],
        [int(t.shape[0]) for _, _, t, _, _ in rows],
        [rid for _, rid, *_ in rows],
    )


def test_adapter_hook_pieces_by_request_id_and_parking(monkeypatch):
    lines = []
    monkeypatch.setattr(PD, "gen_log", lines.append)
    a = FakeAdapter()
    ta, tb = _tok(9000, 1), _tok(3000, 2)
    out = _call(a, [(0, "A", ta, 0, 5120)])
    pa = a.slots.physical(0)
    assert out.tolist() == [0] and a.inprog.parked() == {pa: 5120} and a.pp.lc.state(pa) == PD.PREFILL
    out = _call(a, [(1, "B", tb, 0, 3000)])  # B in another slot, final at once
    pb = a.slots.physical(1)
    assert out.tolist() == [100 + pb] and a.pp.lc.state(pb) == PD.DECODE
    # the plugin re-picks A's state slot (slot 2 now): A is found by its request id, not by the slot
    out = _call(a, [(2, "A", ta, 5120, 9000)])
    assert a.slots.physical(2) == pa and out.tolist() == [100 + pa] and a.pp.lc.state(pa) == PD.DECODE
    assert int(a.book.n[pa]) == 9000 and a._calls["prefill"] == 3
    done = [l for l in lines if l.startswith("DSV4.1 pone prefill done in")]
    assert len(done) == 3 and '"final":0' in done[0] and '"final":1' in done[2] and f"pieces [(5120, 9000)]" in done[2]
    assert a.pp.last["chunks"] == 1 and a.pp.last["rows"] == 4096 and a.pp.last["inflight"] == 0
    a.release_request(2)  # finish of A
    assert a.pp.lc.state(pa) == PD.FREE and a.released == [pa] and pa not in a.inprog.parked()


def test_adapter_hook_preempt_then_resume_from_zero_without_cache():
    """no paged cache: a preempted request's next piece at 0 starts a new life on a free user"""
    a = FakeAdapter()
    t = _tok(12000, 4)
    _call(a, [(0, "A", t, 0, 5120)])
    p0 = a.slots.physical(0)
    a.release_request(0)  # preempted
    assert a.pp.lc.state(p0) == PD.FREE
    _call(a, [(1, "A", t, 0, 5120)])
    p1 = a.slots.physical(1)
    assert a.pp.lc.state(p1) == PD.PREFILL and a.pp.lc.life(p1).start == 0 and a.pp.lc.user_of("A") == p1


def test_adapter_hook_lost_start_without_cache_recomputes_from_zero():
    a = FakeAdapter()
    t = _tok(6000, 5)
    out = _call(
        a, [(0, "A", t, 4096, 6000)]
    )  # vLLM believes 4096 are computed, the model holds nothing (no paged cache): from 0, in one call
    p = a.slots.physical(0)
    assert out.tolist() == [100 + p]
    assert [(c[2], c[3]) for c in a.be.calls if c[0] == "chunk"] == [(0, 5120), (5120, 6000)]
