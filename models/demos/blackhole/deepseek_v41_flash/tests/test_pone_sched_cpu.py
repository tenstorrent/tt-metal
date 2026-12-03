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
    pp = PD.PPrefill(be, _cap(), release_user=be.release, chunk_vis=lambda seq, lo, n: ("vis", lo, n))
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

    # (mm = {"pv": [pixels or None per row], "spans": [[(offset, length, id)] per row]}: the plugin's multimodal kwargs reduced to what the adapter reads)
    _mm_row = staticmethod(lambda mm, i: ((mm["pv"][i], "grid") if mm and mm["pv"][i] is not None else (None, None)))
    _mm_spans = staticmethod(lambda mm, i: (mm["spans"][i] if mm else []))
    _mm_salt = staticmethod(lambda mm, i: None)
    vbook = None

    def _gen_for(self, p):
        return self.gens.get(p, self.rng)

    def release_request(self, slot):  # (generator_vllm.release_request's pone part + the page release after it)
        p = self.slots.release(int(slot))
        if p is not None:
            self.pp.abort(p)
            self.m.release_user(p)
            self.book.clear(p)
            self.inprog.drop(p)


def _call(a, rows, mm=None):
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
        mm,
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


# ---- images (the vision track's hooks: p_vision.prepare_step / chunk_vis, VisionP.install) --------------------------------------------------------------------------------


IMG_SPAN = [(3000, 600, "img-a")]  # (an image at [3000, 3600) of a 9000-token prompt)


def test_images_are_refused_by_default(monkeypatch):
    monkeypatch.delenv("DSV41_PONE_IMAGES", raising=False)
    a = FakeAdapter()
    with pytest.raises(NotImplementedError, match="IMAGES"):  # allow-pytest.raises: CPU test with --noconftest
        _call(a, [(0, "I", _tok(9000, 6), 0, 5120)], mm={"pv": ["px"], "spans": [IMG_SPAN]})


class _FakePV:
    """stand-in for p_vision (ssinghal/pone-vis): records the prepare_step call, cuts the piece end below the image span the way piece_end does, returns a seq per image user"""

    def __init__(self, cut_to=None):
        self.calls, self.cut_to = [], cut_to

    def prepare_step(
        self,
        vbook,
        items,
        rows_mm,
        mm_spans=None,
        salts=None,
        hit_rows=(),
        live_users=(),
        align=None,
        p_inflight=False,
        sync=None,
        mesh_device=None,
        log=None,
    ):
        self.calls.append(
            dict(
                items=[(p, st, e) for p, _, st, e in items],
                rows_mm=rows_mm,
                mm_spans=mm_spans,
                hit_rows=set(hit_rows),
                live=set(live_users),
                p_inflight=p_inflight,
            )
        )
        if p_inflight and sync is not None:
            sync()
        out = []
        for i, (p, t, st, e) in enumerate(items):
            if self.cut_to is not None and rows_mm[i][0] is not None and st < self.cut_to < e:
                e = self.cut_to
            out.append((p, t, st, e))
        return out, set(), {p: f"seq{p}" for i, (p, _, _, _) in enumerate(items) if rows_mm[i][0] is not None}

    @staticmethod
    def chunk_vis(seq, start, n):
        return ("vischunk", seq, start, n)

    @staticmethod
    def bind_policy(mm_spans=None, pixel_values=None):
        img = bool(mm_spans) or pixel_values is not None
        return {"nocommit": img, "may_resume": not img}


def _with_fake_pv(monkeypatch, pv):
    import sys

    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41_flash.tt.p_vision", pv)
    import models.demos.blackhole.deepseek_v41_flash.tt as T

    monkeypatch.setattr(T, "p_vision", pv, raising=False)


def test_image_request_runs_through_prepare_step_and_chunk_vis(monkeypatch):
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    # (the first piece [0, 5120) would end inside the span [3000, 3600): the stand-in cuts it to 3072; the real piece_end would pick 2560, any cut works here)
    pv = _FakePV(cut_to=3072)
    _with_fake_pv(monkeypatch, pv)
    a = FakeAdapter()
    a.pp.chunk_vis = pv.chunk_vis
    t = _tok(9000, 6)
    mm = {"pv": ["px"], "spans": [IMG_SPAN]}
    out = _call(a, [(0, "I", t, 0, 5120)], mm=mm)
    p = a.slots.physical(0)
    assert out.tolist() == [0] and len(pv.calls) == 1
    assert (
        pv.calls[0]["items"] == [(p, 0, 5120)]
        and pv.calls[0]["mm_spans"] == {p: IMG_SPAN}
        and not pv.calls[0]["p_inflight"]
    )
    life = a.pp.lc.life(p)
    assert life.nocommit and life.pos == 3072 and a.pp.lc.reported(p) == 5120  # (cut piece: P at 3072, vLLM at 5120)
    ch = [c for c in a.be.calls if c[0] == "chunk"]
    assert ch[-1][2:4] == (0, 3072)
    # vLLM's next piece starts at 5120; P resumes at its own 3072 (one piece [3072, 9000) -> two chunks this once), the image request is the user's image state
    out = _call(a, [(0, "I", t, 5120, 9000)], mm={"pv": [None], "spans": [IMG_SPAN]})
    assert out.tolist() == [100 + p] and a.pp.lc.state(p) == PD.DECODE
    assert pv.calls[1]["live"] == {p} and pv.calls[1]["items"] == [(p, 3072, 9000)] and pv.calls[1]["p_inflight"]
    begins = [c for c in a.be.calls if c[0] == "begin"]
    assert len(begins) == 1  # (one life: the cut piece did not restart the request)


def test_image_chunks_get_their_vis_slice(monkeypatch):
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    pv = _FakePV()
    _with_fake_pv(monkeypatch, pv)
    seen = []

    class B(FakeBackend):
        def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
            seen.append(vis)
            return super().chunk(user, tokens, lo, hi, size, final, vis, want_logits)

    a = FakeAdapter()
    a.be = B()
    a.pp = PD.PPrefill(a.be, _cap(), chunk_vis=pv.chunk_vis)
    t_img, t_txt = _tok(4000, 7), _tok(2000, 8)
    _call(a, [(0, "I", t_img, 0, 4000)], mm={"pv": ["px"], "spans": [[(100, 500, "img")]]})
    _call(a, [(1, "T", t_txt, 0, 2000)], mm={"pv": [None], "spans": [[]]})
    p_img = a.slots.physical(0)
    assert seen == [("vischunk", f"seq{p_img}", 0, 4096), None]  # (image request: its slice; text request: None)
    assert a.pp.lc.state(a.slots.physical(1)) == PD.DECODE


def test_vision_install_hook(monkeypatch):
    monkeypatch.delenv("P_VIS", raising=False)
    assert PD.vision_install_hook(_cap()) is None
    monkeypatch.setenv("P_VIS", "1")
    monkeypatch.setenv("DSV41_VISION", "1")
    hook = PD.vision_install_hook(_cap())
    assert callable(hook)
    got = []

    class Factory:
        def __call__(self, vision_install=None):
            got.append(vision_install)
            return FakeBackend()

    monkeypatch.setenv("DSV41_PONE", "1")
    PD.build(SimpleNamespace(m=SimpleNamespace(pone_backend=Factory())))
    assert len(got) == 1 and callable(got[0])


def _real_p_vision():
    """the vision track's p_vision.py from its worktree (ssinghal/pone-vis), when mounted (PONE_VIS_TREE): the call signature this module uses is checked against the real one"""
    import importlib.util
    import os

    # (the COMMITTED p_vision.py of ssinghal/pone-vis, extracted with git show: not the track's work in progress)
    f = os.environ.get("PONE_VIS_FILE", "")
    if not f or not os.path.exists(f):
        pytest.skip("PONE_VIS_FILE (p_vision.py of ssinghal/pone-vis) not mounted")
    spec = importlib.util.spec_from_file_location("p_vision_real", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _FakeVBook:
    def __init__(self):
        self.updates, self.drops = [], []

    def update_many(self, requests, mm_spans=None):
        self.updates.append([(r[0], r[2], r[5]) for r in requests])
        return {r[0]: (f"seq{r[0]}" if r[3] is not None or (mm_spans or {}).get(r[0]) else None) for r in requests}

    def drop(self, p):
        self.drops.append(p)

    def cut_end(self, tokens, end, grids, align=512):
        return end


def test_real_prepare_step_through_the_adapter(monkeypatch):
    pv = _real_p_vision()
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    _with_fake_pv(
        monkeypatch,
        SimpleNamespace(prepare_step=pv.prepare_step, chunk_vis=_FakePV.chunk_vis, bind_policy=pv.bind_policy),
    )
    monkeypatch.delenv("DSV41_APC_IMG_KEYS", raising=False)
    a = FakeAdapter()
    a.vbook = _FakeVBook()
    a.pp.chunk_vis = _FakePV.chunk_vis
    t = _tok(9000, 9)
    # the piece [0, 5120) would end inside the image span [4800, 5400): the real piece_end cuts it to the 512 grid below the span (4608)
    out = _call(a, [(0, "I", t, 0, 5120)], mm={"pv": ["px"], "spans": [[(4800, 600, "img")]]})
    p = a.slots.physical(0)
    assert (
        out.tolist() == [0] and a.pp.lc.life(p).pos == 4608 and a.pp.lc.reported(p) == 5120 and a.pp.lc.life(p).nocommit
    )
    assert a.vbook.updates == [[(p, 4608, 0)]]
    out = _call(a, [(0, "I", t, 5120, 9000)], mm={"pv": ["px"], "spans": [[(4800, 600, "img")]]})
    assert out.tolist() == [100 + p] and a.pp.lc.state(p) == PD.DECODE and a.vbook.updates[-1] == [(p, 9000, 4608)]


def test_keyed_image_requests_commit_like_text(monkeypatch):
    """the vision track's bind_policy (7d7eab69ec8): with rel7's DSV41_APC_IMG_KEYS=1 an image request is keyed by its image identity and commits / resumes like text"""
    pv = _real_p_vision()
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    _with_fake_pv(
        monkeypatch,
        SimpleNamespace(prepare_step=pv.prepare_step, chunk_vis=_FakePV.chunk_vis, bind_policy=pv.bind_policy),
    )
    a = FakeAdapter()
    a.vbook = _FakeVBook()
    a.pp.chunk_vis = _FakePV.chunk_vis
    _call(a, [(0, "K", _tok(3000, 10), 0, 3000)], mm={"pv": ["px"], "spans": [[(100, 500, "img")]]})
    p = a.slots.physical(0)
    assert a.pp.lc.state(p) == PD.DECODE and not a.pp.lc.life(p).nocommit


def test_rejected_image_row_restarts_from_zero(monkeypatch):
    """vis 7d7eab69ec8: a new image request on a vLLM hit P cannot honour comes back as ``rejected``: the row computes nothing, returns 0 and the plugin's
    restart hook gets its request id (the scheduler then preempts it and re-admits it from 0 with every image); without the hook / request ids: a loud failure
    """
    import sys

    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    asked = []

    class PV(_FakePV):
        def prepare_step(self, vbook, items, rows_mm, *a, **k):
            out, skipped, seqs = super().prepare_step(vbook, items, rows_mm, *a, **k)
            return out, skipped, {0}, seqs  # (row 0 rejected)

    pv = PV()
    _with_fake_pv(monkeypatch, pv)
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "vllm_tt_plugin.prefix_hooks", SimpleNamespace(request_restart_from_zero=asked.append)
    )
    a = FakeAdapter()
    a.pp.chunk_vis = pv.chunk_vis
    t = _tok(6000, 11)
    out = _call(
        a,
        [(0, "IMG", t, 4096, 6000), (1, "TXT", _tok(3000, 12), 0, 3000)],
        mm={"pv": ["px", None], "spans": [IMG_SPAN, []]},
    )
    p_img, p_txt = a.slots.physical(0), a.slots.physical(1)
    assert asked == ["IMG"] and out.tolist() == [0, 100 + p_txt]
    assert a.pp.lc.state(p_img) == PD.FREE and not [c for c in a.be.calls if c[0] == "chunk" and c[1] == p_img]
    a.release_request(0)  # (the plugin preempts IMG: release_request of its slot)
    assert p_img not in a.slots.live
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin.prefix_hooks", SimpleNamespace())  # (a plugin without the hook)
    with pytest.raises(ValueError, match="restart hook"):  # allow-pytest.raises: CPU test with --noconftest
        _call(a, [(2, "IMG2", t, 4096, 6000)], mm={"pv": ["px"], "spans": [IMG_SPAN]})


# ---- A-10: the backend's begin() returns the start P really computes from (a lost prefix hit) --------------------------------------------------------------------------------


class LosingBackend(FakeBackend):
    """``begin`` cannot honour the start of the request ids in ``lose`` (binds them at 0); others: the start (``none``: returns None, a backend without A-10)"""

    def __init__(self, lose=(), none=False):
        super().__init__()
        self.lose, self.none = set(lose), none

    def begin(self, user, rid, start, total, nocommit):
        super().begin(user, rid, start, total, nocommit)
        if self.none:
            return None
        return 0 if rid in self.lose else start


def test_a10_lost_text_hit_is_replanned_from_zero():
    lines = []
    be = LosingBackend({"a"})
    pp = PD.PPrefill(be, _cap(), log=lines.append)
    t = _tok(9000)
    out = pp.run([(1, t, 6144, 9000)], {1: 9000}, {1: True}, {1: "a"})
    assert [(c[2], c[3], c[4]) for c in be.calls if c[0] == "chunk"] == [(0, 5120, 5120), (5120, 9000, 4096)]
    assert out[1][0] == 101 and pp.lc.state(1) == PD.DECODE and pp.lc.life(1).start == 0
    assert pp.stats["lost_starts"] == 1 and pp.lc.counts["rebase"] == 1 and any("was lost" in l for l in lines)
    pp.lc.check()


@pytest.mark.parametrize("none", [False, True])
def test_a10_honoured_start_and_old_backends_unchanged(none):
    be = LosingBackend(none=none)
    pp = PD.PPrefill(be, _cap())
    t = _tok(9000)
    pp.run([(1, t, 6144, 9000)], {1: 9000}, {1: True}, {1: "a"})
    assert [(c[2], c[3]) for c in be.calls if c[0] == "chunk"] == [(6144, 9000)]
    assert pp.lc.life(1).start == 6144 and "lost_starts" not in pp.stats


def test_a10_lost_image_hit_restarts_from_zero():
    asked = []
    be = LosingBackend({"img"})
    pp = PD.PPrefill(be, _cap(), restart=asked.append, chunk_vis=lambda seq, lo, n: ("vis", lo, n))
    t, t2 = _tok(9000), _tok(3000, 3)
    out = pp.run(
        [(1, t, 6144, 9000), (2, t2, 0, 3000)],
        {1: 9000, 2: 3000},
        {1: True, 2: True},
        {1: "img", 2: "txt"},
        vis={1: None},
    )
    assert asked == ["img"] and out[1] == (0, None) and out[2][0] == 102 and pp.restarted == {1}
    assert (
        pp.lc.state(1) == PD.FREE
        and ("drop", 1) in be.calls
        and not [c for c in be.calls if c[0] == "chunk" and c[1] == 1]
    )
    assert pp.stats["restarts"] == 1
    pp.lc.check()


def test_a10_lost_image_hit_without_restart_hook_is_loud():
    be = LosingBackend({"img"})
    pp = PD.PPrefill(be, _cap(), chunk_vis=lambda seq, lo, n: None)
    with pytest.raises(ValueError, match="no restart hook"):  # allow-pytest.raises: CPU test with --noconftest
        pp.run([(1, _tok(9000), 6144, 9000)], {1: 9000}, {1: True}, {1: "img"}, vis={1: None})
    assert pp.lc.state(1) == PD.FREE


def test_a10_begin_past_the_start_raises():
    class Ahead(FakeBackend):
        def begin(self, user, rid, start, total, nocommit):
            return start + 512

    pp = PD.PPrefill(Ahead(), _cap())
    with pytest.raises(PD.PLifecycleError, match="piece starts at"):  # allow-pytest.raises: CPU test with --noconftest
        pp.run([(1, _tok(9000), 6144, 9000)], {1: 9000}, {1: True}, {1: "a"})
    assert pp.lc.state(1) == PD.FREE


def test_a10_rebase_only_before_the_first_chunk():
    lc = PD.PLifecycle()
    lc.bind(0, "r", 4096, 9000)
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.rebase(0, 5000)
    lc.rebase(0, 0)
    lc.enqueue(0, 0, 5120, False)
    with pytest.raises(PD.PLifecycleError):  # allow-pytest.raises: CPU test with --noconftest
        lc.rebase(0, 0)
    lc.check()


class LosingIndexBackend(IndexBackend):
    """the real block index: a reservation lost before the bind -> bind at 0 (bind_new), begin returns 0 (as tt/p_apc.PoneApc.begin)"""

    def begin(self, user, rid, start, total, nocommit):
        FakeBackend.begin(self, user, rid, start, total, nocommit)
        plan = self.idx.bind(rid, start, user=user, prompt_len=total) if start > 0 else None
        h = start
        if plan is None or plan.hit_tokens != start:
            self.idx.release(rid)
            plan = self.idx.bind(rid, 0, user=user, prompt_len=total)
            h = 0
        self.rid[user] = rid
        if nocommit:
            self.nocommit.add(user)
        return h


def test_a10_lost_reservation_on_the_real_index_drains():
    idx = _index()
    be = LosingIndexBackend(idx)
    pp = PD.PPrefill(be, _cap(), release_user=be.release)
    t = _tok(12000, seed=9)
    pp.run([(0, t, 0, 5120)], {0: 12000}, {0: False}, {0: "a"})
    pp.run([(0, t, 5120, 10240)], {0: 12000}, {0: False}, {0: "a"})
    pp.abort(0)
    plan = idx.plan_hit("b", t.numpy(), 12000, max_hit=12000)
    assert plan.hit_tokens == 10240
    idx.cancel_user(plan.user)  # (lost between place() and the bind)
    n0 = len(be.calls)
    out = pp.run([(plan.user, t, 10240, 12000)], {plan.user: 12000}, {plan.user: True}, {plan.user: "b"})
    assert out[plan.user][0] == 100 + plan.user and pp.lc.life(plan.user).start == 0
    assert [(c[2], c[3]) for c in be.calls[n0:] if c[0] == "chunk"] == [(0, 5120), (5120, 10240), (10240, 12000)]
    pp.abort(plan.user)
    _drained(idx)


def test_a10_adapter_skips_the_book_of_a_restarted_image_row(monkeypatch):
    """an image row whose (reserved) hit is lost at bind time: the plugin's restart hook gets its id, the row returns 0, its token book / tracker are not updated"""
    import sys

    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    asked = []
    pv = _FakePV()
    _with_fake_pv(monkeypatch, pv)
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "vllm_tt_plugin.prefix_hooks", SimpleNamespace(request_restart_from_zero=asked.append)
    )
    orig = PD.place

    def place_with_hit(gen, toks, starts, ends, empty_slots, request_ids=None, totals=None):
        phys, eff, hits = orig(gen, toks, [0] * len(ends), ends, empty_slots, request_ids, totals)
        return (
            phys,
            [int(x) for x in starts],
            set(i for i, st in enumerate(starts) if int(st) > 0),
        )  # (as a reserved APC hit)

    monkeypatch.setattr(PD, "place", place_with_hit)
    a = FakeAdapter()
    a.be = LosingBackend({"IMG"})
    a.pp = PD.PPrefill(a.be, _cap(), restart=PD._restart_hook)
    a.pp.chunk_vis = pv.chunk_vis
    out = _call(
        a,
        [(0, "IMG", _tok(7000, 13), 4096, 7000), (1, "TXT", _tok(3000, 12), 0, 3000)],
        mm={"pv": ["px", None], "spans": [IMG_SPAN, []]},
    )
    p_img, p_txt = a.slots.physical(0), a.slots.physical(1)
    assert asked == ["IMG"] and out.tolist() == [0, 100 + p_txt]
    assert a.pp.lc.state(p_img) == PD.FREE and a.pp.restarted == {p_img}
    assert int(a.book.n[p_img]) == 0 and p_img not in a.inprog.parked() and int(a.book.n[p_txt]) == 3000
    a.release_request(0)  # (the plugin preempts IMG)
    assert p_img not in a.slots.live
