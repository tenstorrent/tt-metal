# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (P3h-3b): the prefix cache THROUGH the plugin adapter: ``prefill_forward(start_pos)`` / ``confirm_prefix_cache_hit`` / the two-phase begin / commit-or-abort, against the real ``PagedKV`` (shared pool),
the real ``PrefixCache`` and a toy driver whose state really depends on where it resumes (a rolling hash of the tokens restored from a record + KV rows written through the lane's page table and read back for the whole
prompt).  A resume that mapped the wrong pages, restored the wrong record or skipped what it should not have changes the first token or fails the driver's own row check.  ``mutants_p3h_v7.py`` breaks each rule once."""

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402

CONTEXT, H, POOL_USERS, CH, SALT, PAD = (
    4096,
    4,
    8,
    256,
    b"toy",
    5,
)  # B = 8: pair p = lanes 4p..4p+3; records every 256 tokens = every 2 pages


def prompt(seed, n):
    r = random.Random(seed)
    return [r.randrange(10, fk.VOCAB) for _ in range(n)]


def kv_val(ids, lo=0):
    return (
        np.asarray(ids, dtype=np.int64) * 4099 + np.arange(lo, lo + len(ids)) + 1
    )  # what a token's KV row holds: depends on the token AND its position


class PMtp(fk.FakeMtp):
    def __init__(self, B, context, paged):
        super().__init__(B, context)
        self.paged = paged
        self.kv = [np.zeros(paged.n_pages * PAGE, dtype=np.int64) for _ in range(2)]
        self.rope_shifts = None

    def set_rope_shifts(self, shifts):
        sh = np.asarray(shifts, dtype=np.int64).reshape(-1)
        self.rope_shifts = sh.copy() if sh.any() else None


class PDriver(fk.FakeDriver):
    """SP4 stand-in with the driver's resume contract: ``restore(binding)`` right after the lane is bound (only when start > 0), chunks of CH from ``start`` on the CH grid, ``on_chunk(binding, end)`` after each."""

    def __init__(self, model):
        super().__init__(model)
        self.st, self.ran, self.fail_at, self.events, self.vlog = {}, [], None, [], []

    def prefill_forward(
        self, ids, tag, user=None, start=0, restore=None, on_chunk=None, vision=None, reserve_rows=None
    ):
        if user in self.bound.values():
            raise RuntimeError(f"SlotBusy: lane {user}")
        self.events.append(("prefill", user, start))
        if vision is not None:
            self.vlog.append((user, vision))
        pg, n, b = self.model.paged, len(ids), SimpleNamespace(user=user)
        pg.reserve(
            user, CONTEXT + 128 if reserve_rows is None else reserve_rows
        )  # the real driver's reservation (driver.py, slot_rows = context + 128): the whole slot unless the caller says how many rows
        pair, u = pg.where(user)
        if start:
            self.st[user] = None
            restore(b)
            assert self.st[user] is not None, "restored nothing"
        else:
            self.st[user] = 0
        pos = start
        while pos < n:
            end = min(n, (pos // CH + 1) * CH)
            self.model.kv[pair][pg.rowmaps[pair].rows(u, np.arange(pos, end))] = kv_val(ids[pos:end], pos)
            for t in ids[pos:end]:
                self.st[user] = fk.upd(self.st[user], t)
            self.ran.append((pos, end))
            if self.fail_at is not None and end >= self.fail_at:
                raise RuntimeError("device error")
            if on_chunk is not None:
                on_chunk(b, end)
            pos = end
        got = self.model.kv[pair][pg.rowmaps[pair].rows(u, np.arange(n))]
        assert (
            got == kv_val(ids)
        ).all(), "the lane's KV rows are not the prompt's (a shared page of another prompt, or an unwritten one)"
        self.model.s[user] = self.st[user]
        self.model.parts.ple_host.contexts[user] = ([0, 0] + list(ids))[-2:]
        self.bound[tag] = user
        self.log.append((tag, user, n))
        return SimpleNamespace(first_token=fk.nxt(int(self.st[user])))


class PStore:
    """The record store of the toy: a record IS the rolling hash of the lane at the snapshot."""

    def __init__(self, drv):
        self.drv, self.slots = drv, {}

    def snapshot(self, b, slot):
        self.slots[slot] = self.drv.st[b.user]

    def restore(self, b, slot):
        self.drv.st[b.user] = self.slots[slot]


def make(B=8, pages=None, arena=64, cache=True, vision=None):
    pg = pk.PagedKV(
        h=H,
        pool_users=POOL_USERS,
        ctx=CONTEXT + 128,
        pages_per_pair=pages,
        pool_cls=SharedPairPool if cache else PairPool,
    )
    model = PMtp(B, CONTEXT, pg)
    drv = PDriver(model)
    prefix = PrefixCache(pg, SALT, arena_slots=arena, store=PStore(drv), grid=CH, ladder=()) if cache else None
    a = ad.Qwen4MTPForCausalLM(model, drv, None, B, CONTEXT, mrope=True, ms_cls=None, vision=vision, prefix=prefix)
    return a, model, drv, pg


def call(a, rows, starts=None, slots=None, **kw):
    N, width = len(rows), max(len(p) for p in rows)
    toks = torch.zeros(N, width, dtype=torch.int64)
    for i, p in enumerate(rows):
        toks[i, : len(p)] = torch.tensor(p)
    return a.prefill_forward(
        toks,
        None,
        None,
        prompt_lens=np.array([len(p) for p in rows]),
        start_pos=np.array(starts or [0] * N),
        empty_slots=slots or list(range(N)),
        **kw,
    )


def first(res):
    return [int(x) for x in (res[0] if isinstance(res, tuple) else res).reshape(-1)]


def cold_first(p):
    return fk.nxt(fk.prompt_state(p))


def sched_start(a, ids, proposal=None):
    """What the plugin scheduler does: vLLM proposes its longest block hit (here: every full page but the last token), the model confirms."""
    return a.confirm_prefix_cache_hit(ids, (), (len(ids) - 1) // PAGE * PAGE if proposal is None else proposal)


def books(a, pg):
    a.prefix.check()
    for p in pg.pools:
        p.check()


def idle(a, pg):
    """Nothing leaked: no lane maps a page, no record is pinned or pending."""
    books(a, pg)
    assert (
        not any(any(p.mapped) for p in pg.pools)
        and not a.prefix.arena.pins
        and not a.prefix.arena.pending
        and not a._tags
    )


class HitSim(fk.PluginSim):
    def prefill(self, prompt, max_new):
        r = fk.Req(prompt=list(prompt), max_new=max_new)
        r.slot = self._slot_for_new()
        res = call(self.a, [prompt], starts=[sched_start(self.a, prompt)], slots=[r.slot])
        ids = res[0] if isinstance(res, tuple) else res
        r.x, r.pos, r.out = int(ids[0, 0]), len(prompt), [int(ids[0, 0])]
        self.reqs.append(r)
        return r


# ------------------------------------------------------------------------------------------------------------------------ flag, capabilities, boot


def fresh(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("adapter_fresh_copy", ad.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.Qwen4MTPForCausalLM


def test_capabilities_and_max_tokens_follow_the_flag(monkeypatch):
    monkeypatch.delenv("QWEN4_PREFIX_CACHE", raising=False)
    monkeypatch.delenv("QWEN4_PAGED_KV_PAGES", raising=False)
    off = fresh(monkeypatch)
    assert (
        off.model_capabilities["supports_prefix_caching"] is False
        and "confirms_prefix_cache_hits" not in off.model_capabilities
    )
    assert off.get_max_tokens_all_users(max_model_len=4096, max_num_seqs=8) == 8 * 4096
    on = fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    assert (
        on.model_capabilities["supports_prefix_caching"] is True
        and on.model_capabilities["confirms_prefix_cache_hits"] is True
    )
    assert on.get_max_tokens_all_users(max_model_len=4096, max_num_seqs=8) == 8 * 4096  # the default pool is one slab
    monkeypatch.setenv("QWEN4_PAGED_KV_PAGES", "500")
    assert (
        on.get_max_tokens_all_users(max_model_len=4096, max_num_seqs=8) == 2 * 500 * PAGE
    )  # a pool of 2 x 500 pages is bigger than the slab
    monkeypatch.setenv("QWEN4_PAGED_KV_PAGES", "100")
    assert on.get_max_tokens_all_users(max_model_len=4096, max_num_seqs=8) == 8 * 4096  # never below the slab
    monkeypatch.setenv("QWEN4_PAGED_KV_PAGES", "500")
    monkeypatch.delenv("QWEN4_PREFIX_CACHE")
    assert (
        off.get_max_tokens_all_users(max_model_len=4096, max_num_seqs=8) == 8 * 4096
    )  # the flag off: as before, whatever the pool


def test_the_cache_needs_the_paged_pool_and_its_own_pages(expect_error):
    a, model, drv, pg = make()
    with expect_error(ValueError, "own PagedKV"):
        ad.Qwen4MTPForCausalLM(
            model,
            drv,
            None,
            8,
            CONTEXT,
            prefix=PrefixCache(
                pk.PagedKV(h=H, pool_users=POOL_USERS, ctx=CONTEXT + 128, pool_cls=SharedPairPool), SALT
            ),
        )


def test_boot_refuses_the_prefix_cache_without_the_paged_pool(monkeypatch, expect_error):
    cls = fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    monkeypatch.delenv("QWEN4_PAGED_KV", raising=False)
    mesh = SimpleNamespace(shape=(1, 4))
    with expect_error(ValueError, "QWEN4_PAGED_KV=1"):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


def test_from_options_picks_the_shared_pool_only_under_the_flag(monkeypatch):
    o = SimpleNamespace(
        mtp_lanes=True, mtp_k=1, mesh_chips=(0, 1, 2, 3), users=8, live=8, mtp_pair_users=None, context=CONTEXT
    )
    monkeypatch.delenv("QWEN4_PREFIX_CACHE", raising=False)
    monkeypatch.delenv(pk.PAGES_ENV, raising=False)
    monkeypatch.delenv(pk.SHUFFLE_ENV, raising=False)
    monkeypatch.delenv(pk.MASK_ENV, raising=False)
    assert all(type(p) is PairPool for p in pk.from_options(o).pools)
    monkeypatch.setenv("QWEN4_PREFIX_CACHE", "1")
    assert all(type(p) is SharedPairPool for p in pk.from_options(o).pools)


# ------------------------------------------------------------------------------------------------------------------------ hit == cold through the adapter


def test_a_hit_resumes_at_the_record_and_equals_cold():
    a, model, drv, pg = make()
    A = prompt(1, 1000)
    assert first(call(a, [A])) == [cold_first(A)] and drv.ran == [(0, 256), (256, 512), (512, 768), (768, 1000)]
    a.release_request(0)
    start = sched_start(a, A)
    assert start == 768  # records at 256 / 512 / 768; the last full page (896) has none
    drv.ran.clear()
    assert first(call(a, [A], starts=[start])) == [cold_first(A)]
    assert drv.ran == [(768, 1000)]  # ONLY the cold plan's tail ran
    assert a.prefix.S["hit"] == 768 and a.prefix.S["phantom"] == 0 and a.prefix.S["requests"] == 2
    books(a, pg)


def test_an_extension_shares_pages_with_a_live_request_and_both_streams_are_right():
    a, model, drv, pg = make()
    sim = HitSim(a)
    A = prompt(2, 1000)
    r1 = sim.prefill(A, 60)  # cold; stays live
    B2 = A + prompt(3, 300)
    assert sched_start(a, B2) == 768
    r2 = sim.prefill(B2, 60)  # resumes while r1 is still decoding on the SAME shared pages
    assert a.prefix.S["hit"] == 768
    p1, u1 = pg.where(a.lanes.lane[0])
    p2, u2 = pg.where(a.lanes.lane[1])
    pool = pg.pools[p1]
    assert (
        p1 == p2
        and (pool.table[u1, :6] == pool.table[u2, :6]).all()
        and (pool.lane_refs[pool.table[u2, :6]] == 2).all()
    )
    while sim.reqs:
        sim.step()
    assert r1.out == fk.chain(A, 60) and r2.out == fk.chain(B2, 60)
    idle(a, pg)


def test_streams_of_many_requests_with_shared_prefixes_equal_their_references():
    rng = random.Random(7)
    a, model, drv, pg = make()
    sim, done, jobs = HitSim(a), [], []
    sysp = [prompt(40 + i, 700) for i in range(3)]
    for i in range(30):
        jobs.append((rng.choice(sysp) + prompt(100 + i, rng.randrange(1, 500)), rng.randrange(8, 50)))
    while jobs or sim.reqs:
        while (
            jobs and len(sim.reqs) < H and rng.random() < 0.5
        ):  # at most one pair's lanes: every request lands on the pair that holds the chains (routing across pairs is ADM-1)
            p, n = jobs.pop()
            done.append((sim.prefill(p, n), p))
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if rng.random() < 0.4 else None)
    for r, p in done:
        assert r.out == fk.chain(p, r.max_new)
    S = a.prefix.S
    assert S["hit"] > 0 and S["phantom"] == 0 and S["requests"] == 30
    idle(a, pg)


def test_start_zero_is_a_cold_prefill_that_still_records():
    """vLLM APC off (stage A): the scheduler always says 0.  The cache serves 0, counts no phantom, and keeps recording for later."""
    a, model, drv, pg = make()
    A = prompt(4, 1000)
    call(a, [A])
    a.release_request(0)
    drv.ran.clear()
    assert first(call(a, [A], starts=[0])) == [cold_first(A)] and drv.ran[0] == (0, 256)
    assert a.prefix.S["hit"] == 0 and a.prefix.S["phantom"] == 0
    a.release_request(0)
    assert sched_start(a, A) == 768  # the records are there for the day the scheduler asks


def test_a_proposal_above_what_is_resident_is_served_honestly_and_counted(caplog):
    a, model, drv, pg = make()
    A = prompt(5, 1000)
    call(a, [A])
    a.release_request(0)
    drv.ran.clear()
    with caplog.at_level("WARNING", logger="vllm.qwen4.prefix"):
        assert first(call(a, [A], starts=[896])) == [cold_first(A)]  # the scheduler believed 896, only 768 has a record
    assert drv.ran == [(768, 1000)] and a.prefix.S["hit"] == 768 and a.prefix.S["phantom"] == 128
    assert any("APC phantom" in r.message for r in caplog.records)


def test_a_chain_evicted_between_confirm_and_prefill_is_a_miss_not_a_crash():
    a, model, drv, pg = make(
        pages=reserved_pages(POOL_USERS) + 34
    )  # 34 data pages: C's lane (33) evicts 5 of A's 6 cached pages
    A, C = prompt(6, 1000), prompt(7, 1500)
    call(a, [A])
    a.release_request(0)
    start = sched_start(a, A)
    assert start == 768
    call(a, [C], slots=[1])  # takes the whole pool: A's cached pages are evicted to make room
    a.release_request(1)
    drv.ran.clear()
    assert first(call(a, [A], starts=[start], slots=[2])) == [cold_first(A)]
    assert drv.ran[0] == (0, 256) and a.prefix.S["phantom"] == 768  # honest: nothing was skipped, and it says so
    books(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ confirm_prefix_cache_hit


class View:
    """vLLM hands over a read-only Sequence view of ``all_token_ids``, not a list."""

    def __init__(self, ids):
        self._ids = list(ids)

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, i):
        return self._ids[i]


def test_confirm_is_pure_bounded_and_refuses_what_it_cannot_serve():
    a, model, drv, pg = make()
    A = prompt(8, 1000)
    call(a, [A])
    a.release_request(0)
    S0, lru = dict(a.prefix.S), [(n.key, n.last_use) for idx in a.prefix.idx for n in idx.nodes.values()]
    free0 = [len(p.free) for p in pg.pools]
    assert a.confirm_prefix_cache_hit(View(A), (), 896) == 768
    assert a.confirm_prefix_cache_hit(A, (), 896) == 768 and a.confirm_prefix_cache_hit(A, (), 896) == 768  # idempotent
    assert a.confirm_prefix_cache_hit(A, (), 512) == 512  # never above the proposal
    assert a.confirm_prefix_cache_hit(A, (), 0) == 0
    assert a.confirm_prefix_cache_hit(A, [("h0", 6, 8, "image")], 896) == 0  # an image request never resumes
    assert a.confirm_prefix_cache_hit(A[:300] + prompt(9, 700), (), 896) == 256  # diverges inside page 2
    assert a.confirm_prefix_cache_hit(prompt(10, 1000), (), 896) == 0
    assert a.confirm_prefix_cache_hit(A + [A[0]], (), 896) == 768 and a.confirm_prefix_cache_hit(A[:128], (), 0) == 0
    assert dict(a.prefix.S) == S0 and [len(p.free) for p in pg.pools] == free0
    assert [(n.key, n.last_use) for idx in a.prefix.idx for n in idx.nodes.values()] == lru  # no LRU touch
    assert not a.prefix.arena.pins
    off = make(cache=False)[0]
    assert off.confirm_prefix_cache_hit(A, (), 896) == 0


# ------------------------------------------------------------------------------------------------------------------------ request checks


def test_start_pos_outside_the_prompt_and_with_an_image_are_request_errors_before_any_lane_is_touched(expect_error):
    a, model, drv, pg = make()
    A = prompt(11, 300)
    for s in (300, 301, -1):
        with expect_error(ad.Qwen4RequestError, "resumes from position"):
            call(a, [A], starts=[s])
    assert not drv.events and not any(any(p.mapped) for p in pg.pools)
    off = make(cache=False)[0]
    with expect_error(ad.Qwen4RequestError, "starts at 0"):
        call(off, [A], starts=[128])


class Vis:
    def encode(self, pv, grids):
        return torch.zeros(int(pv.shape[0]) // 4, 2048, dtype=torch.bfloat16)

    def runs(self, ids, image_grids, video_grids):
        from models.demos.blackhole.qwen4_35b_a3b import vision

        return vision.media_runs(ids, image_grids, video_grids, image_token_id=PAD, video_token_id=PAD + 1)

    def build(self, ids, grids, feats, context=None):
        lanes = [i for i, t in enumerate(ids) if t == PAD]
        return SimpleNamespace(shift=4, delta=-4, lanes=lanes, features=feats, context=context)


def img_prompt(n=300, start=6, pads=8):
    p = prompt(12, n)
    p[start : start + pads] = [PAD] * pads
    return p


def media(p):
    pads = [i for i, t in enumerate(p) if t == PAD]
    return dict(
        pixel_values=[[torch.zeros(4 * len(pads), 1536, dtype=torch.bfloat16)]],
        image_grid_thw=[[torch.tensor([1, 4, len(pads)])]],
        mm_placeholder_offsets=[[pads[0]]],
        mm_placeholder_lengths=[[len(pads)]],
        mm_identifiers=[["h0"]],
    )


def test_an_image_row_bypasses_the_cache_and_a_text_row_of_the_same_call_does_not(expect_error):
    a, model, drv, pg = make(vision=Vis())
    P = img_prompt()
    T = prompt(13, 600)
    with expect_error(ad.Qwen4RequestError, "image request cannot resume"):
        call(a, [P], starts=[128], **media(P))
    assert not drv.events
    res = call(a, [P], **media(P))
    assert first(res) == [cold_first(P)] and a.prefix.S["requests"] == 0 and all(not idx.nodes for idx in a.prefix.idx)
    a.release_request(0)
    # a multi-row call needs per-row media: one image row (row 0) next to a text row (row 1) in ONE call
    toks = torch.zeros(2, 600, dtype=torch.int64)
    toks[0, :300], toks[1] = torch.tensor(P), torch.tensor(T)
    m = {k: [v[0], None] for k, v in media(P).items()}  # row 1 = text
    out = a.prefill_forward(
        toks, None, None, prompt_lens=np.array([300, 600]), start_pos=np.array([0, 0]), empty_slots=[0, 1], **m
    )
    assert first(out) == [cold_first(P), cold_first(T)]
    assert a.prefix.S["requests"] == 1  # only the text row went through begin / commit
    a.release_request(0)
    a.release_request(1)
    idle(a, pg)


def test_warmup_style_prefills_without_a_handle_never_enter_the_cache():
    a, model, drv, pg = make()
    a._bind_and_prefill(0, [1 + (i % 1000) for i in range(900)])
    a._release_lane(0)
    assert a.prefix.S["requests"] == 0 and all(not idx.nodes for idx in a.prefix.idx) and len(a.prefix.arena) == 0
    idle(a, pg)


def test_warmup_prepares_the_record_store_once_after_the_last_warmup_prefill():
    a, model, drv, pg = make()
    ev, reset = [], model.reset_state
    a.prefix.store.prepare = lambda: ev.append(("prepare", len(drv.log)))
    model.reset_state = lambda: (ev.append("reset"), reset())[1]
    a.warmup_model_prefill()
    assert len(drv.log) > 10 and ev == [
        ("prepare", len(drv.log)),
        "reset",
    ]  # after the last prefill, before the whole-batch reset
    assert a.prefix.S["requests"] == 0 and all(
        not i.nodes for i in a.prefix.idx
    )  # warmup prompts never enter the cache
    a.warmup_model_prefill()
    assert len(ev) == 2  # once
    idle(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ two phases, ordering


def test_every_row_is_opened_before_the_first_prefill_and_hit_rows_open_first():
    a, model, drv, pg = make()
    A = prompt(14, 1000)
    call(a, [A])
    a.release_request(0)
    Y = prompt(15, 700)
    order = []
    b0 = a.prefix.begin
    a.prefix.begin = lambda lane, ids, start, rt, req="?": (
        order.append(("begin", lane, start)),
        b0(lane, ids, start, rt, req=req),
    )[1]
    drv.events.clear()
    out = call(a, [Y, A], starts=[0, sched_start(a, A)], slots=[0, 1])  # row 0 = a miss, row 1 = a hit
    assert first(out) == [cold_first(Y), cold_first(A)]
    assert order == [
        ("begin", 1, 768),
        ("begin", 0, 0),
    ]  # the hit row opens first (lane 1), both before the first prefill
    assert [e[0] for e in drv.events] == ["prefill", "prefill"] and drv.events[0][
        1
    ] == 0  # the prefills stay in row order
    assert a.prefix.S["phantom"] == 0
    a.release_request(0)
    a.release_request(1)
    idle(a, pg)


def test_a_miss_rows_eviction_cannot_take_the_chain_of_a_hit_row_of_the_same_call():
    D = 70  # data pages per pair
    a, model, drv, pg = make(pages=reserved_pages(POOL_USERS) + D)
    C = prompt(16, 1000)  # 6 pages held, the OLDEST chain
    call(a, [C], slots=[0])
    a.release_request(0)
    for i, n in enumerate((4000, 1300)):  # unrelated chains: 30 + 10 pages, newer
        call(a, [prompt(20 + i, n)], slots=[0])
        a.release_request(0)
    held = int(pg.pools[0].held.sum())
    assert held == 46 and len(pg.pools[0].free) == D - held
    start = sched_start(a, C)
    assert start == 768
    Y = prompt(
        30, 900
    )  # a miss row on lane 0 that needs 33 pages while only 24 are free: it must evict, and C is the LRU victim
    out = call(a, [Y, C], starts=[0, start], slots=[0, 1])
    assert first(out) == [cold_first(Y), cold_first(C)]
    assert a.prefix.S["phantom"] == 0 and a.prefix.S["hit"] == 768
    books(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ failures


def test_a_failed_prefill_gives_everything_back_and_the_next_request_still_hits(expect_error):
    a, model, drv, pg = make()
    A = prompt(17, 1000)
    call(a, [A])
    a.release_request(0)
    start = sched_start(a, A)
    free0 = [len(p.free) for p in pg.pools]
    nodes0 = sum(len(i.nodes) for i in a.prefix.idx)
    drv.fail_at = 1000
    drv.ran.clear()
    with expect_error(RuntimeError, "device error"):
        call(a, [A], starts=[start])
    drv.fail_at = None
    idle(a, pg)
    assert (
        [len(p.free) for p in pg.pools] == free0
        and sum(len(i.nodes) for i in a.prefix.idx) == nodes0
        and a.prefix.S["aborted"] == 1
    )
    assert sched_start(a, A) == 768
    drv.ran.clear()
    assert first(call(a, [A], starts=[768])) == [cold_first(A)] and drv.ran == [(768, 1000)]


def test_a_failure_in_row_two_of_three_aborts_rows_two_and_three_and_keeps_row_one(expect_error):
    a, model, drv, pg = make()
    A, Y, Z = prompt(18, 1000), prompt(19, 900), prompt(21, 800)
    pf = drv.prefill_forward
    n = []

    def boom(ids, tag, user=None, **kw):
        n.append(user)
        if len(n) == 2:
            raise RuntimeError("device error")
        return pf(ids, tag, user=user, **kw)

    drv.prefill_forward = boom
    with expect_error(RuntimeError, "device error"):
        call(a, [A, Y, Z])
    assert n == [0, 1]  # row 3 never ran
    assert a._tags.keys() == {0} and pg.pools[0].mapped[0]  # row 1 committed, bound, and still holds its pages
    for lane in (1, 2):
        assert not pg.pools[0].mapped[lane]  # the failing row and the one never reached hold no pages
    assert not a.prefix.arena.pins and not a.prefix.arena.pending
    assert a.prefix.S["aborted"] == 2 and a.prefix.S["requests"] == 1  # accounted at commit: only row 1
    books(a, pg)
    a.release_request(0)
    idle(a, pg)


def test_pool_full_in_the_opening_phase_is_a_request_error_and_leaks_nothing(expect_error):
    a, model, drv, pg = make(pages=reserved_pages(POOL_USERS) + 40)  # one lane's whole context per pair
    A, Y = prompt(22, 700), prompt(23, 700)
    free0 = [len(p.free) for p in pg.pools]
    with expect_error(ad.Qwen4RequestError, "no KV pages for lane 1"):  # slots 0 and 1 are lanes 0 and 1 of pair 0
        call(a, [A, Y], slots=[0, 1])
    assert not drv.events and [len(p.free) for p in pg.pools] == free0
    assert a.prefix.S["aborted"] == 1  # the row opened before the refusal was given back
    idle(a, pg)
    assert first(call(a, [A], slots=[0])) == [cold_first(A)]  # the pool is whole again


def test_a_failing_commit_releases_the_lane_and_the_driver_tag(expect_error):
    a, model, drv, pg = make()
    A = prompt(24, 1000)

    def bad(h):
        raise RuntimeError("index error")

    a.prefix.commit = bad
    with expect_error(RuntimeError, "index error"):
        call(a, [A])
    assert not drv.bound and not a._tags and not any(pg.pools[0].mapped) and not a.prefix.arena.pending
    assert a.prefix.S["aborted"] == 1
    books(a, pg)


def test_without_routing_a_chain_on_the_other_pair_is_confirmed_but_not_served_and_counted(caplog):
    """The cache stays honest when routing cannot help (``test_routing_no_device``: no idle lane on the holder pair): ``confirm`` answers with the best pair, the slot's lane is on the other one, the hit is NOT taken (the
    pages live on the other pair's chips) and it is counted as phantom + wrong_pair.  ``_route`` is switched off here to pin that path in isolation.
    """
    a, model, drv, pg = make()
    a._route = lambda *args: None
    A = prompt(25, 1000)
    call(a, [A], slots=[0])  # lane 0 = pair 0
    a.release_request(0)
    start = sched_start(a, A)
    assert start == 768
    drv.ran.clear()
    with caplog.at_level("WARNING", logger="vllm.qwen4.prefix"):
        assert first(call(a, [A], starts=[start], slots=[4])) == [cold_first(A)]  # slot 4 = lane 4 = pair 1
    assert drv.ran[0] == (0, 256) and a.prefix.S["phantom"] == 768 and a.prefix.S["wrong_pair"] > 0


def test_bind_and_prefill_closes_its_own_handle_when_the_driver_or_the_commit_fails(expect_error):
    """The handle must not depend on the caller's cleanup (``prefill_forward`` has its own, a second line of defence)."""
    for how in ("driver", "commit"):
        a, model, drv, pg = make()
        A = prompt(26, 1000)
        tag = a._new_tag()
        h = a.prefix.begin(0, A, 0, a.context, req=tag)
        if how == "driver":
            drv.fail_at = 500
        else:
            a.prefix.commit = lambda h: (_ for _ in ()).throw(RuntimeError("index error"))
        with expect_error(RuntimeError, "device error|index error"):
            a._bind_and_prefill(0, A, tag=tag, h=h)
        assert h.state == "aborted" and not any(pg.pools[0].mapped) and not a._tags and not drv.bound
        books(a, pg)


def test_a_lane_that_is_still_bound_is_released_before_its_row_opens():
    """The plugin re-prefills a preempted / resumed request into its slot without a release_request first."""
    a, model, drv, pg = make()
    A, Y = prompt(27, 1000), prompt(28, 900)
    call(a, [A], slots=[0])
    assert first(call(a, [Y], slots=[0])) == [cold_first(Y)]  # a different prompt into the bound lane
    assert list(drv.bound.values()) == [0] and a._tags.keys() == {0}
    call(a, [A], slots=[0])
    drv.ran.clear()
    assert first(call(a, [A], starts=[sched_start(a, A)], slots=[0])) == [
        cold_first(A)
    ]  # its OWN chain, lane still bound
    assert drv.ran == [(768, 1000)] and a.prefix.S["phantom"] == 0
    a.release_request(0)
    idle(a, pg)
