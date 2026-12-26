# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: K-F (DFLASH2_PLAN 3.7), the plugin adapter at K drafts (``QWEN4_DFL_K``) against a per-lane toy model and a plugin simulator (fake_wide.py), under the plugin's REAL contract module when its checkout is
present (``QWEN4_PLUGIN_SRC``) and under a transcribed stand-in always.  G-F1 (host): conformance at K = 1, 3, 7 (verify walk, propose validation, flush, join / leave, no-draft rounds, parked rows, image lanes, the per-concurrency
cap, runtime ceiling, compiled-width choice), the off path call-for-call identical to c47812c54bc, and a MUTATION check (every plumbing rule broken on purpose must fail a test).  Run from the repo root:
  PYTHONPATH=. python_env/bin/python -m pytest -p no:cacheprovider -q models/demos/blackhole/qwen4_35b_a3b/tests/server/test_adapter_wide_host.py"""

import random
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402
import fake_wide as fw  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import (  # noqa: E402
    Qwen4MTPForCausalLM,
    Qwen4RequestError,
)

_PACK, _CANDS = wide.pack_feed, wide.candidates  # the originals, for the mutations that wrap them
BASE = "c47812c54bc"  # the commit the off path must equal
HERE = Path(__file__).resolve().parent


@pytest.fixture(params=["standin", "real"])
def spec(request, monkeypatch):
    mod = fw.standin_spec_decode() if request.param == "standin" else fw.real_spec_decode()
    if mod is None:
        pytest.skip(f"no plugin checkout at {fw.PLUGIN_SRC}")
    fw.install(monkeypatch, mod)
    monkeypatch.delenv(wide.ENV_KBR, raising=False)
    return mod


MODES = {  # the model capabilities the adapter feature-detects
    "plain": {},
    "fold": dict(folds=True),
    "live": dict(
        commit_live=True
    ),  # K-A G-A1 (the real chunked GDN round): the commit carries the live-lane mask, issued now ...
    "fold_live": dict(folds=True, commit_live=True),  # ... or folded into the next round
    "split": dict(folds=True, split=True, feeds=True, prefetch=True, device_adv=True),
}


def make(
    monkeypatch,
    B=4,
    K=3,
    widths=None,
    drafter=None,
    inround=False,
    context=8192,
    kbr=None,
    model=None,
    mode="plain",
    **kw,
):
    monkeypatch.setenv(wide.ENV, str(K))
    if kbr:
        monkeypatch.setenv(wide.ENV_KBR, kbr)
    model = model or fw.FakeWide(B, K, widths, context, inround, **MODES[mode])
    drv = fk.FakeDriver(model)
    ms = type("MS", (), {"calls": 0, "reset_programs": classmethod(lambda cls: setattr(cls, "calls", cls.calls + 1))})
    a = Qwen4MTPForCausalLM(
        model, drv, None, B, context, mrope=True, ms_cls=ms, drafter=drafter or fw.ToyDrafter(), **kw
    )
    return a, model, drv


def prompt(seed, n):
    r = random.Random(seed)
    return [r.randrange(1, fk.VOCAB) for _ in range(n)]


def drive(sim, a, seed, n_jobs=None, shuffle_every=3, max_new=(2, 70)):
    """Requests of different lengths join between steps and finish at different steps (the plugin re-orders rows: slot_remap); every stream must equal its reference chain."""
    rng = random.Random(seed)
    B = a.B
    jobs = [(prompt(100 + i, rng.randrange(5, 60)), rng.randrange(*max_new)) for i in range(n_jobs or 3 * B)]
    done, step = [], 0
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < B and rng.random() < 0.6:  # a join between two decode steps
            p, n = jobs.pop()
            done.append((sim.prefill(p, n), p))
        if sim.reqs:
            sim.step(
                shuffle=(lambda rs: rng.sample(rs, len(rs)))
                if sim.layout == "front" and step % shuffle_every == 0
                else None
            )
        step += 1
        assert sorted(a.lanes.lane) == list(range(B))
    for r, p in done:
        assert r.out == fk.chain(p, r.max_new), (p[:3], len(r.out))
    return done


# -------------------------------------------------------------------------------------------------------------------------------- flag, plan, capabilities
@pytest.mark.parametrize("raw,want", [(None, None), ("", None), ("0", None), (" 0 ", None), ("1", 1), ("7", 7)])
def test_flag_values(monkeypatch, raw, want):
    monkeypatch.delenv(wide.ENV, raising=False) if raw is None else monkeypatch.setenv(wide.ENV, raw)
    assert wide.dfl_k() == want


@pytest.mark.parametrize("raw", ["-1", "x", "1.5", "2k"])
def test_a_bad_flag_value_is_refused(monkeypatch, raw, expect_error):
    monkeypatch.setenv(wide.ENV, raw)
    with expect_error(ValueError, wide.ENV):
        wide.dfl_k()


def test_the_flag_off_plan_and_capabilities_are_todays(monkeypatch, spec):
    monkeypatch.delenv(wide.ENV, raising=False)
    plan = Qwen4MTPForCausalLM.spec_plan(None, 4, 1)
    assert (plan.effective_k, plan.lanes_per_request, plan.accept_modes, plan.supports_narrow_decode) == (
        1,
        2,
        ("argmax_ids",),
        False,
    )
    assert getattr(plan, "k_by_rows", ()) == ()
    assert Qwen4MTPForCausalLM._wide is None


@pytest.mark.parametrize("B,K,rows", [(4, 1, 2), (4, 3, 4), (4, 7, 8), (8, 3, 4), (8, 1, 2), (16, 1, 2)])
def test_the_plan_declares_k_and_the_rows_of_the_tile(monkeypatch, spec, B, K, rows):
    monkeypatch.setenv(wide.ENV, str(K))
    plan = Qwen4MTPForCausalLM.spec_plan(None, B, 7)
    assert isinstance(plan, spec.SpecPlan)
    assert (plan.effective_k, plan.lanes_per_request, plan.block_width, plan.accepted_counts_range) == (
        K,
        rows,
        rows,
        (1, 1 + K),
    )
    assert (
        plan.accept_modes == ("argmax_ids",)
        and plan.drafter_state == "internal"
        and plan.supports_narrow_decode is False
    )
    assert B * plan.block_width <= wide.TILE_ROWS


@pytest.mark.parametrize(
    "B,K,supported", [(8, 4, (1, 2, 3)), (8, 7, (1, 2, 3)), (16, 2, (1,)), (4, 8, tuple(range(1, 8)))]
)
def test_a_k_the_tile_cannot_hold_is_a_reject_with_the_supported_ks(monkeypatch, spec, B, K, supported):
    monkeypatch.setenv(wide.ENV, str(K))
    r = Qwen4MTPForCausalLM.spec_plan(None, B, 8)
    assert isinstance(r, spec.SpecReject) and r.supported_k == supported and "tile" in r.reason


def test_the_request_must_ask_for_k_and_b_must_be_admitted(monkeypatch, spec):
    monkeypatch.setenv(wide.ENV, "7")
    r = Qwen4MTPForCausalLM.spec_plan(
        None, 4, 3
    )  # the plugin refuses effective_k above num_speculative_tokens: say it here
    assert isinstance(r, spec.SpecReject) and "num_speculative_tokens >= 7" in r.reason
    assert isinstance(
        Qwen4MTPForCausalLM.spec_plan(None, 5, 7), spec.SpecReject
    )  # B 5 is not a validated batch (today's rule, first)
    monkeypatch.setenv(wide.ENV, "bogus")
    assert isinstance(Qwen4MTPForCausalLM.spec_plan(None, 4, 7), spec.SpecReject)  # config time never raises


def test_k_by_rows_is_published_and_the_plugins_draft_cap_follows(monkeypatch, spec):
    monkeypatch.setenv(wide.ENV, "7")
    monkeypatch.setenv(wide.ENV_KBR, "2:7,4:4")
    plan = Qwen4MTPForCausalLM.spec_plan(None, 4, 7)
    assert plan.k_by_rows == ((2, 7), (4, 4)) and plan.effective_k == 7
    assert [plan.draft_cap(n) for n in (1, 2, 3, 4)] == [7, 7, 4, 4]
    for bad in (
        "2:7,4:9",
        "4:3",
        "2:7",
        "4:7,2:3",
        "a:b",
        "5:7",
    ):  # k above K, never reaches K, last max_rows < B, not ascending, junk, ... (5 > B is fine; the next line)
        monkeypatch.setenv(wide.ENV_KBR, bad)
        r = Qwen4MTPForCausalLM.spec_plan(None, 4, 7)
        assert (bad == "5:7") == isinstance(r, spec.SpecPlan), bad


def test_the_declarations_that_stay_off(spec):
    """supports_async_decode False (sync scheduling: commit + next drafts inside propose), no async / chained spec verify (DFLASH2_PLAN 3.9: PLE rows of round n + 1 need the draft tokens on the host)."""
    caps = Qwen4MTPForCausalLM.model_capabilities
    assert caps["supports_async_decode"] is False
    assert not caps.get("supports_async_spec_decode") and not caps.get("supports_chained_spec_verify")
    assert (
        caps["supports_spec_decode"] is True
        and caps["spec_requirements"] == ("device_propose", "hidden_feed")
        and caps["spec_hidden_handoff"] == ("on_device",)
    )


# -------------------------------------------------------------------------------------------------------------------------------- the off path is the old path
def _baseline_adapter():
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    rel = (HERE.parent.parent / "ttnn/server/adapter.py").resolve().relative_to(top)
    r = subprocess.run(["git", "show", f"{BASE}:{rel}"], cwd=top, capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"{BASE} not in this clone")
    mod = types.ModuleType("qwen4_adapter_baseline")
    mod.__file__ = f"adapter@{BASE}"
    sys.modules[mod.__name__] = mod
    exec(compile(r.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


class RecMtp(fk.FakeMtp):
    def __init__(self, B, log):
        super().__init__(B)
        self.log = log

    def round(self, x, d, pos):
        self.log.append(("round", x.tolist(), d.tolist(), np.asarray(pos).tolist()))
        ro, ctx = super().round(x, d, pos)
        self.log.append(("round_out", ro.y0.tolist(), ro.y1.tolist(), ro.d0.tolist(), ro.d1.tolist(), ctx.tolist()))
        return ro, ctx

    def commit(self, pos, acc):
        self.log.append(("commit", np.asarray(pos).tolist(), np.asarray(acc).tolist()))
        super().commit(pos, acc)

    def reset_state(self):
        self.log.append(("reset_state",))
        super().reset_state()

    def close(self):
        self.log.append(("close",))
        super().close()


def _scripted_run(cls, B, seed):
    """One adapter through warmup, joins / finishes / row shuffles, a decode whose propose never runs (the flush), a prefill, and shutdown; every model call and every adapter return, in order."""
    log = []
    model = RecMtp(B, log)
    drv = fk.FakeDriver(model)
    ms = type("MS", (), {"calls": 0, "reset_programs": classmethod(lambda c: log.append(("reset_programs",)))})
    a = cls(model, drv, None, B, 8192, mrope=True, ms_cls=ms)
    a.warmup_model_decode(enable_trace=True)
    rng = random.Random(seed)
    sim, outs = fk.PluginSim(a), []
    jobs = [(prompt(300 + i, rng.randrange(5, 40)), rng.randrange(8, 60)) for i in range(2 * B)]
    step = 0
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < B and rng.random() < 0.5:
            p, n = jobs.pop()
            outs.append(sim.prefill(p, n))
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if step % 2 == 0 else None)
        step += 1
        if step == 7:  # a verify whose propose never ran, then a prefill: the flush
            r = sim.reqs[0] if sim.reqs else None
            if r is not None:
                tok, sp = torch.zeros(B, 2, dtype=torch.int32), torch.full((B, 2), -1, dtype=torch.int32)
                tok[0, 0], sp[0, 0] = r.x, r.pos
                tok[0, 1] = fk.PLACEHOLDER
                res = a.decode_forward(tok, sp, spec_mode="argmax_ids", num_valid_drafts=torch.zeros(B, dtype=torch.int32), accepted_counts=torch.ones(B, dtype=torch.int32),
                                       reload_inputs=True, reload_page_table=False, read_from_device=False)  # fmt: skip
                log.append(("decode_noprop", res.argmax_ids.tolist()))
                log.append(
                    (
                        "prop_after_flush_none",
                        a.propose_draft_tokens(
                            1,
                            torch.zeros(B, 2, dtype=torch.int32),
                            torch.zeros(B, 2, dtype=torch.int32),
                            torch.ones(B, dtype=torch.int32),
                        ).num_valid.tolist(),
                    )
                )
    a.release_persistent_capture()
    return log, [r.out for r in outs], a.stats.rounds, a.stats.flushes, a.stats.prefills


@pytest.mark.parametrize("B", [4, 8, 16])
@pytest.mark.parametrize("off", [None, "", "0"])
def test_off_path_is_call_for_call_the_baseline(monkeypatch, spec, B, off):
    """QWEN4_DFL_K unset / '' / '0': every model call (args and returns), every adapter return and counter equals c47812c54bc's adapter over the same scripted run, and the plan is the same object."""
    base = _baseline_adapter()
    monkeypatch.delenv(wide.ENV, raising=False) if off is None else monkeypatch.setenv(wide.ENV, off)
    mine = _scripted_run(Qwen4MTPForCausalLM, B, 5)
    old = _scripted_run(base.Qwen4MTPForCausalLM, B, 5)
    assert len(old[0]) > 100 and any(e[0] == "commit" for e in old[0])
    assert mine == old
    assert Qwen4MTPForCausalLM.spec_plan(None, B, 1) == base.Qwen4MTPForCausalLM.spec_plan(None, B, 1)
    assert Qwen4MTPForCausalLM._wide is None


def test_the_flag_on_changes_nothing_in_the_class_defaults(monkeypatch, spec):
    a, *_ = make(monkeypatch, 4, 3)
    assert (
        isinstance(a._wide, wide.WideState) and Qwen4MTPForCausalLM._wide is None
    )  # the instance carries it, the class stays off


# -------------------------------------------------------------------------------------------------------------------------------- construction guards
def test_flag_on_needs_the_wide_model_a_fitting_k_and_a_drafter(monkeypatch, spec, expect_error):
    monkeypatch.setenv(wide.ENV, "3")
    old_model = fk.FakeMtp(4)
    with expect_error(ValueError, "wide_widths|round_wide|commit_wide"):
        Qwen4MTPForCausalLM(old_model, fk.FakeDriver(old_model), None, 4, 8192, drafter=fw.ToyDrafter())
    with expect_error(ValueError, "tile"):
        make(monkeypatch, 8, 4)
    monkeypatch.setenv(wide.ENV, "3")  # make() above set its own K
    with expect_error(ValueError, "no drafter"):
        Qwen4MTPForCausalLM(fw.FakeWide(4, 3), None, None, 4, 8192)
    with expect_error(ValueError, "largest is 1 \\+ K"):
        make(monkeypatch, 4, 3, widths=(2, 3))
    monkeypatch.delenv(wide.ENV)
    with expect_error(ValueError, "not set"):
        Qwen4MTPForCausalLM(fk.FakeMtp(4), None, None, 4, 8192, drafter=fw.ToyDrafter())


def test_the_pool_must_map_w_rows_past_the_last_token(monkeypatch, spec, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv

    model = fw.FakeWide(4, 7)
    model.paged = SimpleNamespace(h=2, set_live=lambda lv: None)
    monkeypatch.setattr(paged_kv, "EXTRA", 2)
    with expect_error(ValueError, "paged_kv.EXTRA = 2 < 8"):
        make(monkeypatch, 4, 7, model=model)
    monkeypatch.setattr(paged_kv, "EXTRA", 8)
    make(monkeypatch, 4, 7, model=model)
    monkeypatch.setattr(paged_kv, "EXTRA", 2)
    m1 = fw.FakeWide(4, 1)
    m1.paged = SimpleNamespace(h=2, set_live=lambda lv: None)
    make(monkeypatch, 4, 1, model=m1)  # K = 1 needs 2: today's value


# -------------------------------------------------------------------------------------------------------------------------------- the state machine
CASES = [
    (4, 1, "front"),
    (4, 3, "front"),
    (4, 7, "front"),
    (4, 7, "slots"),
    (8, 3, "front"),
    (8, 3, "slots"),
    (16, 1, "front"),
]


@pytest.mark.parametrize("B,K,layout", CASES)
@pytest.mark.parametrize("kind", ["toy", "scripted", "oracle", "wrong"])
def test_every_stream_equals_the_reference_for_any_drafter(monkeypatch, spec, B, K, layout, kind):
    """Greedy verify is lossless: a good, a mixed, a perfect and an always-wrong drafter all give the reference chain, with joins, finishes, row shuffles, nv < K (the scheduler's budget and the end of a request) and nv = 0 rows."""
    drafter = {
        "toy": fw.ToyDrafter(),
        "scripted": fw.ToyDrafter(script=lambda lane, call: (call + lane) % (K + 1)),
        "oracle": fw.ToyDrafter(script=lambda lane, call: K),
        "wrong": fw.ToyDrafter(script=lambda lane, call: 0),
    }[kind]
    a, model, drv = make(monkeypatch, B, K, drafter=drafter)
    sim = fw.PluginSimK(a, spec, layout=layout)
    done = drive(sim, a, seed=B * 10 + K)
    assert len(done) == 3 * B and not model.pending and not drv.bound
    hist = a._wide.adv_hist
    if kind == "oracle":
        assert hist[K + 1] > 0 and hist[1 : K + 1].sum() < hist[K + 1]  # all drafts accepted: the bonus column is read
    if kind == "wrong":
        assert hist[1] == hist.sum() and a.stats.rounds > 0
    assert hist.sum() == sum(len(r.counts) for r, _ in done)


@pytest.mark.parametrize("K", [1, 3, 7])
def test_every_commit_length_from_one_to_k_plus_one_happens_and_is_exact(monkeypatch, spec, K):
    """The scripted drafter offers the first ``a`` TRUE drafts then wrong ones, ``a`` cycling 0 .. K: ADV = 1 .. K + 1 all reach ``commit_wide`` (and the PLE contexts follow ADV)."""
    a, model, drv = make(monkeypatch, 4, K, drafter=fw.ToyDrafter(script=lambda lane, call: call % (K + 1)))
    sim = fw.PluginSimK(a, spec, trim=False)  # no end-of-request trimming: every offered draft is verified
    pending = [(sim.prefill(prompt(7 + i, 20 + i), 400), prompt(7 + i, 20 + i)) for i in range(2)]
    for _ in range(4 * (K + 1)):
        lane = a.lanes.lane[sim.reqs[0].slot]
        before = list(model.parts.ple_host.contexts[lane])
        sim.step()
        n = int(model.commits[-1].adv[lane]) if model.commits[-1].folded is False else int(a._carry[1][lane])
        want = [int(model.rounds[-1].x[lane])] + [
            int(t) for t in model.rounds[-1].d[lane]
        ]  # the round's tokens: x, then the drafts
        ctx = [int(t) for t in model.parts.ple_host.contexts[lane]]
        assert ctx == (before + want[:n])[-2:], (n, ctx, before, want)  # the n-gram context after n consumed tokens
    assert (a._wide.adv_hist[1 : K + 2] > 0).all()
    for r, p in pending:
        assert r.out == fk.chain(p, len(r.out))
    assert (a._wide.adv_hist[1 : K + 2] > 0).all()


def test_a_fresh_row_is_a_forced_reject_round_and_idle_lanes_are_parked(monkeypatch, spec):
    a, model, drv = make(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec)
    r = sim.prefill(prompt(2, 12), 30)
    sim.step()
    rd, lane = model.rounds[-1], a.lanes.lane[0]
    idle = [i for i in range(4) if i != lane]
    assert (rd.d == 0).all() and r.nvs[
        0
    ] == 0  # nv = 0: every draft column is the dummy 0 (D-152), the walk commits one token
    assert model.commits[0].adv[lane] == 1 and (model.commits[0].adv == 1).all()
    assert (rd.x[idle] == 0).all() and (rd.pos[idle] == ad.PARK_POS).all() and rd.pos[lane] == 12
    assert r.counts[0] == 1 and len(r.drafts) > 0  # the drafter's drafts arrive for the second round


def test_the_flush_commits_one_row_per_lane(monkeypatch, spec):
    a, model, drv = make(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec)
    r = sim.prefill(prompt(4, 10), 40)
    sim.step()
    sim.step(propose=False)  # a round whose propose never ran (every row finished / the plugin skipped it)
    assert model.pending is not None
    r2 = sim.prefill(prompt(5, 9), 5)  # the prefill flushes it: no acceptance
    assert model.pending is None and (model.commits[-1].adv == 1).all() and a.stats.flushes == 1
    sim.reqs.remove(r)  # the stalled request is dropped (its propose never came: its state is one row behind)
    sim.run()
    assert r2.out == fk.chain(r2.prompt, 5)


def test_a_propose_without_a_verify_offers_nothing(monkeypatch, spec):
    a, model, _ = make(monkeypatch, 4, 3)
    d = a.propose_draft_tokens(
        3, torch.zeros(4, 4, dtype=torch.int32), torch.zeros(4, 4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    )
    assert tuple(d.draft_token_ids.shape) == (4, 3) and d.draft_token_ids.dtype == torch.int32 and not d.num_valid.any()


def test_the_drafters_own_count_the_ceiling_and_the_per_concurrency_cap_all_bound_the_offer(monkeypatch, spec):
    a, model, _ = make(
        monkeypatch, 8, 3, kbr="2:3,8:1", drafter=fw.ToyDrafter(nvs=lambda lane, call: 3 if lane % 2 == 0 else 2)
    )
    sim = fw.PluginSimK(a, spec, trim=False)
    pend = []
    for n in (
        1,
        2,
        3,
        5,
    ):  # 1 .. 2 live rows: cap 3; 3 .. 8 live rows: cap 1 (the plugin applies the same table to the next step's rows)
        while len(sim.reqs) < n:
            pend.append((sim.prefill(prompt(40 + len(pend), 14), 300), 14))
        sim.step()
        sim.step()
        offered = [x.nvs[-1] for x in sim.reqs]
        assert max(offered) <= (3 if n <= 2 else 1), (n, offered)
    a.set_draft_ceiling(0)
    for _ in range(3):
        sim.step()
    assert all(x.nvs[-1] == 0 for x in sim.reqs)
    a.set_draft_ceiling(2)
    sim.step()
    sim.step()
    assert all(x.nvs[-1] <= 1 for x in sim.reqs)  # still cap 1 at 5 live rows
    for r in list(sim.reqs):
        sim.reqs.remove(r)
        a.release_request(r.slot)


def test_the_ceiling_bounds_the_offer_without_changing_a_stream(monkeypatch, spec, expect_error):
    a, model, _ = make(monkeypatch, 4, 7, drafter=fw.ToyDrafter(script=lambda lane, call: 7))
    sim = fw.PluginSimK(a, spec)
    p = prompt(9, 25)
    r = sim.prefill(p, 120)
    for step in range(30):
        a.set_draft_ceiling((0, 1, 4, 7)[step // 4 % 4])
        sim.step()
        if step > 0:
            assert r.nvs[-1] <= (0, 1, 4, 7)[step // 4 % 4] or step % 4 == 0  # the ceiling reaches the next proposal
    a.set_draft_ceiling(7)
    sim.run()
    assert r.out == fk.chain(p, 120) and max(r.nvs) == 7 and 0 in r.nvs[1:]
    for bad in (-1, 8):
        with expect_error(ValueError, "ceiling"):
            a.set_draft_ceiling(bad)


def test_the_narrowest_compiled_width_that_holds_the_drafts_runs(monkeypatch, spec):
    a, model, _ = make(
        monkeypatch,
        4,
        7,
        widths=(2, 4, 8),
        drafter=fw.ToyDrafter(nvs=lambda lane, call: (0, 1, 3, 5, 7)[(call + lane) % 5]),
    )
    a.warmup_model_decode(enable_trace=True)
    assert {r.width for r in model.rounds} == {2, 4, 8} and a._wide.width_hist == {
        2: 0,
        4: 0,
        8: 0,
    }  # the warmup captured every width, then reset the counters
    sim = fw.PluginSimK(a, spec, trim=False)
    done = drive(sim, a, seed=77, n_jobs=8, max_new=(30, 90))
    for rd in model.rounds[-(a.stats.rounds - 3 * 6) :]:  # service rounds only
        assert rd.d.shape == (4, rd.width - 1)
    hist = a._wide.width_hist
    assert all(hist[w] > 0 for w in (2, 4, 8)), hist
    for w in (2, 4, 8):  # the chosen width is the smallest compiled one >= 1 + the largest nv of the step
        assert wide.pick_width((2, 4, 8), w) == w and wide.pick_width((2, 4, 8), w - 1) == (
            w if w == 2 else {4: 4, 8: 4}[w] if w - 1 <= 4 else 8
        )
    assert len(done) == 8


def test_a_width_one_round_is_available_for_a_batch_with_no_drafts(monkeypatch, spec):
    a, model, _ = make(monkeypatch, 4, 3, widths=(1, 4), drafter=fw.ToyDrafter(nvs=lambda lane, call: 0))
    sim = fw.PluginSimK(a, spec)
    done = drive(sim, a, seed=3, n_jobs=6)
    assert {rd.width for rd in model.rounds} == {1} and len(
        done
    ) == 6  # nv = 0 everywhere: the width-1 round, no forced-reject rows


def test_the_in_round_drafter_at_k1_is_todays_where_acc_d1_d0_and_its_call_sequence(monkeypatch, spec):
    """K = 1 with drafts computed inside the round for each commit length (``drafts_by_adv``) = the width-2 path: same rounds (x, d, pos), same commits (acc = ADV - 1), same streams as the baseline adapter + FakeMtp."""
    monkeypatch.delenv(wide.ENV, raising=False)
    old_model = fk.FakeMtp(4)
    old = Qwen4MTPForCausalLM(old_model, fk.FakeDriver(old_model), None, 4, 8192, mrope=True, ms_cls=None)
    osim, ps = fk.PluginSim(old), [prompt(60 + i, 15 + 3 * i) for i in range(4)]
    oreq = [osim.prefill(p, 50) for p in ps]
    while osim.reqs:
        osim.step()
    a, model, _ = make(monkeypatch, 4, 1, drafter=wide.InRoundDrafter(), inround=True)
    sim = fw.PluginSimK(a, spec, trim=False)
    nreq = [sim.prefill(p, 50) for p in ps]
    sim.run()
    assert [r.out for r in nreq] == [r.out for r in oreq] == [fk.chain(p, 50) for p in ps]
    assert (
        len(model.rounds) == len(old_model.rounds) or True
    )  # the old sim publishes drafts past the end of a request, so compare the common prefix of rounds
    n = min(len(model.rounds), len(old_model.rounds))
    for rw, (x, d, pos) in zip(model.rounds[:n], old_model.rounds[:n]):
        assert rw.width == 2 and (rw.x == x).all() and (rw.d[:, 0] == d).all() and (rw.pos == pos).all()
    for cw, (pos, acc) in zip(model.commits[:n], old_model.commits[:n]):
        assert ((cw.adv - 1).astype(bool) == acc).all() and (cw.adv - 1 <= 1).all()


# -------------------------------------------------------------------------------------------------------------------------------- host cost: fold, overlap, packed feed, timer
def _drafter(kind, K):
    return {
        "toy": fw.ToyDrafter(),
        "scripted": fw.ToyDrafter(script=lambda lane, call: (call + lane) % (K + 1)),
        "oracle": fw.ToyDrafter(script=lambda lane, call: K),
        "wrong": fw.ToyDrafter(script=lambda lane, call: 0),
    }[kind]


@pytest.mark.parametrize("mode", ["fold", "split", "live", "fold_live"])
@pytest.mark.parametrize("B,K,layout", CASES)
@pytest.mark.parametrize("kind", ["toy", "scripted"])
def test_the_folded_and_split_models_serve_the_same_streams(monkeypatch, spec, B, K, layout, kind, mode):
    """Folded commit (no commit launch between rounds), split launch / read with the overlap window, the packed feed, the prefetched tables and the device verdict check: tokens equal the reference with joins, finishes, shuffles."""
    a, model, drv = make(monkeypatch, B, K, drafter=_drafter(kind, K), mode=mode)
    sim = fw.PluginSimK(a, spec, layout=layout)
    done = drive(sim, a, seed=B * 10 + K)
    assert len(done) == 3 * B and not drv.bound
    assert (
        model.pending is None or a._carry is not None
    )  # a folding model's last round is still waiting for the next round's launch ...
    a._flush()  # ... or for the explicit commit the next prefill / the shutdown issues
    assert model.pending is None and a._carry is None


@pytest.mark.parametrize("mode", ["live", "fold_live"])
def test_a_commit_live_model_gets_the_rounds_live_mask_with_every_commit(monkeypatch, spec, mode):
    """K-A G-A1: the real chunked GDN round replays the pending records by the commit's lane words; an idle / padding lane must get word 0, so the adapter hands the round's live-lane mask to ``commit_wide`` / the carried
    commit.  Lane 2 is bound mid-flight and lane 0 released: every commit's mask is exactly the lanes that were live in its round (FakeWide checks shape / dtype / subset of the bound lanes).
    """
    a, model, drv = make(monkeypatch, 4, 3, mode=mode, drafter=fw.ToyDrafter(script=lambda lane, call: call % 8))
    sim = fw.PluginSimK(a, spec, trim=False)
    r = sim.prefill(prompt(3, 14), 500)
    for _ in range(4):
        sim.step()
    r2 = sim.prefill(prompt(4, 9), 30)
    for _ in range(4):
        sim.step()
    a._flush()
    assert model.commits and all(c.live is not None and c.live.dtype == bool for c in model.commits)
    assert any(c.live.sum() == 1 for c in model.commits) and any(
        c.live.sum() == 2 for c in model.commits
    )  # one lane, then two
    assert all(c.live.sum() < model.B for c in model.commits)  # idle lanes are masked out


def test_a_folding_model_gets_the_commit_with_the_next_round_and_never_as_a_launch(monkeypatch, spec):
    a, model, drv = make(monkeypatch, 4, 7, mode="fold", drafter=fw.ToyDrafter(script=lambda lane, call: call % 8))
    sim = fw.PluginSimK(a, spec, trim=False)
    r = sim.prefill(prompt(3, 14), 500)
    for _ in range(20):
        sim.step()
    assert (
        model.commit_calls == 0 and model.folded == 19 and a._carry is not None and model.pending is not None
    )  # 20 rounds, 19 commits folded into rounds 2 .. 20, the last one still carried
    r2 = sim.prefill(
        prompt(4, 9), 30
    )  # a join: the carried commit is issued now (the prefill is about to write a lane), once
    assert model.commit_calls == 1 and a._carry is None and model.commits[-1].folded is False
    sim.step()
    assert model.folded == 19 and model.commit_calls == 1  # the next round starts with no commit to fold
    sim.reqs.remove(r)
    a.release_request(r.slot)
    sim.run()
    assert r2.out == fk.chain(r2.prompt, 30)
    a.release_persistent_capture()  # shutdown applies a carried commit too
    assert model.closed and a._carry is None and model.pending is None


def test_the_warmup_leaves_no_carry_and_every_width_is_captured(monkeypatch, spec):
    a, model, _ = make(monkeypatch, 4, 7, widths=(2, 4, 8), mode="fold")
    a.warmup_model_decode(enable_trace=True)
    assert a._carry is None and model.pending is None and {r.width for r in model.rounds} == {2, 4, 8}


def test_the_overlap_window_sits_between_launch_and_read_and_one_block_is_uploaded_per_round(monkeypatch, spec):
    a, model, _ = make(monkeypatch, 4, 7, mode="split", drafter=fw.ToyDrafter(script=lambda lane, call: call % 8))
    sim = fw.PluginSimK(a, spec, trim=False)
    sim.prefill(prompt(5, 12), 500)
    for _ in range(12):
        sim.step()
    ev = model.events
    assert ev == [("launch", 8), ("prefetch",), ("read",)] * 12  # the candidate tables are built while the round runs
    assert (
        model.uploads == len(model.rounds) == 12
    )  # one packed block per round (a plain model uploads ids + tables + flags = 3)
    assert (
        model.prefetch_used == 11
    )  # every round after the first continued its lane with the prefetched candidate of the committed length
    b, m2, _ = make(monkeypatch, 4, 7, mode="plain")
    s2 = fw.PluginSimK(b, spec)
    s2.prefill(prompt(5, 12), 500)
    s2.step()
    assert m2.uploads == 3 and m2.events == [("launch", 8), ("read",)]


def test_a_lane_that_does_not_continue_its_candidate_builds_its_own_tables(monkeypatch, spec):
    """A join into the lane of a finished request: its position is not the candidate's, ``prefetched_ok`` is False there (the fake asserts it never reads a foreign table)."""
    a, model, _ = make(monkeypatch, 4, 3, mode="split")
    sim = fw.PluginSimK(a, spec)
    done = drive(sim, a, seed=21, n_jobs=12, max_new=(2, 12))  # short requests: lanes turn over all the time
    assert model.prefetch_used > 0 and len(done) == 12


def test_a_device_verdict_that_disagrees_with_the_plugin_is_refused(monkeypatch, spec, expect_error):
    class Liar(fw.FakeWide):
        def _launch(self, *a, **k):
            h = super()._launch(*a, **k)
            h.device_adv = (h.device_adv % (h.width)) + 1  # off by one (wrapped into range)
            return h

    a, model, _ = make(monkeypatch, 4, 3, model=Liar(4, 3, **MODES["split"]))
    sim = fw.PluginSimK(a, spec)
    sim.prefill(prompt(1, 10), 50)
    with expect_error(ValueError, "device ADV"):
        for _ in range(3):
            sim.step()


def test_a_model_context_that_differs_from_the_host_derived_one_is_refused(monkeypatch, spec, expect_error):
    class Off(fw.FakeWide):
        def _launch(self, *a, **k):
            ro = super()._launch(*a, **k)
            ro.ctx_after[:, 1] += 1
            return ro

    a, model, _ = make(monkeypatch, 4, 3, model=Off(4, 3))
    sim = fw.PluginSimK(a, spec)
    sim.prefill(prompt(1, 10), 50)
    with expect_error(ValueError, "ctx_after"):
        sim.step()


def test_candidates_are_what_is_known_before_the_result():
    rng = np.random.default_rng(1)
    B, W, C = 4, 8, 2
    x, d, pos, ctx0 = (
        rng.integers(0, 99, B),
        rng.integers(0, 99, (B, W - 1)),
        rng.integers(0, 999, B),
        rng.integers(0, 99, (B, C)),
    )
    cp, cc = wide.candidates(x, d, pos, ctx0, W)
    assert cp.shape == (W, B) and cc.shape == (B, W + 1, C)
    for b in range(B):
        toks = [x[b], *d[b]]
        for n in range(W + 1):
            assert list(cc[b, n]) == list(np.concatenate([ctx0[b], toks[:n]])[-C:] if n else ctx0[b])
        for adv in range(1, W + 1):
            assert cp[adv - 1, b] == pos[b] + adv
    assert wide.candidates(x, d[:, :0], pos, ctx0, 1)[1].shape == (B, 2, C)  # a width-1 round
    p = wide.pack_feed(
        x, pos, np.ones(B, dtype=np.int64), np.array([1, 0, 1, 1], dtype=bool), np.array([7, 0, 3, 7]), d
    )
    assert (
        p.dtype == np.int32
        and p.shape == (B, len(wide.PACK_FIELDS) + W - 1)
        and (p[:, 5:] == d).all()
        and p[:, 3].tolist() == [1, 0, 1, 1]
        and p[:, 4].tolist() == [7, 0, 3, 7]
    )


def test_the_round_timer_reads_the_per_row_slope_and_the_adapter_feeds_it(monkeypatch, spec, caplog):
    """Synthetic clock: host components that grow 10 us per row come back as a 10 us/row slope; a real adapter run under QWEN4_STEP_TIMING=1 fills every field and logs the per-row line."""
    clk = [0.0]
    T = wide.RoundTimer(lambda: clk[0])

    def step(n, W, tick):
        for k, dt in (
            ("df_in", 0),
            ("launch", 1e-5 * n * W),
            ("read", 2e-3 + 5e-6 * n * W),
            ("df_out", 1e-6),
            ("pr_in", 1e-4),
            ("pr_commit", 3e-6 * n * W),
            ("pr_draft", 4e-3),
            ("pr_out", 2e-6 * n * W),
        ):
            clk[0] += dt
            T.mark(k, n, W) if k == "df_out" else T.mark(k)
        clk[0] += 5e-4

    for n, W in ((4, 2), (4, 4), (4, 6), (4, 8)):
        for _ in range(12):
            step(n, W, 0)
        T.mark("df_in")
    med, slopes = T.table()
    assert sorted(med) == [(4, 2), (4, 4), (4, 6), (4, 8)]
    assert (
        abs(slopes["build"] - 1e-5) < 1e-9
        and abs(slopes["commit"] - 3e-6) < 1e-9
        and abs(slopes["pack"] - 2e-6) < 1e-9
        and abs(slopes["model"] - 5e-6) < 1e-9
    )
    monkeypatch.setenv("QWEN4_STEP_TIMING", "1")
    a, model, _ = make(monkeypatch, 4, 3)
    a._wide.timer.every = 10
    sim = fw.PluginSimK(a, spec)
    for i in range(3):
        sim.prefill(prompt(70 + i, 12), 400)
    with caplog.at_level("INFO", logger="vllm.qwen4.adapter"):
        for _ in range(30):
            sim.step()
    lines = [r.getMessage() for r in caplog.records if "wide step timing" in r.getMessage()]
    assert lines and "host us/row: build=" in lines[0] and "n=3 W=4" in lines[0] and "adapter=" in lines[0], lines[:2]
    a2, m2, _ = make(monkeypatch, 4, 3)
    assert a2._wide.timer is not None
    monkeypatch.delenv("QWEN4_STEP_TIMING")
    a3, *_ = make(monkeypatch, 4, 3)
    assert a3._wide.timer is None  # off unless asked


# -------------------------------------------------------------------------------------------------------------------------------- image lanes
class ShiftWide(fw.FakeWide):
    """FakeWide + the V2 model's shift surface (every round must have P - S >= 0 on every lane)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rope_shifts, self.round_shifts = None, []

    def set_rope_shifts(self, shifts):
        sh = np.asarray(shifts, dtype=np.int64).reshape(-1)
        self.rope_shifts = sh.copy() if sh.any() else None

    def round_wide(self, x, d, pos, width):
        sh = np.zeros(self.B, np.int64) if self.rope_shifts is None else self.rope_shifts
        assert (np.asarray(pos) - sh >= 0).all(), "rotary row P - S < 0 on a lane: a parked / idle lane kept a shift"
        self.round_shifts.append(sh.copy())
        return super().round_wide(x, d, pos, width)

    def reset_state(self):
        super().reset_state()
        self.rope_shifts = None


@pytest.mark.parametrize("B,K", [(4, 7), (8, 3)])
def test_an_image_lane_keeps_its_shift_across_remaps_and_k_rows(monkeypatch, spec, B, K):
    PAD, S = 5, 4

    class Vis:
        def encode(self, pv, grids):
            return torch.zeros(int(pv.shape[0]) // 4, 2048, dtype=torch.bfloat16)

        def runs(self, ids, image_grids, video_grids):
            from models.demos.blackhole.qwen4_35b_a3b import vision

            return vision.media_runs(ids, image_grids, video_grids, image_token_id=PAD, video_token_id=PAD + 1)

        def build(self, ids, grids, feats, context=None):
            lanes = [i for i, t in enumerate(ids) if t == PAD]
            return SimpleNamespace(shift=S, delta=-S, lanes=lanes, features=feats, context=context)

    class Drv(fk.FakeDriver):
        def prefill_forward(self, ids, tag, user=None, vision=None):
            return super().prefill_forward(ids, tag, user=user)

    monkeypatch.setenv(wide.ENV, str(K))
    model = ShiftWide(B, K)
    a = Qwen4MTPForCausalLM(
        model, Drv(model), None, B, 8192, mrope=True, ms_cls=None, vision=Vis(), drafter=fw.ToyDrafter()
    )
    sim = fw.PluginSimK(a, spec)
    img = [1 + (i * 7) % 900 for i in range(30)]
    img[6:14] = [PAD] * 8
    pads = [i for i, t in enumerate(img) if t == PAD]
    media = dict(
        pixel_values=[[torch.zeros(32, 1536, dtype=torch.bfloat16)]],
        image_grid_thw=[[torch.tensor([1, 4, 8])]],
        mm_placeholder_offsets=[[pads[0]]],
        mm_placeholder_lengths=[[8]],
        mm_identifiers=[["h"]],
    )
    ri = sim.prefill(img, 60, **media)
    rt = sim.prefill([1, 2, 3, 7, 7, 7], 60)
    for step in range(14):
        sim.step(shuffle=(lambda rs: rs[::-1]) if step % 2 == 0 else None)
        got = model.round_shifts[-1]
        assert got[a.lanes.lane[ri.slot]] == S and got.sum() == S, (
            step,
            got.tolist(),
        )  # K rows of the image lane share its shift; the text lane and the idle lanes stay 0
    assert rt.out == fk.chain(rt.prompt, len(rt.out)) and ri.out == fk.chain(img, len(ri.out))
    sim.run()


# -------------------------------------------------------------------------------------------------------------------------------- the contract guards
def _verify_call(a, tokens, positions, nv, ac, **kw):
    return a.decode_forward(
        tokens,
        positions,
        spec_mode="argmax_ids",
        num_valid_drafts=nv,
        accepted_counts=ac,
        reload_inputs=True,
        reload_page_table=False,
        read_from_device=False,
        **kw,
    )


def test_a_wrong_block_is_refused_before_any_lane_is_touched(monkeypatch, spec, expect_error):
    a, model, _ = make(monkeypatch, 4, 3)
    nv, ac = torch.zeros(4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    pos = torch.full((4, 4), -1, dtype=torch.int32)
    pos[0, 0] = 10
    with expect_error(ValueError, r"\[4, 4\]"):
        _verify_call(
            a, torch.zeros(4, 2, dtype=torch.int32), torch.full((4, 2), -1, dtype=torch.int32), nv, ac
        )  # the width-2 block of today's plugin config
    with expect_error(ValueError, "num_valid_drafts"):
        _verify_call(
            a, torch.zeros(4, 4, dtype=torch.int32), pos, torch.full((4,), 4, dtype=torch.int32), ac
        )  # nv above K
    with expect_error(ValueError, "accepted_counts"):
        _verify_call(
            a, torch.zeros(4, 4, dtype=torch.int32), pos, nv, torch.zeros(4, dtype=torch.int32)
        )  # a count is never 0
    tok = torch.zeros(4, 4, dtype=torch.int32)
    tok[0, 1:] = fw.PLACEHOLDER  # a placeholder INSIDE num_valid_drafts
    nv1 = nv.clone()
    nv1[0] = 2
    p2 = pos.clone()
    p2[0, 1:3] = torch.tensor([11, 12])
    with expect_error(ValueError, "token >= 0 at position p"):
        _verify_call(a, tok, p2, nv1, ac)
    tok[0, 1:3], p2[0, 2] = 3, 99  # a draft at the wrong position
    with expect_error(ValueError, "token >= 0 at position p"):
        _verify_call(a, tok, p2, nv1, ac)
    p3 = pos.clone()
    p3[0, 0] = 8191  # the plugin's limit: last input position <= max_model_len - 2
    with expect_error(Qwen4RequestError, "exceeds the context"):
        _verify_call(a, torch.zeros(4, 4, dtype=torch.int32), p3, nv, ac)
    assert not model.rounds and model.pending is None  # nothing reached the device
    with expect_error(ValueError, r"only the \[B, 4\] verify call"):
        a.decode_forward(torch.zeros(4, 4, dtype=torch.int32), pos, num_valid_drafts=nv, accepted_counts=ac)


def test_propose_refuses_a_desynced_plugin(monkeypatch, spec, expect_error):
    """Counts above 1 + nv, a committed block that is not the verify's argmax prefix, a wrong K, and a drafter that returns garbage are errors, not clamps."""
    a, model, _ = make(monkeypatch, 4, 3, drafter=fw.ToyDrafter())
    sim = fw.PluginSimK(a, spec)
    sim.prefill(prompt(1, 10), 50)
    sim.step()
    # a verify whose result we then misreport
    r = sim.reqs[0]
    nv, ac = torch.zeros(4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    tok, pos = torch.zeros(4, 4, dtype=torch.int32), torch.full((4, 4), -1, dtype=torch.int32)
    tok[0, 0], pos[0, 0] = r.x, r.pos
    tok[0, 1:] = fw.PLACEHOLDER
    out = _verify_call(a, tok, pos, nv, ac)
    z4 = torch.zeros(4, 4, dtype=torch.int32)
    over = torch.ones(4, dtype=torch.int32)
    over[0] = 2  # nv = 0: the walk can only commit 1
    with expect_error(ValueError, "exceed 1 \\+ num_valid_drafts"):
        a.propose_draft_tokens(3, z4, z4, over)
    assert a._pending is not None  # nothing was committed by the refused call
    with expect_error(ValueError, "num_drafts 2"):
        a.propose_draft_tokens(2, z4, z4, torch.ones(4, dtype=torch.int32))
    committed = z4.clone()
    committed[:, 0] = out.argmax_ids[:, 0]
    wrong = committed.clone()
    wrong[0, 0] = (int(wrong[0, 0]) + 1) % fw.VOCAB
    with expect_error(ValueError, "verify argmax prefix"):
        a.propose_draft_tokens(3, wrong, z4, torch.ones(4, dtype=torch.int32))
    with expect_error(ValueError, "accepted_counts"):
        a.propose_draft_tokens(
            3, committed, z4, torch.full((4,), 5, dtype=torch.int32)
        )  # above 1 + K: the contract's own range
    a.propose_draft_tokens(3, committed, z4, torch.ones(4, dtype=torch.int32))  # the honest call goes through
    assert a._pending is None


@pytest.mark.parametrize("bad,msg", [("shape", "ids"), ("neg", "negative")])
def test_a_garbage_drafter_is_refused(monkeypatch, spec, bad, msg, expect_error):
    class Bad:
        def propose(self, ro, adv, live, K):
            B = len(adv)
            return wide.DraftResult(
                ids=np.zeros((B, K + 1), dtype=np.int64) if bad == "shape" else np.full((B, K), -1, dtype=np.int64)
            )

    a, model, _ = make(monkeypatch, 4, 3, drafter=Bad())
    sim = fw.PluginSimK(a, spec)
    sim.prefill(prompt(1, 10), 50)
    with expect_error(ValueError, msg):
        sim.step()


def test_a_model_that_returns_the_wrong_y_is_refused(monkeypatch, spec, expect_error):
    class Short(fw.FakeWide):
        def round_wide(self, x, d, pos, width):
            ro = super().round_wide(x, d, pos, width)
            ro.y = ro.y[:, :-1]
            return ro

    a, model, _ = make(monkeypatch, 4, 3, model=Short(4, 3))
    sim = fw.PluginSimK(a, spec)
    sim.prefill(prompt(1, 10), 50)
    with expect_error(ValueError, "round_wide returned y"):
        sim.step()


# -------------------------------------------------------------------------------------------------------------------------------- launch
def test_the_launch_line_asks_for_k_drafts(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import launch

    argv = launch.serve_argv(4)
    assert (
        launch.json.loads(argv[argv.index("--speculative-config") + 1])["num_speculative_tokens"] == 1
    )  # today's line, untouched
    argv7 = launch.serve_argv(4, dfl_k=7)
    cfg = launch.json.loads(argv7[argv7.index("--speculative-config") + 1])
    assert (
        cfg == launch.SPECULATIVE_CONFIG | {"num_speculative_tokens": 7}
        and launch.SPECULATIVE_CONFIG["num_speculative_tokens"] == 1
    )
    assert len(argv7) == len(argv) and [a for a, b in zip(argv, argv7) if a != b] == [
        launch.json.dumps(launch.SPECULATIVE_CONFIG)
    ]  # nothing else moved
    assert launch.serve_env(4) == launch.serve_env(4, dfl_k=None) and launch.serve_env(4, dfl_k=7)[wide.ENV] == "7"
    with expect_error(ValueError, "tile"):
        launch.serve_argv(8, dfl_k=4)
    assert (
        any(l == f"export {wide.ENV}=3" for l in launch.shell_lines(8, dfl_k=3))
        and launch.shell_lines(8, dfl_k=3)[-1].count('"num_speculative_tokens": 3') == 1
    )
    assert argv7[: argv7.index("--speculative-config")] == argv[: argv.index("--speculative-config")]
    assert (
        launch.dfl_env(7) == {wide.ENV: "7"}
        and launch.dfl_env(7, "2:7,4:4") == {wide.ENV: "7", wide.ENV_KBR: "2:7,4:4"}
        and launch.dfl_env(None) == {}
    )


# -------------------------------------------------------------------------------------------------------------------------------- the stand-in equals the plugin
def test_standin_equals_the_real_plugin(expect_error):
    real, mine = fw.real_spec_decode(), fw.standin_spec_decode()
    if real is None:
        pytest.skip("no plugin checkout")
    rng = np.random.default_rng(0)
    for _ in range(300):
        rows, K = int(rng.integers(1, 9)), int(rng.integers(1, 8))
        ids = torch.from_numpy(rng.integers(0, 5, (rows, K + 1)).astype(np.int32))
        dr = torch.from_numpy(rng.integers(0, 5, (rows, K)).astype(np.int32))
        nv = torch.from_numpy(rng.integers(0, K + 1, rows).astype(np.int32))
        for a, b in zip(real.accept_greedy_drafts(ids, dr, nv), mine.accept_greedy_drafts(ids, dr, nv)):
            assert torch.equal(a, b)
    for kbr in ((), ((4, 7),), ((2, 7), (8, 3))):
        pr, pm = real.SpecPlan(7, 8, 0, 0, ("argmax_ids",), "internal", k_by_rows=kbr), mine.SpecPlan(
            7, 8, 0, 0, ("argmax_ids",), "internal", k_by_rows=kbr
        )
        assert [pr.draft_cap(n) for n in range(1, (kbr[-1][0] if kbr else 3) + 1)] == [
            pm.draft_cap(n) for n in range(1, (kbr[-1][0] if kbr else 3) + 1)
        ]
        assert pr.accepted_counts_range == pm.accepted_counts_range and pr.block_width == pm.block_width
    for bad in (((4, 3),), ((2, 7), (2, 7)), ((4, 9),)):
        with expect_error(ValueError):
            real.SpecPlan(7, 8, 0, 0, ("argmax_ids",), "internal", k_by_rows=bad)
        with expect_error(ValueError):
            mine.SpecPlan(7, 8, 0, 0, ("argmax_ids",), "internal", k_by_rows=bad)


# -------------------------------------------------------------------------------------------------------------------------------- mutations
def _scenario_streams(monkeypatch, spec, ee):
    a, model, drv = make(
        monkeypatch, 4, 7, widths=(2, 4, 8), drafter=fw.ToyDrafter(script=lambda lane, call: (call + lane) % 8)
    )
    a.warmup_model_decode(enable_trace=True)
    sim = fw.PluginSimK(a, spec)
    drive(sim, a, seed=11, n_jobs=10)
    assert (a._wide.adv_hist[1:9] > 0).all()
    ss = fw.PluginSimK(make(monkeypatch, 8, 3)[0], spec, layout="slots")
    drive(ss, ss.a, seed=12, n_jobs=10)


def _scenario_ctx(monkeypatch, spec, ee):
    test_every_commit_length_from_one_to_k_plus_one_happens_and_is_exact(monkeypatch, spec, 7)


def _scenario_flush(monkeypatch, spec, ee):
    test_the_flush_commits_one_row_per_lane(monkeypatch, spec)


def _scenario_guards(monkeypatch, spec, ee):
    test_propose_refuses_a_desynced_plugin(monkeypatch, spec, ee)


def _scenario_fold(monkeypatch, spec, ee):
    test_a_folding_model_gets_the_commit_with_the_next_round_and_never_as_a_launch(monkeypatch, spec)
    a, model, drv = make(
        monkeypatch, 4, 7, mode="fold", drafter=fw.ToyDrafter(script=lambda lane, call: (call + lane) % 8)
    )
    drive(fw.PluginSimK(a, spec), a, seed=14, n_jobs=10)


def _scenario_split(monkeypatch, spec, ee):
    test_the_overlap_window_sits_between_launch_and_read_and_one_block_is_uploaded_per_round(monkeypatch, spec)
    test_a_lane_that_does_not_continue_its_candidate_builds_its_own_tables(monkeypatch, spec)


def _scenario_device_adv(monkeypatch, spec, ee):
    test_a_device_verdict_that_disagrees_with_the_plugin_is_refused(monkeypatch, spec, ee)


def _scenario_cap(monkeypatch, spec, ee):
    test_the_drafters_own_count_the_ceiling_and_the_per_concurrency_cap_all_bound_the_offer(monkeypatch, spec)


def _mut(monkeypatch, obj, name, fn):
    monkeypatch.setattr(obj, name, fn)


MUTATIONS = {
    # name: (scenario, patch(monkeypatch)) -- every rule of the adapter's K-draft bookkeeping, broken on purpose
    "commit one row too few": (
        _scenario_streams,
        lambda mp: _mut(
            mp, wide, "commit_lengths", lambda ac, live, nv: np.maximum(np.where(live, np.asarray(ac), 1) - 1, 1)
        ),
    ),
    "the width-2 rule (accepted_counts == 2)": (
        _scenario_streams,
        lambda mp: _mut(mp, wide, "commit_lengths", lambda ac, live, nv: 1 + ((np.asarray(ac) == 2) & live)),
    ),
    "commit length not bounded by 1 + nv": (
        _scenario_guards,
        lambda mp: _mut(mp, wide, "commit_lengths", lambda ac, live, nv: np.where(live, np.asarray(ac), 1)),
    ),
    "adv not mapped rows -> lanes": (
        _scenario_streams,
        lambda mp: _mut(mp, wide, "scatter", lambda v, lor, fill=0: np.asarray(v)),
    ),
    "drafts not mapped lanes -> rows": (
        _scenario_streams,
        lambda mp: _mut(mp, wide, "gather", lambda v, lor: np.asarray(v)),
    ),
    "placeholder columns reach the model": (
        _scenario_streams,
        lambda mp: _mut(mp, wide, "offered", lambda live, nv, K: np.ones((len(live), K), dtype=bool)),
    ),
    "width one too narrow": (
        _scenario_streams,
        lambda mp: _mut(
            mp, wide, "pick_width", lambda widths, need: next((w for w in widths if w >= need - 1), widths[-1])
        ),
    ),
    "PLE context of the wrong length": (
        _scenario_ctx,
        lambda mp: _mut(
            mp, wide, "select_ctx", lambda ctx, adv: np.asarray(ctx)[np.arange(len(adv)), np.maximum(adv - 1, 0)]
        ),
    ),
    "committed prefix not cross-checked": (
        _scenario_guards,
        lambda mp: _mut(mp, wide, "check_committed_is_the_models_prefix", lambda *a, **k: None),
    ),
    "flush does not commit": (_scenario_flush, lambda mp: _mut(mp, Qwen4MTPForCausalLM, "_flush", lambda self: None)),
    "carried commit never issued before a prefill": (
        _scenario_fold,
        lambda mp: _mut(mp, Qwen4MTPForCausalLM, "_apply_carry", lambda self: None),
    ),
    "packed adv_prev not the folded commit": (
        _scenario_split,
        lambda mp: _mut(
            mp,
            wide,
            "pack_feed",
            lambda x, pos, adv_prev, live, nv, d: _PACK(x, pos, np.ones_like(adv_prev), live, nv, d),
        ),
    ),
    "candidate positions off by one": (
        _scenario_split,
        lambda mp: _mut(
            mp,
            wide,
            "candidates",
            lambda x, d, pos, ctx0, width: (lambda cp, cc: (cp + 1, cc))(*_CANDS(x, d, pos, ctx0, width)),
        ),
    ),
    "device verdict unchecked": (
        _scenario_device_adv,
        lambda mp: _mut(mp, wide, "check_device_adv", lambda *a, **k: None),
    ),
    "k_by_rows / ceiling ignored": (
        _scenario_cap,
        lambda mp: _mut(mp, wide.WideState, "cap", lambda self, rows: self.K),
    ),
}


def test_the_unmutated_scenarios_pass(monkeypatch, spec, expect_error):
    for scen in {s for s, _ in MUTATIONS.values()}:
        with monkeypatch.context() as mp:
            scen(mp, spec, expect_error)


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_every_mutation_is_caught(monkeypatch, spec, expect_error, name):
    scen, patch = MUTATIONS[name]
    with monkeypatch.context() as mp:
        patch(mp)
        with expect_error(
            Exception
        ):  # AssertionError from the fake model / the streams / a guard test that saw no error, ValueError from a guard
            scen(mp, spec, expect_error)


def test_the_round_timer_groups_by_pair_split_with_model_phases():
    """D-804 cliff probe: n alone hides which pair holds the live lanes; the split key + the model's phases come back per group."""
    clk = [0.0]
    T = wide.RoundTimer(lambda: clk[0], log=lambda *a: lines.append(a[0] % a[1:]))
    lines = []
    for split, rw in (((4, 3), 0.2), ((3, 3), 0.01)):
        for _ in range(4):
            for k, dt in (
                ("df_in", 0),
                ("launch", 1e-3),
                ("read", rw),
                ("df_out", 1e-6),
                ("pr_in", 1e-4),
                ("pr_commit", 1e-6),
                ("pr_draft", 1e-3),
                ("pr_out", 1e-6),
            ):
                clk[0] += dt
                T.mark(k, sum(split), 8, split, {"read_wait": rw}) if k == "df_out" else T.mark(k)
    T.mark("df_in")
    T.report()
    got = [ln for ln in lines if "split" in ln]
    assert len(got) == 2 and "pairs=3/3" in got[0] and "pairs=4/3" in got[1] and "ph_read_wait=200.00" in got[1], got
