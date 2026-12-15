# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: K-S (SERVE_SPEC_DESIGN.md): the plugin adapter at K drafts with the REAL ring contract behind ``serve_drafter.ServeDrafter`` (fake ring drafter, fake model): lane lifecycle, per-round DLEN agreement, hooked / cold
starts, EOS / max_new truncation mid-round, park / resume, preemption (release + re-prefill on a lane), the warm-up order, the unproposed-round flush, desync detection, and the OFF path (flag off; flag on with a drafter that has no
K-S hooks) call-for-call equal to the g2b tip the slice started from (4a627da2745).  Run from the repo root:
  TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> PYTHONPATH=. python_env/bin/python -m pytest -p no:cacheprovider --confcutdir=models/demos/blackhole/qwen4_35b_a3b/tests -q <this file>"""

import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_mtp as fk  # noqa: E402
import fake_ring_drafter as fr  # noqa: E402
import fake_wide as fw  # noqa: E402
from test_adapter_wide_host import MODES, _scripted_run, drive, prompt, spec  # noqa: E402,F401 (spec = fixture)

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.serve_drafter import ServeDrafter  # noqa: E402

BASE = "4a627da2745"  # the g2b tip this slice branched from: the off path must equal it
Adapter = ad.Qwen4MTPForCausalLM
MS = type("MS", (), {"calls": 0, "reset_programs": classmethod(lambda cls: setattr(cls, "calls", cls.calls + 1))})


def build(monkeypatch, B=4, K=7, arm=True, cls=fw.FakeWide, ctx=8192, **kw):
    """-> (adapter, model, ring drafter, serve drafter): the ServeDrafter over a FakeRingDrafter, a driver that leaves the ring filled (arm) or not."""
    monkeypatch.setenv(wide.ENV, str(K))
    model = cls(B, K, **kw)
    ring = fr.FakeRingDrafter(B)
    sd = ServeDrafter(ring, B, K)
    a = Adapter(model, fr.HookDriver(model, ring, arm), None, B, ctx, mrope=True, ms_cls=MS, drafter=sd)
    return a, model, ring, sd


def check_rings(a, ring, sim):
    """Every live request's lane has DLEN == its next anchor position; every free lane is empty."""
    busy = set()
    for r in sim.reqs:
        lane = a.lanes.lane[r.slot]
        busy.add(lane)
        assert ring.dlen[lane] == r.pos, (lane, int(ring.dlen[lane]), r.pos)
    for lane in set(range(a.B)) - busy:
        assert ring.dlen[lane] == 0 and not ring.ring[lane], lane


def drive_checked(sim, a, ring, seed, n_jobs=12, max_new=(2, 60), pause=None):
    rng = random.Random(seed)
    jobs = [(prompt(500 + i, rng.randrange(5, 50)), rng.randrange(*max_new)) for i in range(n_jobs)]
    done, step = [], 0
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < a.B and rng.random() < 0.6:
            p, n = jobs.pop()
            done.append((sim.prefill(p, n), p))
            check_rings(a, ring, sim)
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if sim.layout == "front" and step % 3 == 0 else None)
            check_rings(a, ring, sim)
        step += 1
    for r, p in done:
        assert r.out == fk.chain(p, r.max_new), (p[:3], len(r.out))
    return done


# ---------------------------------------------------------------------------------------------------------------------- the lifecycle under the plugin walk
@pytest.mark.parametrize("K", [3, 7])
@pytest.mark.parametrize("arm", [True, False])
def test_streams_are_exact_and_the_ring_follows_the_model_every_round(monkeypatch, spec, K, arm):
    """Joins, finishes (max_new truncates the last round: EOS-like), row shuffles: lossless streams, DLEN == the next anchor position after every step, all lanes empty at the end; a hooked prefill starts on the ring, an
    unhooked one starts COLD (empty ring, lo = n)."""
    a, model, ring, sd = build(monkeypatch, 4, K, arm)
    sim = fw.PluginSimK(a, spec)
    done = drive_checked(sim, a, ring, seed=K)
    n = len(done)
    assert (
        sd.stats["ring_starts" if arm else "cold_starts"] == n
        and sd.stats["cold_starts" if arm else "ring_starts"] == 0
    )
    assert sd.stats["rounds"] > n and sd.stats["releases"] >= n
    assert not ring.dlen.any() and not ring.lo.any()
    if not arm:  # cold: lo = the prompt length (the lane's first valid key)
        assert any(e[0] == "start" and e[2] > 0 for e in ring.log)


def test_x_next_pos_and_live_reach_the_real_round_in(monkeypatch, spec):
    """The default round_in is the REAL draft.drafter.RoundIn (frozen dataclass + check()): one lane live, the others parked."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn

    a, model, ring, sd = build(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec, layout="slots")
    r = sim.prefill(prompt(9, 12), 20)
    seen = []
    orig = ring.step
    ring.step = lambda taps, rnd, k: (seen.append(rnd), orig(taps, rnd, k))[1]
    sim.step()
    (rnd,) = seen
    assert isinstance(rnd, RoundIn) and rnd.live.tolist() == [a.lanes.lane[r.slot] == i for i in range(4)]
    assert int(rnd.pos[a.lanes.lane[r.slot]]) == 12 and int(rnd.adv[a.lanes.lane[r.slot]]) >= 1


def test_a_round_with_no_live_lane_runs_no_drafter_step(monkeypatch, spec):
    a, model, ring, sd = build(monkeypatch, 4, 3)
    res = sd.propose(
        types.SimpleNamespace(y=np.zeros((4, 4), np.int64), taps=None), np.ones(4, np.int64), np.zeros(4, bool), 3
    )
    assert res.ids.shape == (4, 3) and not res.num_valid.any() and not ring.log


# ---------------------------------------------------------------------------------------------------------------------- park / resume, preemption
def test_a_parked_lane_resumes_without_a_hand_off(monkeypatch, spec):
    """A bound request that sits out 5 rounds (not live: parked row, its ring untouched) continues at pos == DLEN and its stream is exact."""
    a, model, ring, sd = build(monkeypatch, 4, 7, cls=fr.ParkWide)
    sim = fw.PluginSimK(a, spec, layout="slots")
    ra, rb = sim.prefill(prompt(1, 20), 60), sim.prefill(prompt(2, 25), 60)
    for _ in range(3):
        sim.step()
    la = a.lanes.lane[ra.slot]
    parked_at = int(ring.dlen[la])
    sim.reqs.remove(ra)
    for _ in range(5):
        sim.step()
        assert int(ring.dlen[la]) == parked_at and not ra.done
    sim.reqs.insert(0, ra)
    sim.run()
    assert ra.out == fk.chain(ra.prompt, ra.max_new) and rb.out == fk.chain(rb.prompt, rb.max_new)


def test_preemption_is_release_plus_a_fresh_prefill_on_the_same_lane(monkeypatch, spec):
    """vLLM recompute: the request leaves mid-stream and the same prompt prefills again (on the lane it left): the old ring is gone, the new stream is exact."""
    a, model, ring, sd = build(monkeypatch, 4, 7)
    sim = fw.PluginSimK(a, spec, layout="slots")
    p = prompt(3, 30)
    r1 = sim.prefill(p, 40)
    for _ in range(4):
        sim.step()
    lane = a.lanes.lane[r1.slot]
    assert ring.dlen[lane] == r1.pos > len(p)
    sim.reqs.remove(r1)
    a.release_request(r1.slot)
    assert ring.dlen[lane] == 0 and not ring.ring[lane]
    r2 = sim.prefill(p, 40)
    assert a.lanes.lane[r2.slot] == lane and ring.dlen[lane] == len(p)
    sim.run()
    assert r2.out == fk.chain(p, 40)


# ---------------------------------------------------------------------------------------------------------------------- warm-up, flush, desync
@pytest.mark.parametrize("trace", [True, False])
def test_the_drafter_warms_up_after_the_models_rounds_and_leaves_no_state(monkeypatch, spec, trace):
    a, model, ring, sd = build(monkeypatch, 4, 7)
    a.warmup_model_prefill()
    resets0, order = model.resets, []
    orig = ring.step
    ring.step = lambda taps, rnd, k: (order.append((model.resets, len(model.commits))), orig(taps, rnd, k))[1]
    a.warmup_model_decode(enable_trace=trace)
    n_model = len(model.commits)
    assert n_model >= 1 and sd.stats["warm"] == ring.warm + 3 == len(order)
    assert all(
        r == resets0 and c == n_model for r, c in order
    )  # every drafter step came after ALL of the model's idle rounds, before its reset_state
    assert model.resets == resets0 + (1 if trace else 0)
    assert not ring.dlen.any() and not ring.ring[0]


def test_an_unproposed_round_is_followed_by_the_ring(monkeypatch, spec):
    """A verify whose propose never ran, then a prefill (the flush: commit as nothing accepted): the model advanced one row (the anchor), so the ring appends that row too."""
    a, model, ring, sd = build(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec, layout="slots")
    r = sim.prefill(prompt(4, 15), 50)
    sim.step()
    lane = a.lanes.lane[r.slot]
    dl = int(ring.dlen[lane])
    sim.step(propose=False)  # the verify ran, the plugin never called propose
    sim.prefill(prompt(5, 10), 10)  # flush of the pending round, the prefill is on another lane
    assert a.stats.flushes == 1 and int(ring.dlen[lane]) == dl + 1
    assert [int(e[2][lane]) for e in ring.log if e[0] == "step"][
        -1
    ] == 1  # the discarded-draft step appended exactly the anchor row


def test_a_flush_after_every_lane_was_released_runs_no_drafter_step(monkeypatch, spec):
    """All rows finished (the plugin never proposed), the lanes were released, then the next prefill flushes: the ring is already empty, no step, no error."""
    a, model, ring, sd = build(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec, layout="slots")
    r = sim.prefill(prompt(7, 14), 50)
    sim.step(propose=False)
    sim.reqs.remove(r)
    a.release_request(r.slot)
    n = sum(e[0] == "step" for e in ring.log)
    sim.prefill(prompt(8, 9), 5)
    assert sum(e[0] == "step" for e in ring.log) == n and a.stats.flushes == 1


def test_a_ring_that_disagrees_with_the_model_is_a_named_error(monkeypatch, spec, expect_error):
    a, model, ring, sd = build(monkeypatch, 4, 3)
    sim = fw.PluginSimK(a, spec, layout="slots")
    r = sim.prefill(prompt(6, 12), 30)
    ring.dlen[a.lanes.lane[r.slot]] += 3  # a missed release / a lost prefill end
    with expect_error(ValueError, "desync.*lanes \\[%d\\]" % a.lanes.lane[r.slot]):
        sim.step()


def test_a_ring_that_is_not_the_servers_k_is_refused(monkeypatch, expect_error):
    ring = fr.FakeRingDrafter(4)
    with expect_error(ValueError, "built for 4 lanes|B = 8"):
        ServeDrafter(ring, 8, 7)
    sd = ServeDrafter(ring, 4, 7)
    with expect_error(ValueError, "K = 7"):
        sd.propose(
            types.SimpleNamespace(y=np.zeros((4, 8), np.int64), taps=None), np.ones(4, np.int64), np.ones(4, bool), 3
        )


# ---------------------------------------------------------------------------------------------------------------------- the off path
def _base_adapter():
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    rel = (HERE.parent.parent / "ttnn/server/adapter.py").resolve().relative_to(top)
    r = subprocess.run(["git", "show", f"{BASE}:{rel}"], cwd=top, capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"{BASE} not in this clone")
    mod = types.ModuleType("qwen4_adapter_g2b_base")
    mod.__file__ = f"adapter@{BASE}"
    sys.modules[mod.__name__] = mod
    exec(compile(r.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("B", [4, 8])
@pytest.mark.parametrize("off", [None, "", "0"])
def test_flag_off_is_call_for_call_the_g2b_tip(monkeypatch, spec, B, off):
    """The production B = 8 (and B = 4) non-spec path: every model call and adapter return over a scripted run equals the adapter at the commit this slice branched from."""
    base = _base_adapter()
    monkeypatch.delenv(wide.ENV, raising=False) if off is None else monkeypatch.setenv(wide.ENV, off)
    mine = _scripted_run(Adapter, B, 5)
    old = _scripted_run(base.Qwen4MTPForCausalLM, B, 5)
    assert len(old[0]) > 100 and any(e[0] == "commit" for e in old[0])
    assert mine == old and Adapter._wide is None


def _wide_run(cls, monkeypatch, spec_mod, mode):
    monkeypatch.setenv(wide.ENV, "3")
    model = fw.FakeWide(4, 3, **MODES[mode])
    a = cls(model, fk.FakeDriver(model), None, 4, 8192, mrope=True, ms_cls=MS, drafter=fw.ToyDrafter())
    sim = fw.PluginSimK(a, spec_mod)
    a.warmup_model_decode(enable_trace=True)
    done = drive(sim, a, 11)
    model.events = [e for e in model.events]
    return (
        [(r.out, r.counts) for r, _ in done],
        [(c.pos.tolist(), c.adv.tolist(), c.folded, None if c.live is None else c.live.tolist()) for c in model.commits],
        list(model.events), model.resets, a.stats.rounds, a.stats.flushes, a._wide.adv_hist.tolist(), dict(a._wide.width_hist),
    )  # fmt: skip


@pytest.mark.parametrize("mode", ["plain", "fold_live", "split"])
def test_flag_on_with_a_drafter_that_has_no_serve_hooks_is_call_for_call_the_g2b_tip(monkeypatch, spec, mode):
    """The K-F path of every model capability set, driven by the toy drafter (no ``wants_pos`` / lifecycle methods): nothing the slice added is observable."""
    base = _base_adapter()
    assert _wide_run(Adapter, monkeypatch, spec, mode) == _wide_run(base.Qwen4MTPForCausalLM, monkeypatch, spec, mode)
