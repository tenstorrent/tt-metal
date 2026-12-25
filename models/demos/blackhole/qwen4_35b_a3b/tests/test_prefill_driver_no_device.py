# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""No-device tests of the C3 prefill host pieces: chunk plan, slot fit / binding, request lifecycle with a fake backend (overlap order, abort,
cancel, incomplete hand-off), the SP4 layer schedule, the hand-off checklist, the MoE host helpers (``call_plan``, ``pack_unified``) and the
multi-thread PLE rows lookup on a synthetic table (equal to the single-thread hash for any thread count).

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q <this file>
"""

from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import ngram_ids
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import moe as moe_host
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple_rows


# ---------------------------------------------------------------------------------------------------------------- chunk plan
@pytest.mark.parametrize("n", [1, 5, 127, 128, 129, 4095, 4096, 4097, 8192, 8193, 12345, 20000])
@pytest.mark.parametrize("chunk", [128, 1024, 4096, 8192])
def test_plan_covers_prompt_exactly(n, chunk):
    plan = d.plan_chunks(n, chunk)
    assert sum(c.n_real for c in plan) == n
    assert [c.start for c in plan] == [i * chunk for i in range(len(plan))]
    assert all(c.n_real == chunk and c.n_pad == chunk for c in plan[:-1])
    last = plan[-1]
    assert last.last and not any(c.last for c in plan[:-1])
    assert last.n_pad % d.ALIGN == 0 and last.n_real <= last.n_pad < last.n_real + d.ALIGN
    assert last.end == n and last.padded_end == last.start + last.n_pad


# ---------------------------------------------------------------------------------------------------------------- D-343 width buckets
BUCKETS = (128, 256, 512, 1024, 2048, 4096)


def check_bucket_plan(plan_fn, buckets=BUCKETS, context=8192):
    """The properties of a bucketed plan for EVERY admissible prompt length (1 .. context - 1): it covers the prompt, only built widths, full chunks unpadded, slot respected, padding < 2x above the smallest width."""
    slot_rows = context + d.DECODE_WINDOW
    widths = set()
    for n in range(1, context):
        plan = plan_fn(n, 4096, slot_rows)
        assert sum(c.n_real for c in plan) == n and plan[0].start == 0, n
        assert [c.start for c in plan] == list(np.cumsum([0] + [c.n_real for c in plan[:-1]])), n
        assert all(c.n_pad in buckets for c in plan), (n, [c.n_pad for c in plan])
        assert all(c.n_real == c.n_pad for c in plan[:-1]), n  # only the last chunk is padded
        last = plan[-1]
        assert last.last and not any(c.last for c in plan[:-1]) and last.n_real <= last.n_pad, n
        assert last.n_pad == next(w for w in buckets if w >= last.n_real), n  # the SMALLEST built width that holds it
        assert last.n_pad <= max(buckets[0], 2 * last.n_real), n  # at most 2x the rows
        assert last.padded_end <= slot_rows, n
        widths.update(c.n_pad for c in plan)
    assert widths <= set(buckets), sorted(widths)  # nothing else is ever built
    return widths


def natural_widths(context=8192):
    return {c.n_pad for n in range(1, context) for c in d.plan_chunks(n, 4096)}


def test_bucket_plan_is_off_by_default_and_unchanged(monkeypatch):
    monkeypatch.delenv("QWEN4_PF_WIDTH_BUCKETS", raising=False)
    assert d.width_buckets() == ()
    for n in range(1, 8200):
        plan = d.plan_chunks(n)
        assert [(c.start, c.n_real, c.n_pad) for c in plan] == [
            (i * 4096, min(4096, n - i * 4096), -(-min(4096, n - i * 4096) // 128) * 128) for i in range(-(-n // 4096))
        ]
    assert (
        len(natural_widths()) == 32
    )  # the 32 widths n <= 8192 can have: 8 KiB of L1_SMALL, the shipped region holds ~8 (SP4_L1SMALL)
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "")
    assert d.width_buckets() == ()


def test_every_n_maps_to_a_bucket_and_the_plan_covers_it(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", ",".join(map(str, BUCKETS)))
    assert d.width_buckets() == BUCKETS
    assert check_bucket_plan(d.plan_chunks) == set(
        BUCKETS
    )  # every bucket is used by some n, and only the 6 widths are ever built (32 without the lever)


def test_bucket_plan_examples(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", ",".join(map(str, BUCKETS)))
    pads = lambda n: [(c.n_real, c.n_pad) for c in d.plan_chunks(n)]  # noqa: E731
    assert pads(30) == [(30, 128)] and pads(129) == [(129, 256)] and pads(257) == [(257, 512)]
    assert pads(600) == [(600, 1024)] and pads(1500) == [(1500, 2048)]  # natural 640 / 1536 (the window-6 INFO prompts)
    assert pads(4096) == [(4096, 4096)] and pads(4097) == [(4096, 4096), (1, 128)]
    assert pads(8191) == [(4096, 4096), (4095, 4096)] and pads(8000) == [(4096, 4096), (3904, 4096)]


def test_chunks_beyond_the_widest_bucket_and_gappy_lists(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "128,2048")  # widest 2048 < the 4096 chunk: full chunks are 2048
    plan = d.plan_chunks(5000)
    assert [(c.n_real, c.n_pad) for c in plan] == [(2048, 2048), (2048, 2048), (904, 2048)]
    assert d.plan_chunks(100)[0].n_pad == 128 and d.plan_chunks(129)[0].n_pad == 2048
    monkeypatch.setenv(
        "QWEN4_PF_WIDTH_BUCKETS", "128,3072,8192"
    )  # 4096 is no width: full chunks are 3072 (a full chunk must be a built width)
    assert [(c.n_real, c.n_pad) for c in d.plan_chunks(7000)] == [(3072, 3072), (3072, 3072), (856, 3072)]


def test_bucket_env_validation(monkeypatch):
    for bad in ("100", "0", "8320", "128,x", "64"):
        monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", bad)
        with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
            d.width_buckets()
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "8192")  # no width <= the 4096 chunk
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        d.plan_chunks(100)
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "1024,128,128,512")  # sorted, de-duplicated
    assert d.width_buckets() == (128, 512, 1024)


def test_bucket_plan_slot_check_still_refuses(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", ",".join(map(str, BUCKETS)))
    with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --noconftest
        d.plan_chunks(1100, 4096, slot_rows=1536 + 128)  # natural width 1152 would fit, the bucket 2048 does not
    d.plan_chunks(1100, 4096, slot_rows=2048 + 128)


def test_bucket_plan_mutations_are_caught(monkeypatch):
    """The property checker must fail for each broken planner: no bucketing, round DOWN, the largest bucket for everything, a padded full chunk."""
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", ",".join(map(str, BUCKETS)))
    real = d.plan_chunks

    def mutate(f):
        def plan(n, chunk=4096, slot_rows=None):
            monkeypatch.delenv("QWEN4_PF_WIDTH_BUCKETS")
            try:
                base = real(n, chunk, slot_rows)
            finally:
                monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", ",".join(map(str, BUCKETS)))
            return [d.Chunk(c.index, c.start, c.n_real, f(c), c.last) for c in base]

        return plan

    mutants = {
        "unbucketed": lambda c: c.n_pad,
        "round_down": lambda c: max([w for w in BUCKETS if w <= c.n_pad] or [128]),
        "largest": lambda c: 4096,
        "next_pow2_plus": lambda c: next(w for w in BUCKETS if w >= c.n_pad) * (2 if c.n_pad == 640 else 1),
    }
    for name, f in mutants.items():
        with pytest.raises(AssertionError):  # allow-pytest.raises: --noconftest
            check_bucket_plan(mutate(f))
    check_bucket_plan(real)


def test_plan_rejects_bad_chunks_and_empty():
    for bad in (0, 64, 4097, 8192 + 128, -128):
        with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
            d.plan_chunks(10, bad)
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        d.plan_chunks(0, 4096)


def test_plan_padded_end_must_fit_the_slot():
    d.plan_chunks(8192, 4096, slot_rows=8192)  # exactly full: ok
    with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --noconftest
        d.plan_chunks(8193, 4096, slot_rows=8192 + 64)  # padded end 8320 > 8256


# ---------------------------------------------------------------------------------------------------------------- slots
def test_slot_fit_and_geometry():
    s = d.SlotTable(users=32, context=8192, dp=2)
    assert s.slot_rows == 8192 + 128 and s.qusers == 16
    s.fit(8192, 0)
    s.fit(4000, 4192)
    for n, new in [(8192, 1), (8193, 0), (1, 8192)]:
        with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --noconftest
            s.fit(n, new)
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        s.fit(0, 4)
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        d.SlotTable(context=8000)  # not a multiple of 128: a padded last chunk could leave the slot
    # the longest allowed prompt always plans inside the slot
    assert d.plan_chunks(8192, 4096, s.slot_rows)[-1].padded_end <= s.slot_rows


def test_slot_binding_maps_lane_to_dp_pair_and_qslot():
    s = d.SlotTable(users=32, context=1024, dp=2)
    b = [s.bind(f"r{u}") for u in range(32)]
    assert [x.user for x in b] == list(range(32))
    assert [(x.dp_pair, x.qslot) for x in b] == [(u // 16, u % 16) for u in range(32)]
    with pytest.raises(d.SlotBusy):  # allow-pytest.raises: --noconftest
        s.bind("r32")
    s.release(b[5])
    assert s.bind("again").user == 5
    with pytest.raises(d.SlotBusy):  # allow-pytest.raises: --noconftest
        s.bind("x", user=6)
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        s.release(b[5])  # owned by 'again' now


# ---------------------------------------------------------------------------------------------------------------- lifecycle
class FakeBackend:
    def __init__(self, layer_types, fail_at=None, skip=()):
        self.ev, self.layer_types, self.fail_at, self.skip = [], layer_types, fail_at, set(skip)

    def begin(self, b, tail=None):
        self.ev.append(("begin", b.user))

    def run_chunk(self, b, inp):
        self.ev.append(("run", inp.chunk.index))
        assert inp.tokens.shape == (inp.chunk.n_pad,)
        if inp.ple_rows is not None:
            assert inp.ple_rows.shape == (inp.chunk.n_pad, 2048) and not inp.ple_rows[inp.chunk.n_real :].any()
        if self.fail_at == inp.chunk.index:
            raise RuntimeError("boom")

    def finish(self, b, n):
        self.ev.append(("finish", n))
        report = {k: "ok" for k in d.handoff_names(self.layer_types)}
        for k in self.skip:
            report.pop(k)
        return 123, report

    def abort(self, b):
        self.ev.append(("abort", b.user))


class FakePle:
    """Rows of a token = its id broadcast; records submit order so the test can see the overlap."""

    def __init__(self, ev):
        self.ev, self.pool = ev, ThreadPoolExecutor(1)

    def initial_tail(self):
        return np.array([7, 7], dtype=np.int64)

    def submit(self, tokens, tail):
        self.ev.append(("ple_submit", int(tokens.size), int(tail[-1])))
        f = Future()
        f.set_result((np.repeat(tokens.astype(np.int16)[:, None], 2048, axis=1), np.concatenate([tail, tokens])[-2:]))
        return f


@pytest.fixture(scope="module")
def layer_types():
    return Qwen4Config.from_json(SNAPSHOT / "config.json").layer_types


def _driver(layer_types, backend, ple=True, chunk=128):
    return d.PrefillDriver(
        backend, d.SlotTable(4, 1024, 2), layer_types=layer_types, chunk=chunk, ple=FakePle(backend.ev) if ple else None
    )


def test_lifecycle_happy_path_overlaps_ple_with_the_device(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be)
    r = drv.prefill_forward(list(range(1, 301)), "a", max_new_tokens=8)  # 128 + 128 + 44 (pad to 128)
    assert r.first_token == 123 and r.n_tokens == 300 and [c.n_real for c in r.chunks] == [128, 128, 44]
    # the next chunk's host lookup is submitted BEFORE the current chunk runs on the device
    kinds = [e for e in be.ev if e[0] in ("ple_submit", "run")]
    assert kinds == [
        ("ple_submit", 128, 7),
        ("ple_submit", 128, 128),
        ("run", 0),
        ("ple_submit", 44, 256),
        ("run", 1),
        ("run", 2),
    ]
    assert be.ev[0][0] == "begin" and be.ev[-1] == ("finish", 300)
    assert r.handoff["position"] == 300 and r.handoff["lane_live"] is True
    assert drv.state["a"] == d.State.DONE and drv.slots.bound == {0: "a"}  # lane stays bound for the decode
    drv.release("a")
    assert drv.slots.bound == {}


def test_lifecycle_failure_aborts_and_frees_the_lane(layer_types):
    be = FakeBackend(layer_types, fail_at=1)
    drv = _driver(layer_types, be, ple=False)
    with pytest.raises(RuntimeError, match="boom"):  # allow-pytest.raises: --noconftest
        drv.prefill_forward(list(range(300)), "a")
    assert ("abort", 0) in be.ev and drv.slots.bound == {} and drv.state["a"] == d.State.FAILED
    drv.backend.fail_at = None
    assert drv.prefill_forward(list(range(10)), "b").lane == 0  # the lane is reusable


def test_lifecycle_cancel_between_chunks(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    orig = be.run_chunk

    def run(b, inp):
        orig(b, inp)
        if inp.chunk.index == 0:
            drv.cancel("a")

    be.run_chunk = run
    with pytest.raises(d.Cancelled):  # allow-pytest.raises: --noconftest
        drv.prefill_forward(list(range(500)), "a")
    assert [e for e in be.ev if e[0] == "run"] == [("run", 0)] and ("abort", 0) in be.ev
    assert drv.slots.bound == {} and drv.state["a"] == d.State.CANCELLED


def test_lifecycle_incomplete_handoff_is_refused(layer_types):
    be = FakeBackend(layer_types, skip=["qsa_kv_rows[3]"])
    drv = _driver(layer_types, be, ple=False)
    with pytest.raises(d.HandoffIncomplete, match="qsa_kv_rows"):  # allow-pytest.raises: --noconftest
        drv.prefill_forward(list(range(10)), "a")
    assert ("abort", 0) in be.ev and drv.slots.bound == {}


def test_lifecycle_refuses_over_length_before_touching_the_device(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be)
    with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --noconftest
        drv.prefill_forward(list(range(1025)), "a")
    with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --noconftest
        drv.prefill_forward(list(range(1000)), "b", max_new_tokens=25)
    assert be.ev == [] and drv.slots.bound == {}


def test_job_steps_equal_the_one_call_path(layer_types):
    """D-628: begin_job + step(...) + finish runs the same device / PLE events as prefill_forward, however the steps are cut on chunk boundaries."""
    prompt = list(range(1, 301))  # 128 + 128 + 44 at chunk 128
    ref = FakeBackend(layer_types)
    r0 = _driver(layer_types, ref).prefill_forward(prompt, "a", max_new_tokens=8)
    for cuts in ([None], [128, 256, None], [256, None], [128, 300]):
        be = FakeBackend(layer_types)
        drv = _driver(layer_types, be)
        job = drv.begin_job(prompt, "a", max_new_tokens=8)
        assert job.pos == 0 and job.boundaries() == [128, 256, 300] and not job.done
        for u in cuts:
            job.step(u)
            assert drv.state["a"] == d.State.PREFILLING or job.done
        assert job.done and job.pos == 300
        r = job.finish()
        assert (
            be.ev == ref.ev
            and r.first_token == r0.first_token == 123
            and [c.n_real for c in r.chunks] == [128, 128, 44]
        )
        assert drv.state["a"] == d.State.DONE and drv.slots.bound == {0: "a"}


def test_job_keeps_the_lane_bound_between_steps_and_resumes_at_pos(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(1, 301)), "a")
    assert (
        job.step(128) == 128 and job.pos == 128 and drv.slots.bound == {0: "a"} and drv.state["a"] == d.State.PREFILLING
    )
    assert job.step(128) == 0  # a call at the current position runs nothing
    assert job.step(300) == 172 and job.done
    assert [e for e in be.ev if e[0] == "run"] == [("run", 0), ("run", 1), ("run", 2)] and ("finish", 300) not in be.ev
    job.finish()
    assert be.ev[-1] == ("finish", 300)


def test_job_cut_inside_a_chunk_is_refused_before_anything_runs(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(1, 301)), "a")
    with pytest.raises(ValueError, match="not a chunk boundary"):  # allow-pytest.raises: --noconftest
        job.step(100)
    assert [e for e in be.ev if e[0] == "run"] == [] and drv.state[
        "a"
    ] == d.State.PREFILLING  # a refused cut does not kill the job
    job.step(128)
    with pytest.raises(ValueError, match="finish at chunk"):  # allow-pytest.raises: --noconftest
        job.finish()


def test_job_resumed_from_a_prefix_start_plans_the_tail(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(1, 301)), "a", start=128)
    assert job.pos == 128 and job.boundaries() == [256, 300]
    job.step(256)
    job.step(300)
    assert job.finish().n_tokens == 300


def test_job_cut_below_the_resume_position_is_a_noop_not_an_error(layer_types):
    # the scheduler counted a smaller hit than the model resumed from (D-673: ISL 10000 repeat, hit 9984, scheduler cut [0, 8192)): the cut is already served
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(1, 301)), "a", start=256)
    assert job.pos == 256 and job.boundaries() == [300]
    assert job.step(128) == 0 and job.pos == 256 and not job.closed and [e for e in be.ev if e[0] == "run"] == []
    assert job.step(300) == 44 and job.done
    assert job.finish().n_tokens == 300


def test_job_cancel_between_steps_releases_the_lane(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(500)), "a")
    job.step(128)
    drv.cancel("a")
    with pytest.raises(d.Cancelled):  # allow-pytest.raises: --noconftest
        job.step(256)
    assert [e for e in be.ev if e[0] == "run"] == [("run", 0)] and ("abort", 0) in be.ev
    assert drv.slots.bound == {} and drv.state["a"] == d.State.CANCELLED and job.closed
    with pytest.raises(ValueError, match="closed"):  # allow-pytest.raises: --noconftest
        job.step()
    assert drv.begin_job([1, 2, 3], "b").pos == 0  # the lane is reusable


def test_job_failure_in_a_later_step_aborts_and_frees_the_lane(layer_types):
    be = FakeBackend(layer_types, fail_at=2)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(500)), "a")
    job.step(256)
    with pytest.raises(RuntimeError, match="boom"):  # allow-pytest.raises: --noconftest
        job.step(384)
    assert ("abort", 0) in be.ev and drv.slots.bound == {} and drv.state["a"] == d.State.FAILED and job.closed


def test_job_abort_gives_the_lane_back_and_is_idempotent(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    job = drv.begin_job(list(range(500)), "a")
    job.step(128)
    job.abort()
    job.abort()
    assert (
        [e for e in be.ev if e[0] == "abort"] == [("abort", 0)]
        and drv.slots.bound == {}
        and drv.state["a"] == d.State.CANCELLED
    )


def test_job_begin_failure_releases_the_lane(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    be.begin = lambda b: (_ for _ in ()).throw(RuntimeError("no carries"))
    with pytest.raises(RuntimeError, match="no carries"):  # allow-pytest.raises: --noconftest
        drv.begin_job([1, 2, 3], "a")
    assert drv.slots.bound == {} and drv.state["a"] == d.State.FAILED


def test_lifecycle_slot_exhaustion(layer_types):
    be = FakeBackend(layer_types)
    drv = _driver(layer_types, be, ple=False)
    for i in range(4):
        drv.prefill_forward([1, 2, 3], f"r{i}")
    with pytest.raises(d.SlotBusy):  # allow-pytest.raises: --noconftest
        drv.prefill_forward([1], "r4")


# ---------------------------------------------------------------------------------------------------------------- schedule + checklist
def test_sp4_schedule_is_consistent_and_has_two_ag_two_rs():
    d.check_schedule()
    kinds = [k for _, k, _, _ in d.SP4_LAYER_SCHEDULE]
    assert kinds.count("ag") == 2 and kinds.count("rs") == 2
    bad = list(d.SP4_LAYER_SCHEDULE)
    bad[2] = ("mixer_core", "mixer", "T/4", "T")  # the all-gather was skipped
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        d.check_schedule(bad)


def test_handoff_checklist_names_follow_the_layer_types(layer_types):
    cfg = Qwen4Config.from_json(SNAPSHOT / "config.json")
    names = d.handoff_names(layer_types)
    n_gdn, n_qsa = len(cfg.gdn_layers), len(cfg.qsa_layers)
    assert n_gdn + n_qsa == cfg.num_hidden_layers == len(layer_types)
    for it in d.HANDOFF_ITEMS:
        got = [n for n in names if n.split("[")[0] == it.name]
        assert len(got) == (1 if not it.per_layer else (n_gdn if it.per_layer == "gdn" else n_qsa)), it.name
    assert len(names) == len(set(names))


# ---------------------------------------------------------------------------------------------------------------- MoE host helpers
def test_call_plan():
    assert moe_host.call_plan(128) == [(0, 128)]
    assert moe_host.call_plan(300) == [(0, 128), (128, 128), (256, 44)]
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        moe_host.call_plan(0)


def test_pack_unified_is_a_consistent_permutation():
    g = torch.Generator().manual_seed(0)
    t, k, lo = 200, 8, 128  # chip 2 of EP4 (experts 128..191)
    idx = torch.stack([torch.randperm(256, generator=g)[:k] for _ in range(t)])
    p = moe_host.pack_unified(idx, lo)
    counts, offsets, rows, spare = p["counts"], p["offsets"], p["rows"], p["spare"]
    local = (idx >= lo) & (idx < lo + 64)
    assert int(counts.sum()) == int(local.sum()) and spare % 32 == 0 and rows == spare + 32
    assert bool((offsets % 32 == 0).all()) and bool((offsets[1:] >= offsets[:-1] + counts[:-1]).all())
    # every local (token, slot) points at a row inside its expert's block that reads that token; non-local points at the spare zero row
    for tok in range(t):
        for slot in range(k):
            r = int(p["rowpos"][tok, slot])
            if not local[tok, slot]:
                assert r == spare
                continue
            e = int(idx[tok, slot]) - lo
            assert offsets[e] <= r < offsets[e] + counts[e] and int(p["row_token"][r]) == tok
    assert len(set(p["rowpos"][local].tolist())) == int(local.sum())  # no two pairs share a row


# ---------------------------------------------------------------------------------------------------------------- PLE rows threading
class SynthTable:
    """The slice of ``PleTable`` that ``ple_rows`` touches, with a deterministic gather (row = f(id))."""

    width, eos = 8, 5
    multipliers = (1000003, 998244353, 1000000007)
    head_vocab_sizes = (101, 103, 107, 109)
    head_offsets = (0, 101, 204, 311)
    mode = "pread"

    class cfg:
        vocab_size = 50

    def gather(self, ids, out):
        out[:] = (ids[:, None] * 31 + np.arange(self.width)[None]).astype(np.int16)

    def advise_rows(self, ids):  # mmap mode: the WILLNEED pre-pass of the real table (counted here, no syscalls)
        self.advised = getattr(self, "advised", 0) + int(np.asarray(ids).size)

    def release_mappings(self):
        self.released = True


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
@pytest.mark.parametrize("n", [1, 63, 64, 200, 777])
def test_threaded_rows_equal_the_single_thread_hash(threads, n):
    t = SynthTable()
    rng = np.random.default_rng(n)
    toks = rng.integers(0, 50, n).astype(np.int64)
    toks[rng.integers(0, n, max(1, n // 7))] = t.eos  # EOS inside the history exercises the shift rule
    tail = np.array([3, t.eos], dtype=np.int64)
    ids, hist = ngram_ids(toks[None], tail[None], t.eos, t.multipliers, t.head_vocab_sizes, t.head_offsets)
    ref = np.empty((n, ids.shape[-1] * t.width), dtype=np.int16)
    t.gather(ids.reshape(-1), ref.reshape(-1, t.width))
    with ThreadPoolExecutor(threads) as pool:
        rows, tail_after = ple_rows.lookup_rows(t, toks, tail, pool, threads)
    assert np.array_equal(rows, ref) and np.array_equal(tail_after, hist[0, -2:])


def test_chunked_rows_chain_the_history():
    t = SynthTable()
    toks = np.random.default_rng(1).integers(0, 50, 300).astype(np.int64)
    one, _ = ple_rows.lookup_rows(t, toks, ple_rows.initial_tail(t))
    tail, parts = ple_rows.initial_tail(t), []
    for a, b in [(0, 128), (128, 256), (256, 300)]:
        rows, tail = ple_rows.lookup_rows(t, toks[a:b], tail)
        parts.append(rows)
    assert np.array_equal(np.concatenate(parts), one)
    assert np.array_equal(tail, ple_rows.next_tail(ple_rows.initial_tail(t), toks))


def test_rows_prefetch_runs_in_the_background_and_releases_mappings():
    t = SynthTable()
    pf = ple_rows.RowsPrefetch(t, threads=4)
    try:
        toks = np.arange(300) % 50
        rows, tail = pf.submit(toks, ple_rows.initial_tail(t)).result()
        ref, _ = ple_rows.lookup_rows(t, toks, ple_rows.initial_tail(t))
        assert np.array_equal(rows, ref) and getattr(t, "released", False)
    finally:
        pf.close()


@pytest.mark.parametrize("threads", [1, 4])
def test_every_row_is_advised_once_before_the_gather(threads):
    """The mmap pre-pass: ``advise_rows`` sees every row of the chunk exactly once (WILLNEED before the mapping touch),
    whatever the slice split is, so a cold chunk's faults are one parallel disk round trip."""
    t = SynthTable()
    n = 517
    toks = np.random.default_rng(5).integers(0, 50, n).astype(np.int64)
    with ThreadPoolExecutor(threads) as pool:
        ple_rows.lookup_rows(t, toks, ple_rows.initial_tail(t), pool, threads)
    assert t.advised == n * 4  # 4 heads per token in the fixture (len(head_vocab_sizes)); one advise per id


# ---------------------------------------------------------------------------------------------------------------- D-798: admission prefetch
def _ple_adapter(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    monkeypatch.setenv(sp4_dev.PREFILL_GATHER_ENV, "same")  # the fixture table is its own prefill view
    t = SynthTable()
    return sp4_dev, t, sp4_dev.PleRowsAdapter(t, threads=2)


def test_prefetched_span_slices_are_the_chunked_lookups(monkeypatch):
    """D-798: the admission prefetch gathers the request's suffix once; each chunk's ``submit`` slices that same lookup (bit-identical
    rows and tail: the same ``lookup_rows`` from the same history), the span is dropped by its last chunk, and a submit outside every
    span falls back to its own lookup."""
    sp4_dev, t, ple = _ple_adapter(monkeypatch)
    monkeypatch.setenv(sp4_dev.PREFETCH_ENV, "1")
    try:
        toks = np.random.default_rng(3).integers(0, 50, 700).astype(np.int64)
        start, chunks = 500, [(500, 640), (640, 700)]
        ple.prefetch(toks, start)
        tail, got = toks[start - 2 : start].copy(), []
        for a, b in chunks:
            rows, tail = ple.submit(toks[a:b], tail).result()
            got.append(rows)
        ref_tail, ref = toks[start - 2 : start].copy(), []
        for a, b in chunks:
            rows, ref_tail = ple_rows.lookup_rows(t, toks[a:b], ref_tail)
            ref.append(rows)
        assert np.array_equal(np.concatenate(got), np.concatenate(ref)) and np.array_equal(tail, ref_tail)
        assert not ple._spans  # the last chunk consumed the span
        rows, _ = ple.submit(toks[:64], ple_rows.initial_tail(t)).result()
        want, _ = ple_rows.lookup_rows(t, toks[:64], ple_rows.initial_tail(t))
        assert np.array_equal(rows, want)
    finally:
        ple.close()


def test_prefetch_is_off_by_default_and_skips_a_span_without_history(monkeypatch):
    sp4_dev, t, ple = _ple_adapter(monkeypatch)
    toks = np.random.default_rng(4).integers(0, 50, 400).astype(np.int64)
    try:
        ple.prefetch(toks, 128)  # the flag is unset: nothing runs
        assert not ple._spans
        monkeypatch.setenv(sp4_dev.PREFETCH_ENV, "1")
        for start in (0, 1, 400):  # < k (no history inside the prompt) / nothing left to gather
            ple.prefetch(toks, start)
        assert not ple._spans
        ple.prefetch(toks, 2)
        assert len(ple._spans) == 1 and ple._spans[0].start == 2
        assert np.array_equal(ple._spans[0].tail, toks[:2])
    finally:
        ple.close()


def test_prefetch_spans_are_bounded(monkeypatch):
    sp4_dev, t, ple = _ple_adapter(monkeypatch)
    monkeypatch.setenv(sp4_dev.PREFETCH_ENV, "1")
    try:
        toks = np.random.default_rng(6).integers(0, 50, 400).astype(np.int64)
        for i in range(sp4_dev.MAX_SPANS + 3):
            ple.prefetch(toks, 10 + i)
        assert len(ple._spans) == sp4_dev.MAX_SPANS and ple._spans[-1].start == 10 + sp4_dev.MAX_SPANS + 2
    finally:
        ple.close()


def test_prefetch_runs_once_per_admitted_span(monkeypatch):
    """``admission.AdmissionGate.admit`` is idempotent (the scheduler asks on every pass until the prefill binds): a request's one
    span is gathered once, not once per pass."""
    sp4_dev, t, ple = _ple_adapter(monkeypatch)
    monkeypatch.setenv(sp4_dev.PREFETCH_ENV, "1")
    try:
        toks = np.random.default_rng(7).integers(0, 50, 600).astype(np.int64)
        for _ in range(5):  # the same admission, five passes
            ple.prefetch(toks, 128)
        assert len(ple._spans) == 1
        fut = ple._spans[0].fut
        for _ in range(3):
            ple.prefetch(toks, 128)
        assert len(ple._spans) == 1 and ple._spans[0].fut is fut  # no second lookup
        ple.prefetch(toks, 200)  # a different hit: its own span
        assert len(ple._spans) == 2
    finally:
        ple.close()
