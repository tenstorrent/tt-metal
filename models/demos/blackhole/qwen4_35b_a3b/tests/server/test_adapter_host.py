# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the plugin adapter of the MTP V2 decode against a per-lane toy model (fake_mtp.py).  The same file runs in python_env (stand-in plugin classes) and in the serving venv (the real
vllm_tt_plugin spec_decode classes and vllm's VLLMValidationError)."""

import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import (  # noqa: E402
    Qwen4MTPForCausalLM,
    Qwen4RequestError,
)


def make(B=4, mrope=True, context=8192, io=None):
    model = fk.FakeMtp(B, context)
    drv = fk.FakeDriver(model)
    ms = type("MS", (), {"calls": 0, "reset_programs": classmethod(lambda cls: setattr(cls, "calls", cls.calls + 1))})
    return Qwen4MTPForCausalLM(model, drv, io, B, context, mrope=mrope, ms_cls=ms), model, drv, ms


def make_traced(B=4, context=8192):
    """An adapter whose io.sync, model.reset_state / commit / close and driver prefills append to ONE event list (the order the S1 audit F2 / F3 fences are about)."""
    ev = []
    io = type("IO", (), {"sync": lambda self: ev.append("sync")})()
    a, model, drv, ms = make(B, context=context, io=io)
    for obj, name in ((model, "reset_state"), (model, "commit"), (model, "close"), (drv, "prefill_forward")):
        f = getattr(obj, name)
        setattr(obj, name, lambda *x, f=f, name=name, **k: (ev.append(name), f(*x, **k))[1])
    return a, model, drv, ev


def prompt(seed, n):
    r = random.Random(seed)
    return [r.randrange(1, fk.VOCAB) for _ in range(n)]


def run(sim):
    while sim.reqs:
        sim.step()


@pytest.mark.parametrize("B", [4, 8, 16])
def test_single_request_stream_equals_the_reference_chain(B):
    a, model, drv, _ = make(B)
    sim = fk.PluginSim(a)
    p = prompt(1, 30)
    r = sim.prefill(p, 80)
    run(sim)
    assert r.out == fk.chain(p, 80)
    accs = np.concatenate([c[1] for c in model.commits])
    assert accs.any() and not accs.all()  # the toy drafter is right on 2 of 3 states: accepts and rejects both happened
    x0, d0, pos0 = model.rounds[0]
    assert d0[a.lanes.lane[0]] == 0 and (d0 == 0).all()  # first round after SP4: the dummy draft (D-152 forced reject)
    assert not model.commits[0][1].any()  # ... which never counts as accepted
    assert not model.pending and not drv.bound  # finished request: lane released, nothing left uncommitted


@pytest.mark.parametrize("B", [4, 8, 16])
def test_concurrent_requests_join_finish_and_row_shuffles(B):
    """Requests of different lengths join mid-flight and finish at different steps; the plugin re-orders rows between steps (slot_remap) and re-uses freed slots.  Every stream must equal its own reference."""
    rng = random.Random(B)
    a, model, drv, _ = make(B)
    sim = fk.PluginSim(a)
    finished, pending = [], []
    jobs = [(prompt(100 + i, rng.randrange(5, 60)), rng.randrange(10, 90)) for i in range(3 * B)]
    step = 0
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < B and rng.random() < 0.6:  # a join between two decode steps
            p, n = jobs.pop()
            pending.append((sim.prefill(p, n), p))
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if step % 3 == 0 else None)
        step += 1
        assert sorted(a.lanes.lane) == list(range(B))
    assert len(pending) == 3 * B
    for r, p in pending:
        assert r.out == fk.chain(p, r.max_new)
    assert not model.pending and not drv.bound


def test_idle_lanes_run_parked_dummy_rounds():
    a, model, _, _ = make(4)
    sim = fk.PluginSim(a)
    sim.prefill(prompt(2, 12), 6)
    sim.step()
    x, d, pos = model.rounds[-1]
    live_lane = a.lanes.lane[0]
    idle = [i for i in range(4) if i != live_lane]
    assert (x[idle] == 0).all() and (d[idle] == 0).all() and (pos[idle] == ad.PARK_POS).all()
    assert pos[live_lane] == 12


def test_a_row_that_accepts_gets_ple_contexts_of_the_accepted_pair():
    a, model, _, _ = make(4)
    sim = fk.PluginSim(a)
    r = sim.prefill(prompt(3, 20), 200)
    ctxs = []
    for _ in range(12):
        lane = a.lanes.lane[0]
        sim.step()
        acc = model.commits[-1][1][lane]
        x, d, _ = model.rounds[-1]
        want = (
            [x[lane], d[lane]] if acc else [0, x[lane]]
        )  # the fake's ctx_after: [x, d] after 2 consumed tokens, [0, x] after 1
        assert list(model.parts.ple_host.contexts[lane]) == want
        ctxs.append(bool(acc))
    assert any(ctxs) and not all(ctxs)


def test_dummy_draft_equal_to_y0_is_not_accepted():
    """After SP4 d is the dummy 0; if the main model's next token IS 0 the device compare would call it accepted, the plugin (num_valid 0) commits one token: the adapter must follow the plugin."""
    p = next(prompt(s, 9) for s in range(200000) if fk.chain(prompt(s, 9), 2)[1] == 0)
    a, model, _, _ = make(4)
    sim = fk.PluginSim(a)
    r = sim.prefill(p, 40)
    run(sim)
    assert r.out == fk.chain(p, 40)
    assert not model.commits[0][1].any()


def test_reprefill_into_a_still_bound_slot_releases_the_lane_first():
    a, model, drv, _ = make(4)
    sim = fk.PluginSim(a)
    r1 = sim.prefill(prompt(4, 15), 30)
    sim.step()
    # the plugin preempts r1 and later resumes it: prefill into the same slot without a finish (release_request is called first in the real plugin, but a leak must not wedge the lane)
    sim.reqs.clear()
    r2 = sim.prefill(prompt(5, 25), 30)
    assert r2.slot == r1.slot
    run(sim)
    assert r2.out == fk.chain(prompt(5, 25), 30)


def test_a_pending_round_is_flushed_before_a_prefill_and_before_the_next_round():
    a, model, _, _ = make(4)
    sim = fk.PluginSim(a)
    sim.prefill(prompt(6, 10), 50)
    tokens = torch.zeros(4, 2, dtype=torch.int32)
    sp = torch.full((4, 2), -1, dtype=torch.int32)
    tokens[0, 0], sp[0, 0] = sim.reqs[0].x, sim.reqs[0].pos
    nv, ac = torch.zeros(4, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    a.decode_forward(tokens, sp, spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac)
    assert model.pending
    a.prefill_forward(
        torch.tensor([prompt(7, 8)]), None, None, prompt_lens=np.array([8]), start_pos=np.array([0]), empty_slots=[1]
    )
    assert not model.pending and not model.commits[-1][1].any() and a.stats.flushes == 1
    a.decode_forward(tokens, sp, spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac)  # pending again
    a.decode_forward(
        tokens, sp, spec_mode="argmax_ids", num_valid_drafts=nv, accepted_counts=ac
    )  # flushed, no RuntimeError from the model
    assert a.stats.flushes == 2


def test_propose_without_a_round_offers_nothing():
    a, *_ = make(4)
    out = a.propose_draft_tokens(
        1, torch.zeros(4, 2, dtype=torch.int32), torch.zeros(4, 2, dtype=torch.int32), torch.ones(4, dtype=torch.int32)
    )
    assert out.num_valid.tolist() == [0, 0, 0, 0]


def test_request_errors_are_4xx_and_value_errors(expect_error):
    a, model, _, _ = make(4)
    for kw, match in (
        (dict(start_pos=np.array([128]), prompt_lens=np.array([200])), "starts at 0"),
        (dict(start_pos=np.array([0]), prompt_lens=np.array([8192])), "need 1..8191"),
        (dict(start_pos=np.array([0]), prompt_lens=np.array([0])), "need 1.."),
    ):
        with expect_error(Qwen4RequestError, match):
            a.prefill_forward(torch.zeros(1, 8200, dtype=torch.int64), None, None, empty_slots=[0], **kw)
    assert not model.s.any()  # nothing touched
    out = a.prefill_forward(
        torch.ones(1, 8191, dtype=torch.int64), None, None, empty_slots=[0]
    )  # vLLM's longest admitted prompt
    assert out[0].shape == (1, 1) and a.stats.prefills == 1
    assert issubclass(Qwen4RequestError, (ValueError, ad.VLLMValidationError))  # a 4xx, and a ValueError
    sp = torch.full((4, 2), -1, dtype=torch.int32)
    sp[0, 0] = 8191
    tk = torch.zeros(4, 2, dtype=torch.int32)
    with expect_error(Qwen4RequestError, "exceeds the context"):
        a.decode_forward(
            tk,
            sp,
            spec_mode="argmax_ids",
            num_valid_drafts=torch.zeros(4, dtype=torch.int32),
            accepted_counts=torch.ones(4, dtype=torch.int32),
        )


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(), "verify call"),  # ordinary decode: no spec_mode
        (dict(spec_mode="logits"), "only argmax_ids"),
        (dict(spec_mode="argmax_ids", reload_inputs=False), "staged from the host"),
        (dict(spec_mode="argmax_ids", reset_batch=True), "staged from the host"),
    ],
)
def test_decode_refuses_what_it_does_not_serve(kw, match, expect_error):
    a, *_ = make(4)
    if "spec_mode" in kw:
        kw = dict(
            num_valid_drafts=torch.zeros(4, dtype=torch.int32), accepted_counts=torch.ones(4, dtype=torch.int32), **kw
        )
    with expect_error(ValueError, match):
        a.decode_forward(torch.zeros(4, 2, dtype=torch.int32), torch.full((4, 2), -1, dtype=torch.int32), **kw)


def test_decode_block_must_be_B_by_2(expect_error):
    a, *_ = make(4)
    with expect_error(ValueError, r"\[4, 2\]"):
        a.decode_forward(torch.zeros(3, 2, dtype=torch.int32), torch.zeros(3, 2, dtype=torch.int32), spec_mode="argmax_ids",
                         num_valid_drafts=torch.zeros(3, dtype=torch.int32), accepted_counts=torch.ones(3, dtype=torch.int32))  # fmt: skip


@pytest.mark.parametrize("mrope", [True, False])
def test_prefill_return_shape(mrope):
    a, *_ = make(4, mrope=mrope)
    out = a.prefill_forward(
        torch.tensor([prompt(8, 10), prompt(9, 10)]),
        None,
        None,
        prompt_lens=np.array([10, 7]),
        start_pos=np.array([0, 0]),
        empty_slots=[2, 0],
    )
    if mrope:
        ids, deltas = out
        assert deltas.dtype == torch.int64 and deltas.tolist() == [0, 0]
    else:
        ids = out
    assert ids.dtype == torch.int32 and tuple(ids.shape) == (2, 1)
    assert ids[0, 0] == fk.chain(prompt(8, 10), 1)[0] and ids[1, 0] == fk.chain(prompt(9, 10)[:7], 1)[0]


def test_two_row_prefill_uses_the_lane_of_each_empty_slot():
    a, model, drv, _ = make(8)
    a.lanes.remap([3, 4, 5, 6, 7, 0, 1, 2])
    a.prefill_forward(
        torch.tensor([prompt(8, 10), prompt(9, 10)]),
        None,
        None,
        prompt_lens=np.array([10, 10]),
        start_pos=np.array([0, 0]),
        empty_slots=[5, 1],
    )
    assert sorted(l for _, l, _ in drv.log) == sorted([a.lanes.lane[5], a.lanes.lane[1]]) == [0, 4]


def test_release_request_frees_the_lane_of_the_current_slot_and_is_idempotent():
    a, model, drv, _ = make(4)
    a.lanes.remap([1, 0, 2, 3])
    a.prefill_forward(
        torch.tensor([prompt(8, 10)]), None, None, prompt_lens=np.array([10]), start_pos=np.array([0]), empty_slots=[0]
    )
    assert list(drv.bound.values()) == [1]
    a.release_request(0)
    a.release_request(0)
    a.release_request(3)  # a slot that never held a request
    assert not drv.bound


def test_spec_plan():
    sd = ad._spec()
    for B in (4, 8, 16):
        plan = Qwen4MTPForCausalLM.spec_plan(None, B, 1)
        assert isinstance(plan, sd.SpecPlan)
        assert (
            plan.effective_k,
            plan.lanes_per_request,
            plan.accept_modes,
            plan.drafter_state,
            plan.supports_narrow_decode,
        ) == (1, 2, ("argmax_ids",), "internal", False)
        assert Qwen4MTPForCausalLM.spec_plan(None, B, 3).effective_k == 1  # requested_k above 1: admitted at k = 1
    for B in (1, 2, 5, 12, 24, 32):
        rej = Qwen4MTPForCausalLM.spec_plan(None, B, 1)
        assert isinstance(rej, sd.SpecReject) and "validated" in rej.reason


def test_capabilities_and_kv_hooks():
    caps = Qwen4MTPForCausalLM.model_capabilities
    assert (
        caps["supports_spec_decode"]
        and caps["spec_requirements"] == ("device_propose", "hidden_feed")
        and caps["spec_hidden_handoff"] == ("on_device",)
    )
    assert (
        not caps["supports_async_decode"]
        and not caps["supports_prefix_caching"]
        and not caps["supports_chunked_prefill"]
    )
    assert caps["output_tokens_per_step"] == 1 and caps["supports_sample_on_device"] and caps["max_device_top_k"] == 1
    assert caps["supports_multimodal_prefill_resume"] is False
    assert Qwen4MTPForCausalLM.decode_input_update_contract == 1
    assert (
        Qwen4MTPForCausalLM.get_max_tokens_all_users(
            model_name="m", num_devices=4, tt_data_parallel=1, max_model_len=8192, max_num_seqs=4
        )
        == 4 * 8192
    )
    assert Qwen4MTPForCausalLM.get_kv_cache_spec(None) is None
    a, *_ = make(4)
    assert len(a.allocate_kv_cache((10, 1, 64, 128), torch.bfloat16, 7)) == 7


def test_factory_refuses_unvalidated_configurations(expect_error):
    mesh = type("Mesh", (), {"shape": (1, 4)})
    bad_mesh = type("Mesh", (), {"shape": (1, 2)})
    for args, match in (
        ((bad_mesh, 4, 8192), "MeshShape"),
        ((mesh, 32, 8192), "not in"),
        ((mesh, 5, 8192), "not in"),
        (
            (mesh, 4, 16384),
            "multiple of 128 in 256..16000",
        ),  # S4: the QSA prefill block mask (BLK_COLS 4096) bounds the context at 16000
        ((mesh, 4, 32768), "multiple of 128 in 256..16000"),
        (
            (mesh, 4, 8000),
            "multiple of 128 in 256..16000",
        ),  # S1 audit F7: SlotTable / plan_chunks need a multiple of 128
        (
            (mesh, 4, 16128),
            "multiple of 128 in 256..16000",
        ),  # 16128 + 128 pool rows = 4096 compressed rows: the first width the mask cannot hold
        ((mesh, 4, 128), "multiple of 128 in 256..16000"),
        ((mesh, 4, 0), "multiple of 128 in 256..16000"),
    ):
        with expect_error(ValueError, match):
            Qwen4MTPForCausalLM.initialize_vllm_model(None, *args)


def test_warmup_covers_both_lane_pairs_then_decode_traces_and_leaves_no_state():
    a, model, drv, _ = make(8)
    a.warmup_model_prefill(None, False)
    assert (
        {lane for _, lane, _ in drv.log} == set(range(8)) and not drv.bound and model.resets == 1
    )  # D-339: every lane, not only 0 and B // 2
    n_log = len(drv.log)
    a.warmup_model_prefill(None, True)  # idempotent
    assert len(drv.log) == n_log
    a.warmup_model_decode(None, False)
    a.warmup_model_decode(None, True)
    assert len(model.rounds) == 1 + ad.TRACE_WARMUP_ROUNDS and not model.pending and model.resets == 2
    assert all((p == ad.PARK_POS).all() and (x == 0).all() for x, _, p in model.rounds)
    assert not np.concatenate([c[1] for c in model.commits]).any()


def test_warmup_compiles_every_padded_chunk_width_on_lane_0_and_a_spread_on_the_other_pair():
    """S1 audit F4: SP4 pads the last chunk to a multiple of 128 (full chunks 4096): 32 first-chunk widths, all of them on lane 0; both multi-chunk shapes (4100, 8000); the other pair's lane gets a spread."""
    a, _, drv, _ = make(8)
    a.warmup_model_prefill(None, False)
    width = lambda n: min(4096, -(-n // 128) * 128)  # noqa: E731
    lane0 = [n for _, lane, n in drv.log if lane == 0]
    lane4 = [n for _, lane, n in drv.log if lane == 4]
    assert {width(n) for n in lane0} == set(range(128, 4097, 128)) and {4100, 8000} <= set(lane0)
    assert len(lane0) == len(set(lane0)) and {128, 2048, 4096, 8000} <= set(lane4)
    small, _, drv2, _ = make(4, context=1024)  # lengths clip to context - 2 and are not repeated
    small.warmup_model_prefill(None, False)
    assert all(n <= 1022 for _, _, n in drv2.log)
    assert len([1 for _, lane, _ in drv2.log if lane == 0]) == len({n for _, lane, n in drv2.log if lane == 0})


def test_every_lane_is_warmed_once_before_the_first_capture(monkeypatch):
    """D-339 (b5 SP4_FINISH_ALLOC): GdnPrefill.write_lane builds a lane-dependent concat program; window 3 warmed lanes 0 and 2 only, so the first requests on lanes 1 and 3 launched new programs AFTER the capture (persist_guard: +12288 / +4096 B per bank)."""
    a, model, drv, _ = make(4)
    a.warmup_model_prefill(None, True)
    by_lane = {}
    for _, lane, n in drv.log:
        by_lane.setdefault(lane, []).append(n)
    assert sorted(by_lane) == [0, 1, 2, 3] and by_lane[1] == by_lane[3] == [
        128
    ]  # one short prefill on each of the other lanes
    assert len(by_lane[0]) == len(ad.WARMUP_LENS) and len(by_lane[2]) == len(
        ad.WARMUP_LENS_PAIR
    )  # the ladders are unchanged
    assert not model.rounds  # ... all of it before any decode round (= before any capture)
    monkeypatch.setattr(ad, "WARMUP_LENS_LANE", ())  # the override can switch it off
    b, _, drv2, _ = make(4)
    b.warmup_model_prefill(None, True)
    assert {lane for _, lane, _ in drv2.log} == {0, 2}
    assert ad._lens("QWEN4_SERVER_WARMUP_LENS_LANE", (128,)) == (128,)


def test_the_unaligned_partner_warmup_is_opt_in_and_adds_w_minus_64_on_lane_0_only(monkeypatch):
    """D-341 (5): the QSA runs at tp = ceil64(n): the ladder widths are all aligned, the partners W - 64 build the other tp class before the first capture."""
    monkeypatch.setattr(ad, "WARMUP_LENS", (128, 256, 384, 512, 1024, 2048, 4096))
    monkeypatch.setattr(ad, "WARMUP_LENS_PAIR", (128, 1024, 4096))
    a, _, drv, _ = make(4)
    a.warmup_model_prefill(None, False)
    assert [n for _, lane, n in drv.log if lane == 0] == [128, 256, 384, 512, 1024, 2048, 4096]  # default: off
    monkeypatch.setattr(ad, "WARMUP_PARTNERS", True)
    b, _, drv2, _ = make(4)
    b.warmup_model_prefill(None, False)
    lane0 = sorted(n for _, lane, n in drv2.log if lane == 0)
    assert lane0 == [
        64,
        128,
        192,
        256,
        320,
        384,
        448,
        512,
        960,
        1024,
        1984,
        2048,
        4032,
        4096,
    ]  # + 7: 64, 192, 320, 448, 960, 1984, 4032
    assert sorted(n for _, lane, n in drv2.log if lane == 2) == [128, 1024, 4096] and {
        lane for _, lane, _ in drv2.log
    } == {0, 1, 2, 3}


def test_every_warmup_prefill_logs_its_lane_width_and_seconds(caplog, monkeypatch):
    """D-337: S2 window 2 died inside warmup with nothing in the log naming the width."""
    monkeypatch.setattr(ad, "WARMUP_LENS", (128, 256))
    monkeypatch.setattr(ad, "WARMUP_LENS_PAIR", (128,))
    a, _, _, _ = make(4)
    with caplog.at_level("INFO", logger=ad.logger.name):
        a.warmup_model_prefill(None, False)
    lines = [r.getMessage() for r in caplog.records if "warmup prefill lane" in r.getMessage()]
    assert [" ".join(x.split()[3:6]).rstrip(":") for x in lines] == [
        "lane 0 n=128",
        "lane 0 n=256",
        "lane 2 n=128",
        "lane 1 n=128",
        "lane 3 n=128",
    ], lines
    assert all(" s (#" in x for x in lines) and lines[-1].endswith("(#5)")
    summary = [r.getMessage() for r in caplog.records if "prefill warmup:" in r.getMessage()]
    assert (
        len(summary) == 1
        and summary[0].startswith("[qwen4] prefill warmup: 5 SP4 prefills")
        and "the other 2 lane(s): 1 each" in summary[0]
    )


def test_a_failing_warmup_prefill_is_named_and_still_raises(caplog, monkeypatch, expect_error):
    monkeypatch.setattr(ad, "WARMUP_LENS", (128, 256, 384))
    monkeypatch.setattr(ad, "WARMUP_LENS_PAIR", (128,))
    a, _, drv, _ = make(4)
    real = drv.prefill_forward

    def boom(ids, tag, user=None):
        if len(ids) == 256:
            raise RuntimeError("TT_THROW: Statically allocated circular buffers clash")
        return real(ids, tag, user=user)

    drv.prefill_forward = boom
    with caplog.at_level("INFO", logger=ad.logger.name), expect_error(RuntimeError, "clash"):
        a.warmup_model_prefill(None, False)
    err = [r.getMessage() for r in caplog.records if "prefill warmup FAILED" in r.getMessage()]
    assert len(err) == 1 and "lane 0 n=256 (prefill #2" in err[0] and "clash" in err[0]
    assert not a._warmed_prefill  # nothing is half-marked as warmed


def test_the_adapter_logger_is_in_the_vllm_tree_so_the_engine_core_prints_it():
    """D-339: a plain module-name logger never reached the server log (vLLM configures only its own 'vllm' tree)."""
    assert ad.logger.name.startswith("vllm.")


def test_bind_release_and_live_rows_are_logged_for_the_canary_attribution(caplog):
    a, model, drv, _ = make(4)
    with caplog.at_level("INFO", logger=ad.logger.name):
        tok = torch.tensor([prompt(1, 20), prompt(2, 20)])
        a.prefill_forward(tok, prompt_lens=[20, 20], start_pos=[0, 0], empty_slots=[1, 3])
        a.release_request(1)
    msgs = [r.getMessage() for r in caplog.records]
    binds = [m for m in msgs if m.startswith("[qwen4] bind ")]
    assert len(binds) == 2 and "call=1 row=1/2 slot=1" in binds[0] and "call=1 row=2/2 slot=3" in binds[1]
    assert (
        f"digest={ad.prompt_digest(prompt(1, 20))}" in binds[0]
        and "n=20" in binds[0]
        and "round=0" in binds[0]
        and "live_before=[]" in binds[0]
    )
    assert "live_before=[" in binds[1] and binds[1].count("pair=") == 1
    assert any(m.startswith("[qwen4] release slot=1 ") for m in msgs)
    assert ad.prompt_digest([1, 2, 3]) == hashlib.sha1(b"1,2,3").hexdigest()[:8]


def test_a_failing_prefill_names_its_lane_and_width(caplog, expect_error):
    """D-339: with QWEN4_PERSIST_BYTES_RAISE=1 a post-capture growth raises inside the prefill: the log must name the lane / width."""
    a, _, drv, _ = make(4)
    drv.prefill_forward = lambda *x, **k: (_ for _ in ()).throw(
        RuntimeError("persistent device allocation AFTER a decode trace was captured")
    )
    with caplog.at_level("INFO", logger=ad.logger.name), expect_error(RuntimeError, "AFTER a decode trace"):
        a.prefill_forward(torch.tensor([prompt(1, 20)]), prompt_lens=[20], start_pos=[0], empty_slots=[3])
    err = [r.getMessage() for r in caplog.records if "prefill FAILED" in r.getMessage()]
    assert len(err) == 1 and "lane 3 n=20" in err[0] and not a._tags


def test_the_round_log_is_off_by_default_and_names_live_and_accepting_lanes(caplog, monkeypatch):
    assert ad.ROUND_LOG is False  # QWEN4_SERVER_ROUND_LOG=1 is a window-only switch (s2_window.sh)
    monkeypatch.setattr(ad, "ROUND_LOG", True)
    a, _, _, _ = make(4)
    sim = fk.PluginSim(a)
    with caplog.at_level("INFO", logger=ad.logger.name):
        sim.prefill(prompt(1, 20), 12)
        run(sim)
    rounds = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[qwen4] round ")]
    assert rounds and all(" live lanes [0] accepted lanes " in m for m in rounds), rounds[:3]
    assert any("accepted lanes [0]" in m for m in rounds) and any(
        "accepted lanes []" in m for m in rounds
    )  # the toy drafter accepts and rejects


def test_the_live_row_set_is_logged_when_it_changes(caplog):
    a, _, _, _ = make(4)
    sim = fk.PluginSim(a)
    with caplog.at_level("INFO", logger=ad.logger.name):
        sim.prefill(prompt(1, 20), 6)
        run(sim)
    live = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[qwen4] live rows")]
    assert (
        len(live) == 1 and live[0].startswith("[qwen4] live rows None -> (0,)") and " at round " in live[0]
    ), live  # logged once: the set does not change while the row decodes


def test_the_warmup_lengths_can_be_overridden_by_env(monkeypatch):
    assert (
        ad.WARMUP_LENS[-2:] == (4100, 8000)
        and len(ad.WARMUP_LENS) == 34
        and ad.WARMUP_LENS_PAIR == (128, 2048, 4096, 8000)
    )
    monkeypatch.setenv("QWEN4_SERVER_WARMUP_LENS", "128,256")
    assert ad._lens("QWEN4_SERVER_WARMUP_LENS", ()) == (128, 256)
    monkeypatch.setenv("QWEN4_SERVER_WARMUP_LENS", "")
    assert ad._lens("QWEN4_SERVER_WARMUP_LENS", (1,)) == ()


def test_the_host_fences_of_the_s1_audit_f2_and_f3():
    """io.sync after each warmup reset_state, at the end of the prefill loop (once, after every row's prefill), and after _flush before model.close."""
    a, model, drv, ev = make_traced(8)
    a.warmup_model_prefill(None, False)
    assert ev[-2:] == ["reset_state", "sync"] and ev.count("sync") == 1
    del ev[:]
    a.warmup_model_decode(None, True)
    assert ev[-2:] == ["reset_state", "sync"]
    del ev[:]
    toks = torch.tensor([prompt(1, 6), prompt(2, 6)], dtype=torch.int64)
    a.prefill_forward(toks, None, None, prompt_lens=np.array([6, 6]), start_pos=np.array([0, 0]), empty_slots=[0, 1])
    assert ev == ["prefill_forward", "prefill_forward", "sync"]  # one fence after the loop, none between the rows
    z = np.zeros(8, dtype=np.int64)
    a._round(z, z, np.full(8, ad.PARK_POS, dtype=np.int64))  # a round whose propose never ran: _flush commits it
    del ev[:]
    a.release_persistent_capture()
    assert ev == ["commit", "sync", "close"]


def test_release_persistent_capture_closes_the_model_and_resets_programs():
    a, model, drv, ms = make(4)
    sim = fk.PluginSim(a)
    sim.prefill(prompt(10, 10), 5)
    a.release_persistent_capture()
    assert model.closed and ms.calls == 1 and not drv.bound


def test_model_options_are_the_demos_sp4_v2_ring_options():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import Qwen4MTPForCausalLM as C

    for B in (4, 8, 16):
        o = C.model_options(B, 8192)
        assert (o.live, o.context, o.mtp_lanes, o.use_trace, o.split_trace, o.ring_devices, o.mesh_chips) == (
            B,
            8192,
            True,
            True,
            True,
            4,
            (0, 1, 2, 3),
        )
        assert (
            not o.device_feed and not o.early_positions
        )  # MtpV2Model raises when either is on (the reason best() cannot be used)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# D-343: SP4 chunk widths are bucketed (QWEN4_PF_WIDTH_BUCKETS); the warmup builds exactly the bucket widths before the first capture
BUCKET_ENV = "128,256,512,1024,2048,4096"


def test_warmup_lens_follow_the_bucket_list(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    for k in ("QWEN4_SERVER_WARMUP_LENS", "QWEN4_SERVER_WARMUP_LENS_PAIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(
        ad, "WARMUP_LENS", (128, 256, 384)
    )  # the module default must be ignored when the buckets are on
    a, model, drv, _ = make(4)
    a.warmup_model_prefill()
    by_lane = {}
    for _, lane, n in drv.log:
        by_lane.setdefault(lane, []).append(n)
    pair = 2
    assert by_lane[0] == [
        128,
        256,
        512,
        1024,
        2048,
        4096,
        4224,
        8190,
    ]  # one prompt per bucket width + the two multi-chunk shapes (a 4096 chunk + a 128 chunk, a 4096 chunk + a 4094 -> 4096 chunk)
    assert by_lane[pair] == [128, 4096] and by_lane[1] == [128] and by_lane[3] == [128]
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as pdrv

    for n in by_lane[0]:  # every width those warmups run is a bucket
        assert {c.n_pad for c in pdrv.plan_chunks(n)} <= set(pdrv.width_buckets())
    assert (
        len(drv.log) == 8 + 2 + 1 + 1
    )  # 12 prefills + the two multi-chunk shapes: ~the 12-prefill 5.5 s warm warmup of window 4 plus ~2 long prefills


def test_warmup_logs_the_bucket_list_for_the_window_report(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    a, model, drv, _ = make(4)
    with caplog.at_level(logging.INFO, logger="vllm.qwen4.adapter"):
        a.warmup_model_prefill()
    assert "[qwen4] SP4 width buckets [128, 256, 512, 1024, 2048, 4096]" in caplog.text


def test_warmup_lens_env_keeps_the_last_word_with_buckets(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    monkeypatch.setenv("QWEN4_SERVER_WARMUP_LENS", "128,1024")
    monkeypatch.setenv("QWEN4_SERVER_WARMUP_LENS_PAIR", "256")
    monkeypatch.setattr(ad, "WARMUP_LENS", (128, 1024))  # (the module constants are read from the env at import)
    monkeypatch.setattr(ad, "WARMUP_LENS_PAIR", (256,))
    a, model, drv, _ = make(4)
    a.warmup_model_prefill()
    assert [n for _, lane, n in drv.log if lane == 0] == [128, 1024] and [n for _, lane, n in drv.log if lane == 2] == [
        256
    ]


def test_warmup_without_the_lever_is_unchanged(monkeypatch):
    monkeypatch.delenv("QWEN4_PF_WIDTH_BUCKETS", raising=False)
    monkeypatch.setattr(ad, "WARMUP_LENS", (128, 4100))
    monkeypatch.setattr(ad, "WARMUP_LENS_PAIR", (256,))
    a, model, drv, _ = make(4)
    a.warmup_model_prefill()
    assert [n for _, lane, n in drv.log if lane == 0] == [128, 4100] and [n for _, lane, n in drv.log if lane == 2] == [
        256
    ]


def test_warmup_buckets_wider_than_the_context_are_dropped(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    for k in ("QWEN4_SERVER_WARMUP_LENS", "QWEN4_SERVER_WARMUP_LENS_PAIR"):
        monkeypatch.delenv(k, raising=False)
    a, model, drv, _ = make(4, context=1024)
    a.warmup_model_prefill()
    assert [n for _, lane, n in drv.log if lane == 0] == [
        128,
        256,
        512,
        1022,
    ]  # 1024 > context - 2 is no prompt; 1022 = the longest prompt (a 1024 chunk would need the 1024 bucket)
    assert [n for _, lane, n in drv.log if lane == 2] == [
        128,
        1022,
    ]  # the widest width a prompt of this context uses (1022 pads to the 1024 bucket)


def test_boot_check_every_prompt_length_plans_inside_the_slot(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    for ctx in (256, 1024, 8192):
        ad.check_width_buckets(ctx)
    with expect_error(ValueError, "does not fit max_model_len 1536"):
        ad.check_width_buckets(1536)  # n = 1100: bucket 2048 > the 1536 + 128 slot rows
    monkeypatch.delenv("QWEN4_PF_WIDTH_BUCKETS")
    ad.check_width_buckets(1536)  # lever off: nothing to check


def test_max_servable_context_is_the_qsa_prefill_block_mask_bound():
    """S4 (b): 16000 is the largest multiple of 128 whose pool (context + 128 rows) keeps ctx // 4 + 32 compressed rows below qsa_prefill.BLK_COLS (4096)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as q

    lim = ad.max_servable_context()
    assert lim == 16000 and lim % 128 == 0
    assert (lim + 128) // 4 + q.TILE < q.BLK_COLS <= (lim + 256) // 4 + q.TILE
    assert q.chunk_violation(4096, 4096, lim + 128) is None and q.chunk_violation(4096, 4096, lim + 256) is not None


def test_rows_path_lifts_the_context_bound_to_the_probed_tier(monkeypatch, expect_error):
    """P4 T3: with QWEN4_PF_QSA_ROWS=1 there is no block mask: the bound is the probed tier (qsa_rows.PROBED_CONTEXT = 131072, raised with each tier's window; NOT the program's 1M), the host replay admits prompts of every
    shape at every tier of the ladder, a tier that is not a multiple of 4096 pads its tail chunk past the slot, and with the composite (default) nothing above the dense regime is admissible past 16000.
    """
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    monkeypatch.delenv("QWEN4_PF_QSA_ROWS", raising=False)
    assert ad.max_servable_context() == 16000
    assert ad.prefill_admissible(4097, 32768) is not None  # composite: 12-bit block ids
    monkeypatch.setenv("QWEN4_PF_QSA_ROWS", "1")
    assert ad.max_servable_context() == 1 << 17
    mesh = type("Mesh", (), {"shape": (1, 4)})
    with expect_error(ValueError, "multiple of 128 in 256..131072"):
        ad.Qwen4MTPForCausalLM.initialize_vllm_model(None, mesh, 4, (1 << 17) + 128)  # above the probed tier
    with expect_error(ValueError, "multiple of 128 in 256..131072"):
        ad.Qwen4MTPForCausalLM.initialize_vllm_model(
            None, mesh, 4, 1 << 20
        )  # the program's full context is not cleared yet
    for tier in (16384, 32768, 131072, 262144, 524288, 1048576):  # the host replay itself has no bound below 1M
        for n in sorted({1, 2051, 2052, 4096, 4097, 8193, tier // 2 + 5, tier - 4097, tier - 4096, tier - 1}):
            assert ad.prefill_admissible(n, tier) is None, (tier, n, ad.prefill_admissible(n, tier))
    assert "slot" in ad.prefill_admissible(
        43135, 43136
    )  # 10 x 4096 + 2176: the tail pads to 4096 and ends past the slot


def test_boot_check_every_prompt_is_admissible_per_context_tier(monkeypatch, expect_error):
    """S4 (b): the tiers 8192 and 12288 pass with the six launch widths, 16000 needs ONE extra width (3712), 16384 is not servable at all."""
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV)
    for ctx in (256, 8192, 12288):
        ad.check_context_admissible(ctx)
    with expect_error(ValueError, "not admissible"):
        ad.check_context_admissible(16000)  # n = 14337: the last chunk pads to 4096, ends at 16384 > 16128 slot rows
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKET_ENV + ",3712")
    ad.check_width_buckets(16000)
    ad.check_context_admissible(16000)
    with expect_error(ValueError, "not admissible"):
        ad.check_context_admissible(
            16384
        )  # every prompt above 2051 tokens: the 4160 compressed rows do not fit the block mask


# D-348: the admission check replays the SP4 planner and the QSA chunk preconditions on the host (n = 4097 .. 4099 killed S2 window 7)
@pytest.mark.parametrize("buckets", ["", BUCKET_ENV])
def test_prefill_admissible_every_prompt_up_to_the_context(monkeypatch, buckets):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", buckets)
    assert [n for n in range(1, 8192) if ad.prefill_admissible(n, 8192)] == []
    assert ad.prefill_admissible(0, 8192)  # an empty prompt has no first token


def test_prefill_rejects_a_chunk_the_op_would_refuse_before_touching_a_lane(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp

    monkeypatch.setattr(
        qp, "sparse_kvl", lambda p0, t, ratio=4: -(-((p0 + t) // ratio) // 32) * 32
    )  # the pre-D-348 kv_len
    for n in (4097, 4098, 4099):
        assert "nothing would be scored" in ad.prefill_admissible(n, 8192)
    assert ad.prefill_admissible(4100, 8192) is None and ad.prefill_admissible(4096, 8192) is None
    a, model, drv, _ = make(4)
    with expect_error(Qwen4RequestError, "4097 tokens cannot be prefilled"):
        a.prefill_forward(torch.ones(1, 4097, dtype=torch.int64), None, None, empty_slots=[0])
    assert drv.log == [] and not model.s.any()  # the driver (the device) was never called
