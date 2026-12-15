# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G2 loop wiring (tests/perf/wide/g2_run.py) on K-H's FAKE device (``test_mtp_wide_host.make_model``: a toy bigram target, the REAL ``MtpWideModel.generate_wide`` loop) with a fake drafter that applies the REAL
``Drafter.step`` contract (DLEN == pos on a live lane, adv in 1..W, taps present except the cold first draft): the wrappers feed it the right ``RoundIn`` every round (prefill rounds included), the proposals reach the next
round as drafts, the tokens stay the plain greedy ids whatever the drafter proposes, the ring / DLEN bookkeeping covers every position once (prefill ring) or only the decode (cold ring), the seams are restored; plus the pure
helpers (quartets, context, token gate, summary)."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, lm, make_model, prompts_of

_spec = importlib.util.spec_from_file_location("g2_run", Path(__file__).parent / "perf" / "wide" / "g2_run.py")
g2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g2)


class FakeDrafter:
    """Obeys the LockstepDrafter contract; proposes by chaining the toy LM from (the last consumed token, x_next) when ``good`` else wrong tokens."""

    def __init__(self, m, B, W, good=True):
        self.m, self.B, self.W, self.good = m, B, W, good
        self.dlen = np.zeros(B, np.int64)
        self.lo = np.zeros(B, np.int64)
        self.steps, self.starts, self.resets = [], [], 0

    def reset_lane(self, u):
        self.dlen[u] = self.lo[u] = 0
        self.resets += 1

    def start_lane(self, u, p0, record=None):
        assert record is None
        self.dlen[u] = self.lo[u] = p0
        self.starts.append((u, int(p0)))

    def step(self, taps, rnd, k):
        rnd.check(self.B, self.W)
        live = np.asarray(rnd.live, bool)
        assert (np.asarray(rnd.pos)[live] == self.dlen[live]).all(), (rnd.pos, self.dlen)
        if taps is not None:
            assert len(taps) == 5
        self.steps.append(
            (
                np.asarray(rnd.pos).copy(),
                np.asarray(rnd.adv).copy(),
                np.asarray(rnd.x_next).copy(),
                "taps" if taps is not None else "none",
            )
        )
        if taps is not None:
            self.dlen += np.asarray(rnd.adv)
        d = np.zeros((self.B, k), np.int32)
        for u in range(self.B):
            prev = self.m.dev.hist[u][-1] if self.m.dev.hist[u] else 0
            cur = int(rnd.x_next[u])
            for j in range(k):
                nxt = lm(prev, cur) if self.good else 2
                d[u, j] = nxt
                prev, cur = cur, nxt
        return SimpleNamespace(read=lambda d=d: (d, np.full(self.B, k, np.int32)))


def loop_for(B=4, W=8, ring="prefill", good=True, install=True):
    m = make_model(B, W)
    m.taps = SimpleNamespace(slots=["s0", "s1", "s2", "s3", "s4"])
    dr = FakeDrafter(m, B, W, good)
    loop = g2.DraftInLoop(m, dr, W - 1, B, ring=ring)
    return m, dr, loop.install() if install else loop


@pytest.mark.parametrize("P", [3, 8, 9, 17, 24])
@pytest.mark.parametrize("good", [True, False])
def test_tokens_are_the_plain_greedy_ids_and_the_ring_covers_every_prompt_position(P, good):
    B, W, n = 4, 8, 40
    m, dr, loop = loop_for(good=good)
    prompts = prompts_of(B, P, seed=P)
    res = m.generate_wide(prompts, n, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, n) for p in prompts]
    # the drafter saw every round (prefill + decode) in order: positions contiguous from 0, dlen == the model's final pos
    pos = np.array([s[0] for s in dr.steps])
    adv = np.array([s[1] for s in dr.steps])
    assert (pos[0] == 0).all() and (pos[1:] == pos[:-1] + adv[:-1]).all()
    assert dr.starts == [(u, 0) for u in range(B)]
    assert loop.prefill_rounds == -(-P // W) and len(loop.rec) == len(res.rounds)
    advs = np.array([r["adv"] for r in loop.rec])
    assert (advs == np.array([r["adv"] for r in res.rounds])).all()
    if good:  # perfect proposals -> every decode round but the last accepts all W
        assert advs[:-1].min() == W
    else:
        assert (advs == 1).all()
    # the first draft after prefill came from the step at the end of the prefill (x_next = the first generated token)
    assert dr.steps[loop.prefill_rounds - 1][2].tolist() == [greedy(p, 1)[0] for p in prompts]


def test_cold_ring_feeds_nothing_during_prefill_and_starts_the_lanes_at_the_end_of_the_prompt():
    B, W, P, n = 4, 8, 19, 30
    m, dr, loop = loop_for(ring="cold")
    prompts = prompts_of(B, P, seed=2)
    res = m.generate_wide(prompts, n, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, n) for p in prompts]
    assert dr.starts[:B] == [(u, 0) for u in range(B)] and dr.starts[B:] == [(u, P) for u in range(B)]
    assert (
        dr.steps[0][3] == "none" and (dr.steps[0][0] == P).all()
    )  # the first draft: no taps, anchored at the end of the prompt
    assert all(s[3] == "taps" for s in dr.steps[1:])
    assert loop.prefill_rounds == -(-P // W)
    assert len(dr.steps) == 1 + len(res.rounds)


def test_uninstall_restores_the_model_and_a_second_generation_resets_the_lanes():
    m, dr, loop = loop_for(install=False)
    orig = (m.reset_state, m.round, m.commit_wide)
    loop.install()
    assert (m.reset_state, m.round, m.commit_wide) != orig
    loop.uninstall()
    assert (m.reset_state, m.round, m.commit_wide) == orig
    loop.install()
    p1, p2 = prompts_of(4, 9, seed=1), prompts_of(4, 12, seed=2)
    r1 = m.generate_wide(p1, 20, draft_hook=loop.hook, on_round=loop.on_round)
    n1 = len(loop.rec)
    r2 = m.generate_wide(p2, 20, draft_hook=loop.hook, on_round=loop.on_round)
    assert r1.tokens == [greedy(p, 20) for p in p1] and r2.tokens == [greedy(p, 20) for p in p2]
    assert (
        dr.resets == 8 and len(loop.rec) > n1 > 0 and loop.rec[n1]["pos"] == [12] * 4
    )  # the records restart per generation: the second decode starts at its prompt length


def test_round_records_split_the_wall_into_verify_commit_draft_host():
    clock = iter(np.arange(0, 100, 0.001).tolist())
    m, dr, loop = loop_for()
    loop.clock = lambda: next(clock)
    prompts = prompts_of(4, 9, seed=4)
    m.generate_wide(prompts, 40, draft_hook=loop.hook, on_round=loop.on_round)
    s = g2.summarize(loop.rec, skip=1)
    assert s["rounds"] == len(loop.rec) and s["steady"] == len(loop.rec) - 1
    assert s["loop_ms"] > 0 and s["draft_ms"] > 0 and s["commit_ms"] > 0
    assert s["host_ms"] == pytest.approx(s["loop_ms"] - s["verify_ms"] - s["commit_ms"] - s["draft_ms"], abs=0.01)
    assert s["al"] == pytest.approx(np.mean([r["adv"] for r in loop.rec]), abs=1e-3)
    assert s["tok_s_user"] == pytest.approx(s["al_steady"] / (s["loop_ms"] / 1e3), rel=1e-3)
    assert sum(s["adv_hist"]) == 4 * len(loop.rec)


# ---- pure helpers ---------------------------------------------------------------------------------------------------------------------------------------------
def test_quartets_by_kind_and_context():
    meta = dict(
        batch=4, quartets=[dict(kind="gsm8k", length=3), dict(kind="agentx", length=5), dict(kind="agentx", length=7)]
    )
    prompts = [[1] * 3] * 4 + [[2] * 5] * 4 + [[3] * 7] * 4
    qs = g2.select_quartets(prompts, meta, ["agentx"])
    assert [(q["q"], q["idx"], q["length"]) for q in qs] == [(1, [4, 5, 6, 7], 5), (2, [8, 9, 10, 11], 7)]
    assert [q["q"] for q in g2.select_quartets(prompts, meta, ["agentx"], first=1, count=1)] == [2]
    assert [q["q"] for q in g2.select_quartets(prompts, meta, None)] == [0, 1, 2]
    assert g2.context_for(qs, 128) == 256 and g2.context_for([dict(length=2048)], 256) == 2560
    try:
        g2.select_quartets(prompts[:11] + [[3] * 6], meta, ["agentx"])
    except ValueError:
        return
    raise AssertionError("an unequal quartet was accepted")


def test_token_gate():
    ref = list(range(100, 140))
    ok = g2.token_gate(ref[:30], ref, [], 30)
    assert ok["ok"] and ok["compared"] == 30
    bad = g2.token_gate(ref[:10] + [0] + ref[11:30], ref, [], 30)
    assert bad["ok"] is False and bad["first_div"] == 10
    # arm B recorded a near-tie flip at index 12: equal before, free after (our stream may differ there and later)
    flip = [dict(user=3, i=12, got=999, want=ref[12])]
    ours = ref[:12] + [999] + [7] * 17
    g = g2.token_gate(ours, ref, flip, 30)
    assert g["ok"] and g["compared"] == 12 and g["at_mismatch"] == dict(i=12, ours=999, arm_b_got=999, arm_a=ref[12])
    assert g2.token_gate(ref[:11] + [0] * 19, ref, flip, 30)["ok"] is False
    assert g2.token_gate(ref[:5], ref, [], 30)["ok"] is False  # too short to compare
    assert g2.token_gate(ref, None, [], 30)["ok"] is None


def test_load_ti_missing_dir_is_empty(tmp_path):
    assert g2.load_ti(None) == {} and g2.load_ti(str(tmp_path)) == {}
    (tmp_path / "arm_a.json").write_text('{"meta": {"prompt_len": 0}, "tokens": [[1]]}')
    assert list(g2.load_ti(str(tmp_path))) == ["a"]


# ---- run_batches: records, gates, cold pass, verdict ---------------------------------------------------------------------------------------------------------
def _batches(n=2, P=11):
    out = []
    for q in range(n):
        ps = prompts_of(4, P, seed=10 + q)
        out.append(dict(q=q, kind="agentx", length=P, idx=list(range(4 * q, 4 * q + 4)), prompts=ps))
    return out


def _args(tmp_path, **kw):
    d = dict(
        prompt_len=0,
        kinds="agentx",
        cold_quartets=1,
        ring="prefill",
        al_gate=3.0,
        new_tokens=24,
        rounds_out=str(tmp_path / "rounds.jsonl"),
    )
    d.update(kw)
    return SimpleNamespace(**d)


def _ti(batches, n, flip=None, b_mism=()):
    toks = [greedy(p, n + 16) for b in batches for p in b["prompts"]]
    if flip is not None:
        toks[flip[0]][flip[1]] += 1
    return dict(a=dict(meta=dict(prompt_len=0), tokens=toks), b=dict(mismatches=list(b_mism)))


def _run(tmp_path, good=True, **kw):
    m, dr, loop = loop_for(good=good)
    recs = []
    bs = _batches()
    a = _args(tmp_path, **kw.pop("args", {}))
    ti = kw.pop("ti", _ti(bs, a.new_tokens))
    rc = g2.run_batches(m, loop, bs, a, ti, lambda **k: recs.append(k), 8)
    return rc, recs, a


def test_run_batches_pass_records_and_rounds_file(tmp_path):
    rc, recs, a = _run(tmp_path)
    evs = [r["ev"] for r in recs]
    assert rc == 0 and evs == ["batch", "batch", "batch_cold", "cold_loss", "verdict"]
    v = recs[-1]
    assert v["al_ok"] and v["tokens_ok"] is True and "G2 PASS" in v["line"] and v["pooled"]["al"] > 3.0
    assert (
        all(g["ok"] for r in recs[:2] for g in r["token_gate"]) and recs[0]["prefill_rounds"] == 2
    )  # 11 prompt ids = 2 rounds of 8
    assert recs[2]["tokens_equal_main"] is True and recs[3]["quartets"] == 1
    lines = [json.loads(l) for l in open(a.rounds_out)]
    assert len(lines) == recs[0]["rounds"] + recs[1]["rounds"] and {
        "draft_ms",
        "verify_ms",
        "commit_ms",
        "host_ms",
        "acc",
        "al",
        "tok_s_user",
    } <= set(lines[0])
    l = next(x for x in lines if x["loop_ms"])  # (the first round of a batch has no previous stamp)
    assert l["host_ms"] == pytest.approx(l["loop_ms"] - l["verify_ms"] - l["commit_ms"] - l["draft_ms"], abs=1e-3)


def test_run_batches_al_gate_fails_with_wrong_proposals(tmp_path):
    rc, recs, _ = _run(tmp_path, good=False)
    assert rc == 1 and recs[-1]["al_ok"] is False and "G2 FAIL" in recs[-1]["line"] and recs[-1]["pooled"]["al"] == 1.0


def test_run_batches_token_gate_fails_on_a_flipped_reference_and_honours_an_arm_b_mismatch(tmp_path):
    bs = _batches()
    rc, recs, _ = _run(tmp_path, ti=_ti(bs, 24, flip=(5, 7)))  # prompt 5 = user 1 of quartet 1, generated index 7
    bad = [g for g in recs[1]["token_gate"] if g["ok"] is False]
    assert rc == 4 and [g["prompt"] for g in bad] == [5] and bad[0]["first_div"] == 7
    ok_ti = _ti(
        bs, 24, flip=(5, 7), b_mism=[dict(user=5, i=7, got=1, want=2)]
    )  # arm B saw the same flip: equal before index 7 is all that is asked
    rc2, recs2, _ = _run(tmp_path, ti=ok_ti)
    assert rc2 == 0 and recs2[1]["token_gate"][1]["arm_b_first_mismatch"] == 7


def test_run_batches_without_arm_files_skips_the_token_gate(tmp_path):
    rc, recs, _ = _run(tmp_path, ti={})
    assert (
        rc == 0
        and recs[-1]["tokens_ok"] is None
        and all(g["ok"] is None for g in recs[0]["token_gate"])
        and "n/a" in recs[-1]["line"]
    )


def test_mesh_drafter_flag_and_the_host_split_in_the_verdict(tmp_path, monkeypatch):
    a = g2.parse(["--drafter", "mesh", "--drafter-embed", "own", "--trace-draft"])
    assert (a.drafter, a.drafter_embed, a.trace_draft) == ("mesh", "own", True)
    assert g2.parse([]).drafter == "lockstep" and g2.parse([]).drafter_embed == "model"
    split = dict(a_ms=1.0, merge_ms=0.3, b_ms=0.2)
    monkeypatch.setattr(FakeDrafter, "prof_summary", lambda self: split, raising=False)
    rc, recs, _ = _run(tmp_path, args=dict(drafter="mesh"))
    v = recs[-1]
    assert rc == 0 and v["draft_split_ms"] == split and v["drafter"] == "mesh" and "mesh drafter: D" in v["line"]
    monkeypatch.delattr(FakeDrafter, "prof_summary")
    rc, recs, _ = _run(tmp_path)  # the lockstep drafter has no split
    assert (
        recs[-1]["draft_split_ms"] is None
        and recs[-1]["drafter"] == "lockstep"
        and "serial lockstep" in recs[-1]["line"]
    )


# ---- D-733: projection, informational token gates, ids reference, the plan env -------------------------------------------------------------------------------
def test_projection_replaces_only_the_draft_ms_of_the_round():
    s = dict(loop_ms=30.0, draft_ms=13.0, al_steady=3.0)
    p = g2.project(s, (3.315, 5.04))
    assert p["3.315"]["round_ms"] == pytest.approx(20.315) and p["3.315"]["tok_s_user"] == pytest.approx(
        3.0 / 20.315e-3, rel=1e-3
    )
    assert p["5.04"]["round_ms"] == pytest.approx(22.04)
    assert g2.project(dict(rounds=3)) == {}


def test_per_lane_tok_s_in_the_summary_and_the_projection_in_the_verdict(tmp_path):
    clock = iter(np.arange(0, 100, 0.001).tolist())
    m, dr, loop = loop_for()
    loop.clock = lambda: next(clock)
    m.generate_wide(prompts_of(4, 9, seed=4), 40, draft_hook=loop.hook, on_round=loop.on_round)
    s = g2.summarize(loop.rec, skip=1)
    assert len(s["tok_s_users"]) == 4 and np.mean(s["tok_s_users"]) == pytest.approx(s["tok_s_user"], rel=1e-2)
    rc, recs, _ = _run(tmp_path)
    assert set(recs[-1]["projection"]) <= {"3.315", "5.04"}


def test_token_gate_info_reports_but_does_not_fail(tmp_path):
    bs = _batches()
    rc, recs, _ = _run(tmp_path, ti=_ti(bs, 24, flip=(5, 7)), args=dict(token_gate="info"))
    v = recs[-1]
    assert (
        rc == 0
        and v["tokens_ok"] is False
        and v["token_gate"] == "info"
        and "DIFFER (informational)" in v["line"]
        and "G2 PASS" in v["line"]
    )
    assert [g["ok"] for g in recs[1]["token_gate"]] == [True, False, True, True]  # still recorded


def test_tokens_out_and_ref_compare_by_prompt(tmp_path):
    out = tmp_path / "ids.json"
    _run(tmp_path, args=dict(tokens_out=str(out)))
    ids = json.load(open(out))
    assert sorted(map(int, ids)) == list(range(8)) and all(len(v) >= 24 for v in ids.values())
    rc, recs, _ = _run(tmp_path, args=dict(tokens_ref=str(out)))
    v = recs[-1]
    assert (
        rc == 0
        and v["ids_ref_ok"] is True
        and v["ids_ref_prompts"] == 8
        and "ids vs the reference cell: equal" in v["line"]
    )
    ids["3"][5] += 1  # one flipped id in the reference
    json.dump(ids, open(out, "w"))
    rc, recs, _ = _run(tmp_path, args=dict(tokens_ref=str(out)))
    bad = [c for r in recs if r["ev"] == "ids_ref" for c in r["prompts"] if not c["equal"]]
    assert rc == 0 and recs[-1]["ids_ref_ok"] is False and [(c["prompt"], c["first_div"]) for c in bad] == [(3, 5)]


def test_plan_env_defaults_and_flags():
    assert dict(g2.PLAN_ENV) == {
        "QWEN4_WIDE_PLE_BATCH": "1",
        "QWEN4_WIDE_COMMIT_BATCH": "1",
        "QWEN4_WIDE_FEED": "dev",
        "QWEN4_V2_READ0": "8",
    }
    a = g2.parse(["--token-gate", "info", "--tokens-out", "o.json", "--tokens-ref", "r.json"])
    assert (a.token_gate, a.tokens_out, a.tokens_ref) == ("info", "o.json", "r.json") and g2.parse(
        []
    ).token_gate == "hard"


def test_window_report_lines(tmp_path):
    rep = importlib.util.spec_from_file_location(
        "g2_report_v2", Path(__file__).parent / "perf" / "wide" / "g2_report_v2.py"
    )
    R = importlib.util.module_from_spec(rep)
    rep.loader.exec_module(R)
    rc, recs, a = _run(tmp_path, args=dict(drafter="lockstep"))
    lines = R.report("main", recs)
    txt = "\n".join(lines)
    assert (
        "in-loop AL" in txt
        and "per lane" in txt
        and "PROJECTED with D = 3.315" in txt
        and "PROJECTED with D = 5.04" in txt
        and "cold ring" in txt
    )
    assert R.report("x", [])[-1].startswith("x: NO VERDICT")
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\nnoise\n")
    assert R.main(["main", str(p)]) == 0
    p.write_text("noise\n")
    assert R.main(["main", str(p)]) == 1


def test_sync_runs_at_both_hand_offs_before_the_feed_and_after_the_read():
    """D-733 (the mock caught it: the parent mesh + its drafter submesh share cq 0 of chip 0; tt-metal allows one MeshDevice per CQ): ``sync`` (= ``mesh.quiesce_devices``) runs once before every
    ``feed()`` (after the model's round + commit) and once after every proposals read, in that order; the tokens do not change; the cost is recorded per round (``sync_ms``).
    """
    B, W, P, n = 4, 8, 10, 24
    m, dr, loop = loop_for(install=False)
    events = []
    m.taps = SimpleNamespace(slots=["s0"] * 5)
    loop.feed = lambda: events.append("feed") or m.taps.slots
    loop.sync = lambda: events.append("sync")
    loop.install()
    orig_step = dr.step
    dr.step = lambda *a, **k: events.append("step") or orig_step(*a, **k)
    prompts = prompts_of(B, P, seed=4)
    res = m.generate_wide(prompts, n, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, n) for p in prompts]
    assert events[:3] == ["sync", "feed", "step"]  # the first commit: sync, then the taps, then the drafter's step
    steps = [i for i, e in enumerate(events) if e == "step"]
    assert all(events[i - 2 : i + 1] == ["sync", "feed", "step"] for i in steps)
    assert events.count("sync") >= 2 * (len(steps) - 1)  # ... and (but the last) its post-read sync
    assert all("sync_ms" in r for r in loop.rec)
    s = g2.summarize(loop.rec, skip=1)
    assert "sync_ms" in s or s.get("steady", 0) == 0


# ---- D-738: the mesh drafter's capture order + the v3 window's smoke gates ---------------------------------------------------------------------------------------
def test_draft_warm_captures_after_the_models_first_decode_rounds():
    """D-738 capture-order rule: the mesh drafter's traces are captured after the prefill rounds of the first batch (one drafter step each) + DRAFT_WARM_DECODE decode rounds (the verify model captures its own traces in
    its first decode rounds); the cold ring has no prefill steps; ``--draft-warm`` overrides."""
    a = g2.parse(["--drafter", "mesh"])
    assert a.draft_warm == -1
    batches = [dict(prompts=[[1] * 768] * 4), dict(prompts=[[1] * 100] * 4)]
    assert g2.draft_warm(a, batches, 8) == 96 + g2.DRAFT_WARM_DECODE  # only the FIRST batch counts
    batches = [dict(prompts=[[1] * 19] * 4)]
    assert g2.draft_warm(a, batches, 8) == 3 + g2.DRAFT_WARM_DECODE  # a tail round: ceil(19 / 8)
    a.ring = "cold"
    assert g2.draft_warm(a, batches, 8) == g2.DRAFT_WARM_DECODE
    a.draft_warm = 0
    assert g2.draft_warm(a, batches, 8) == 0


def _load_report():
    spec = importlib.util.spec_from_file_location(
        "g2_report_v2", Path(__file__).parent / "perf" / "wide" / "g2_report_v2.py"
    )
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


def _rec(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_report_cmp_and_smokechk_gate_the_traced_smoke(tmp_path):
    rep = _load_report()
    rd = lambda adv: [
        dict(batch=b, round=i, adv=a, acc=[x - 1 for x in a]) for b, rr in enumerate(adv) for i, a in enumerate(rr)
    ]
    e, t, t2 = tmp_path / "e.jsonl", tmp_path / "t.jsonl", tmp_path / "t2.jsonl"
    same = [[[1, 2, 3, 4], [2, 2, 2, 2]], [[5, 5, 5, 5]]]
    _rec(e, rd(same))
    _rec(t, rd(same))
    assert rep.cmp_rounds(str(e), str(t)) == 0
    other = [[[1, 2, 3, 4], [2, 2, 2, 3]], [[5, 5, 5, 5]]]  # one lane advanced differently in batch 0 round 1
    _rec(t2, rd(other))
    assert rep.cmp_rounds(str(e), str(t2)) == 1
    _rec(t2, [])
    assert rep.cmp_rounds(str(e), str(t2)) == 1  # an empty rounds file is a failure, not an equality

    def smoke(path, **v):
        base = dict(ev="verdict", trace_error=None, trace_unsafe=[0, []], traces_live=2, ids_ref_ok=True)
        _rec(path, [dict(ev="batch")] * 2 + [dict(base, **v)])

    s = tmp_path / "s.jsonl"
    smoke(s)
    assert rep.smoke_check(str(s), traced=True) == 0
    for bad in (
        dict(trace_error="TT_FATAL"),
        dict(trace_unsafe=[3, ["unsafe"]]),
        dict(traces_live=0),
        dict(ids_ref_ok=False),
        dict(ids_ref_ok=None),
    ):
        smoke(s, **bad)
        assert rep.smoke_check(str(s), traced=True) == 1, bad
    smoke(s, traces_live=None, ids_ref_ok=None)
    assert rep.smoke_check(str(s), traced=False) == 0  # the eager cell has no trace fields to gate
    _rec(s, [dict(ev="batch"), dict(ev="verdict")])
    assert rep.smoke_check(str(s)) == 1  # one batch: the second-batch reset is not exercised
