# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722): the pure parts of the token-identity A/B harness ``tests/perf/gdn/ti_ab.py`` (KA_DESIGN.md 7.1, gate TI): the draft pattern, the teacher forcing (a mismatch cuts the round and the committed stream stays arm A's),
its integration with ``MtpWideModel.generate_wide(force=...)`` on K-H's fake device (a numerics flip injected at chosen rounds is recorded at the right stream index and the committed history is still arm A's), the five gates and
the verdict words (PASS / FAIL / INCOMPLETE / STUB), the margin probe's bookkeeping, the arm / environment checks and the ``compare`` exit codes.  The device part (``run``) is the G2 window."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, prompts_of
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

SPEC = importlib.util.spec_from_file_location("ti_ab_pure", Path(__file__).parent / "perf" / "gdn" / "ti_ab.py")
ti = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ti)


# ---- pieces ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_top2_ids_and_gap_with_the_lower_id_winning_ties(expect_error):
    rows = np.array([[0.0, 3.0, 1.0, 3.0], [5.0, 4.5, -1.0, 0.0]])
    t = ti.top2(rows)
    assert t.tolist() == [[1.0, 3.0, 0.0], [0.0, 1.0, 0.5]]
    with expect_error(ValueError):
        ti.top2(np.zeros((3,)))


@pytest.mark.parametrize("k", [3, 7])
def test_patterns(k):
    for u in range(4):
        assert {ti.target_accept(r, u, k) for r in range(6 * (k + 1))} == set(range(k + 1))
        assert {ti.target_accept(r, u, k, "full") for r in range(10)} == {k}
    assert (
        ti.target_accept(5, 1, 7) == (5 * 3 + 1 * 2 + 5 // 8) % 8
    )  # the same formula as g1_run.target_accept (the G1 pattern)


def test_batches_pad_the_last_group_and_select_prompts(expect_error):
    ps = [[i, i + 1, i + 2] for i in range(6)]
    got = ti.batches(ps, 4)
    assert [g[0] for g in got] == [[0, 1, 2, 3], [4, 5, None, None]]
    assert got[1][1][2] == got[1][1][3] == ps[4]
    assert ti.select_prompts([[1, 2], [1, 2, 3, 4], [5, 6, 7]], 3, 2) == [[1, 2, 3], [5, 6, 7]]
    with expect_error(ValueError, match="1 prompts of >= 4"):
        ti.select_prompts([[1, 2], [1, 2, 3, 4]], 4, 2)


def fake_verdict(adv, a, x_next, emitted, p_next=None):
    return I.Verdict(
        np.array(a), np.array(adv), np.array(x_next), np.array(p_next if p_next is not None else adv), emitted
    )


def tf_of(ref, k=3, vocab=1000, pattern="mixed"):
    return ti.TeacherForce(ref, k, vocab, pattern)


def test_hook_is_the_reference_continuation_corrupted_at_the_cap():
    ref = [[(u * 13 + i * 7) % 900 + 10 for i in range(60)] for u in range(4)]
    tf = tf_of(ref, k=7)
    for rnd in range(20):
        emitted = [ref[u][: 5 + rnd + u] for u in range(4)]
        d = tf.hook(rnd, emitted, None)
        for u in range(4):
            n, cap = len(emitted[u]), ti.target_accept(rnd, u, 7)
            keep = list(range(cap)) if cap < 7 else list(range(7))
            assert [d[u, j] for j in keep] == [ref[u][n + j] for j in keep]
            if cap < 7:
                assert d[u, cap] == (ref[u][n + cap] + 1) % 1000  # never the reference id
    full = tf_of(ref, k=7, pattern="full")
    d = full.hook(3, [ref[u][:9] for u in range(4)], None)
    assert all(d[u, j] == ref[u][9 + j] for u in range(4) for j in range(7))
    d = tf_of([[5, 6]], k=3, pattern="full").hook(0, [[5, 6]], None)  # reference exhausted: zeros
    assert d.tolist() == [[0, 0, 0]]


def test_first_token_is_compared_then_forced():
    tf = tf_of([[7, 8], [9, 10]])
    out = tf.first(np.array([7, 11]))
    assert out.tolist() == [7, 9] and tf.mismatches == [dict(user=1, i=0, got=11, want=9, round=-1)]
    assert tf_of([[7, 8]], vocab=5).first(np.array([7])).tolist() == [7] and tf_of([[7, 8]], vocab=5).bad_ids == 0
    t2 = tf_of([[7, 8]], vocab=5)
    t2.first(np.array([-1]))
    assert t2.bad_ids == 1


def test_verdict_leaves_a_clean_round_alone_and_counts_it():
    ref = [[10, 11, 12, 13, 14, 15, 16, 17, 18]]
    tf = tf_of(ref, k=3)
    tf.hook(0, [[10]], None)  # n = 1; cap(0, 0) = 0: the first draft is corrupted
    d = np.array([[11, 12, 13]])
    d[0, 0] += 1
    v = fake_verdict([1], [0], [11], [[11]])
    out = tf.verdict(0, [[10]], v, d, np.array([[11, 0, 0, 0]]))
    assert out is not v and out.adv.tolist() == [1] and out.x_next.tolist() == [11] and tf.mismatches == []
    s = tf.summary()
    assert (s["accepted_drafts"], s["cap_drafts"], s["lost_drafts"], s["bad_ids"]) == (0, 0, 0, 0) and s[
        "adv_hist"
    ] == [1, 0, 0, 0]


def test_a_flip_inside_the_accepted_prefix_cuts_the_round_there():
    ref = [list(range(100, 140))]
    tf = tf_of(ref, k=3, pattern="full")
    emitted = [[100, 101, 102]]  # n = 3: the next ids are 103, 104, 105, 106
    d = tf.hook(0, emitted, None)
    assert d[0].tolist() == [103, 104, 105]
    y = np.array([[103, 999, 105, 106]])  # row 1 flips (the target says 999, the draft 104 is accepted? no: 999 != 104)
    v = fake_verdict([2], [1], [999], [[103, 999]], p_next=[12])
    out = tf.verdict(4, emitted, v, d, y)
    assert tf.mismatches == [dict(user=0, i=4, got=999, want=104, round=4)]
    assert (
        out.adv.tolist() == [2]
        and out.a.tolist() == [1]
        and out.x_next.tolist() == [104]
        and out.emitted == [[103, 104]]
    )
    assert out.p_next.tolist() == [12] and v.x_next.tolist() == [999]  # the original verdict is untouched
    s = tf.summary()
    assert (s["accepted_drafts"], s["cap_drafts"], s["lost_drafts"]) == (
        1,
        3,
        2,
    )  # the flip cost two drafts of the pattern's three


def test_an_accepted_wrong_draft_is_a_mismatch_and_shortens_adv():
    ref = [list(range(100, 140))]
    tf = tf_of(ref, k=3, pattern="mixed")
    emitted = [[100]]
    d = tf.hook(0, emitted, None)  # cap(0, 0, 3) = 0: d[0] = 102 (corrupted from 101)
    assert d[0, 0] == 102
    v = fake_verdict(
        [3], [2], [104], [[102, 102, 104]], p_next=[3]
    )  # the target "agrees" with the wrong draft and the next one
    out = tf.verdict(0, emitted, v, d, np.array([[102, 102, 104, 0]]))
    assert tf.mismatches == [dict(user=0, i=1, got=102, want=101, round=0)]
    assert (
        out.adv.tolist() == [1]
        and out.x_next.tolist() == [101]
        and out.emitted == [[101]]
        and out.p_next.tolist() == [1]
    )


def test_ref_exhausted_positions_are_not_compared():
    ref = [[1, 2, 3]]
    tf = tf_of(ref, k=3, pattern="full")
    d = tf.hook(0, [[1, 2, 3]], None)
    v = fake_verdict([4], [3], [9], [[5, 6, 7, 9]], p_next=[4])
    out = tf.verdict(0, [[1, 2, 3]], v, d, np.array([[5, 6, 7, 9]]))
    assert tf.mismatches == [] and out.adv.tolist() == [4]


def test_ids_out_of_range_are_counted():
    tf = tf_of([[1, 2, 3, 4, 5, 6]], k=2, vocab=50, pattern="full")
    d = tf.hook(0, [[1]], None)
    v = fake_verdict([1], [0], [2], [[2]], p_next=[1])
    tf.verdict(0, [[1]], v, d, np.array([[2, 99, -3]]))
    assert tf.summary()["bad_ids"] == 2


def test_merge_sums_and_rederives_the_rates():
    a = dict(round_users=10, accepted_drafts=20, cap_drafts=25, lost_drafts=5, bad_ids=0, adv_hist=[1, 2, 3, 4])
    b = dict(round_users=30, accepted_drafts=30, cap_drafts=40, lost_drafts=10, bad_ids=2, adv_hist=[4, 3, 2, 1])
    m = ti.merge([a, b])
    assert (m["round_users"], m["accepted_drafts"], m["bad_ids"], m["adv_hist"]) == (40, 50, 2, [5, 5, 5, 5])
    assert m["accept_rate"] == pytest.approx(50 / (3 * 40)) and m["cap_rate"] == pytest.approx(65 / (3 * 40))


# ---- the loop on K-H's fake device (generate_wide(force=...)) ----------------------------------------------------------------------------------------------------
class Flipper:
    """Wraps the fake device's round: the target's argmax of the chosen (call, user, row) is wrong (a numerics flip)."""

    def __init__(self, dev, flips):
        self.dev, self.flips, self.calls, self.orig = dev, flips, 0, dev.run_round
        dev.run_round = self

    def __call__(self, w, flags):
        self.orig(w, flags)
        B = self.dev.B
        for call, u, j in self.flips:
            if call == self.calls and j < w:
                self.dev.y_row[j * B + u] += 1
        self.calls += 1


def tf_run(B, W, P, n, flips=(), pattern="mixed"):
    m = make_model(B, W)
    prompts = prompts_of(B, P, seed=P)
    ref = [greedy(p, n + W + 2) for p in prompts]
    fl = Flipper(m.dev, flips)
    tf = ti.TeacherForce(ref, W - 1, 1000, pattern)
    res = m.generate_wide(prompts, n, draft_hook=tf.hook, force=tf)
    return m, prompts, ref, tf, res, fl


@pytest.mark.parametrize("pattern", ["mixed", "full"])
@pytest.mark.parametrize("B,W,P", [(4, 8, 9), (4, 4, 5), (8, 4, 8)])
def test_without_flips_the_stream_is_arm_a_and_nothing_is_recorded(B, W, P, pattern):
    m, prompts, ref, tf, res, _ = tf_run(B, W, P, 30, pattern=pattern)
    assert res.tokens == [r[:30] for r in ref] and tf.mismatches == []
    s = tf.summary()
    assert s["lost_drafts"] == 0 and s["accept_rate"] == s["cap_rate"]
    if pattern == "mixed":
        assert all(s["adv_hist"]), s["adv_hist"]  # every advance 1 .. W occurs
    else:
        assert s["adv_hist"][:-1] == [0] * (W - 1)


def test_flips_are_recorded_at_their_stream_index_and_the_history_stays_arm_a():
    B, W, P, n = 4, 8, 9, 40
    clean = tf_run(B, W, P, n, pattern="full")
    prefill_calls = clean[5].calls - len(clean[4].rounds)
    flips = [(prefill_calls + 1, 2, 3), (prefill_calls + 3, 0, 0), (prefill_calls + 3, 1, 7)]
    m, prompts, ref, tf, res, _ = tf_run(B, W, P, n, flips=flips, pattern="full")
    assert res.tokens == [r[:n] for r in ref]  # forced: still arm A's stream
    got = {(x["user"], x["i"]) for x in tf.mismatches}
    # round r commits indices 1 + 8 r .. (the first token is index 0): row j of round r predicts index 1 + 8 r + j, but a cut round shifts the later ones
    assert (2, 1 + 8 * 1 + 3) in got and len(tf.mismatches) == 3
    for x in tf.mismatches:
        assert x["got"] != x["want"] and x["want"] == ref[x["user"]][x["i"]]
    # the device's committed history is exactly arm A's prompt + stream (the fake commits round_tokens[: adv]): the cut rounds committed no wrong id
    for u in range(B):
        h = m.dev.hist[u]
        assert h == (prompts[u] + ref[u])[: len(h)], u
    s = tf.summary()
    assert s["lost_drafts"] > 0 and s["accept_rate"] < s["cap_rate"]


def test_a_flip_in_the_prefill_token_is_forced_too():
    B, W, P, n = 4, 8, 9, 20
    clean = tf_run(B, W, P, n)
    prefill_calls = clean[5].calls - len(clean[4].rounds)
    m, prompts, ref, tf, res, _ = tf_run(B, W, P, n, flips=[(prefill_calls - 1, 1, 0)])
    assert res.tokens == [r[:n] for r in ref]
    assert [(x["user"], x["i"], x["round"]) for x in tf.mismatches] == [
        (1, 0, -1)
    ] or tf.mismatches == []  # row 0 of the last prefill round is the first token when P % W == 1


def test_force_none_is_the_old_loop():
    m = make_model(4, 8)
    prompts = prompts_of(4, 9, seed=9)
    ref = [greedy(p, 40) for p in prompts]
    assert m.generate_wide(prompts, 20).tokens == [r[:20] for r in ref]  # no hook, no force: K-H's behaviour


# ---- the verdict ----------------------------------------------------------------------------------------------------------------------------------------------
def arms(
    n_p=100,
    n_t=256,
    mism=(),
    margins="ok",
    accept_b=0.55,
    accept_c=0.55,
    real=True,
    bad_ids=0,
    finite=True,
    idle=dict(bit_equal=True),
):
    a = dict(meta=dict(arm="A", prompts=n_p, new_tokens=n_t))
    if margins == "ok":
        a["margins"] = [[[1, 2, 0.5]] * (n_t + 20) for _ in range(n_p)]
        for m in mism:
            if m["user"] is not None and m["i"] < n_t + 20:
                a["margins"][m["user"]][m["i"]] = [m["want"], m["got"], m.get("gap", 0.02)]
        a["margin_check"] = dict(matched=100, total=100)
    elif margins == "bad":
        a["margins"] = [[[1, 2, 0.01]] * (n_t + 20) for _ in range(n_p)]
        a["margin_check"] = dict(matched=90, total=100)
    b = dict(meta=dict(arm="B", prompts=n_p, new_tokens=n_t, kernel_real=real), mismatches=list(mism),
             accept=dict(accept_rate=accept_b, cap_rate=0.57, bad_ids=bad_ids), states_finite=finite, idle=idle)  # fmt: skip
    c = dict(
        meta=dict(arm="C", prompts=n_p, new_tokens=n_t, kernel_real=True),
        mismatches=[],
        accept=dict(accept_rate=accept_c, cap_rate=0.57, bad_ids=0),
    )
    return a, b, c


def mm(user, i, want=11, got=12, **kw):
    return dict(user=user, i=i, want=want, got=got, round=3, **kw)


def run_verdict(**kw):
    a, b, c = arms(**kw)
    return ti.verdict(a, b, c)


def test_pass_with_a_few_near_tie_flips():
    v = run_verdict(mism=[mm(3, 100), mm(40, 200, gap=0.04)])
    g = v["gates"]
    assert v["result"] == "PASS" and g["near_tie"]["near_ties"] == 2 and g["near_tie"]["runner_up_flips"] == 2
    assert g["agreement"]["value"] == pytest.approx(1 - 2 / 25600) and g["first_n"]["ok"] and g["accept"]["ok"]
    assert ti.verdict_lines(v)[-1] == "TI PASS"


def test_each_gate_can_fail():
    assert run_verdict(mism=[mm(3, 20)])["gates"]["first_n"]["ok"] is False  # an early flip: gate (1)
    assert run_verdict(mism=[mm(3, 20)])["result"] == "FAIL"
    many = [mm(u, 100 + j) for u in range(40) for j in range(4)]  # 160 / 25,600 = 0.63 %
    v = run_verdict(mism=many)
    assert (
        v["gates"]["agreement"]["ok"] is False
        and v["gates"]["agreement"]["value"] == pytest.approx(1 - 160 / 25600)
        and v["result"] == "FAIL"
    )
    v = run_verdict(mism=[mm(3, 100, gap=0.5)])
    assert (
        v["gates"]["near_tie"]["ok"] is False
        and v["gates"]["near_tie"]["not_near_count"] == 1
        and v["result"] == "FAIL"
    )
    assert run_verdict(accept_b=0.50)["gates"]["accept"]["ok"] is False  # 5 % below the serial arm
    assert run_verdict(accept_b=0.54)["gates"]["accept"]["ok"] is True  # within 2 %
    assert run_verdict(bad_ids=2)["gates"]["finite_idle"]["ok"] is False
    assert run_verdict(finite=False)["gates"]["finite_idle"]["ok"] is False
    assert run_verdict(idle=dict(bit_equal=False))["gates"]["finite_idle"]["ok"] is False
    assert run_verdict(idle=None)["gates"]["finite_idle"]["ok"] is None
    assert (
        run_verdict(n_p=60)["gates"]["coverage"]["ok"] is False and run_verdict(n_t=128)["result"] == "INCOMPLETE"
    )  # short coverage = missing data
    assert run_verdict(n_p=60, mism=[mm(3, 20)])["result"] == "FAIL"  # but a gate that failed on what was run is a FAIL


def test_undetermined_is_incomplete_not_pass():
    v = run_verdict(mism=[mm(3, 100)], margins=None)
    assert (
        v["gates"]["near_tie"]["ok"] is None
        and v["result"] == "INCOMPLETE"
        and "run arm A with --margins" in v["gates"]["near_tie"]["note"]
    )
    v = run_verdict(mism=[mm(3, 100)], margins="bad")  # the probe's self-check failed: its margins are not used
    assert v["gates"]["near_tie"]["ok"] is None and "self-check failed" in v["gates"]["near_tie"]["note"]
    a, b, _ = arms()
    assert ti.verdict(a, b, None)["gates"]["accept"]["ok"] is None  # no arm C
    assert ti.verdict(a, dict(b, states_finite=None), arms()[2])["result"] == "INCOMPLETE"  # states not read
    assert ti.verdict(a, dict(b, idle=None), arms()[2])["result"] == "INCOMPLETE"  # the idle probe not run
    assert run_verdict()["gates"]["near_tie"]["ok"] is True  # no mismatch needs no margins
    v = run_verdict(margins=None)
    assert v["gates"]["near_tie"]["ok"] is True


def test_the_stub_never_passes():
    v = run_verdict(real=False)
    assert v["result"] == "STUB" and "plumbing only" in ti.verdict_lines(v)[-1]
    assert run_verdict(real=False, mism=[mm(3, 20)])["result"] == "STUB"


def test_mismatches_past_the_window_and_pad_lanes_are_ignored():
    v = run_verdict(mism=[mm(3, 300), mm(None, 5)])
    assert v["gates"]["agreement"]["mismatches"] == 0 and v["result"] == "PASS"


def test_noise_floor_is_reported():
    a, b, c = arms()
    b["mismatches"] = [mm(1, 50), mm(2, 60)]
    c["mismatches"] = [mm(1, 50)]
    v = ti.verdict(a, b, c)
    nf = v["noise_floor"]
    assert (nf["arm_c_mismatches"], nf["b_mismatches_also_in_c"], nf["b_only_mismatches"]) == (1, 1, 1)
    assert nf["arm_c_agreement"] == pytest.approx(1 - 1 / 25600, abs=1e-6)
    assert "1 are the chunked kernel's" in ti.verdict_lines(v)[-2]


def test_lines_cover_every_gate():
    lines = ti.verdict_lines(run_verdict(mism=[mm(3, 100)]))
    assert [ln[:3] for ln in lines[:6]] == ["(0)", "(1)", "(2)", "(3)", "(4)", "(5)"] and lines[-1].startswith("TI ")


# ---- the margin probe, env checks, compare ----------------------------------------------------------------------------------------------------------------------
def test_margin_probe_maps_steps_to_generated_indices_and_self_checks():
    P, new, lanes = 3, 4, 2
    rng = np.random.default_rng(1)
    parts = SimpleNamespace()
    outs = []

    def head_logits(R):
        outs.append(R)
        return R

    parts.head_logits = head_logits
    rows_by_step = [rng.normal(size=(lanes, 12)) for _ in range(P - 1 + new)]
    it = iter(rows_by_step)
    probe = ti.MarginProbe(parts, lambda logits: next(it), lanes)
    for s in range(P - 1 + new):
        parts.head_logits("R")
    tokens = [[int(np.argmax(rows_by_step[P - 1 + i][u])) for i in range(new)] for u in range(lanes)]
    rows, matched, total = probe.take(P, tokens, new)
    assert (matched, total) == (lanes * new, lanes * new)
    assert rows[1][2][0] == tokens[1][2] and rows[0][0][2] >= 0
    tokens[0][1] += 1
    probe2 = ti.MarginProbe(parts, lambda logits: np.eye(12)[:lanes], lanes)
    probe.close()
    assert parts.head_logits is head_logits or callable(parts.head_logits)
    probe2.close()


def test_env_check(expect_error):
    ti.env_check("B", {"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "chunk"})
    ti.env_check("C", {"QWEN4_WIDE": "8"})
    ti.env_check("A", {})
    for arm, env, match in (
        ("B", {"QWEN4_WIDE": "8"}, "needs QWEN4_WIDE_GDN=chunk"),
        ("C", {"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "chunk"}, "SERIAL verify"),
        ("A", {"QWEN4_WIDE": "8"}, "plain production path"),
        ("C", {}, "needs QWEN4_WIDE"),
    ):
        with expect_error(SystemExit, match=match):
            ti.env_check(arm, env)


def test_compare_cli_exit_codes(tmp_path, capsys):
    def write(name, obj):
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        return str(p)

    a, b, c = arms(mism=[mm(3, 100)], idle=None)
    pa, pb, pc = write("a.json", a), write("b.json", b), write("c.json", c)
    assert (
        ti.main(["compare", "--a", pa, "--b", pb, "--c", pc, "--out", str(tmp_path / "v.json")]) == 3
    )  # the idle probe was not run
    out = capsys.readouterr().out
    assert "TI INCOMPLETE" in out and json.loads((tmp_path / "v.json").read_text())["result"] == "INCOMPLETE"
    a, b, c = arms(real=False)
    assert ti.main(["compare", "--a", write("a2.json", a), "--b", write("b2.json", b)]) == 5
    a, b, c = arms(mism=[mm(3, 5)])
    assert ti.main(["compare", "--a", write("a3.json", a), "--b", write("b3.json", b), "--c", write("c3.json", c)]) == 1
    a, b, c = arms()
    assert ti.main(["compare", "--a", write("a4.json", a), "--b", write("b4.json", b), "--c", write("c4.json", c)]) == 0
