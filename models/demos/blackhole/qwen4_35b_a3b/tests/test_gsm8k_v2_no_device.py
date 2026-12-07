# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the D-254 GSM8K relative gate harness (``tests/perf/mtp/gsm8k_v2_loop.py`` + ``gsm8k_pair.py``): batches, resume, budget, recheck, scoring, the PASS / FAIL / VOID rule."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PERF = Path(__file__).resolve().parent / "perf"
sys.path.insert(0, str(PERF / "mtp"))
sys.path.insert(0, str(PERF / "prefill"))
import gsm8k_pair as gp  # noqa: E402
import gsm8k_v2_loop as gl  # noqa: E402

NT, B = 8, 4


def _ids(n_q=37, seed=1):
    r = random.Random(seed)
    return [[r.randrange(1000) for _ in range(r.choice([5, 5, 6, 7, 7, 7, 9]))] for _ in range(n_q)]


def test_parse_ks():
    assert gl.parse_ks("0-3") == [0, 1, 2, 3]
    assert gl.parse_ks("5,0-1,9") == [0, 1, 5, 9]


def test_manifest_every_question_once_equal_length_dead_lanes_from_own_batch_seeded_order():
    ids = _ids()
    m = gl.build_manifest_from_ids(ids, B, seed=3)
    live = [q for b in m["order"] for q in b["q"][: b["real"]]]
    assert sorted(live) == list(range(len(ids)))
    for k, b in enumerate(m["order"]):
        assert b["k"] == k and len(b["q"]) == B and 1 <= b["real"] <= B
        assert all(len(x) == b["plen"] for x in b["ids"]) and b["ids"] == [ids[q] for q in b["q"]]
        assert set(b["q"][b["real"] :]) <= set(b["q"][: b["real"]])  # dead lanes repeat a member of the SAME batch
    assert gl.build_manifest_from_ids(ids, B, seed=3)["order"] == m["order"]
    assert [b["q"] for b in gl.build_manifest_from_ids(ids, B, seed=4)["order"]] != [b["q"] for b in m["order"]]


def _fake(manifest, calls=None, flaky_second=False):
    """generate(prompts, n, **kw) -> tokens derived from the prompt ids (deterministic); optional: the first batch differs on its second run."""
    seen = {}

    def gen(prompts, n, **kw):
        key = json.dumps(prompts)
        seen[key] = seen.get(key, 0) + 1
        if calls is not None:
            calls.append(kw)
        bump = 1 if (flaky_second and seen[key] == 2) else 0
        toks = [[(sum(p) + i + bump) % 997 for i in range(n)] for p in prompts]
        return SimpleNamespace(tokens=toks, rounds=[dict(acc=[True, False, True, False])] * 3, prefill_s=0.5)

    return gen


def test_run_batches_dumps_resumes_and_rechecks(tmp_path):
    m = gl.build_manifest_from_ids(_ids(), B)
    m["new_tokens"] = NT
    calls = []
    r = gl.run_batches(_fake(m, calls), m, [0, 1, 2], tmp_path, first_kw=dict(on_round="x"), log=lambda s: None)
    assert r["ran"] == [0, 1, 2] and sorted(p.name for p in tmp_path.glob("b*.json")) == [
        "b0000.json",
        "b0001.json",
        "b0002.json",
    ]
    assert calls[0] == dict(on_round="x") and all(
        c == {} for c in calls[1:]
    )  # decode_demo's kwargs reach the first call only
    d = json.loads((tmp_path / "b0001.json").read_text())
    assert (
        d["k"] == 1
        and d["real"] == m["order"][1]["real"]
        and len(d["tokens"]) == B
        and all(len(t) == NT for t in d["tokens"])
        and d["acc"] == 0.5
    )
    assert (
        r["recheck"] == dict(k=0, equal=True, after_calls=3)
        and json.loads((tmp_path / "recheck.json").read_text())["equal"]
    )
    assert (
        r["recheck"]["after_calls"] == 3 and len(calls) == 3 + 1 + 1
    )  # 3 batches, the early recheck after the 3rd, the final recheck
    n_calls = len(
        calls
    )  # resume: the dumped batches 1 and 2 are skipped, batch 0 (first) runs again and is compared, batch 3 is new
    r2 = gl.run_batches(_fake(m, calls), m, [0, 1, 2, 3], tmp_path, log=lambda s: None)
    assert (
        r2["skipped_dumped"] == [1, 2]
        and r2["ran"] == [0, 3]
        and r2["resume_mismatch"] == []
        and len(calls) == n_calls + 3
    )  # 0, 3, the final recheck of 0 (2 ran: no early one)
    assert (tmp_path / "b0003.json").exists()


def test_run_batches_flags_state_leaking_between_calls(tmp_path, expect_error):
    m = gl.build_manifest_from_ids(_ids(), B)
    m["new_tokens"] = NT
    r = gl.run_batches(
        _fake(m, flaky_second=True), m, [0, 1], tmp_path, log=lambda s: None
    )  # fewer than 3 batches: only the final recheck runs
    assert r["recheck"]["equal"] is False  # the recheck run of batch 0 differs from its first run
    with expect_error(RuntimeError, match="state leak"):  # 3 batches: the early recheck (after the 3rd) raises at once
        gl.run_batches(_fake(m, flaky_second=True), m, [0, 1, 2, 3], tmp_path / "x", log=lambda s: None)
    assert not (tmp_path / "x" / "b0003.json").exists()


def test_run_batches_budget_stops_before_a_batch_that_would_not_fit(tmp_path, monkeypatch):
    m = gl.build_manifest_from_ids(_ids(), B)
    m["new_tokens"] = NT
    t = [0.0]
    monkeypatch.setattr(gl.time, "time", lambda: t[0])
    gen = _fake(m)

    def slow(p, n, **kw):
        t[0] += 10.0
        return gen(p, n, **kw)

    r = gl.run_batches(slow, m, list(range(6)), tmp_path, budget_s=34.0, recheck=False, log=lambda s: None)
    assert (
        r["ran"] == [0, 1] and not (tmp_path / "b0002.json").exists()
    )  # after 2 batches: elapsed 20 + 1.5 x 10 = 35 > 34


def test_run_batches_rejects_short_generations(tmp_path, expect_error):
    m = gl.build_manifest_from_ids(_ids(), B)
    m["new_tokens"] = NT
    bad = lambda p, n, **kw: SimpleNamespace(tokens=[[0] * (n - 1)] * B, rounds=[], prefill_s=0.0)  # noqa: E731
    with expect_error(AssertionError):
        gl.run_batches(bad, m, [0], tmp_path, recheck=False, log=lambda s: None)


def test_mcnemar_exact_values():
    assert gp.mcnemar_p(0, 0) == 1.0 and gp.mcnemar_p(5, 5) == 1.0
    assert gp.mcnemar_p(1, 9) == pytest.approx(2 * (1 + 10) / 1024) and gp.mcnemar_p(9, 1) == gp.mcnemar_p(1, 9)


# a fake tokenizer: id 1 = "The answer is ", id 100 + v = str(v), id 2 = "\n"
decode = lambda ids: "".join(
    "The answer is " if i == 1 else "\n" if i == 2 else str(i - 100) for i in ids
)  # noqa: E731


def _dump(k, answers, plen=7, real=4):
    """a batch whose lane u answers answers[u] (None = garbage, no marker)."""
    toks = [[1, 100 + a, 2] + [2] * (NT - 3) if a is not None else [5] * NT for a in answers]
    return dict(k=k, q=[4 * k + u for u in range(4)], real=real, plen=plen, tokens=toks)


def _arms(n_batches, off_wrong=(), on_wrong=()):
    """questions 0..4n-1 with reference 7; a lane is wrong when its question index is listed."""
    off = {k: _dump(k, [None if 4 * k + u in off_wrong else 7 for u in range(4)]) for k in range(n_batches)}
    on = {k: _dump(k, [None if 4 * k + u in on_wrong else 7 for u in range(4)]) for k in range(n_batches)}
    return off, on, {q: 7.0 for q in range(4 * n_batches)}


def _an(off, on, refs, repeat=None, **kw):
    return gp.analyse({}, off, on, repeat, kw.get("ks"), kw.get("repeat_ks"), decode, refs)


def test_identical_arms_pass_with_a_bit_equal_repeat():
    off, on, refs = _arms(10)
    o = _an(off, on, refs, repeat={k: off[k] for k in range(4)}, repeat_ks=[0, 1, 2, 3])
    assert o["status"] == "VALID" and o["final"] == "PASS" and o["n"] == 40
    assert (
        o["strict"]["diff_pt"] == 0.0 and o["strict"]["off"]["acc"] == 100.0 and o["agreement"]["same_generation"] == 40
    )


def test_pending_without_a_repeat_and_void_with_an_unequal_one():
    off, on, refs = _arms(10)
    assert _an(off, on, refs)["final"].startswith("NO VERDICT (VALID-PENDING-REPEAT")
    bad = {k: dict(off[k]) for k in range(2)}
    bad[1] = dict(off[1], tokens=[t[:-1] + [9] for t in off[1]["tokens"]])
    o = _an(off, on, refs, repeat=bad, repeat_ks=[0, 1])
    assert o["status"].startswith("VOID") and o["off_repeat"]["unequal"] == [1] and o["final"].startswith("NO VERDICT")


def test_incomplete_arm_gives_no_verdict_and_names_the_missing_batches():
    off, on, refs = _arms(6)
    del on[5]
    o = _an(off, on, refs, ks=list(range(6)))
    assert o["status"] == "INCOMPLETE" and o["missing_on"] == [5] and o["final"].startswith("NO VERDICT")


@pytest.mark.parametrize(
    "n_lost,a_holds,final", [(0, True, "PASS"), (1, True, "PASS"), (2, True, "PASS"), (3, False, "FAIL")]
)
def test_rule_point_estimate_boundary_is_minus_one_point(n_lost, a_holds, final):
    off, on, refs = _arms(
        50, on_wrong=tuple(range(n_lost))
    )  # n = 200 questions: 2 lost = exactly -1.0 pt (>= -1.0 holds), 3 lost = -1.5 pt
    o = _an(off, on, refs, repeat={0: off[0]}, repeat_ks=[0])
    assert o["strict"]["diff_pt"] == -100.0 * n_lost / 200
    assert o["verdict"]["a_point"]["strict"] is a_holds and o["final"] == final


def test_significant_mcnemar_loss_fails_on_its_own():
    off, on, refs = _arms(
        150, on_wrong=tuple(range(6))
    )  # n = 600: 6 only-OFF = -1.0 pt (a holds), CI lower ~ -1.8 pt (b holds), exact p = 2 / 64 = 0.031 < 0.05 with OFF-only > ON-only (c fails)
    o = _an(off, on, refs, repeat={0: off[0]}, repeat_ks=[0])
    v = o["verdict"]
    assert (
        o["strict"]["only_off"] == 6
        and o["strict"]["only_on"] == 0
        and o["strict"]["mcnemar_p"] == pytest.approx(2 / 64, abs=1e-4)
    )
    assert v["a_point"]["strict"] and v["b_ci"]["strict"] and not v["c_mcnemar"]["strict"] and o["final"] == "FAIL"


def test_a_loss_of_8_in_400_fails_the_point_estimate_and_mcnemar():
    off, on, refs = _arms(100, on_wrong=tuple(range(8)))
    o = _an(off, on, refs, repeat={0: off[0]}, repeat_ks=[0])
    v = o["verdict"]
    assert (
        o["strict"]["diff_pt"] == -2.0
        and not v["a_point"]["strict"]
        and not v["c_mcnemar"]["strict"]
        and o["final"] == "FAIL"
    )
    assert o["strict"]["mcnemar_p"] == pytest.approx(2 / 2**8, abs=1e-4)


def test_paired_bootstrap_ci_brackets_the_difference_and_is_deterministic():
    off, on, refs = _arms(50, on_wrong=tuple(range(0, 40, 4)))  # 10 lost of 200 = -5 pt
    so, sn = gp.score(off, list(range(50)), decode, refs), gp.score(on, list(range(50)), decode, refs)
    r1, r2 = gp.paired(so, sn, "strict"), gp.paired(so, sn, "strict")
    assert r1 == r2 and r1["diff_pt"] == -5.0 and r1["boot95_pt"][0] < -5.0 < r1["boot95_pt"][1]
    assert r1["only_off"] == 10 and r1["only_on"] == 0 and r1["both"] == 190


def test_score_uses_only_live_lanes():
    off, on, refs = _arms(2)
    off[1] = _dump(1, [7, 7, 3, 3], real=2)  # lanes 2 and 3 are dead copies: never scored
    s = gp.score(off, [0, 1], decode, refs)
    assert sorted(s) == [0, 1, 2, 3, 4, 5] and all(s[q]["strict"] for q in s)


def test_script_finds_the_model_package_from_any_cwd(tmp_path):
    """claim 1 died at 'No module named models.demos.blackhole.qwen4_35b_a3b': run as a script only the script directory is on sys.path."""
    import subprocess

    code = (
        "import sys, runpy; sys.argv = ['x', '--help']; "
        f"sys.path.insert(0, {str(PERF / 'mtp')!r}); import gsm8k_v2_loop as g; "
        "import importlib; importlib.import_module('models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2'); print('ok', g.ROOT)"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"},
    )
    assert "ok" in r.stdout, r.stderr[-800:]
