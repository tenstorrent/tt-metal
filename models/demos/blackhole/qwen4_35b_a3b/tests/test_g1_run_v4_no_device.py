# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-727): g1_run_v4.py on the host: the informational cross-width / strict same-width + cross-feed gates of the real chunked kernel, the load probe, the 1 ms grid statistic, the scheduler snapshot, the n-pinned
replay timing, the comparison (exit codes 0 / 1 / 4 / 5).  The per-width cell loop runs against a fake model."""
import json
import random
from types import SimpleNamespace

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.wide import g1_run_v4 as V4

g1 = V4.g1


# ---- pure helpers ---------------------------------------------------------------------------------------------------------------------------------------
def test_agreement():
    ref = [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert V4.agreement(ref, ref, 4) == dict(frac=1.0, first=[None, None])
    a = V4.agreement([[1, 2, 9, 4], [5, 6, 7, 8]], ref, 4)
    assert a == dict(frac=0.875, first=[2, None])
    assert V4.agreement([[1, 2], [5, 6, 7, 8]], ref, 4)["first"] == [2, None]  # too short: the first missing index


def test_grid_stats_sees_a_one_ms_quantum():
    rng = random.Random(1)
    t, quant, free = 1000.0, [], []
    for _ in range(60):  # walls 18 / 19 / 20 ms + small jitter: on the grid
        t += rng.choice([0.018, 0.019, 0.020]) + rng.uniform(-3e-5, 3e-5)
        quant.append(t)
    t = 1000.0
    for _ in range(60):  # walls anywhere in 17.5 .. 20.5 ms
        t += rng.uniform(0.0175, 0.0205)
        free.append(t)
    q, f = V4.grid_stats(quant), V4.grid_stats(free)
    assert q["frac"] > 0.9 and f["frac"] < 0.5 and q["n"] == 59
    assert V4.grid_stats(quant[:5]) is None
    # stamps all at one phase mod 1 ms: R ~ 1; uniform phases: small
    on = [1000.0 + k * 0.0187 + (0.00025 - (1000.0 + k * 0.0187) % 1e-3) % 1e-3 for k in range(40)]
    assert V4.grid_stats(on)["R"] > 0.95 and V4.grid_stats(free)["R"] < 0.4


def fake_task(root, tid, comm, run, delay, slices, nonvol, cpus="0-3"):
    d = root / str(tid)
    d.mkdir()
    (d / "schedstat").write_text(f"{run} {delay} {slices}\n")
    (d / "comm").write_text(comm + "\n")
    (d / "status").write_text(
        f"Name:\t{comm}\nvoluntary_ctxt_switches:\t5\nnonvoluntary_ctxt_switches:\t{nonvol}\nCpus_allowed_list:\t{cpus}\n"
    )


def test_sched_snapshot_and_delta(tmp_path):
    root = tmp_path / "task"
    root.mkdir()
    fake_task(root, 11, "python3", 5_000_000, 100_000, 10, 1)
    fake_task(root, 12, "reader", 9_000_000, 0, 4, 0, cpus="2")  # a pool worker: pinned to one cpu
    (root / "13").mkdir()  # a thread that vanished: no files
    a = V4.sched_snapshot(str(root))
    assert set(a) == {"11", "12"} and a["11"] == ("python3", 5_000_000, 100_000, 10, 1, "0-3") and a["12"][5] == "2"
    (root / "11" / "schedstat").write_text("9000000 4100000 30\n")
    (root / "11" / "status").write_text("nonvoluntary_ctxt_switches:\t7\nCpus_allowed_list:\t0-3\n")
    (root / "12" / "schedstat").write_text("19000000 200000 9\n")
    fake_task(root, 14, "new", 1_000_000, 3_000_000, 2, 2)  # a thread born during the window counts from 0
    d = V4.sched_delta(a, V4.sched_snapshot(str(root)), top=2)
    assert d["threads"] == 3 and d["nonvol"] == 6 + 0 + 2
    assert d["delay_ms"] == 7.2 and d["run_ms"] == 15.0
    assert [t["comm"] for t in d["top"]] == ["python3", "new"] and d["top"][0]["delay_ms"] == 4.0
    assert d["by_cpus"]["2"] == dict(
        n=1, run_ms=10.0, delay_ms=0.2, nonvol=0
    )  # the pinned worker is told from the floating threads
    assert d["by_cpus"]["0-3"]["n"] == 2 and d["by_cpus"]["0-3"]["delay_ms"] == 7.0


def test_load_probe(tmp_path):
    f = tmp_path / "loadavg"
    now = [0.0]
    p = V4.LoadProbe(limit=4.5, every=5.0, path=str(f), clock=lambda: now[0])
    f.write_text("1.20 2.00 3.00 1/200 99\n")
    p.tick()  # the first tick samples
    now[0] = 3.0
    f.write_text("9.00 2.00 3.00 1/200 99\n")
    p.tick()  # < 5 s: not sampled
    assert p.summary() == dict(n=1, max=1.2, last=1.2, contaminated=False)
    now[0] = 5.5
    p.tick()
    s = p.summary()
    assert s["n"] == 2 and s["max"] == 9.0 and s["contaminated"] is True
    p.tick(force=True)
    assert p.summary()["n"] == 3
    gone = V4.LoadProbe(path=str(tmp_path / "nope"))
    gone.tick()
    assert gone.summary()["contaminated"] is False and gone.summary()["n"] == 0


def test_feed_gate_v4():
    ref = [[1, 2, 3, 4]]
    now = V4.tokens_doc([[7] * 4], 4, "chunk", 4, ref, {8: [[1, 2, 3, 4]], 4: ref}, {8: [[1, 2, 3, 5]]})
    same = json.loads(json.dumps(now))
    g = V4.feed_gate_v4(now, same, 4)
    assert g["ok"] and g["compared"] == ["mixed8", "ref", "zero4", "zero8"]
    bad = json.loads(json.dumps(now))
    bad["mixed"]["8"][0][3] = 9
    g = V4.feed_gate_v4(now, bad, 4)
    assert not g["ok"] and g["parts"]["mixed8"]["mismatches"] == [dict(user=0, first=3)] and g["parts"]["zero8"]["ok"]
    other = dict(same, prompts="deadbeef0000")
    assert "different prompt sets" in V4.feed_gate_v4(now, other, 4)["reason"]
    assert V4.feed_gate_v4(now, ref, 4)["ok"]  # a v3 file: the reference ids only
    assert not V4.feed_gate_v4(now, [[1, 2, 3, 0]], 4)["ok"]
    partial = dict(same, zero={"4": ref}, mixed={})  # only the widths both runs have are compared
    assert V4.feed_gate_v4(now, partial, 4)["compared"] == ["ref", "zero4"]
    assert V4.prompts_sha([[1, 2]]) == V4.prompts_sha([[1, 2]]) != V4.prompts_sha([[1, 3]])


def test_strict_failed():
    ok = dict(
        is_ref=False, repeat_ok=True, tokens_zero_ok=False, tokens_mixed_ok=False
    )  # the informational flags may be False
    ref = dict(ok, is_ref=True, tokens_zero_ok=True)
    assert V4.strict_failed({8: ok, 4: ref}, "chunk", False, True) == []
    assert V4.strict_failed({8: dict(ok, repeat_ok=False), 4: ref}, "chunk", False, True) == ["W=8 repeat run differs"]
    assert V4.strict_failed({8: dict(ok, repeat_ok=False), 4: ref}, "chunk", False, False) == []  # --repeat 0
    assert "reference pass" in V4.strict_failed({4: dict(ref, tokens_zero_ok=False)}, "chunk", False, True)[0]
    # serial: v2's gate (a False flag IS a failure)
    s = dict(tokens_zero_ok=True, tokens_mixed_ok=True)
    assert V4.strict_failed({8: s, 4: s}, "serial", False, False) == []
    assert V4.strict_failed({8: dict(s, tokens_mixed_ok=False)}, "serial", False, False) == [
        "W=8 mixed ids != the reference"
    ]
    assert V4.strict_failed({8: dict(s, tokens_mixed_ok=False)}, "serial", True, False) == []  # --no-mixed
    assert V4.strict_failed({8: dict(s, tokens_zero_ok=False)}, "serial", True, False) == [
        "W=8 zero-draft ids != the reference"
    ]


def cell(w, loop, **kw):
    xw = dict(zero=dict(frac=0.9, first=[3, None]), mixed=dict(frac=0.8, first=[1, 2]))
    return dict(width=w, loop_ms=loop, tokens_zero_ok=False, tokens_mixed_ok=False, repeat_ok=True, xwidth=xw, **kw)


def test_verdict_lines_chunk_passes_with_informational_disagreement():
    cells = {8: cell(8, 21.0), 4: dict(cell(4, 17.0), tokens_zero_ok=True)}
    lines = V4.verdict_lines_v4(cells, 4, "chunk", dict(total=1.0), [], [])
    text = "\n".join(lines)
    assert lines[-1] == "G1 PASS" and "zero agree 0.9 first [3, None]" in text and "repeat ids equal True" in text
    assert "NOT bit-equal by design" in lines[0]
    lines = V4.verdict_lines_v4(cells, 4, "chunk", None, [], ["W=8 repeat run differs"])
    assert "STRICT FAIL: W=8 repeat run differs" in lines and lines[-1].startswith("G1 NOT PASS")
    over = {8: cell(8, 40.0)}  # the timing bands still gate
    assert V4.verdict_lines_v4(over, 4, "chunk", None, [], [])[-1].startswith("G1 NOT PASS")
    hot = {8: cell(8, 21.0, load=dict(max=6.2, contaminated=True), grid=dict(frac=0.9, R=0.8))}
    text = "\n".join(V4.verdict_lines_v4(hot, 4, "chunk", None, [], []))
    assert "LOAD1 max 6.2 CONTAMINATED" in text and "1 ms grid frac 0.9" in text


def test_verdict_lines_serial_keep_v2_and_add_the_feed_gate():
    s = {
        8: dict(loop_ms=30.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        4: dict(loop_ms=25.0, tokens_zero_ok=True, tokens_mixed_ok=True),
    }
    lines = V4.verdict_lines_v4(s, 4, "serial", None, [], [])
    assert lines == V4.v2.verdict_lines_v2(s, 4, "serial", None, []) and lines[-1].startswith("G1 STUB: tokens PASS")
    lines = V4.verdict_lines_v4(s, 4, "serial", None, [], ["cross-feed ids differ from feed off"])
    assert "STRICT FAIL: cross-feed ids differ from feed off" in lines and "(a strict gate failed)" in lines[-1]
    bad = {**s, 8: dict(s[8], tokens_zero_ok=False)}
    assert "tokens FAIL" in V4.verdict_lines_v4(bad, 4, "serial", None, [], ["W=8 zero-draft ids != the reference"])[-1]


# ---- the cell loop against a fake model ----------------------------------------------------------------------------------------------------------------
class FakeModel:
    """Deterministic ids per (width, drafts) unless told otherwise; the replay time follows the commit table's n like the real kernel (+ 4 us per pending record per layer: 30 layers)."""

    B, ROUNDS = 4, 40

    def __init__(self, ids_of=None, flaky=False):
        self.phase_s, self.chunk, self.pins, self.table, self.flaky = {}, True, [], 1, flaky
        self.ids_of = ids_of or (lambda w, mixed: [[(w * 7 + u + i) % 50 for i in range(8)] for u in range(self.B)])
        self.committer = SimpleNamespace(
            _host=np.array([3, 1, 4, 1] + [0] * 28, dtype=np.int32), set_adv=self._set_table
        )
        self.vk = SimpleNamespace(set_adv=lambda adv: self.pins.append(("vk", adv.tolist())))
        self.n_runs = 0

    def _set_table(self, adv, live=None):
        self.table = int(adv[0]) if live is None or bool(live[0]) else 0  # an idle lane's word is 0: no pending record
        self.pins.append(("committer", adv.tolist(), None if live is None else live.tolist()))

    def generate_wide(self, prompts, new_tokens, width=None, draft_hook=None, on_round=None):
        self.n_runs += 1
        mixed = draft_hook is not None
        self.hooks = getattr(self, "hooks", {})
        if mixed:
            self.hooks[width] = draft_hook
        ids = [list(x) for x in self.ids_of(width, mixed)]
        if self.flaky and self.n_runs % 2 == 0 and not mixed:
            ids[0][5] += 1
        self.phase_s.setdefault("ids", []).extend([0.0005] * self.ROUNDS)
        rounds = [dict(pos=[0] * self.B, acc=[0] * self.B, adv=[1 + (i + u) % width for u in range(self.B)] if mixed else [1] * self.B, width=width) for i in range(self.ROUNDS)]  # fmt: skip
        for r in rounds:
            on_round and on_round(r, SimpleNamespace(wall_s=0.02))
        return SimpleNamespace(tokens=ids, rounds=rounds, prefill_s=0.5)

    def round_us(self, w, with_min=False):
        rnd = 15000.0 + 30 * 4.0 * max(self.table - 1, 0) + 100 * w
        return (rnd, 500.0, rnd - 10, 490.0) if with_min else (rnd, 500.0)

    def stage_us(self, w):
        return [300.0, 1700.0, round(self.round_us(w)[0] - 2000, 1)]


def args(**kw):
    base = dict(new_tokens=8, ablate=None, no_mixed=False)
    base.update(kw)
    return SimpleNamespace(**base)


def extra(**kw):
    base = dict(repeat=True, no_pin=False, load_max=4.5, tokens_out=None, tokens_ref=None)
    base.update(kw)
    return SimpleNamespace(**base)


def run_cells(model, gdn="chunk", ref=None, ex=None, a=None, widths=(8, 4)):
    recs = []
    ref = ref or model.ids_of(4, False)
    cells, zero, mixed = V4.run_cells(model, [[1] * 16] * 4, a or args(), ex or extra(), lambda **k: recs.append(k), ref=ref, widths=list(widths), ref_w=4, B=4, vocab=50, gdn=gdn)  # fmt: skip
    return cells, zero, mixed, recs


def test_cells_chunk_cross_width_ids_are_information_not_a_gate():
    model = FakeModel()  # W=8's ids differ from the W=4 reference (the real kernel's numerics)
    cells, zero, mixed, recs = run_cells(model)
    c8, c4 = cells[8], cells[4]
    assert c8["tokens_zero_ok"] is False and c8["xwidth"]["zero"]["frac"] < 1.0 and c8["repeat_ok"] is True
    assert c4["tokens_zero_ok"] is True and c4["is_ref"] and not c8["is_ref"] and c4["repeat_ok"] is True
    assert V4.strict_failed(cells, "chunk", False, True) == []
    assert "tokens_zero" not in c8 and "repeat" not in c8  # no giant mismatch dumps in chunk mode
    assert set(zero) == {8, 4} and set(mixed) == {8, 4} and [r["ev"] for r in recs] == ["width", "width"]
    assert c8["xwidth"]["mixed_vs_zero"]["frac"] == 1.0  # the fake emits the same ids for mixed
    assert c8["load"]["n"] >= 1 and c8["sched"]["threads"] >= 1 and c8["grid"]["n"] > 8
    assert c8["loop_rep"]["n"] > 0 and c8["loop_ms_rep"] is not None


def test_cells_chunk_oracle_drafts_follow_the_width_s_own_ids_serial_the_reference():
    for gdn, own in (("chunk", True), ("serial", False)):
        model = FakeModel()
        run_cells(model, gdn=gdn, ex=extra(repeat=False, no_pin=True))
        mine, ref = model.ids_of(8, False), model.ids_of(4, False)
        out = model.hooks[8](0, [[mine[u][0]] for u in range(4)], np.zeros((4, 7)))
        want = mine if own else ref
        assert all(int(out[u, 0]) in (want[u][1], (want[u][1] + 1) % 50) for u in range(4)), gdn


def test_cells_a_repeat_that_differs_is_a_strict_failure():
    cells, *_ = run_cells(FakeModel(flaky=True))
    assert cells[4]["repeat_ok"] is False and cells[4]["repeat"]["mismatches"][0]["first"] == 5
    bad = V4.strict_failed(cells, "chunk", False, True)
    assert "W=8 repeat run differs" in bad and "W=4 repeat run differs" in bad
    cells, *_ = run_cells(FakeModel(flaky=True), ex=extra(repeat=False))
    assert "repeat_ok" not in cells[4] and "loop_rep" not in cells[4]


def test_cells_serial_keeps_the_strict_cross_width_gate():
    cells, *_ = run_cells(FakeModel(), gdn="serial", ex=extra(repeat=False, no_pin=True))
    assert cells[8]["tokens_zero_ok"] is False and cells[8]["tokens_zero"]["mismatches"] and "repeat_ok" not in cells[8]
    assert V4.strict_failed(cells, "serial", False, False)  # W=8 differs from the reference: a failure for the stand-in
    same = FakeModel(ids_of=lambda w, mixed: [[1, 2, 3, 4, 5, 6, 7, 8]] * 4)
    cells, *_ = run_cells(same, gdn="serial", ex=extra(repeat=False, no_pin=True))
    assert V4.strict_failed(cells, "serial", False, False) == [] and "replay_pin" not in cells[8]


def test_cells_pin_the_commit_table_and_report_both_regimes():
    model = FakeModel()
    cells, *_ = run_cells(model)
    c8 = cells[8]
    assert [p[0] for p in model.pins[:6]] == ["vk", "committer"] * 3
    assert model.pins[1][2] == [False] * 4  # n0: every lane idle (word 0)
    assert model.pins[3][1] == [1] * 4 and model.pins[3][2] == [True] * 4 and model.pins[5][1] == [8] * 4
    assert c8["replay_pin"]["left"] == [3, 1, 4, 1]
    assert (
        c8["replay_round_us_left"] == 15000.0 + 800.0 and c8["replay_round_us"] == 15800.0
    )  # the table was 1 (as left by the fake)
    assert c8["replay_round_us_n0"] == 15800.0 and c8["replay_pin"]["n0"]["round_us"] == 15800.0
    assert (
        c8["replay_round_us_nW"] == 15000.0 + 120.0 * 7 + 800.0
        and c8["replay_pin"]["nW"]["stage_us"][2] > c8["stage_us"][2]
    )
    assert c8["host_ms"] == round(c8["loop_ms"] - (15800.0 + 500.0) / 1e3, 3)
    # --no-pin: v2 numbers only
    cells, *_ = run_cells(FakeModel(), ex=extra(no_pin=True))
    assert "replay_pin" not in cells[8] and cells[8]["replay_total_ms"] == round((15800.0 + 500.0) / 1e3, 3)


def test_cells_a_pin_failure_does_not_cost_the_cell():
    model = FakeModel()
    model.vk = SimpleNamespace(set_adv=lambda adv: (_ for _ in ()).throw(ValueError("advance index")))
    cells, *_ = run_cells(model)
    assert (
        "ValueError: advance index" in cells[8]["replay_pin_error"]
        and "replay_pin" not in cells[8]
        and cells[8]["replay_total_ms"] > 0
    )


def test_cells_ablate_and_no_mixed():
    cells, zero, mixed, _ = run_cells(FakeModel(), a=args(ablate="gdn"))
    assert "tokens_zero_ok" not in cells[8] and not zero and "xwidth" not in cells[8]
    cells, zero, mixed, _ = run_cells(FakeModel(), a=args(no_mixed=True))
    assert not mixed and "mixed" not in cells[8]["xwidth"] and "tokens_mixed_ok" not in cells[8]


# ---- the comparison -------------------------------------------------------------------------------------------------------------------------------------
def width_rec(w, loop, host, **kw):
    ph = dict(
        ids=0.05,
        lane_pos=0.46,
        ple_rows=host * 0.5,
        ple_taps=host * 0.2,
        stages_launch=0.01,
        accept_masks=host * 0.3,
        commit_launch=0.005,
        read_wait=17.0,
    )
    return dict(ev="width", width=w, loop_ms=loop, host_ms=host, host_phase_ms=ph, tokens_zero_ok=False, tokens_mixed_ok=False, **kw)  # fmt: skip


def write(tmp_path, name, recs):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return str(p)


def test_compare_exit_codes(tmp_path):
    strict_ok = dict(ev="strict", ok=True, failed=[])
    off = write(tmp_path, "off", [width_rec(8, 22.0, 3.0, loop_ms_rep=21.0), width_rec(4, 18.0, 1.5), strict_ok])
    dev = write(
        tmp_path,
        "dev",
        [width_rec(8, 21.0, 1.0, loop_ms_rep=20.0), width_rec(4, 17.0, 0.5), strict_ok, dict(ev="feed_gate", ok=True)],
    )
    res = V4.compare(dict(off=off, dev=dev))
    text = "\n".join(res["lines"])
    assert (
        res["rc"] == 0
        and "dev vs off: host-phase gain per width (ms)" in text
        and "best of the two runs" in text
        and "SLOWER" not in text
    )
    # informational token flags (False in chunk cells) do not fail a feed that has a strict event; a failed strict event does
    bad = write(
        tmp_path,
        "bad",
        [
            width_rec(8, 21.0, 1.0),
            strict_ok,
            dict(ev="strict", ok=False, failed=["cross-feed ids differ from feed off"]),
        ],
    )
    res = V4.compare(dict(off=off, dev=bad))
    assert res["rc"] == 4 and "STRICT GATE FAILED (cross-feed ids differ from feed off)" in "\n".join(res["lines"])
    # v3 files (no strict event): the old rule
    legacy = write(tmp_path, "legacy", [width_rec(8, 21.0, 1.0)])
    assert V4.compare(dict(off=off, dev=legacy))["rc"] == 4
    # slower: judged on the host phases, not on the (quantized) loop wall
    slow = write(tmp_path, "slow", [width_rec(8, 20.0, 3.5), strict_ok])
    assert V4.compare(dict(off=off, host=slow))["rc"] == 1
    quiet = write(tmp_path, "quiet", [width_rec(8, 23.9, 3.05), strict_ok])
    assert V4.compare(dict(off=off, host=quiet))["rc"] == 0
    # contaminated final cell: rc 5 only when nothing else is wrong; the rerun's record is the one that counts
    hot1 = dict(ev="contamination", cell="feed_off", max_load1=7.1, limit=4.5, contaminated=True, rerun=False)
    hot2 = dict(hot1, max_load1=2.0, contaminated=False, rerun=True)
    off_hot = write(tmp_path, "off_hot", [width_rec(8, 22.0, 3.0), strict_ok, hot1])
    res = V4.compare(dict(off=off_hot, dev=dev))
    assert (
        res["rc"] == 5
        and res["contaminated"] == ["off"]
        and "TIMING CONTAMINATED (load1 max 7.1 > 4.5, no rerun)" in "\n".join(res["lines"])
    )
    off_rerun = write(tmp_path, "off_rerun", [width_rec(8, 22.0, 3.0), strict_ok, hot1, hot2])
    assert V4.compare(dict(off=off_rerun, dev=dev))["rc"] == 0
    assert V4.compare(dict(off=off_hot, dev=bad))["rc"] == 4


def test_ab_compare_table_and_exit_codes(tmp_path, capsys):
    ok = dict(ev="strict", ok=True, failed=[])
    sc = dict(
        threads=36,
        delay_ms=6000.0,
        nonvol=2_000_000,
        by_cpus={"0-3": dict(n=10, delay_ms=1000.0), "1": dict(n=4, delay_ms=5000.0)},
    )
    base = write(
        tmp_path,
        "base",
        [
            width_rec(8, 22.0, 3.0, loop_ms_rep=21.0, sched=sc, grid=dict(frac=0.8), load=dict(max=3.0)),
            width_rec(4, 18.0, 1.5),
            ok,
        ],
    )
    pt = write(
        tmp_path,
        "pt",
        [
            width_rec(
                8,
                20.0,
                2.0,
                loop_ms_rep=19.0,
                sched=dict(sc, delay_ms=900.0, by_cpus={"0-3": dict(n=10, delay_ms=900.0)}),
            ),
            width_rec(4, 17.0, 1.0),
            ok,
        ],
    )
    res = V4.ab_compare([("base", base), ("pt", pt), ("base2", base)])
    text = "\n".join(res["lines"])
    assert res["rc"] == 0 and "base2" in text
    row = lambda lab, w: next(ln for ln in res["lines"] if ln.startswith(lab) and ln.split()[1] == str(w))  # noqa: E731
    assert (
        row("base ", 8).split()[4] == "21.500" and row("base ", 8).split()[5] == "+0.000"
    )  # mean of the two runs; the baseline's d is 0
    assert row("pt ", 8).split()[4] == "19.500" and row("pt ", 8).split()[5] == "-2.000"
    assert (
        float(row("base ", 8).split()[11]) == 5000.0 and float(row("pt ", 8).split()[11]) == 0.0
    )  # pinned-worker delay
    bad = write(
        tmp_path,
        "bad",
        [
            width_rec(8, 20.0, 2.0),
            dict(ev="strict", ok=False, failed=["cross-feed ids differ from feed off"]),
            dict(ev="contamination", max_load1=5.0, limit=4.5, contaminated=True),
        ],
    )
    res = V4.ab_compare([("base", base), ("bad", bad)])
    assert (
        res["rc"] == 4 and "STRICT GATE FAILED" in "\n".join(res["lines"]) and "CONTAMINATED" in "\n".join(res["lines"])
    )
    assert V4.main(["--ab-compare", f"base={base}", f"pt={pt}"]) == 0 and "loop_ms" in capsys.readouterr().out


def test_main_dispatch_and_flags(tmp_path, capsys, monkeypatch):
    off = write(
        tmp_path, "off", [width_rec(8, 22.0, 3.0), width_rec(4, 18.0, 1.5), dict(ev="strict", ok=True, failed=[])]
    )
    assert V4.main(["--feed-compare", f"off={off}", "--target-ms", "9", "--target-slope", "9"]) == 0
    assert '"ev": "feed_compare"' in capsys.readouterr().out
    monkeypatch.setenv("QWEN4_WIDE_GDN", "chunk")
    argv, ex = V4.parse_extra(["--users", "4", "--tokens-ref", "r.json", "--no-pin", "--load-max", "6", "--out", "x"])
    assert (
        argv == ["--users", "4", "--out", "x"]
        and ex.tokens_ref == "r.json"
        and ex.no_pin
        and ex.load_max == 6.0
        and ex.repeat is True
    )
    monkeypatch.setenv("QWEN4_WIDE_GDN", "serial")
    assert V4.parse_extra([])[1].repeat is False and V4.parse_extra(["--repeat", "1"])[1].repeat is True
    monkeypatch.setenv("QWEN4_WIDE_GDN", "chunk")
    assert V4.parse_extra(["--repeat", "0"])[1].repeat is False and V4.parse_extra([])[1].load_max == V4.LOAD_MAX
