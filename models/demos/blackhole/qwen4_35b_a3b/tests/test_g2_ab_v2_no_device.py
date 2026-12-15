# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-740 follow-up): ``g2_ab_run_v2.py`` = v1's stub / replay / probe loop + the GAP in the stub hook (an idle device for ``--gap-ms`` before the verify launches) and its report (the idle terms, the components of
the offset), on the host: the wait is exact and does not touch the device, the gapped hook still returns v1's drafts, the real-drafter mode refuses a gap, the attribution partitions (run A - G1), and the v2 window / queue
scripts parse and carry the new cells.  The loop tests import ``g2_run.py`` of the K-E line (skipped when it is not there)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.test_g2_ab_v1_no_device import g2dir, needs_g2, probe_for, rounds_for
from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, prompts_of

WIDE = Path(__file__).parent / "perf" / "wide"


def _load(name, path):
    sys.path.insert(0, str(path.parent))  # v2 imports v1 of the same directory
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = _load("g2_ab_run_v2_t", WIDE / "g2_ab_run_v2.py")
V1 = v2.V1


# ---- the wait -------------------------------------------------------------------------------------------------------------------------------------------------
def test_wait_ms_waits_at_least_the_gap_and_a_busy_wait_never_sleeps():
    slept = []
    got = v2.wait_ms(2.0, False, sleep=slept.append)
    assert got >= 2.0 and slept == [
        0.002
    ]  # the sleep call is asked for exactly the gap; the rest is finished by the clock
    slept.clear()
    got = v2.wait_ms(1.5, True, sleep=slept.append)
    assert got >= 1.5 and slept == []  # --gap-spin: the host core stays busy, no sleep call
    assert v2.wait_ms(0.0, False, sleep=lambda s: None) < 1.0


def test_wait_ms_finishes_the_bit_a_short_sleep_left():
    t = iter(
        [0.0, 0.0, 0.0006, 0.0021, 0.0021]
    )  # sleep(2 ms) returned "early" (clock 0.6 ms): the loop runs until 2 ms

    def clock():
        return next(t)

    got = v2.wait_ms(2.0, False, clock=clock, sleep=lambda s: None)
    assert got == pytest.approx(2.1)


# ---- the loop on the fake device ------------------------------------------------------------------------------------------------------------------------------
def gapped(mode, tmp_path, gap=1.0, spin=False, **kw):
    waited = []

    def waiter(ms, sp):
        waited.append((ms, sp))
        return ms

    G2 = _load("g2_run_t2", g2dir / "g2_run.py")
    base = V1.probe_loop_class(G2, mode, kw.get("tables"), kw.get("index"), str(tmp_path / "p.jsonl"), sched=None)
    cls = v2.gap_loop_class(base, gap, spin, waiter=waiter)
    m = make_model(4, 8)
    m.taps = type("T", (), {"slots": ["s"] * 5})()
    m.phase_s = {}
    return m, cls(m, V1.StubDrafter(), 7, 4, ring="prefill").install(), waited


@needs_g2
def test_a_gapped_zero_stub_waits_once_per_hook_call_and_changes_nothing_else(tmp_path):
    m, loop, waited = gapped("zero", tmp_path, gap=1.25, spin=True)
    prompts = prompts_of(4, 19, seed=1)
    res = m.generate_wide(prompts, 24, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, 24) for p in prompts]  # the zero-draft loop, as v1
    assert all(r["adv"] == [1] * 4 for r in res.rounds)
    assert waited and all(w == (1.25, True) for w in waited) and len(waited) == loop.hook_calls
    assert loop.gap_total_ms == pytest.approx(1.25 * len(waited))
    loop.uninstall()


@needs_g2
def test_a_gapped_replay_keeps_the_replay_drafts(tmp_path):
    B, P, n = 4, 19, 40
    prompts = prompts_of(B, P, seed=3)
    rng = np.random.default_rng(0)
    acc_tab = [[int(x) for x in rng.integers(0, 8, B)] for _ in range(60)]
    ids = {4 * 2 + u: greedy(prompts[u], n + 24) for u in range(B)}
    index = {tuple(p): 4 * 2 + u for u, p in enumerate(prompts)}
    m, loop, waited = gapped("replay", tmp_path, tables=(ids, {2: acc_tab}), index=index)
    res = m.generate_wide(prompts, n, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, n) for p in prompts] and waited
    for r, want in zip(res.rounds[:-1], acc_tab):
        assert r["acc"] == want  # the gap does not disturb the accept pattern
    loop.uninstall()


@needs_g2
def test_the_real_drafter_mode_refuses_a_gap(tmp_path, expect_error):
    G2 = _load("g2_run_t3", g2dir / "g2_run.py")
    base = V1.probe_loop_class(G2, "none", None, None, None, sched=None)
    cls = v2.gap_loop_class(base, 5.1)
    m = make_model(4, 8)
    m.taps = type("T", (), {"slots": ["s"] * 5})()
    m.phase_s = {}
    with expect_error(SystemExit, match="goes with --stub zero"):
        cls(m, V1.StubDrafter(), 7, 4, ring="prefill")


# ---- the report -----------------------------------------------------------------------------------------------------------------------------------------------
def cells_for(**bases):
    return {k: V1.cell_stats(rounds_for(b, q0=1), []) for k, b in bases.items()}


def test_attribution_partitions_the_offset_into_harness_depth_gap_and_drafter_activity():
    cells = cells_for(stub_short=16.1, idle_short=18.0, real_short=18.4, stub_long=16.4, idle_long=18.3)
    att = v2.attribute2(cells, 16.058, 18.60)
    t, c = att["terms"], att["components"]
    assert t["idle gap, short depth: idle_short - stub_short"] == pytest.approx(1.9)
    assert t["  the drafter's own activity beyond the idle gap, short depth: real_short - idle_short"] == pytest.approx(
        0.4
    )
    assert t["idle gap, long depth: idle_long - stub_long"] == pytest.approx(1.9)
    assert t["  the drafter's own activity beyond the idle gap, long depth: main - idle_long"] == pytest.approx(0.3)
    assert c["harness (stub, G1 depth) - G1"] == pytest.approx(0.042)
    assert c["depth + real text + accept pattern"] == pytest.approx(0.3)
    assert c["idle gap (long)"] == pytest.approx(1.9) and c["the drafter's own activity (long)"] == pytest.approx(0.3)
    assert sum(c.values()) == pytest.approx(att["offset"])  # the components add up to (run A - G1)
    txt = v2.render2(cells, att)
    assert "LARGEST COMPONENT: idle gap (long)" in txt and "COMPONENTS" in txt


def test_attribution_falls_back_to_the_short_cells_without_the_long_ones():
    cells = cells_for(stub_short=16.1, idle_short=16.2, real_short=18.5)
    att = v2.attribute2(cells, 16.058, None)
    c = att["components"]
    assert c["idle gap (short)"] == pytest.approx(0.1) and c["the drafter's own activity (short)"] == pytest.approx(2.3)
    assert "LARGEST COMPONENT: the drafter's own activity (short)" in v2.render2(cells, att)
    assert att["offset"] is None and v2.attribute2({}, 16.0, None)["components"] == {}


def test_spin_vs_sleep_is_a_term_of_its_own_and_not_a_component():
    cells = cells_for(stub_short=16.1, idle_short=18.0, spin_short=17.2)
    att = v2.attribute2(cells, 16.058, None)
    assert att["terms"]["  host-busy gap vs sleeping gap: spin_short - idle_short"] == pytest.approx(-0.8)
    assert not any("spin" in k for k in att["components"])


def test_report_reads_the_g2ab2_files_and_the_run_a_rounds_of_the_same_quartets(tmp_path):
    for lab, base in (("stub_short", 16.1), ("idle_short", 18.0), ("stub_long", 16.5), ("idle_long", 18.4)):
        r = rounds_for(base, q0=1)
        (tmp_path / f"g2ab2_S_{lab}_rounds.jsonl").write_text("\n".join(json.dumps(x) for x in r))
        (tmp_path / f"g2ab2_S_{lab}_probe.jsonl").write_text("\n".join(json.dumps(x) for x in probe_for(r, 15.2)))
    (tmp_path / "g2ab1_S_stub_short_rounds.jsonl").write_text("garbage not read")  # v1 files are ignored
    main = tmp_path / "main_rounds.jsonl"
    main.write_text("\n".join(json.dumps(x) for x in rounds_for(18.6, q0=1) + rounds_for(25.0, n_batches=1, q0=9)))
    g1 = tmp_path / "g1.jsonl"
    g1.write_text(json.dumps(dict(ev="width", width=8, launch_read=dict(median=16.0))) + "\n")
    cells, att = v2.report(str(tmp_path), "S", g1_path=str(g1), main_path=str(main))
    assert set(cells) == {"stub_short", "idle_short", "stub_long", "idle_long"}
    assert att["main_same_quartets"] == pytest.approx(18.6)
    assert att["components"]["idle gap (long)"] == pytest.approx(1.9)
    assert att["components"]["the drafter's own activity (long)"] == pytest.approx(0.2)
    out = subprocess.run(
        [
            "python3",
            str(WIDE / "g2_ab_run_v2.py"),
            "report",
            "--dir",
            str(tmp_path),
            "--stamp",
            "S",
            "--g1",
            str(g1),
            "--main-rounds",
            str(main),
            "--json",
            str(tmp_path / "r.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and "LARGEST COMPONENT: idle gap (long)" in out.stdout, out.stdout + out.stderr
    assert json.loads((tmp_path / "r.json").read_text())["attribution"]["components"]
    med = subprocess.run(
        ["python3", str(WIDE / "g2_ab_run_v2.py"), "median", str(tmp_path / "g2ab2_S_stub_short_rounds.jsonl")],
        capture_output=True,
        text=True,
    )
    assert med.stdout.strip() == "16.1"  # median / selfcheck are v1's


def test_the_reference_run_is_the_clean_traced_run_a():
    assert v2.MAIN_ROUNDS.endswith("g2v4_1215_1905Z_main_rounds.jsonl") and v2.MAIN_IDS.endswith(
        "g2v4_1215_1905Z_ids.json"
    )
    assert v2.GAP_MS_DEFAULT == pytest.approx(5.1)


# ---- the window + queue scripts --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["g2_ab_v2.sh", "queue_g2ab_v2.sh"])
def test_scripts_are_executable_and_parse(name):
    p = WIDE / name
    assert p.stat().st_mode & 0o111
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0


def test_v1_scripts_are_untouched_by_v2():
    v1 = (WIDE / "g2_ab_v1.sh").read_text()
    assert "g2_ab_run_v1.py" in v1 and "g2ab1" in v1 and "idle_short" not in v1  # handed over: frozen


def test_window_v2_cells_claim_gates_and_the_plan_env():
    s = (WIDE / "g2_ab_v2.sh").read_text()
    for cell in ("stub_short", "idle_short", "spin_short", "real_short", "stub_long", "idle_long", "stub_g1cfg"):
        assert f"{cell})" in s
    for needle in (
        "TASK=kh-g2ab2",
        "QWEN4_WIDE_PLE_BATCH=1",
        "QWEN4_WIDE_COMMIT_BATCH=1",
        "QWEN4_DFL_TAPS=1",
        "QWEN4_WIDE_FEED=dev",
        "QWEN4_V2_READ0=$READ0",
        "--stub replay --gap-ms $GAP_MS",
        "--stub zero --gap-ms $GAP_MS --gap-spin",
        "--stub none --trace-draft",  # the real cell is the production shape: the TRACED mesh drafter
        "--trace-mb $TRACE_MB",
        "TRACE_MB=${TRACE_MB:-1024}",
        "g2v4_1215_1905Z_ids.json",
        "g2v4_1215_1905Z_main_rounds.jsonl",
        "g2ab2_",
        "exit 3",
        "selfcheck",
        "report --dir",
    ):
        assert needle in s, needle
    assert "g2ab1" not in s and "g2_ab_run_v1" not in s  # no v1 state is written or read by name
    assert (
        "RUNNER=$HERE/g2_ab_run_v2.py" in s
        and "CELLS=${CELLS:-stub_short idle_short real_short stub_long idle_long}" in s
    )
    q = (WIDE / "queue_g2ab_v2.sh").read_text()
    assert "[ $rc = 3 ] || exit $rc" in q and "MAXWAIT" in q and "g2_ab_v2.sh" in q and "g2ab1" not in q
