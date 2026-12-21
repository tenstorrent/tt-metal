# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F340 (owner 2026-12-05: "There needs to be a probe before doing long accuracy runs and full perf ladders"): a perf
pick's probe record (core/probe.py) decides what follows its agent. No record: its gate --check and the A/B refuse;
no_gain: reverted, REJECTED, evidence kept, no A/B; pays: the A/B as before. Other tasks are not touched. CPU only."""

import json
import os

import pytest

from models.demos.common.bringup import watch as W
from models.demos.common.bringup.core import probe, stamps
from models.demos.common.bringup.core.gate import run_gate
from models.demos.common.bringup.orchestrator import DONE, HUMAN
from models.demos.common.bringup.selftest.conftest import record_cmd
from models.demos.common.bringup.selftest.test_perf_ab import CHANGE, mk, pick  # noqa: F401 (mk: the fixture)

PROBE_TEST = "tests/perf/test_p1_probe.py"
NO_GAIN = {
    "verdict": "no_gain",
    "evidence": "the changed op is slower at every shape (+0.1 ms a call at 128)",
    "op": [{"case": "op 128", "off_ms": 1.0, "on_ms": 1.1}],
    "model": [],
    "tests": [PROBE_TEST],
}


def after():
    return {"id": "X.3", "title": "final", "step": "perf", "deps": ["P.1"], "gate": {"cmd": record_cmd(n=1)}}


def change(probe_rec="default", **more):
    act = {"write": dict(CHANGE["P.1.perf.1.md"]["write"], **more)}
    if probe_rec != "default":
        act["probe"] = probe_rec
    return {"P.1.perf.1.md": act}


def cli(o, *args):
    return probe.main(["write", "--task", "P.1", "--spec", str(o.spec.path), *args])


def test_without_a_probe_the_ab_and_the_gate_check_are_refused(mk):
    o = mk([pick()], change(probe_rec=None))
    assert o.run() == HUMAN, mk.lines
    assert mk.calls == []  # no A/B side ran
    st = o.led.state()["P.1"]
    assert "no probe record" in st["waiting"] and "probe first" in st["waiting"] and probe.CLI in st["waiting"]
    assert st["ab_pending"] and "ab" not in st  # the agent's work is kept for the A/B once a probe pays
    res = run_gate(o.spec, o.led, "P.1", check=True)
    assert res.verdict == "REFUSED" and "probe first" in res.summary(), res.summary()
    assert res.exit_code == 1 and "last_run" not in o.led.state()["P.1"]  # nothing ran, nothing recorded


def test_a_probe_written_afterwards_lets_the_ab_run_without_a_new_agent(mk):
    o = mk([pick()], change(probe_rec=None))
    assert o.run() == HUMAN
    rc = cli(o, "--verdict", "pays", "--evidence", "faster", "--op", "op 128", "2.0", "1.5")
    assert rc == 1 and not probe.path(o.led, "P.1").exists()
    rc = cli(o, "--verdict", "pays", "--evidence", "faster", "--op", "op 128", "2.0", "1.5",
             "--cell", "last", "300", "250", "100", "90")  # fmt: skip
    assert rc == 0
    assert o.run() == HUMAN, mk.lines
    assert mk.calls and "apply P.1 or not" in o.led.state()["P.1"]["waiting"]
    assert mk.agents() == ["P.1.perf.1.md bringup-engineer"]  # measured, no new agent attempt
    assert run_gate(o.spec, o.led, "P.1", check=True).verdict != "REFUSED"


def test_a_probe_that_pays_runs_the_normal_flow(mk):
    o = mk([pick()], CHANGE)  # the mock perf agent probes (pays) as the rules say
    assert o.run() == HUMAN, mk.lines
    assert json.loads(probe.path(o.led, "P.1").read_text())["verdict"] == "pays"
    brief = (o.run_dir / "briefs" / "P.1.perf.1.md").read_text()
    assert "Probe first (owner rule 2026-12-05" in brief and f"{probe.CLI} write --task P.1 --spec" in brief
    assert "results/probes/P.1.json" in brief
    assert mk.calls and "apply P.1 or not" in o.led.state()["P.1"]["waiting"]
    assert not any("NO GAIN" in x for x in mk.lines)


def test_no_gain_at_probe_reverts_the_change_keeps_the_evidence_and_runs_no_ab(mk, sandbox):
    o = mk([pick(), after()], CHANGE)
    report = os.path.relpath(o.led.results_dir / "P.1_report.md", sandbox.repo)
    crumbs = os.path.relpath(o.spec.bringup_dir / "BREADCRUMBS.md", sandbox.repo)
    o = mk(
        [pick(paths=["src", "tests", report]), after()],
        change(NO_GAIN, **{PROBE_TEST: "def test_probe():\n    pass\n", report: "# P.1\n", crumbs: "P.1: slower\n"}),
    )
    assert o.run() == DONE, mk.lines
    assert mk.calls == []  # no A/B, no gate run of P.1
    st = o.led.state()["P.1"]
    assert st["status"] == "REJECTED" and st["reason"][0].startswith("no gain at probe: the changed op is slower")
    assert "ab" not in st and st.get("ab_pending") is None and "last_run" not in st
    assert o.led.status("X.3") == "PASS"  # REJECTED is done: the dependents run
    assert (sandbox.repo / "src/impl.txt").read_text() == "hifi4\n" and not (sandbox.repo / "src/new_path.py").exists()
    committed = set(sandbox.git("show", "--name-only", "--format=", "HEAD~1").split())
    subject = sandbox.git("log", "-1", "--skip=1", "--format=%s")
    assert subject == "[toy][P.1] experts at HiFi2 (rejected: no gain at probe)", subject
    rec = os.path.relpath(probe.path(o.led, "P.1"), sandbox.repo)
    for kept in (PROBE_TEST, report, rec, crumbs):
        assert (sandbox.repo / kept).exists() and kept in committed, (kept, committed)
    assert "src/new_path.py" not in committed
    line = next(x for x in mk.lines if "NO GAIN AT PROBE" in x)
    assert line.startswith("  [P.1] NO GAIN AT PROBE: the changed op is slower") and W.events([line]) == [line]


def test_is1_resolution_a_no_gain_record_written_after_the_agent_ends_the_pick(mk, sandbox):
    """DeepSeek-V4.1 IS.1: the agent wrote its report (no gain) but no probe record; the orchestrator stopped before the
    A/B (ab_pending). The overseer writes the record from the report's numbers; resume ends the pick at the probe."""
    o = mk(
        [pick(paths=["src", "tests"]), after()], change(probe_rec=None, **{PROBE_TEST: "def test_probe():\n    pass\n"})
    )
    assert o.run() == HUMAN and mk.calls == []
    o.led.update("P.1", status="RUNNING")
    assert cli(o, "--verdict", "no_gain", "--evidence", "slower at every shape", "--op", "single 131072", "1.13",
               "1.26", "--op", "single 1024000", "8.81", "10.81", "--test", PROBE_TEST) == 0  # fmt: skip
    assert o.run() == DONE, mk.lines
    assert mk.calls == [] and mk.agents() == ["P.1.perf.1.md bringup-engineer"]
    assert o.led.status("P.1") == "REJECTED" and (sandbox.repo / PROBE_TEST).exists()
    assert (sandbox.repo / "src/impl.txt").read_text() == "hifi4\n"


def test_an_earlier_attempts_probe_does_not_hold_for_the_next(mk):
    o = mk([pick()], change(probe_rec=None))
    o.led.update("P.1", attempt=1)
    probe.write(o.spec, o.led, o.led.task("P.1"), "no_gain", NO_GAIN["evidence"], ops=NO_GAIN["op"])
    assert probe.current(o.spec, o.led, o.led.task("P.1"))[0] is not None
    o.led.update("P.1", attempt=2)
    rec, why = probe.current(o.spec, o.led, o.led.task("P.1"))
    assert rec is None and "attempt 1, not the current attempt 2" in why
    o.led.update("P.1", attempt=1)
    assert o.run() == HUMAN, mk.lines  # attempt 2 starts: attempt 1's record is set aside, never read as this one's
    assert (probe.path(o.led, "P.1").parent / "P.1.attempt1.json").exists() and not probe.path(o.led, "P.1").exists()
    assert "no probe record" in o.led.state()["P.1"]["waiting"] and mk.calls == []


def test_a_new_brief_voids_the_probe(mk):
    o = mk([pick()], CHANGE)
    assert o.run() == HUMAN
    t = o.led.task("P.1")
    assert probe.current(o.spec, o.led, t)[0] is not None
    t2 = dict(t, brief={"details": "something else"})
    assert "earlier brief or switch" in probe.current(o.spec, o.led, t2)[1]
    assert probe.pick_key(t) == o.ab_key(t)  # the A/B report's key, unchanged by the move to core/probe


def test_the_record_format_is_checked(mk):
    o = mk([pick()], CHANGE)
    t = o.led.task("P.1")
    slower = [probe.model_cell("last", 300, 310, 100, 101)]
    with pytest.raises(ValueError, match="that is no_gain"):
        probe.write(o.spec, o.led, t, "pays", "x", [probe.op_row("op", 1, 0.9)], slower)
    with pytest.raises(ValueError, match="evidence"):
        probe.write(o.spec, o.led, t, "no_gain", " ", [probe.op_row("op", 1, 1.1)])
    with pytest.raises(ValueError, match="no such file"):
        probe.write(o.spec, o.led, t, "no_gain", "x", [probe.op_row("op", 1, 1.1)], tests=["tests/perf/none.py"])
    with pytest.raises(ValueError, match="--why and --by"):
        probe.write(o.spec, o.led, t, "waived", "a merge", [probe.op_row("op", 1, 1.1)])
    with pytest.raises(ValueError, match="> 0"):
        probe.op_row("op", "-", 1.0) and probe.write(o.spec, o.led, t, "no_gain", "x", [probe.op_row("op", 0, 1)])
    assert not probe.path(o.led, "P.1").exists()
    p = probe.write(o.spec, o.led, t, "waived", "a merge", why="no switch: a branch merge", by="overseer")
    assert json.loads(p.read_text())["verdict"] == "waived"
    assert probe.refusal(o.spec, o.led, t) is None  # an owner's / overseer's waiver lets the long runs start


def test_tasks_that_are_not_perf_picks_are_not_asked_for_a_probe(sandbox):
    gate = {"cmd": record_cmd(x=1), "metrics": {"x": "== 1"}}
    led = sandbox.tasks(
        {"id": "A.1", "title": "an implement step", "deps": [], "gate": gate},
        {"id": "PS.1", "title": "design", "step": "perf", "role": "perf", "device": False, "deps": [], "gate": gate},
        {
            "id": "WA.2",
            "title": "op probe",
            "step": "perf",
            "role": "perf",
            "ab_mode": "none",
            "deps": [],
            "gate": gate,
        },
    )
    for tid in ("A.1", "PS.1", "WA.2"):
        assert probe.refusal(sandbox.spec, led, led.task(tid)) is None
        res = run_gate(sandbox.spec, led, tid, check=True)
        assert res.verdict == "PASS", res.summary()


def test_the_probe_module_measures_nothing():
    """The stamps: core/probe.py is NO_MEASURE (it writes and judges records), so adding it re-runs no passed unit."""
    assert stamps._SKIP.match("models/demos/common/bringup/core/probe.py")
    assert W.PATTERN.search("  [IS.1] NO GAIN AT PROBE: slower at every shape")


def test_a_no_gain_probe_ends_an_ab_mode_none_perf_task_before_its_gate(mk, sandbox):
    """F365 (DeepSeek-V4.1 IX.6, 2026-12-16): a perf-step task with `ab_mode: none` (gated, not A/B'd) whose agent
    wrote a no_gain probe record went into its full gate (~35 device-minutes on the 8x4) and would have committed the
    change on a pass. The probe ends it as for a pick: reverted, REJECTED, no gate run."""
    o = mk(
        [pick(paths=["src", "tests"], ab_mode="none"), after()],
        change(NO_GAIN, **{PROBE_TEST: "def test_probe():\n    pass\n"}),
    )
    assert o.run() == DONE, mk.lines
    assert mk.calls == []  # no gate run of P.1
    assert o.led.status("P.1") == "REJECTED" and o.led.status("X.3") == "PASS"
    assert (sandbox.repo / "src/impl.txt").read_text() == "hifi4\n" and not (sandbox.repo / "src/new_path.py").exists()
    assert any("NO GAIN AT PROBE" in x for x in mk.lines)


def test_owner_held_no_gain_waits_with_the_change_kept(mk, sandbox):
    """F368 (owner 2026-12-21, DeepSeek-V4.1 KC.1): `probe_no_gain: owner` holds a no_gain probe for the owner: no
    revert, no REJECTED, no A/B, no gate; the task waits with the numbers and the change stays in the tree."""
    o = mk(
        [pick(paths=["src", "tests"], probe_no_gain="owner"), after()],
        change(NO_GAIN, **{PROBE_TEST: "def test_probe():\n    pass\n"}),
    )
    assert o.run() == HUMAN, mk.lines
    assert mk.calls == []  # no A/B, no gate run of P.1
    st = o.led.state()["P.1"]
    assert st["status"] != "REJECTED" and "held for the owner" in st["waiting"], st
    assert (sandbox.repo / "src/impl.txt").read_text() != "hifi4\n"  # the change is kept
    assert o.led.status("X.3") != "PASS"  # nothing after it runs
    assert not any("NO GAIN AT PROBE" in x for x in mk.lines)


def test_dropping_an_ab_position_keeps_the_probe(mk):
    """F372 (DeepSeek-V4.1 KC.1): the probe is about the change; the orchestrator's measuring positions are not part of
    it. Dropping ab_positions kept the brief and switch but voided a probe that pays, and the A/B refused to start."""
    o = mk([pick(ab_positions=[51200, 512000]), after()], CHANGE)
    t = o.led.task("P.1")
    probe.write(
        o.spec,
        o.led,
        t,
        "pays",
        "faster at every shape",
        [probe.op_row("op 128", 1.1, 1.0)],
        cells=[probe.model_cell("4x2k|1024000", 101.0, 100.0, 99.0, 98.0)],
    )
    t2 = dict(t)
    t2.pop("ab_positions")
    rec, why = probe.current(o.spec, o.led, t2)
    assert rec is not None and rec["verdict"] == "pays", why
    t3 = dict(t2, brief={"details": "another change"})
    assert probe.current(o.spec, o.led, t3)[0] is None  # a new brief still voids it
