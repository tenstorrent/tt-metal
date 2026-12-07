# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F57: perf picks. The agent makes the change; the orchestrator runs the A/B report (change off and on: since F330 the
timing items only, profiles, positions and executed-layer performance tests) with a fake command runner, then waits for
the owner, whose decision it applies.
And the profile guard: a perf pick whose frozen test failed in this attempt is never profiled. CPU only, no device."""

import json
import os
import re
import shlex
import sys
from pathlib import Path

import pytest

from models.demos.common.bringup.core import batch as B
from models.demos.common.bringup.core import metrics as M
from models.demos.common.bringup.orchestrator import DONE, HUMAN, Orchestrator, decide
from models.demos.common.bringup.selftest.conftest import record_cmd
from models.demos.common.bringup.testing import accuracy_guard

MOCK = f"{sys.executable} -m models.demos.common.bringup.selftest.mock_agent"
LADDER = "models/demos/common/bringup/tests/test_ladder.py"
PROFILE = "models/demos/common/bringup/tests/test_profile.py"
GATE = (
    "scripts/run_safe_pytest.sh --run-all tests/test_c_x.py && BRINGUP_RUNG=last scripts/run_safe_pytest.sh "
    f"--no-precompile --run-all {LADDER} && TT_METAL_DEVICE_PROFILER=1 BRINGUP_PROFILE_OPS=1 "
    f"scripts/run_safe_pytest.sh --run-all --no-precompile {PROFILE}"
)
POSITIONS = "models/demos/common/bringup/tests/test_positions.py"
R_POS = f"scripts/run_safe_pytest.sh --no-precompile --run-all {POSITIONS}"
# F330: a gate whose every unit is a timing item, so an A/B side covers the whole gate and F105 may reuse it
TIMING_GATE = f"TT_METAL_DEVICE_PROFILER=1 scripts/run_safe_pytest.sh --run-all --no-precompile {PROFILE}"
LADDER_SPEC = [
    {"name": "s64", "seq": 64, "chunk": 32},
    {"name": "last", "seq": 128, "chunk": 32, "golden": "full", "prefix_from_golden": True},
    {"name": "full", "seq": 128, "chunk": 32},
]


def pick(**kw):
    t = {
        "id": "P.1",
        "title": "experts at HiFi2",
        "step": "perf",
        "role": "perf",
        "deps": [],
        "paths": ["src"],
        "brief": {"details": "run the experts at HiFi2"},
        "ab": {"env": {"TOY_FIDELITY": "hifi4"}, "change": {"TOY_FIDELITY": "hifi2"}},
        "gate": {"cmd": GATE, "metrics": {"device_ms_experts": "< 10"}},  # F138: accuracy only `limit` (tests below)
        "ab_mode": "full",  # F122: these tests cover the full A/B; the quick one has its own
        "ab_off": "measure",  # F345: these tests cover the on / off report; the reused off side has its own
    }
    t.update(kw)
    return t


QUICK_LIMITS = {}


def fake_runner(calls, on_of=None):
    """Stands in for the device: the change (no TOY_FIDELITY) fails the component check and runs faster. A batch
    process (F259: an A/B side's shareable runs in one process, core/batch.py) runs its plan's entries as the single
    runs they replace, each into its own results dir and log, and leaves the plan's results file as the real one does.
    ``on_of(env)``: which side a run measures (default: the TOY_FIDELITY switch)."""
    on_of = on_of or (lambda env: env.get("TOY_FIDELITY", "hifi2") == "hifi2")

    def one(cmd, env, log, append=False):
        on = on_of(env)
        out = Path(env[M.RESULTS_ENV])
        calls.append(
            {"cmd": cmd, "on": on, "dir": out, "rung": env.get("BRINGUP_RUNG"), "ab": env.get("BRINGUP_AB"), "env": env}
        )
        rec = {}
        text = ""
        pos = re.search(r"\bBRINGUP_POS=(\d+)", cmd)
        if pos:  # F230: one chunk at a position, metrics named _p<pos> as testing/profile.py does
            rec = {"device_ms_total": 90.0 if on else 100.0, "device_ms_experts": 8.0 if on else 12.0}
            rec.update(chunk_wall_ms=250.0 if on else 300.0, host_launch_ms=150.0 if on else 180.0)
            rec = {f"{k}_p{pos.group(1)}": v for k, v in rec.items()}
        elif "test_positions.py" in cmd:  # an executed-layer performance test: an A/B item on both sides (F285)
            rec = {"steady_wall_ms_p64": 93.0 if on else 108.0}
        elif "test_ladder.py" in cmd:
            rec = {"pcc_layer_L00": 0.999, "pcc_layer_L01": 0.990 if on else 0.995, "pcc_final_hidden": 0.99}
            rec.update(pcc_logits_tail=0.998, top1_match=1.0, top5_overlap=0.95 if on else 1.0)
        elif "BRINGUP_QUICK=1" in cmd:  # F122: one process a side
            rec = {"pcc_layer_L00": 0.999, "pcc_layer_L01": 0.990 if on else 0.995, "pcc_chunk_out": 0.99}
            rec.update(chunk_wall_ms=250.0 if on else 840.0, chunk_wall_ms_spread=4.0, host_transfers_per_layer=0)
            rec.update(QUICK_LIMITS)  # F131: the quick profile records the ladder's limits
        elif "test_profile.py" in cmd:
            rec = {"device_ms_total": 90.0 if on else 100.0, "device_ms_experts": 8.0 if on else 12.0}
            rec["pcc_chunk_out"] = 0.99
        elif on:
            text = "FAIL auto_experts_L02_vs_cpu: rel=0.0168 rel_limit=0.0137 (rel 0.01677 > 0.01367)\n"
            text += "FAILED tests/test_c_x.py::test_component - AssertionError\n"
        out.mkdir(parents=True, exist_ok=True)
        f = out / "P.1.json"  # a batch's runs of one item share its dir (the clean wall, then the profiled run)
        data = json.loads(f.read_text()) if append and f.exists() else {"metrics": {}}
        data["metrics"].update({k: {"value": v} for k, v in rec.items()})
        f.write_text(json.dumps(data))
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a" if append else "w") as fh:
            fh.write(f"$ {cmd}\n{text}")
        return 1 if (text and on) else 0

    def run_cmd(cmd, env, log):
        if f"{B.PLAN_ENV}=" not in cmd:
            return one(cmd, env, log)
        plan = Path(shlex.split(cmd.split(f"{B.PLAN_ENV}=")[1])[0])
        res = {"running": None, "runs": {}}
        for e in json.loads(plan.read_text())["entries"]:
            pre = " ".join(f"{k}={v}" for k, v in e["env"].items() if k != M.RESULTS_ENV)
            run = f"{pre} scripts/run_safe_pytest.sh --no-precompile --run-all {' '.join(e['args'])}".strip()
            res["runs"][e["name"]] = {"rc": one(run, {**env, **e["env"]}, Path(e["log"]), append=True), "s": 1.0}
        B.results_path(plan).write_text(json.dumps(res))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"$ {cmd}\n")
        return next((r["rc"] for r in res["runs"].values() if r["rc"]), 0)

    return run_cmd


@pytest.fixture
def mk(sandbox, monkeypatch, tmp_path):
    script = tmp_path / "script.json"
    monkeypatch.setenv("BRINGUP_AGENT_CMD", MOCK)
    monkeypatch.setenv("MOCK_AGENT_SCRIPT", str(script))
    (sandbox.repo / "src").mkdir()
    (sandbox.repo / "src/impl.txt").write_text("hifi4\n")
    sandbox.git("add", "src")
    sandbox.git("commit", "-q", "-m", "src")
    sandbox.write_spec(ladder=LADDER_SPEC, target={"seq": 128, "chunk": 32})  # a real spec's target (validated)
    calls, lines = [], []

    def make(tasks, actions):
        script.write_text(json.dumps(actions))
        sandbox.tasks(*tasks)
        o = Orchestrator(sandbox.spec, echo=lines.append)
        o.run_cmd = fake_runner(calls)
        return o

    make.calls, make.lines = calls, lines
    make.agents = (
        lambda: script.with_suffix(".calls").read_text().split("\n")[:-1]
        if script.with_suffix(".calls").exists()
        else []
    )
    return make


CHANGE = {
    "P.1.perf.1.md": {
        "write": {
            "src/impl.txt": "hifi2\n",
            "src/new_path.py": "import os\nF = os.environ.get('TOY_FIDELITY', 'hifi2')\n",
        }
    }
}


def test_the_ab_report_runs_off_and_on_then_waits_for_the_owner(mk):
    o = mk([pick()], CHANGE)
    assert o.run() == HUMAN, mk.lines
    assert mk.agents() == ["P.1.perf.1.md bringup-engineer"]
    st = o.led.state()["P.1"]
    assert "last_run" not in st  # no gate before or after the agent: the gate never ran
    d = o.run_dir / "ab" / "P.1"
    # F330: per config the timing items only, here the one plain profile; the frozen accuracy test and the ladder run
    # on neither side (the 'off' side is the committed path, already judged; the accept gate judges the change once).
    # F259: the profile's clean wall and its profiled run in one process a side, into the item's own dir
    got = [(c["on"], c["dir"].relative_to(d).as_posix()) for c in mk.calls]
    assert got == [(False, "old/profile")] * 2 + [(True, "new/profile")] * 2, got
    assert all(c["ab"] == "1" for c in mk.calls)  # the profile guard lets the orchestrator's own profile through
    assert not any("test_ladder.py" in c["cmd"] or "test_c_x" in c["cmd"] for c in mk.calls)
    prof = [c["cmd"] for c in mk.calls if "test_profile.py" in c["cmd"]]
    # F155: the profile measures with the real-time profiler (a clean wall run first, no device profiler build)
    assert len(prof) == 4 and all("BRINGUP_PROFILE_OPS" not in c and "TT_METAL_DEVICE_PROFILER" not in c for c in prof)
    assert ["BRINGUP_PROFILE_WALL=1" in c for c in prof] == [True, False] * 2  # F114: the clean wall first
    assert ["BRINGUP_WALL_CLEAN=1" in c for c in prof] == [False, True] * 2
    rec = st["ab"]
    assert rec["table"] == str(d / "table.md") and rec["env"] == {"TOY_FIDELITY": "hifi4"}
    assert rec["ladder"] == {} and rec["tests"] == {} and rec["determinism"] == {}
    assert rec["profile"]["new"]["device_ms_experts"] == 8.0 and rec["profile"]["old"]["device_ms_total"] == 100.0
    # the thresholds the sides measured hold; the frozen test's verdict is the accept gate's
    assert rec["gate_on"] == {"ok": True, "failing": [], "partial": True}
    table = (d / "table.md").read_text()
    assert "apply or not" in table and "test_c_x" not in table and "min layer PCC" not in table
    timing = next(x for x in table.splitlines() if x.startswith("Timing only"))
    assert "resident runner" not in timing, timing  # F330: no runner serves the toy spec, the note says none
    assert "(the thresholds these timing runs measured)" in table
    assert "| device_ms_experts (gate < 10) | 8.0 | 12.0 |" in table
    assert "apply P.1 or not" in st["waiting"] and str(d / "table.md") in st["waiting"]
    # nothing reruns while the owner has not decided: no agent, no measurement
    n = len(mk.calls)
    assert o.run() == HUMAN and len(mk.calls) == n and mk.agents() == ["P.1.perf.1.md bringup-engineer"]


def test_a_side_whose_process_crashed_runs_once_more(mk):
    """F207: the old side's profile died of a bus error while loading weights (DeepSeek-V4.1 P.2); the report ran it
    once more instead of recording the off side as failed. F259: the side's one process died; its unfinished runs ran
    once more."""
    o = mk([pick()], CHANGE)
    real, crashed = o.run_cmd, []

    def run_cmd(cmd, env, log):  # F259: the profile runs in the side's one process; that process dies
        if f"{B.PLAN_ENV}=" in cmd and env.get("TOY_FIDELITY") == "hifi4" and not crashed:
            crashed.append(cmd)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("Fatal Python error: Bus error\n")
            return -7
        return real(cmd, env, log)

    o.run_cmd = run_cmd
    assert o.run() == HUMAN, mk.lines
    rec = o.led.state()["P.1"]["ab"]
    assert crashed and rec["profile"]["old"]["device_ms_total"] == 100.0, rec["profile"]
    assert any("the process died (Fatal Python error: Bus error); its unfinished runs once more" in x for x in mk.lines)
    assert list((o.run_dir / "ab" / "P.1" / "old").glob("batch*.crashed.log"))
    assert "F207" in (o.run_dir / "ab" / "P.1" / "old" / "profile" / "profile.log").read_text()


def test_without_an_ab_switch_the_change_is_measured_on_only(mk):
    o = mk([pick(ab=None)], CHANGE)
    assert o.run() == HUMAN
    assert [(c["on"], c["dir"].parent.name) for c in mk.calls] == [(True, "new")] * 2  # the profile's two runs (F330)
    rec = o.led.state()["P.1"]["ab"]
    assert "no `ab` switch" in rec["note"] and "no `ab` switch" in (Path(rec["table"])).read_text()


def test_an_agent_that_changed_nothing_measures_nothing(mk):
    o = mk([pick()], {})
    assert o.run() == HUMAN and mk.calls == []
    assert "changed nothing" in o.led.state()["P.1"]["ab"]["note"]


def test_reject_reverts_the_change_and_lets_the_dependents_run(mk, sandbox):
    after = {"id": "X.3", "title": "final", "step": "perf", "deps": ["P.1"], "gate": {"cmd": record_cmd(n=1)}}
    o = mk([pick(), after], CHANGE)
    assert o.run() == HUMAN
    assert decide(o, "P.1", "reject") == 0
    assert o.run() == DONE, mk.lines
    assert (sandbox.repo / "src/impl.txt").read_text() == "hifi4\n" and not (sandbox.repo / "src/new_path.py").exists()
    assert o.led.status("P.1") == "REJECTED" and o.led.status("X.3") == "PASS"
    assert "[toy][P.1] experts at HiFi2 (rejected by the owner)" in sandbox.git("log", "--format=%s")


def test_reject_keeps_the_task_report_in_results(mk, sandbox):
    """F337 (DeepSeek-V4.1 PF.1, 2026-12-03): a reject reverted every changed file under the task's paths, so the agent's
    report in the ledger's results/ was deleted with the code. The report stays and is committed with the decision."""
    o = mk([pick()], CHANGE)
    report = os.path.relpath(o.led.results_dir / "P.1_report.md", sandbox.repo)
    change = {"P.1.perf.1.md": {"write": dict(CHANGE["P.1.perf.1.md"]["write"], **{report: "# P.1 report\n"})}}
    o = mk([pick(paths=["src", report])], change)
    assert o.run() == HUMAN
    assert decide(o, "P.1", "reject") == 0
    assert o.run() == DONE, mk.lines
    assert not (sandbox.repo / "src/new_path.py").exists()
    assert (sandbox.repo / report).read_text() == "# P.1 report\n"
    assert sandbox.git("show", f"HEAD:{report}") == "# P.1 report"


def test_a_decided_pick_is_applied_before_a_queued_fix_is_placed(mk, sandbox):
    """F235 (DeepSeek-V4.1 FIX.15 after P.20's reject): a fix released while a decided pick still had its changes in the
    tree was placed first, and its agent started on the rejected change. The decided pick is applied first."""
    from models.demos.common.bringup import overseer as OV

    base = {"id": "A.1", "title": "base", "step": "perf", "deps": [], "gate": {"cmd": record_cmd(n=1)}}
    o = mk([base, pick(deps=["A.1"])], CHANGE)
    assert o.run() == HUMAN, mk.lines
    assert decide(o, "P.1", "reject") == 0
    OV.queue_fix(o.spec.ledger_dir, "Cap the cores.", ["A.1"], tasks={t: o.led.task(t) for t in o.led.tasks()})
    o.run(until="P.1")
    rejected = next(i for i, x in enumerate(mk.lines) if "[P.1]" in x and "REJECTED" in x)
    placed = next((i for i, x in enumerate(mk.lines) if "placed by the overseer" in x), len(mk.lines))
    assert rejected < placed, mk.lines
    assert (sandbox.repo / "src/impl.txt").read_text() == "hifi4\n"


def test_accept_runs_the_gate_and_commits_the_change(mk, sandbox):
    o = mk([pick(gate={"cmd": record_cmd(device_ms_experts=8.0), "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN
    assert decide(o, "P.1", "accept", note="HiFi2 is fine end to end") == 0
    assert o.run() == DONE, mk.lines
    assert o.led.status("P.1") == "PASS" and sandbox.git("log", "-1", "--format=%s") == "[toy][P.1] experts at HiFi2"
    assert sandbox.git("show", "HEAD:src/impl.txt") == "hifi2"
    assert o.led.state()["P.1"]["ab"]["note"] == "HiFi2 is fine end to end"


def test_an_accepted_change_that_fails_the_gate_waits_again(mk):
    o = mk([pick(gate={"cmd": record_cmd(device_ms_experts=12.0), "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN
    decide(o, "P.1", "accept")
    assert o.run() == HUMAN and o.led.status("P.1") == "FAIL"
    assert "accepted, but the gate fails" in o.led.state()["P.1"]["waiting"]


def test_a_fix_is_placed_while_an_accepted_pick_waits_on_its_failed_gate(mk):
    """F343 (DeepSeek-V4.1 HS.4): an accepted pick whose accept gate failed waits for a fix; F235's 'apply decided
    picks first' must not block that fix (deadlock: the fix was queued and never placed)."""
    from models.demos.common.bringup import overseer as OV

    o = mk([pick(gate={"cmd": record_cmd(device_ms_experts=12.0), "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN
    decide(o, "P.1", "accept")
    assert o.run() == HUMAN and o.led.status("P.1") == "FAIL"
    assert o.decided_picks() == []
    OV.queue_fix(o.spec.ledger_dir, "Fix the test's counter.", ["P.1"], tasks={t: o.led.task(t) for t in o.led.tasks()})
    assert o.place_fixes(), mk.lines


def test_a_new_brief_voids_the_report_and_decide_needs_one(mk, sandbox):
    o = mk([pick()], {**CHANGE, "P.1.perf.2.md": {}})
    assert o.run() == HUMAN
    sandbox.tasks(pick(brief={"details": "another idea"}))
    assert decide(o, "P.1", "accept") == 1  # the report was about the old brief
    assert o.run() == HUMAN and mk.agents()[-1] == "P.1.perf.2.md bringup-engineer" and len(mk.agents()) == 2  # F107


# ---------------------------------------------------------------- the profile guard
@pytest.fixture
def guard(sandbox, monkeypatch):
    sandbox.tasks(pick(), {"id": "C.1", "title": "component", "step": "implement", "gate": {"cmd": GATE}})
    monkeypatch.delenv("BRINGUP_AB", raising=False)
    monkeypatch.setenv(M.TASK_ENV, "P.1")
    return sandbox.spec


def as_test(monkeypatch, node):
    """What pytest sets while the frozen test runs (set inside the test body: pytest rewrites it per phase)."""
    monkeypatch.setenv("PYTEST_CURRENT_TEST", f"{node} (call)")


def refused(spec) -> str:
    try:
        accuracy_guard.check(spec)
    except accuracy_guard.AccuracyFailed as e:
        return str(e)
    return ""


def test_a_failed_frozen_test_blocks_the_profile_until_it_passes(guard, monkeypatch):
    as_test(monkeypatch, "tests/test_c_x.py::test_component[box]")
    assert refused(guard) == ""
    accuracy_guard.note(guard, False)
    assert accuracy_guard.failing(guard, "P.1") == ["tests/test_c_x.py::test_component[box]"]
    assert "refusing to profile P.1" in refused(guard)
    monkeypatch.setenv("BRINGUP_AB", "1")
    assert refused(guard) == ""  # the orchestrator's A/B profile
    monkeypatch.delenv("BRINGUP_AB")
    accuracy_guard.note(guard, True)
    assert refused(guard) == "" and not accuracy_guard.marker(guard, "P.1").exists()


def test_the_guard_ignores_other_tasks_and_tests(guard, monkeypatch):
    as_test(monkeypatch, "tests/test_other.py::test_component")
    accuracy_guard.note(guard, False)  # not one of the pick's frozen tests
    assert accuracy_guard.failing(guard, "P.1") == []
    monkeypatch.setenv(M.TASK_ENV, "C.1")
    as_test(monkeypatch, "tests/test_c_x.py::test_component")
    accuracy_guard.note(guard, False)  # a component task, not a perf pick
    accuracy_guard.write(guard, "C.1", ["x"])
    assert refused(guard) == ""


def test_run_profile_checks_the_guard_first(guard):
    from models.demos.common.bringup.testing.profile import run_profile

    accuracy_guard.write(guard, "P.1", ["tests/test_c_x.py::test_component"])
    try:
        run_profile(guard, None)
    except accuracy_guard.AccuracyFailed as e:
        assert "refusing to profile P.1" in str(e)
    else:
        raise AssertionError("run_profile profiled a pick whose frozen test failed")


def test_each_agent_attempt_starts_with_a_clean_marker(mk, sandbox):
    o = mk([pick()], {})
    accuracy_guard.write(o.spec, "P.1", ["tests/test_c_x.py::test_component"])
    o.run()
    assert not accuracy_guard.marker(o.spec, "P.1").exists()


def test_the_switch_is_set_explicitly_on_both_sides(mk):
    """The agent may leave either default in the tree: 'on' runs with ab.change, 'off' with ab.env."""
    o = mk([pick()], CHANGE)
    assert o.run() == HUMAN
    envs = {c["dir"].parent.name for c in mk.calls if c["on"]}
    assert envs == {"new"} and not any(c["on"] for c in mk.calls if c["dir"].parent.name == "old")


def test_a_switch_the_code_never_reads_is_invalid(mk):
    o = mk([pick(ab={"env": {"NOPE_SWITCH": "a"}, "change": {"NOPE_SWITCH": "b"}})], CHANGE)
    assert o.run() == HUMAN
    rec = o.led.state()["P.1"]["ab"]
    assert rec["note"].startswith("INVALID") and "NOPE_SWITCH" in rec["note"] and not mk.calls


def test_bit_identical_sides_are_flagged(mk):
    """The switch changed nothing: every frozen test both sides ran gave the same metrics. F330: a side runs the gate's
    executed-layer performance tests (test_positions.py), not its accuracy tests, so the check is on those."""
    gate = f"scripts/run_safe_pytest.sh --no-precompile --run-all {POSITIONS} && {TIMING_GATE}"
    o = mk([pick(gate={"cmd": gate, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    run = fake_runner(mk.calls)
    o.run_cmd = lambda cmd, env, log: run(cmd, dict(env, TOY_FIDELITY="hifi4"), log)  # the switch does nothing
    assert o.run() == HUMAN
    assert o.led.state()["P.1"]["ab"]["note"].startswith("INVALID: off and on gave bit-identical")


def test_a_measured_side_is_reused(mk):
    o = mk([pick()], CHANGE)
    assert o.run() == HUMAN
    n = len(mk.calls)
    assert decide(o, "P.1", "rerun") == 0
    assert o.run() == HUMAN
    assert len(mk.calls) == n  # same code and switch: both sides reused, nothing re-run
    assert sum(" reused (same code and switch)" in x for x in mk.lines) == 2  # F116: per run; F330: the profile a side


def test_a_side_killed_before_any_test_is_measured_again_on_rerun(mk):
    """F228: DeepSeek-V4.1 P.16's 'on' side was SIGKILLed at model load (rc 1, no metric); `decide --rerun` then
    reused it as 'same code and switch' and the report showed nothing for the change."""
    o = mk([pick(ab_mode="quick")], CHANGE)
    real, killed = o.run_cmd, []

    def run_cmd(cmd, env, log):
        if env.get("TOY_FIDELITY", "hifi2") == "hifi2" and not killed:
            killed.append(cmd)
            Path(env[M.RESULTS_ENV]).mkdir(parents=True, exist_ok=True)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("Killed\n")
            return 1
        return real(cmd, env, log)

    o.run_cmd = run_cmd
    assert o.run() == HUMAN, mk.lines
    assert killed and o.led.state()["P.1"]["ab"]["quick"]["new"]["chunk_wall_ms"] is None
    n = len(mk.calls)
    assert decide(o, "P.1", "rerun") == 0
    assert o.run() == HUMAN, mk.lines
    assert [c["on"] for c in mk.calls[n:]] == [True]  # the killed side ran again, the finished one was reused
    assert o.led.state()["P.1"]["ab"]["quick"]["new"]["chunk_wall_ms"] == 250.0


def test_a_flip_pick_measures_existing_switches_with_no_code_change(mk, sandbox):
    """F233: ab.flip: the switch is already in the code and the agent changes nothing; both sides are still measured."""
    (sandbox.repo / "src/sw.py").write_text("import os\nF = os.environ.get('TOY_FIDELITY', 'hifi2')\n")
    sandbox.git("add", "src")
    sandbox.git("commit", "-q", "-m", "switch")
    ab = {"env": {"TOY_FIDELITY": "hifi4"}, "change": {"TOY_FIDELITY": "hifi2"}, "flip": True}
    o = mk([pick(ab=ab, ab_mode="quick")], {})
    assert o.run() == HUMAN, mk.lines
    rec = o.led.state()["P.1"]["ab"]
    assert sorted(c["on"] for c in mk.calls) == [False, True], mk.calls
    assert rec["note"].startswith("no code change") and rec["quick"]["new"]["chunk_wall_ms"] == 250.0


def test_a_keep_default_pick_with_no_code_change_is_measured(mk, sandbox):
    """F245 (DeepSeek-V4.1 P.29): a keep_default pick is switch-only; an earlier pick built the value, the agent
    changes nothing, and both sides are still measured (as ab.flip)."""
    (sandbox.repo / "src/sw.py").write_text("import os\nF = os.environ.get('TOY_FIDELITY', 'hifi2')\n")
    sandbox.git("add", "src")
    sandbox.git("commit", "-q", "-m", "switch")
    ab = {"env": {"TOY_FIDELITY": "hifi4"}, "change": {"TOY_FIDELITY": "hifi2"}, "keep_default": True}
    o = mk([pick(ab=ab, ab_mode="quick")], {})
    assert o.run() == HUMAN, mk.lines
    rec = o.led.state()["P.1"]["ab"]
    assert sorted(c["on"] for c in mk.calls) == [False, True], mk.calls
    assert rec["note"].startswith("no code change")


def test_without_flip_an_unchanged_tree_is_not_measured(mk):
    o = mk([pick(ab_mode="quick")], {})
    assert o.run() == HUMAN and mk.calls == []


def test_a_pause_stops_the_ab_between_runs_and_resume_measures_without_an_agent(mk):
    """F240 (DeepSeek-V4.1 P.17 / P.25): a pause did not stop a task's A/B, so a useless measurement ran to its end
    (killing it marks every card dirty). The A/B stops before its next run; resume measures the rest, no new agent."""
    from models.demos.common.bringup.orchestrator import PAUSED

    o = mk([pick(ab_mode="quick")], CHANGE)
    real = o.run_cmd

    def run_cmd(cmd, env, log):
        rc = real(cmd, env, log)
        o.pause_file.write_text("x")  # the overseer pauses during the first run
        return rc

    o.run_cmd = run_cmd
    with pytest.raises(SystemExit) as e:
        o.run()
    assert e.value.code == PAUSED, mk.lines
    assert len(mk.calls) == 1 and mk.agents() == ["P.1.perf.1.md bringup-engineer"]
    o.pause_file.unlink()
    o.run_cmd = real
    assert o.run() == HUMAN, mk.lines
    assert len(mk.calls) == 2 and mk.agents() == ["P.1.perf.1.md bringup-engineer"]  # the rest measured, no agent
    assert o.led.state()["P.1"]["ab"]["quick"]["new"]["chunk_wall_ms"] == 250.0


def before_mode(mk, sandbox, **kw):
    """F230: a pick without a switch (a branch merge): the tree itself is the switch. The fake runner reads the tree
    (src/impl.txt) instead of a variable; positions record their metrics with _p<pos>, as testing/profile.py does."""
    o = mk(
        [pick(ab={"before": True, "env": {"TOY_TABLE": "resident"}}, ab_mode="quick", ab_positions=[51200], **kw)],
        CHANGE,
    )
    o.run_cmd = fake_runner(mk.calls, on_of=lambda env: (sandbox.repo / "src/impl.txt").read_text().strip() == "hifi2")
    return o


def test_a_merge_pick_measures_before_then_lets_the_agent_change_the_tree(mk, sandbox):
    """F230 (owner 2026-10-30): 'before' runs on the tree before the agent's merge, 'after' on the merged tree; one
    table with the position rows (device and host) on and off."""
    o = before_mode(mk, sandbox)
    assert o.run() == HUMAN, mk.lines
    # quick + p51200 (its clean wall and its profiled run) before, then after: F259, one process a side
    assert [c["on"] for c in mk.calls] == [False] * 3 + [True] * 3, mk.calls
    assert any("A/B before: measuring the tree before the change" in x for x in mk.lines)
    rec = o.led.state()["P.1"]["ab"]
    assert rec["positions"]["p51200"]["old"]["device_ms_total"] == 100.0
    assert rec["positions"]["p51200"]["new"]["host_launch_ms"] == 150.0
    table = Path(rec["table"]).read_text()
    assert "measured before the agent started" in table and "position 51,200" in table and "TOY_TABLE=resident" in table
    assert [c["env"].get("TOY_TABLE") for c in mk.calls if "BRINGUP_POS=" in c["cmd"]] == ["resident"] * 4  # ab.env
    assert "| device_ms_total | 90.0000 | 100.0000 | -10.0 |" in table, table
    assert not rec["note"], rec["note"]


def test_a_merge_picks_before_side_is_never_measured_on_the_changed_tree(mk, sandbox):
    """F230: decide --rerun measures 'after' again and keeps 'before' (the tree no longer holds it)."""
    o = before_mode(mk, sandbox)
    assert o.run() == HUMAN
    n = len(mk.calls)
    assert decide(o, "P.1", "rerun") == 0
    assert o.run() == HUMAN, mk.lines
    assert mk.calls[n:] == [] or all(c["on"] for c in mk.calls[n:])  # nothing off on the merged tree


def test_a_merge_pick_without_its_before_side_on_a_changed_tree_waits(mk, sandbox):
    """F230: no 'before' measured and the tree already changed under the task's paths: a person decides."""
    o = before_mode(mk, sandbox)
    (sandbox.repo / "src/impl.txt").write_text("hifi2\n")
    assert o.run() == HUMAN, mk.lines
    assert mk.calls == [] and mk.agents() == []
    assert "is not measured and the tree already holds changes" in o.led.state()["P.1"]["waiting"]


def test_a_setting_name_switches_its_variable(mk, monkeypatch):
    """F103: ab names a model setting (EXPERTS_IMPL), the code reads its variable (DS41_EXPERTS_IMPL): the report sets
    the variable on both sides (DeepSeek-V4.1 P.1 measured bfp8 against bfp8: an identical table); a value outside the
    setting's choices is refused."""
    from models.demos.common.bringup.core.model_settings import Setting, Settings
    from models.demos.common.bringup.testing import model_precision

    toy = Settings("TOY_", {"FIDELITY": Setting("hifi4", ("hifi4", "hifi2"))})
    monkeypatch.setattr(model_precision, "model_settings", lambda spec, fresh=False: [toy])
    o = mk([pick(ab={"env": {"FIDELITY": "hifi4"}, "change": {"FIDELITY": "hifi2"}})], CHANGE)
    assert o.run() == HUMAN, mk.lines
    assert [c["on"] for c in mk.calls] == [False] * 2 + [True] * 2  # the profile's two runs a side (F330, F259)
    rec = o.led.state()["P.1"]["ab"]
    assert rec["env"] == {"TOY_FIDELITY": "hifi4"} and rec["on"] == {"TOY_FIDELITY": "hifi2"} and not rec["note"]
    assert model_precision.switch_env(None, {"TOY_FIDELITY": "hifi2", "OTHER": "1"}) == (
        {"TOY_FIDELITY": "hifi2", "OTHER": "1"},
        ["OTHER"],
    )
    with pytest.raises(ValueError, match="takes one of"):
        model_precision.switch_env(None, {"FIDELITY": "lofi"})


def test_accepting_a_setting_switch_ships_it_as_the_default(tmp_path, monkeypatch):
    """F104: an accepted pick behind a model setting becomes its default (tt/settings.py rewritten in place), so the
    accept gate and every later task run the change (DeepSeek-V4.1 P.2: the opt-in EXPERTS_KERNEL stayed `loop`, the
    accept gate measured the old path and failed device_ms_experts < 2522 at 2522)."""
    from types import SimpleNamespace

    from models.demos.common.bringup.core.model_settings import Setting, Settings
    from models.demos.common.bringup.testing import model_precision

    (tmp_path / "tt").mkdir()
    src = (
        "TABLE = {\n"
        '    "KERNEL": Setting(\n        "loop",\n        ("loop", "unified"),\n        "the experts",\n    ),\n'
        '    "FIDELITY": Setting("HiFi4", ("HiFi4", "HiFi2")),\n'
        '    "FP32": Setting(True),\n'
        "}\n"
    )
    (tmp_path / "tt" / "settings.py").write_text(src)
    table = {"KERNEL": Setting("loop", ("loop", "unified")), "FIDELITY": Setting("HiFi4"), "FP32": Setting(True)}
    monkeypatch.setattr(model_precision, "model_settings", lambda spec, fresh=False: [Settings("TOY_", table)])
    spec = SimpleNamespace(model_dir=str(tmp_path))
    done = model_precision.set_defaults(spec, {"KERNEL": "unified", "TOY_FP32": "0", "OTHER_VAR": "1"})
    assert done == ["KERNEL: 'loop' -> 'unified'", "FP32: True -> False"]
    out = (tmp_path / "tt" / "settings.py").read_text()
    assert '"KERNEL": Setting(\n        "unified",\n        ("loop", "unified")' in out
    assert '"FP32": Setting(False)' in out and '"FIDELITY": Setting("HiFi4", ("HiFi4", "HiFi2"))' in out
    assert model_precision.set_defaults(spec, {"FIDELITY": "HiFi4"}) == []  # already the default: no edit
    assert model_precision.set_defaults(spec, {"FP32": False}) == ["FP32: True -> False"]  # F274: a YAML bool (off)


def test_the_accept_reuses_the_on_side_when_the_code_is_unchanged(mk, sandbox):
    """F105: the accept gate takes the A/B 'on' side's measurement (same commands, same code, every command rc 0)
    instead of running the gate again (DeepSeek-V4.1 P.2: the accept repeated ~50 min of tests the A/B had just run);
    a ledger commit in between (state, results, tasks.yaml) is no code change. Changed code: the gate runs. F299 / F330:
    only a gate of timing units, which a side covers whole (an accuracy unit runs in the accept gate)."""
    o = mk([pick(gate={"cmd": TIMING_GATE, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN, mk.lines
    n = len(mk.calls)
    sandbox.git("commit", "-q", "--allow-empty", "-m", "a ledger commit in between")
    assert decide(o, "P.1", "accept") == 0
    assert o.run() == DONE, mk.lines
    assert len(mk.calls) == n  # nothing measured again
    assert o.led.status("P.1") == "PASS" and any("not run again" in ln for ln in mk.lines)
    got = M.load("P.1", o.led.results_dir)
    assert got["device_ms_experts"]["value"] == 8.0  # the on side's profile
    assert sandbox.git("show", "HEAD:src/impl.txt") == "hifi2"


def test_a_switch_only_accept_keeps_the_shipped_default(mk, sandbox, monkeypatch):
    """F241: ab.keep_default: true accepts the pick as a switch (its value committed and measured) without making it
    the default (DeepSeek-V4.1 P.27: the accept set EXPERTS_IMPL bfp4 -> bfp8 while the owner's order kept bfp4 until
    P.28 / P.29's tables were in). Without the flag the accept ships ab.change as before (F104)."""
    from models.demos.common.bringup import orchestrator as orch_mod
    from models.demos.common.bringup.testing import model_precision

    assert orch_mod.accept_defaults({"ab": {"change": {"X": "1"}}}) == {"X": "1"}
    assert orch_mod.accept_defaults({"ab": {"change": {"X": "1"}, "keep_default": True}}) == {}
    seen = []
    monkeypatch.setattr(model_precision, "set_defaults", lambda spec, change: seen.append(dict(change)) or [])
    t = pick(gate={"cmd": TIMING_GATE, "metrics": {"device_ms_experts": "< 10"}})  # F330: the side is the whole gate
    t["ab"] = dict(t["ab"], keep_default=True)
    o = mk([t], CHANGE)
    assert o.run() == HUMAN, mk.lines
    assert decide(o, "P.1", "accept") == 0
    assert o.run() == DONE, " | ".join(mk.lines[-8:])
    assert seen == [{}], seen  # nothing shipped as a default
    assert any("accepted as a switch" in ln for ln in mk.lines), mk.lines
    assert o.led.status("P.1") == "PASS"


def test_a_knowledge_format_slip_does_not_cost_a_perf_attempt(mk):
    """F247 (DeepSeek-V4.1 P.30): a perf agent's new known_issues.md entry lacked 'Found:'; the format check made the
    attempt fail and a whole second agent attempt ran. The slip is recorded for review and the A/B goes on."""
    from models.demos.common.bringup.orchestrator import rel

    o = mk([pick()], CHANGE)
    bad = f"{rel(o.spec, o.spec.bringup_dir)}/known_issues.md: entry 'x' lacks ['Found:']"
    assert o.is_knowledge_format(bad) and not o.is_knowledge_format("changed files outside the paths: a.py")
    seen = iter([[], [bad]])
    o.knowledge_errors = lambda: next(seen, [bad])
    assert o.run() == HUMAN, mk.lines
    assert mk.agents() == ["P.1.perf.1.md bringup-engineer"], mk.agents()
    assert o.led.state()["P.1"].get("review") == [bad]


def test_adding_keep_default_after_the_ab_keeps_its_report(mk, sandbox):
    """F241: keep_default only says what the accept ships; set after the A/B ran (DeepSeek-V4.1 P.28), the report and
    its decision still match the task."""
    t = pick()
    o = mk([t], CHANGE)
    before = o.ab_key(o.led.task("P.1"))
    t2 = dict(t, ab=dict(t["ab"], keep_default=True))
    assert o.ab_key(t2) == before
    assert o.ab_key(dict(t, ab=dict(t["ab"], change={"TOY_FIDELITY": "hifi3"}))) != before


def test_the_accept_runs_the_gate_when_the_code_changed_since_the_ab(mk, sandbox):
    gate = f"BRINGUP_RUNG=last scripts/run_safe_pytest.sh --no-precompile --run-all {LADDER}"
    o = mk([pick(gate={"cmd": gate, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN, mk.lines
    (sandbox.repo / "src/impl.txt").write_text("hifi2 tuned\n")  # the code moved after the report
    assert o.ab_on_reuse(o.led.task("P.1"), o.led.state()["P.1"]["ab"]) is None


def test_a_resumed_pick_continues_the_attempt_numbering(mk):
    """F107 (F95 for perf picks): after earlier perf attempts (here two, stopped by the overseer), the next agent run
    is attempt 3, not 1 again (DeepSeek-V4.1 P.3 restarted at attempt 1 after a resume, reusing attempt 1's brief)."""
    o = mk([pick()], {"P.1.perf.3.md": CHANGE["P.1.perf.1.md"]})
    runs = [{"role": "perf", "attempt": a, "t": f"2026-10-18T0{a}:00:00"} for a in (1, 2)]
    o.led.update("P.1", agent_runs=runs)
    assert o.run() == HUMAN, mk.lines
    assert mk.agents() == ["P.1.perf.3.md bringup-engineer"]


def test_the_report_measures_an_earlier_attempts_change(mk, sandbox):
    """F108: a later attempt that changes nothing (the change is already in the tree from an earlier attempt) still
    gets a report of that change (DeepSeek-V4.1 P.4 attempt 2: 'the agent changed nothing', nothing measured)."""
    (sandbox.repo / "src/impl.txt").write_text("hifi2\n")  # an earlier attempt's uncommitted change
    (sandbox.repo / "src/new_path.py").write_text("import os\nF = os.environ.get('TOY_FIDELITY', 'hifi2')\n")
    o = mk([pick()], {})
    assert o.run() == HUMAN, mk.lines
    rec = o.led.state()["P.1"]["ab"]
    assert "changed nothing" not in rec["note"] and len(mk.calls) == 4  # the profile's two runs a side (F330)
    assert "src/impl.txt" in rec["changed"]


def test_a_pick_waiting_for_the_owner_does_not_hold_up_independent_tasks(mk, sandbox):
    """F109: while a pick waits for a person, the run goes on with tasks that do not depend on it, but only when the
    pick has nothing uncommitted in the tree (another task's commit would take it along); its dependents wait.
    (DeepSeek-V4.1: the owner asked to run P.5 regardless of the P.4 decision.)"""
    other = {"id": "X.9", "title": "independent", "step": "perf", "deps": [], "gate": {"cmd": record_cmd(n=1)}}
    after = {"id": "X.10", "title": "after the pick", "step": "perf", "deps": ["P.1"], "gate": {"cmd": record_cmd(n=1)}}
    o = mk([pick(), other, after], CHANGE)
    assert o.run() == HUMAN, mk.lines
    assert o.led.status("X.9") != "PASS"  # the pick's change is uncommitted: the run stops at the pick
    sandbox.git("add", "src")
    sandbox.git("commit", "-q", "-m", "the pick's switch, opt-in")
    assert o.run() == HUMAN, mk.lines
    assert o.led.status("X.9") == "PASS" and o.led.status("X.10") != "PASS"
    assert any("waits for a person; the run goes on" in ln for ln in mk.lines) or o.led.state()["P.1"].get("waiting")


def test_a_waiting_pick_is_judged_by_its_own_change_not_its_neighbours(mk, sandbox):
    """F109: a waiting pick whose own change is committed may be passed even when another task's uncommitted change
    sits under the same paths (DeepSeek-V4.1: P.5's uncommitted tt/ files made P.4 look unsafe, the run stopped)."""
    other = {"id": "X.9", "title": "independent", "step": "perf", "deps": [], "gate": {"cmd": record_cmd(n=1)}}
    o = mk([pick(), other], CHANGE)
    assert o.run() == HUMAN, mk.lines
    sandbox.git("add", "src")
    sandbox.git("commit", "-q", "-m", "the pick's switch, opt-in")
    (sandbox.repo / "src/neighbour.py").write_text("x = 1\n")  # someone else's uncommitted work under src/
    assert o.run() == HUMAN, mk.lines
    assert o.led.status("X.9") == "PASS"


def _apply_change(sandbox):
    for p, text in CHANGE["P.1.perf.1.md"]["write"].items():
        (sandbox.repo / p).write_text(text)


def test_an_agents_measure_run_is_the_reports_on_side(mk, sandbox):
    """F116: `orchestrator measure` runs the change-on side's run as the report would; the report reuses it. F330: an
    A/B item is a timing run (here the profile); the frozen accuracy test is none, so measure finds no run of it."""
    from models.demos.common.bringup.orchestrator import measure

    o = mk([pick()], CHANGE)
    _apply_change(sandbox)  # the agent's change, as its last edit left it
    assert measure(o, "P.1", ["test_c_x"]) == 1 and mk.calls == []  # not an A/B item: nothing runs
    assert measure(o, "P.1", ["profile"]) == 0
    d = o.run_dir / "ab" / "P.1"
    assert [(c["on"], c["dir"].relative_to(d).as_posix()) for c in mk.calls] == [(True, "new/profile")] * 2
    n = len(mk.calls)
    assert o.run() == HUMAN, mk.lines  # the mock agent writes the same change: the code key is unchanged
    runs = [(c["on"], c["dir"].relative_to(d).as_posix()) for c in mk.calls[n:]]
    assert runs == [(False, "old/profile")] * 2, runs  # only the off side runs
    assert any("A/B on: profile reused" in ln for ln in mk.lines)
    rec = o.led.state()["P.1"]["ab"]
    assert rec["profile"]["new"]["device_ms_experts"] == 8.0  # the reused result, in the table


def test_a_code_edit_after_measure_measures_again(mk, sandbox):
    from models.demos.common.bringup.orchestrator import measure

    o = mk(
        [pick()], {"P.1.perf.1.md": {"write": dict(CHANGE["P.1.perf.1.md"]["write"], **{"src/impl.txt": "hifi2b\n"})}}
    )
    _apply_change(sandbox)
    measure(o, "P.1", ["profile"])
    assert o.run() == HUMAN, mk.lines  # the agent's last edit differs from what was measured
    d = o.run_dir / "ab" / "P.1"
    walls = [c["dir"].relative_to(d).as_posix() for c in mk.calls if "BRINGUP_PROFILE_WALL=1" in c["cmd"]]
    assert walls.count("new/profile") == 2  # measured, then measured again on the edited code


def test_frozen_tests_run_on_both_sides_at_the_shipped_settings_only_when_they_time(mk):
    """F137 (owner): no max-precision device run: a side's runs take that side's switch at the shipped settings (the
    F120 / F121 split, which took them from the side max precision pinned, is gone). F330 (owner 2026-12-03): of the
    gate's frozen tests a side runs the executed-layer performance tests only; an accuracy test (test_c_x) runs on
    neither side, the accept gate judges it once."""
    gate = f"scripts/run_safe_pytest.sh --run-all tests/test_c_x.py && {R_POS} && {TIMING_GATE}"
    o = mk([pick(gate={"cmd": gate, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    assert o.run() == HUMAN, mk.lines
    d = o.run_dir / "ab" / "P.1"
    runs = [(c["on"], c["dir"].relative_to(d).as_posix()) for c in mk.calls]
    assert (False, "old/test_positions") in runs and (True, "new/test_positions") in runs
    assert not any(n.endswith("/test_c_x") for _, n in runs)
    assert all(c["on"] == (c["dir"].parent.name == "new") for c in mk.calls)  # each side at its own switch
    rec = o.led.state()["P.1"]["ab"]
    assert list(rec["tests"]) == ["test_positions"] and "shared" not in rec["tests"]["test_positions"]["new"]
    assert not hasattr(o, "gate_tests_side") and not hasattr(o, "switches_pinned")


def test_the_quick_ab_runs_one_process_a_side(mk):
    """F122: the default A/B: one run a side (the last chunk after the golden prefix, every layer, clean wall)."""
    gate = {
        "cmd": GATE,
        "metrics": {"device_ms_experts": "< 10"},
    }
    o = mk([pick(ab_mode="quick", gate=gate)], CHANGE)
    assert o.run() == HUMAN, mk.lines
    d = o.run_dir / "ab" / "P.1"
    assert [(c["on"], c["dir"].relative_to(d).as_posix()) for c in mk.calls] == [
        (False, "old/quick"),
        (True, "new/quick"),
    ]
    rec = o.led.state()["P.1"]["ab"]
    assert rec["quick"]["new"]["min layer PCC"] == 0.990 and rec["quick"]["old"]["chunk_wall_ms"] == 840.0
    assert rec["gate_on"]["ok"] and rec["gate_on"]["partial"]  # device_ms_experts waits for the full gate
    table = (d / "table.md").read_text()
    assert "Quick A/B" in table and "Frozen accuracy tests" not in table


def test_a_quick_pick_is_accepted_now_and_its_full_gate_runs_once_before_the_final_task(mk, sandbox):
    """F122: accept on the quick A/B (no run), the pick's full gate pending; before the final task the pending gates
    run once, picks with the same gate command sharing one run."""
    full = record_cmd(device_ms_experts=8.0, err_layer_L00=0.01, err_layer_L00_limit=0.02, pcc_chunk_out=0.99)
    gate = {"cmd": full, "metrics": {"device_ms_experts": "< 10", "err_layer_L*": "<= limit"}}
    final = {"id": "X.3", "title": "final", "step": "perf", "deps": ["P.1", "P.2"], "gate": {"cmd": record_cmd(n=1)}}
    p2 = pick(id="P.2", ab_mode="quick", gate=gate, deps=["P.1"])
    o = mk(
        [pick(ab_mode="quick", gate=gate), p2, final], dict(CHANGE, **{"P.2.perf.1.md": {"write": {"src/b.txt": "x"}}})
    )
    assert o.run() == HUMAN
    assert decide(o, "P.1", "accept") == 0
    assert o.run() == HUMAN  # P.1 accepted without a run; P.2's quick A/B waits
    st = o.led.state()["P.1"]
    assert st["status"] == "PASS" and st.get("full_pending")
    assert decide(o, "P.2", "accept") == 0
    assert o.run() == DONE, mk.lines[-4:]
    assert not o.led.state()["P.1"].get("full_pending") and not o.led.state()["P.2"].get("full_pending")
    assert sum("full gate (quick-accepted pick)" in ln for ln in mk.lines) == 1  # P.1 shares P.2's run
    # F175: the newest pick runs first (its own units already passed on this code: the delta); the older one shares it
    assert any("[P.2] full gate (quick-accepted pick)" in ln for ln in mk.lines)
    assert "the same gate as P.2" in Path(o.led.state()["P.1"]["log"]).read_text()


@pytest.mark.parametrize("limits", [True, False])
def test_a_quick_ab_judges_limit_gates_on_the_limits_it_recorded(mk, monkeypatch, limits):
    """F131: a `>= limit` gate passes on a quick A/B that recorded its limits and fails without them; the table shows
    value / limit / share of the margin used."""
    lim = {"pcc_layer_L00_limit": 0.995, "pcc_layer_L01_limit": 0.985, "pcc_state_kv_L01": 0.999}
    monkeypatch.setattr(sys.modules[__name__], "QUICK_LIMITS", dict(lim, pcc_state_kv_L01_limit=0.99) if limits else {})
    gate = {"cmd": GATE, "metrics": {"pcc_layer_L*": ">= limit", "device_ms_experts": "< 10"}}
    o = mk([pick(ab_mode="quick", gate=gate)], CHANGE)
    assert o.run() == HUMAN, mk.lines
    g = o.led.state()["P.1"]["ab"]["gate_on"]
    assert g["ok"] is limits, g
    table = (o.run_dir / "ab" / "P.1" / "table.md").read_text()
    if limits:
        assert "| pcc_layer_L01 | 0.99000 / 0.98500 (0.67) | 0.99500 / 0.98500 (0.33) |" in table, table
        assert "pcc_state_kv_L01" in table
    else:
        assert "no pcc_layer_L00_limit recorded" in " ".join(g["failing"]) and "Accuracy vs" not in table


def test_a_pick_accepted_after_the_final_task_runs_its_full_gate_at_the_end(mk, sandbox):
    """F188: the final task already passed, so it cannot run a later quick pick's full gate; the end of the run does."""
    full = record_cmd(device_ms_experts=8.0, err_layer_L00=0.01, err_layer_L00_limit=0.02, pcc_chunk_out=0.99)
    gate = {"cmd": full, "metrics": {"device_ms_experts": "< 10", "err_layer_L*": "<= limit"}}
    final = {"id": "X.3", "title": "final", "step": "perf", "deps": [], "gate": {"cmd": record_cmd(n=1)}}
    o = mk([final, pick(ab_mode="quick", gate=gate, deps=["X.3"])], CHANGE)
    assert o.run() == HUMAN and o.led.status("X.3") == "PASS"
    assert decide(o, "P.1", "accept") == 0
    assert o.run() == DONE, mk.lines[-4:]
    assert not o.led.state()["P.1"].get("full_pending")
    assert sum("[P.1] full gate (quick-accepted pick)" in ln for ln in mk.lines) == 1


def test_every_real_time_profile_records_op_rows(fx, monkeypatch):
    """F187 (owner): the per-op rows come with every real-time profile, so the dashboard never shows an older code's
    op list; the device profiler's slow op mode only when asked."""
    from models.demos.common.bringup.core.spec import Spec
    from models.demos.common.bringup.testing.profile import want_ops

    monkeypatch.delenv("BRINGUP_PROFILE_OPS", raising=False)
    s = Spec.load(fx())
    assert want_ops(s, rt=True) and not want_ops(s)
    assert want_ops(Spec.load(fx(perf={"op_profile": True})))
    assert not want_ops(Spec.load(fx(perf={"op_profile": False})), rt=True)
    monkeypatch.setenv("BRINGUP_PROFILE_OPS", "1")
    assert want_ops(s)


def test_ab_nonlast_times_each_position_as_a_non_last_chunk_too(mk):
    """F248 (DeepSeek-V4.1 P.30): the decoder skip changes only chunks that are not the request's last, but every A/B
    position timed a last chunk, so both sides measured the same full path. ab_nonlast adds, per position, the same
    chunk with BRINGUP_CHUNK_LAST=0; tasks without it keep their items and their A/B key."""
    o = mk([pick(ab_positions=[51200])], CHANGE)
    t = o.led.task("P.1")
    key = o.ab_key(t)
    names = [n for n, _, _, _ in o.ab_position_items(t)]
    assert names == ["p51200"]
    t2 = dict(t, ab_nonlast=True)
    items = {n: (c, e) for n, _, c, e in o.ab_position_items(t2)}
    assert list(items) == ["p51200", "p51200_nonlast"]
    assert "BRINGUP_CHUNK_LAST=0" in items["p51200_nonlast"][0] and items["p51200_nonlast"][1] == {
        "BRINGUP_CHUNK_LAST": "0"
    }
    assert o.ab_key(t2) != key and o.ab_key(dict(t)) == key


def test_begin_chunk_passes_last_only_to_a_model_that_takes_it(monkeypatch):
    """F248: BRINGUP_CHUNK_LAST=0 reaches begin_chunk(..., last=False); a model without the argument refuses rather
    than timing the full chunk as if it were a non-last one."""
    from models.demos.common.bringup.testing import harness

    got = []

    class WithLast:
        def begin_chunk(self, tokens, start, last=True):
            got.append(last)

    class Without:
        def begin_chunk(self, tokens, start):
            got.append("plain")

    monkeypatch.delenv(harness.CHUNK_LAST_ENV, raising=False)
    harness.begin_chunk(WithLast(), [], 0)
    harness.begin_chunk(Without(), [], 0)
    monkeypatch.setenv(harness.CHUNK_LAST_ENV, "0")
    harness.begin_chunk(WithLast(), [], 0)
    with pytest.raises(RuntimeError):
        harness.begin_chunk(Without(), [], 0)
    assert got == [True, "plain", False]


def test_a_position_profile_names_its_chunk_role(monkeypatch):
    """F249 (DeepSeek-V4.1 P.32): one gate times the same position as a last and as a non-last chunk; without the role
    in the suffix both wrote *_p51200 and the second overwrote the first."""
    from models.demos.common.bringup.testing import harness

    role = lambda: {None: "", True: "_last", False: "_nonlast"}[harness.chunk_last()]  # noqa: E731
    monkeypatch.delenv(harness.CHUNK_LAST_ENV, raising=False)
    assert role() == ""
    monkeypatch.setenv(harness.CHUNK_LAST_ENV, "1")
    assert role() == "_last"
    monkeypatch.setenv(harness.CHUNK_LAST_ENV, "0")
    assert role() == "_nonlast"
    import inspect

    from models.demos.common.bringup.testing import profile

    assert 'f"_p{pos}{role}"' in inspect.getsource(profile.run_profile)


def test_ab_table_shows_gated_test_metrics(tmp_path):
    """F273: a frozen test's fixed-threshold metric (a steady wall) appears on vs off in the A/B table."""
    from models.demos.common.bringup.orchestrator import Orchestrator

    o = Orchestrator.__new__(Orchestrator)
    o.run_dir = tmp_path
    vals = {"new": {"steady_wall_ms_p1": 93.4, "err_layer_L1": 0.1}, "old": {"steady_wall_ms_p1": 108.1}}
    o.ab_metrics = lambda tid, d, side, name: vals[side]
    task = {"id": "P.1", "gate": {"metrics": {"steady_wall_ms_p1": "> 0", "err_layer_L*": "<= limit"}}}
    rows = o.ab_gated_rows(task, {"tests": {"t": {}}}, [("new", "on"), ("old", "off")], str)
    assert any("steady_wall_ms_p1 (t) | 93.4 | 108.1 | -14.7" in r for r in rows)
    assert not any("err_layer" in r for r in rows)


def test_the_accept_runs_the_gate_when_the_ab_side_was_timing_only(mk, sandbox):
    """F299 (DeepSeek-V4.1 PB.BM / PB.KR): with a resident runner serving the spec an A/B side measures timing only
    (F285), so it never ran the gate's accuracy units; reusing it as the accept gate (F105) wrote results without their
    metrics and the gate failed MISSING. Such a side is not reused: the accept gate runs. F330: a side is timing only
    with or without the runner, so a gate with an accuracy unit (the ladder) is never reused (a timing gate is: F105's
    test)."""
    gate = f"BRINGUP_RUNG=last scripts/run_safe_pytest.sh --no-precompile --run-all {LADDER} && {TIMING_GATE}"
    o = mk([pick(gate={"cmd": gate, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    o.resident_serves = lambda: False
    assert o.run() == HUMAN, mk.lines
    assert decide(o, "P.1", "accept") == 0
    rec = o.led.state()["P.1"]["ab"]
    assert rec["ladder"] == {} and rec["profile"]["new"]["rc"] == 0  # the side ran the profile only
    assert o.ab_on_reuse(o.led.task("P.1"), rec) is None  # no resident runner, still timing only (F330)
    o.resident_serves = lambda: True
    assert o.ab_on_reuse(o.led.task("P.1"), rec) is None


def test_an_ab_side_measures_timing_only_without_a_resident_runner_too(mk, sandbox):
    """F330 (OWNER 2026-12-03, NB.1): the 'off' side is the committed default path, its accuracy, determinism and bit
    identity already recorded; an A/B side runs only the timing items (profiles, positions, executed-layer performance
    tests) whether or not a resident runner serves the spec; the accept gate judges the change once."""
    gate = (
        f"BRINGUP_RUNG=last scripts/run_safe_pytest.sh --no-precompile --run-all {LADDER} && TT_METAL_DEVICE_PROFILER=1 "
        f"scripts/run_safe_pytest.sh --run-all --no-precompile {PROFILE}"
    )
    o = mk([pick(gate={"cmd": gate, "metrics": {"device_ms_experts": "< 10"}})], CHANGE)
    o.resident_serves = lambda: False
    kinds = {k for _, k, _, _ in o.ab_items(o.led.task("P.1"))}
    assert "determinism" not in kinds and "ladder" not in kinds and "profile" in kinds, kinds


def test_the_off_side_is_reused_by_default_no_device_ab(mk):
    """F345 (owner 2026-12-06, MAXIMIZE MEASUREMENT REUSE): a pick's 'off' side is today's committed code, already
    measured: after a probe that pays, the pick waits for the decision with no A/B device run; accept runs the gate."""
    p = pick()
    del p["ab_off"]
    o = mk([p], CHANGE)
    assert o.run() == HUMAN
    rec = o.led.state()["P.1"]["ab"]
    assert rec.get("off") == "reused (F345)", rec
    assert not (o.run_dir / "ab" / "P.1" / "old").exists()  # nothing measured for 'off'
    assert any("off side reused (F345)" in line for line in mk.lines), mk.lines
    decide(o, "P.1", "accept")
    o.run()
    assert o.led.status("P.1") in ("PASS", "FAIL"), o.led.status("P.1")  # the accept ran the gate


def test_a_reused_off_side_pick_can_be_rejected(mk):
    """F345: a pick waiting with the off side reused has no A/B table; reject must still revert and close it
    (DeepSeek-V4.1 WR.1: KeyError 'table' in perf_reject)."""
    p = pick()
    del p["ab_off"]
    o = mk([p], CHANGE)
    assert o.run() == HUMAN
    decide(o, "P.1", "reject")
    o.run()
    assert o.led.status("P.1") == "REJECTED", o.led.status("P.1")


def test_the_perf_brief_runs_accuracy_once_through_gate_check_when_the_off_side_is_reused():
    """F347 (DeepSeek-V4.1 IL.2): with the off side reused (F345, the default) the accept keeps the agent's gate --check
    units, so the brief must not also send the gate's commands through `orchestrator measure` (every wall ran twice)."""
    import yaml

    perf = yaml.safe_load((Path(__file__).parents[1] / "briefs" / "roles.yaml").read_text())["perf"]
    flat = " ".join(perf.split())
    assert "through your `gate $task_id --check`" in flat
    assert "never run the same commands through `orchestrator measure` as well" in flat
    assert "Only when tasks.yaml sets `ab_off: measure`" in flat
    assert "with `ab_off: measure` do not run the whole gate" in flat
