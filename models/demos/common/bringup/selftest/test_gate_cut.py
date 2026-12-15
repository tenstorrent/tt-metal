# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F356 (owner, binding: "A measurement is a set of units, each checkpointed and kept: a failed or cut unit costs only
itself, never the units beside it"). DeepSeek-V4.1 MW.1, 2026-12-15: the F285 performance group finished, the node was
lost in the accuracy group's process, and none of the finished units was recorded (they were recorded only when the
gate loop reached them in plan order); the accuracy group's plan also overwrote the performance group's results.
Now a group's units are recorded as soon as its process returns, each group has its own plan file, and `gate
--adopt-cut` (overseer only) keeps the finished units of a cut run whose evidence is complete. CPU only: the stand-in
safe runner of test_gate_one_process plays the batch process."""

import json
import os
import subprocess
import time

import pytest

from models.demos.common.bringup import resident
from models.demos.common.bringup.core import gate as G
from models.demos.common.bringup.core import stamps
from models.demos.common.bringup.selftest import test_gate_one_process as TG

T = "models/demos/common/bringup/tests/"
PROFILE = f"BRINGUP_PROFILE_WALL=1 {TG.R} {T}test_profile.py"
CMD = f"{TG.LADDER} && {TG.CONTRACT} && {PROFILE}"  # units: determinism (FIX.25), ladder, contract, profile
# (the stand-in runner: a profile metric, values from FAKE_VALUE, a pytest summary line in each passed unit's log,
# FAKE_KILL kills the process in that test's run)
FAKE = (
    TG.FAKE.replace(
        '"test_ckv_codec.py": "codec_ok"}', '"test_ckv_codec.py": "codec_ok", "test_profile.py": "profile_ok"}'
    )
    .replace("VALUE = {}", 'VALUE = json.loads(os.environ.get("FAKE_VALUE") or "{}")')
    .replace(
        '("E   AssertionError: injected\\n" if rc else ""))',
        '("E   AssertionError: injected\\n" if rc else "======= 1 passed in 1.00s =======\\n"))',
    )
    .replace(
        '        rc = one(e["args"][0])\n',
        "        if os.environ.get('FAKE_KILL') == e['args'][0].rsplit('/', 1)[-1]:\n"
        "            out['running'] = e['name']\n"
        "            Path(str(plan_path) + '.results.json').write_text(json.dumps(out))\n"
        "            os.kill(os.getpid(), 9)\n"
        '        rc = one(e["args"][0])\n',
    )
)


class NodeLost(RuntimeError):
    pass


@pytest.fixture
def cut(sandbox, monkeypatch, tmp_path):
    """A gate of two groups (the performance unit first, F285; then determinism, ladder, contract in one process)."""
    assert FAKE.count("profile_ok") == 1 and "FAKE_VALUE" in FAKE and "FAKE_KILL" in FAKE and "1 passed" in FAKE
    calls = TG._setup(sandbox, monkeypatch, tmp_path)
    (sandbox.repo.parent / "fake_runner.py").write_text(FAKE)
    (sandbox.repo / "src").mkdir()
    (sandbox.repo / "src/impl.py").write_text("x = 1\n")
    sandbox.write_spec(tests={"one_process": True})
    task = TG._gate(CMD)
    task["gate"]["metrics"].pop("gate_model_loads")
    task["gate"]["metrics"].pop("served_bytes_differ")  # (no unit of this gate records it)
    led = sandbox.tasks(task)
    monkeypatch.delenv("BRINGUP_TASK", raising=False)
    units = [u for u, _ in G.gate_units(led.tasks()["A.1"], led.tasks())]
    assert [u.split("#")[1] for u in units] == ["test_determinism", "test_ladder", "test_contract", "test_profile"]
    return calls, led, units


def _lose_node_in_group(monkeypatch, k: int, run_it: bool):
    """The gate process dies in its k-th group: before its process (``run_it`` False) or right after it returned, before
    anything else (the node lost; the live record stays, as no finally runs on a lost node)."""
    real, seen = G._run_group, []

    def group(*a, **kw):
        seen.append(1)
        if len(seen) == k:
            if run_it:
                real(*a, **kw)
            raise NodeLost("node lost")
        return real(*a, **kw)

    close = G._live_gate.close
    monkeypatch.setattr(G, "_run_group", group)
    monkeypatch.setattr(G._live_gate, "close", lambda self: None)

    def back():  # the node is back
        monkeypatch.setattr(G, "_run_group", real)
        monkeypatch.setattr(G._live_gate, "close", close)

    return back


def _dead_live_record(sandbox, led):
    """The cut gate's live record names a process that is gone."""
    p = subprocess.Popen(["true"])
    p.wait()
    for f in (sandbox.spec.run_dir(G.run_name(led)) / "live").glob("gate-*.json"):
        f.write_text(json.dumps(dict(json.loads(f.read_text()), pid=p.pid)))


def _adopt(sandbox, led, monkeypatch):
    rc, lines = G.adopt_cut(sandbox.spec, led, "A.1")
    return rc, {ln.split(":", 1)[0].strip(): ln for ln in lines if ln.startswith("  A.1#")}, lines


# ---------------------------------------------------------------- FIX 1: a group's units recorded when it returns
def test_a_lost_node_in_the_second_group_keeps_the_first_groups_units(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = cut
    back = _lose_node_in_group(monkeypatch, 2, run_it=False)
    with pytest.raises(NodeLost):
        G.run_gate(sandbox.spec, led, "A.1")
    assert "test_profile" in calls.read_text()  # the performance group ran first (F285)
    states = G.unit_states(sandbox.spec, led, "A.1")
    assert states == {det: "not run", ladder: "not run", contract: "not run", profile: "PASS"}, states
    assert dict(G.delta_status(sandbox.spec, led, "A.1"))[profile].startswith("kept")
    # the next gate runs only the rest, in one process
    back()
    calls.write_text("")
    res = G.run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    assert profile in res.reused and "test_profile" not in calls.read_text(), calls.read_text()


def test_a_second_group_that_dies_leaves_the_first_groups_units_kept(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = cut
    monkeypatch.setenv("FAKE_KILL", "test_ladder.py")  # the accuracy group's process is killed in the ladder run
    res = G.run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL"
    states = G.unit_states(sandbox.spec, led, "A.1")
    assert states == {det: "PASS", ladder: "FAIL", contract: G.NOT_RUN, profile: "PASS"}, states
    assert f"# {contract}: {G.NOT_RUN}" in res.log.read_text()


def test_two_groups_keep_their_own_plan_and_results(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = cut
    res = G.run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    d = res.log.parent / f"{res.log.stem}.shared"
    got = {}
    for n in (1, 2):
        runs = json.loads((d / f"plan.{n}.json.results.json").read_text())["runs"]
        got[n] = sorted(runs)
        side = json.loads((d / f"plan.{n}.json{G.GROUP_SIDE}").read_text())
        assert set(side["units"]) == {r.rsplit(".", 1)[0] for r in runs} and side["under_test"] and side["t0"]
    assert got == {1: [f"{profile}.0"], 2: sorted([f"{det}.0", f"{ladder}.0", f"{contract}.0"])}, got
    assert not (d / "plan.json").exists()
    assert (d / "process.1.log").exists() and (d / "process.2.log").exists()


# ---------------------------------------------------------------- FIX 2: gate --adopt-cut
def _cut_in_accuracy_group(cut, sandbox, monkeypatch, **env):
    calls, led, units = cut
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    back = _lose_node_in_group(monkeypatch, 2, run_it=True)
    with pytest.raises(NodeLost):
        G.run_gate(sandbox.spec, led, "A.1")
    back()
    _dead_live_record(sandbox, led)
    for k in env:
        monkeypatch.delenv(k)
    return calls, led, units


def test_adopt_cut_keeps_finished_units_and_refuses_a_running_one(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = _cut_in_accuracy_group(
        cut, sandbox, monkeypatch, FAKE_KILL="test_contract.py"
    )
    assert G.unit_states(sandbox.spec, led, "A.1") == {
        det: "not run",
        ladder: "not run",
        contract: "not run",
        profile: "PASS",
    }
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    assert rc == 0, lines
    assert "ADOPTED (rc 0 in plan.2.json's results" in by[det] and "NOT" not in by[det], lines
    assert "NOT" not in by[ladder] and "code under test: the key recorded with the run" in by[ladder], lines
    assert "NOT ADOPTED: its run" in by[contract] and "was running when the gate was cut" in by[contract], lines
    assert "NOT ADOPTED: already kept" in by[profile], lines
    states = G.unit_states(sandbox.spec, led, "A.1")
    assert states == {det: "PASS", ladder: "PASS", contract: "not run", profile: "PASS"}, states
    sids = {
        u: sid
        for u, _, _, sid in G.unit_stamps(
            sandbox.spec, led.tasks()["A.1"], G.gate_env(sandbox.spec, led, "A.1"), led.tasks()
        )
    }
    rec = stamps.Store(sandbox.spec.run_dir(G.run_name(led))).get(det, sids[det])
    assert rec["verdict"] == "PASS" and "adopted (F356)" in rec["adopted"]
    # the gate then runs only the unit that was cut
    calls.write_text("")
    res = G.run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    ran = calls.read_text()
    assert "test_contract" in ran and "test_ladder" not in ran and "test_determinism" not in ran, ran
    # a second adopt finds nothing new to adopt
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    assert all("NOT ADOPTED" in x for x in by.values()), lines


def test_adopt_cut_refuses_a_unit_whose_metrics_miss_a_limit(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = _cut_in_accuracy_group(
        cut, sandbox, monkeypatch, FAKE_VALUE=json.dumps({"ladder_failed": 3})
    )
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    assert "NOT ADOPTED: metrics miss a gate limit" in by[ladder] and "ladder_failed = 3" in by[ladder], lines
    assert "NOT" not in by[det] and "NOT" not in by[contract], lines
    assert G.unit_states(sandbox.spec, led, "A.1")[ladder] == "not run"


def test_adopt_cut_refuses_after_a_code_change(cut, sandbox, monkeypatch):
    calls, led, (det, ladder, contract, profile) = _cut_in_accuracy_group(cut, sandbox, monkeypatch)
    (sandbox.repo / "src/impl.py").write_text("x = 2\n")  # the code under test changed after the run
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    for u in (det, ladder, contract):
        assert "NOT ADOPTED: the code under test changed since the run" in by[u], lines
    assert G.unit_states(sandbox.spec, led, "A.1")[det] == "not run"
    (sandbox.repo / "src/impl.py").write_text("x = 1\n")  # the same code again: adopted
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    assert all("NOT" not in by[u] for u in (det, ladder, contract)), lines


def test_adopt_cut_is_refused_to_an_agent_and_while_the_gate_runs(cut, sandbox, monkeypatch):
    calls, led, units = _cut_in_accuracy_group(cut, sandbox, monkeypatch)
    monkeypatch.setenv("BRINGUP_TASK", "A.1")
    rc, _, lines = _adopt(sandbox, led, monkeypatch)
    assert rc == 2 and "overseer" in lines[0]
    monkeypatch.delenv("BRINGUP_TASK")
    for f in (sandbox.spec.run_dir(G.run_name(led)) / "live").glob("gate-*.json"):
        f.write_text(json.dumps(dict(json.loads(f.read_text()), pid=os.getpid())))
    rc, _, lines = _adopt(sandbox, led, monkeypatch)
    assert rc == 2 and "still going" in lines[0]


def test_adopt_cut_of_a_run_before_f356_by_its_logs_results_and_resident_request(cut, sandbox, monkeypatch):
    """MW.1's case: no key recorded beside the plans, the performance group's results overwritten (only the unit logs
    and results/<task>.json are left): adopted by the logs' pytest summaries, the task's metrics, the files' mtimes and
    the run's resident-runner request environment; never without that environment, never after a code change."""
    calls, led, (det, ladder, contract, profile) = _cut_in_accuracy_group(cut, sandbox, monkeypatch)
    d = G.log_dir(sandbox.spec, led) / "A.1.shared"
    for p in d.glob("plan.*"):
        p.unlink()  # (before F356: no side record; the plan's results overwritten by another group's)
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    for u in (det, ladder, contract):
        assert "NOT ADOPTED: the run's environment was not recorded" in by[u], lines
    req = resident.state_dir(sandbox.spec) / "active" / "20261215-073259-e918ef.json"
    req.parent.mkdir(parents=True)
    req.write_text(json.dumps({"plan": str(d / "plan.2.json"), "env": G.gate_env(sandbox.spec, led, "A.1")}))
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    assert any("code under test checked by mtime (no key was recorded with this run): no file" in x for x in lines)
    for u in (det, ladder, contract):
        assert "NOT" not in by[u] and "ends with pytest passed" in by[u] and "delta only" in by[u], lines
    assert G.unit_states(sandbox.spec, led, "A.1") == dict.fromkeys((det, ladder, contract, profile), "PASS")
    # a code change after the run (by mtime): refused
    for u in (det, ladder, contract):
        stamps.Delta(sandbox.spec.run_dir(G.run_name(led)), "A.1").drop([u])
    time.sleep(0.01)
    (sandbox.repo / "src/impl.py").write_text("x = 1\n")  # (the same bytes, a newer mtime: it may have changed)
    rc, by, lines = _adopt(sandbox, led, monkeypatch)
    for u in (det, ladder, contract):
        assert "NOT ADOPTED: the code under test may have changed since the run (by mtime" in by[u], lines


def test_a_pytest_summary_decides_a_logs_evidence():
    ok = "x\n========== 1 passed, 2 warnings in 363.17s (0:06:03) ==========\n"
    assert G._pytest_passed(ok, 1) is None
    assert "1 failed" in G._pytest_passed("== 1 failed, 1 passed in 3.00s ==\n", 1)
    assert "does not end" in G._pytest_passed(ok + "ISOLATION chunk 7\n", 1)
    assert "2 run(s)" in G._pytest_passed(ok, 2)
    assert "error" in G._pytest_passed("== 1 passed, 1 error in 3.00s ==\n", 1)
