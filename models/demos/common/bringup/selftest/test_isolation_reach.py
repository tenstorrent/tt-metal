# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F339 (OWNER 2026-12-05): a gate's isolation tests must reach the code a change touches (core/isolation.py,
testing/isolation_trace.py). CPU only: a toy model in the sandbox, its isolation test run by plain pytest (a gate
unit's own process) and by the resident runner's run_plan (in this process)."""

import json

from models.demos.common.bringup.core import isolation
from models.demos.common.bringup.core import metrics as M
from models.demos.common.bringup.core import stamps
from models.demos.common.bringup.core.gate import run_gate
from models.demos.common.bringup.selftest.conftest import PY, record_cmd
from models.demos.common.bringup.selftest.test_core import task

TOY = "models/demos/toy"
IMPL = f"{TOY}/tt/impl.py"
TEST = f"{TOY}/tests/test_iso.py"
IMPL_TEXT = """\
def reached(x):
    return x + 1


def other(x):
    if x < 0:
        raise ValueError(x)
    return x - 1
"""
TEST_TEXT = """\
import importlib.util
from pathlib import Path

ISOLATION_TEST = {mark}

_s = importlib.util.spec_from_file_location("toy_impl", Path(__file__).resolve().parents[1] / "tt" / "impl.py")
impl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(impl)


def test_slots():
    assert impl.reached(1) == 2


def test_not_isolation():
    assert impl.other(1) == 0
"""
# (pytest through python -c: a gate never calls pytest directly)
RUN = f"{PY} -c \"import sys, pytest; sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '{TEST}']))\""


def toy(sandbox, mark='("test_slots",)', tests=True):
    """The toy model committed: tt/impl.py and (``tests``) its test file, test_slots its isolation test."""
    sandbox.write_spec(model_dir=TOY)
    (sandbox.repo / TOY / "tt").mkdir(parents=True)
    (sandbox.repo / IMPL).write_text(IMPL_TEXT)
    if tests:
        (sandbox.repo / TOY / "tests").mkdir()
        (sandbox.repo / TEST).write_text(TEST_TEXT.format(mark=mark))
    sandbox.git("add", "-A")
    sandbox.git("commit", "-q", "-m", "toy")


def edit(sandbox, old, new, path=IMPL):
    p = sandbox.repo / path
    p.write_text(p.read_text().replace(old, new))


def test_a_change_the_isolation_test_reaches_passes_and_one_it_does_not_fails(sandbox):
    toy(sandbox)
    edit(sandbox, "return x + 1", "y = x + 1\n    return y")
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    assert any("isolation reach (F339" in ln and "A.1" in ln for ln in res.lines), res.summary()
    hits = json.loads((led.results_dir / "A.1.json").read_text())["metrics"]["isolation_reach_test_iso"]
    assert [t.rsplit("/", 1)[-1] for t in hits["tests"]] == ["test_iso.py::test_slots"] and hits["value"] > 0

    sandbox.git("checkout", "--", IMPL)
    edit(sandbox, "return x - 1", "return -1 + x")  # other(): only the unmarked test calls it
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL", res.summary()
    assert any(f"not reached: {IMPL}:other (lines 8-8)" in ln for ln in res.lines), res.summary()

    sandbox.git("checkout", "--", IMPL)  # a comment only: nothing to reach
    edit(sandbox, "def other(x):\n", "def other(x):\n    # why\n")
    assert run_gate(sandbox.spec, led, "A.1").verdict == "PASS"


def test_a_raise_only_hunk_needs_its_function_reached(sandbox):
    toy(sandbox)
    edit(sandbox, "raise ValueError(x)", "raise ValueError(f'negative {x}')")
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any(f"{IMPL}:other" in ln for ln in res.lines), res.summary()
    # the owner's waiver passes it, reported (the unit kept: judged again, not run again)
    sandbox.write_spec(tests={"isolation_waivers": {"A.1": {"why": "a guard", "items": [f"{IMPL}:other"]}}})
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS" and any("WAIVED (owner" in ln for ln in res.lines), res.summary()
    assert res.reused == ["A.1"]  # kept with its hits


def test_a_gate_with_no_isolation_unit_fails(sandbox):
    toy(sandbox)
    edit(sandbox, "return x + 1", "return 1 + x")
    led = sandbox.tasks(task("A.1", record_cmd(pcc=1.0), paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any("runs no isolation test" in ln and TEST in ln for ln in res.lines)


def test_tasks_without_a_model_code_change_are_not_judged(sandbox):
    toy(sandbox)
    (sandbox.repo / TOY / "notes.md").write_text("x\n")
    led = sandbox.tasks(
        task("G.1", record_cmd(pcc=1.0)),  # a gate-only check: no paths
        task("D.1", record_cmd(pcc=1.0), paths=[TOY]),  # docs only
    )
    for tid in ("G.1", "D.1"):
        res = run_gate(sandbox.spec, led, tid)
        assert res.verdict == "PASS" and not any("F339" in ln for ln in res.lines), res.summary()
    assert isolation.plan(sandbox.spec, led.tasks()["D.1"]) is None


def test_a_model_without_isolation_tests_is_not_judged_yet(sandbox):
    toy(sandbox, tests=False)
    edit(sandbox, "return x + 1", "return 1 + x")
    assert isolation.plan(sandbox.spec, {"id": "A.1", "paths": [TOY]}) is None


def test_a_native_change_needs_the_python_entry_that_drives_it(sandbox):
    toy(sandbox)
    (sandbox.repo / TOY / "tt" / "kernel.cpp").write_text("int k() { return 1; }\n")
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any("isolation_reach: [<module>:<function>" in ln for ln in res.lines)
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY], isolation_reach=[f"{IMPL}:reached"]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS" and res.reused == [], res.summary()  # its kept pass traced nothing: run again
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY], isolation_reach=["models.demos.toy.tt.impl:other"]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any("none of their entries" in ln for ln in res.lines), res.summary()


def test_the_resident_runner_records_the_hits(sandbox, tmp_path):
    """The resident runner (testing/resident.Server over testing/batch.run_plan, here in this process): the
    request's environment turns the tracer on for its runs; the hits land in the run's results with its metrics."""
    from models.demos.common.bringup.selftest.test_resident import FP
    from models.demos.common.bringup.testing import batch as TB
    from models.demos.common.bringup.testing import resident as TR
    from models.demos.common.bringup.testing import weights as W

    toy(sandbox)
    edit(sandbox, "return x + 1", "return 1 + x")
    p = isolation.plan(sandbox.spec, {"id": "A.1", "paths": [TOY]})
    assert p["py"] == [IMPL] and p["tests"] == [TEST]
    results = tmp_path / "results"
    plan = tmp_path / "plan.json"
    log = tmp_path / "run.log"
    args = [str(sandbox.repo / TEST), "-p", "no:cacheprovider", "-q", "--rootdir", str(sandbox.repo)]
    plan.write_text(
        json.dumps({"entries": [{"name": "u.0", "env": {}, "args": args, "run_all": True, "log": str(log)}]})
    )
    d = tmp_path / "res"
    try:
        s = TR.Server("MESH", (1, 1), d, run=TB.run_plan, fingerprint=FP(), mesh_memory=lambda m: {})
        s.launch_env = {}
        env = dict(isolation.env(sandbox.spec, p), **{M.TASK_ENV: "A.1", M.RESULTS_ENV: str(results)})
        TR._write(d / "queue" / "r1.json", {"id": "r1", "plan": str(plan), "env": env, "fresh": False, "t_submit": 0})
        assert s.serve(poll=0.01, max_idle=0.3) == "idle"
    finally:
        W.enable(False)
        W.clear()
        TB.release()
    reply = json.loads((d / "done" / "r1.json").read_text())
    assert reply["rc"] == 0, log.read_text()
    rec = M.load("A.1", results)["isolation_reach_test_iso"]
    assert rec["hits"] == {str(sandbox.repo / IMPL): [2]} and rec["tests"] == [f"{TEST}::test_slots"], rec
    assert "isolation_reach_test_iso" in reply["runs"]["u.0"]["metrics"]  # the unit's result, next to its metrics
    ok, lines = isolation.judge(sandbox.spec, {"id": "A.1"}, p, M.load("A.1", results), [("A.1", RUN)])
    assert ok, lines


def test_the_marker_changes_no_stamp_key(sandbox):
    """Marking a test re-runs nothing: the code key and the code-under-test key hash a test without its marker line."""
    toy(sandbox, tests=False)
    (sandbox.repo / TOY / "tests").mkdir()
    (sandbox.repo / TEST).write_text(TEST_TEXT.replace("ISOLATION_TEST = {mark}\n", ""))
    sandbox.git("add", "-A")
    sandbox.git("commit", "-q", "-m", "tests")
    spec = sandbox.spec
    before = stamps.code_key(spec.repo, spec), stamps.under_test_key(spec.repo, spec, [TOY], with_bytes=True)
    (sandbox.repo / TEST).write_text(TEST_TEXT.format(mark="True"))
    after = stamps.code_key(spec.repo, spec), stamps.under_test_key(spec.repo, spec, [TOY], with_bytes=True)
    assert after == before
    sandbox.git("commit", "-qam", "mark")
    assert stamps.keys_at(spec.repo, "HEAD", spec)[1] == before[0]
    edit(sandbox, "assert impl.reached(1) == 2", "assert impl.reached(2) == 3", TEST)  # a real edit still counts
    assert stamps.code_key(spec.repo, spec) != before[0]
