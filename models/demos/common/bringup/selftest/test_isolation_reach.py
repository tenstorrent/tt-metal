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
from models.demos.common.bringup.core.gate import gate_units, run_gate, run_name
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


def test_a_docstring_only_change_of_an_unreached_function_passes(sandbox):
    """F357 (DeepSeek-V4.1 TK.1, 2026-12-15): a function whose docstring line was replaced (body unchanged) was
    reported "not reached": the removed docstring line was judged as code. Removed lines now match HEAD's docstrings."""
    toy(sandbox)
    edit(sandbox, "def other(x):\n", 'def other(x):\n    """Old words."""\n')
    sandbox.git("commit", "-q", "-am", "doc")
    edit(sandbox, '"""Old words."""', '"""New words."""')
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    edit(sandbox, "return x - 1", "return -1 + x")  # a real change of other(): still caught
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any(f"{IMPL}:other" in ln for ln in res.lines), res.summary()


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


def test_an_unrun_branch_of_a_reached_function_is_a_note_not_a_failure(sandbox):
    """F344 (owner 2026-12-06, DeepSeek-V4.1 IQ.1): a changed branch only a non-default setting takes, inside a
    function the isolation test enters, is reported; the gate passes. A function never entered still fails."""
    toy(sandbox)
    edit(sandbox, "def reached(x):\n", "def reached(x):\n    if x < -100:\n        return 0\n")
    sandbox.git("add", "-A")
    sandbox.git("commit", "-q", "-m", "branch")
    edit(sandbox, "        return 0\n", "        return -1\n")
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    assert any("note:" in ln and "branch not run" in ln for ln in res.lines), res.summary()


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
        from models.demos.common.bringup.testing import isolation_trace

        isolation_trace.stop()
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


# F341: a model whose load builds a pool and a long-lived thread before any isolation item runs
THREADS_IMPL = """\
import queue
import threading
from concurrent.futures import ThreadPoolExecutor


def at_load(x):
    return x * 2


def on_pool(x):
    return x + 1


def on_thread(x):
    return x - 1


def never(x):
    return x * 3


class Model:
    def __init__(self):
        self.v = at_load(1)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="toy-pool")
        self.pool.submit(int, 0).result()  # its worker runs before the test
        self.q, self.out = queue.Queue(), queue.Queue()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            x = self.q.get()
            self.out.put(on_thread(x))
"""
THREADS_LOAD = """\
import importlib.util
from pathlib import Path

from models.demos.common.bringup.testing import batch

_s = importlib.util.spec_from_file_location("toy_impl", Path(__file__).resolve().parents[1] / "tt" / "impl.py")
impl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(impl)


def model():
    return batch.shared_model("MESH", [0], seq=1, lm_head=False, load=lambda seq, head: impl.Model())
"""
THREADS_TEST = """\
from toy_load import impl, model

ISOLATION_TEST = True
M = model()  # the model loads (its pool and its thread start) before the test


def test_slots():
    m = model()
    assert m.pool.submit(impl.on_pool, 1).result() == 2
    m.q.put(5)
    assert m.out.get(timeout=10) == 4
"""
WARM_TEST = """\
from toy_load import model


def test_warm():
    assert model().v == 2
"""


def toy_threads(sandbox):
    sandbox.write_spec(model_dir=TOY)
    for d in ("tt", "tests"):
        (sandbox.repo / TOY / d).mkdir(parents=True)
    (sandbox.repo / IMPL).write_text(THREADS_IMPL)
    (sandbox.repo / TOY / "tests" / "toy_load.py").write_text(THREADS_LOAD)
    (sandbox.repo / TEST).write_text(THREADS_TEST)
    (sandbox.repo / TOY / "tests" / "test_warm.py").write_text(WARM_TEST)
    sandbox.git("add", "-A")
    sandbox.git("commit", "-q", "-m", "toy")


RUN_THREADS = (
    f"{PY} -c \"import sys, pytest; sys.path.insert(0, '{TOY}/tests'); "
    f"sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '{TEST}']))\""
)


def test_code_on_threads_from_before_the_test_and_at_load_is_reached(sandbox):
    """F341 (HS.1): a function run on a pool and on a long-lived thread that both started before the test, and the
    model's load-time code, are reached (a plain process: the tracer starts with it); never-run code is not."""
    toy_threads(sandbox)
    edit(sandbox, "return x * 2", "y = x * 2\n    return y")  # at_load: the model's load
    edit(sandbox, "return x + 1", "return 1 + x")  # on_pool: the pool's worker (started at the load)
    edit(sandbox, "return x - 1", "return -1 + x")  # on_thread: the model's long-lived thread
    edit(sandbox, "self.v = at_load(1)", "self.v = at_load(1)\n        self.w = 0")  # Model.__init__
    led = sandbox.tasks(task("A.1", RUN_THREADS, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    assert any("isolation reach (F339" in ln and "4 changed function(s)" in ln for ln in res.lines), res.summary()

    edit(sandbox, "return x * 3", "return 3 * x")  # never: nothing runs it
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL", res.summary()
    missed = [ln.strip() for ln in res.lines if "not reached:" in ln]
    assert missed == [f"not reached: {IMPL}:never (lines 20-20)"], res.summary()


def test_the_resident_runner_counts_the_load_and_the_threads_of_an_earlier_run(sandbox, tmp_path, monkeypatch):
    """F341: the resident runner: the model loads (its pool and thread start) in a run before the isolation run;
    the isolation run's record holds the load and the threads' hits. The process then serves another traced request
    of the same files; an untraced run that uses the model quiets the tracer: the next traced request asks for a
    fresh process (core/batch._drive_resident)."""
    from models.demos.common.bringup.selftest.test_resident import FP
    from models.demos.common.bringup.testing import batch as TB
    from models.demos.common.bringup.testing import isolation_trace as IT
    from models.demos.common.bringup.testing import resident as TR
    from models.demos.common.bringup.testing import weights as W

    toy_threads(sandbox)
    edit(sandbox, "return x * 2", "return 2 * x")
    p = isolation.plan(sandbox.spec, {"id": "A.1", "paths": [TOY]})
    results = tmp_path / "results"
    d = tmp_path / "res"
    monkeypatch.setenv("BRINGUP_RESIDENT_DIR", str(d))
    monkeypatch.setitem(TB._LOADS, "n", 0)  # a new process (earlier selftests loaded models in this one)
    monkeypatch.syspath_prepend(str(sandbox.repo / TOY / "tests"))
    common = ["-p", "no:cacheprovider", "-q", "--rootdir", str(sandbox.repo)]

    def entry(name, test):
        return {"name": name, "env": {}, "args": [str(sandbox.repo / test)] + common, "run_all": True,
                "log": str(tmp_path / f"{name}.log")}  # fmt: skip

    entries = [entry("u.0", f"{TOY}/tests/test_warm.py"), entry("u.1", TEST)]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"entries": entries}))
    env = dict(isolation.env(sandbox.spec, p), **{M.TASK_ENV: "A.1", M.RESULTS_ENV: str(results)})
    try:
        s = TR.Server("MESH", (1, 1), d, run=TB.run_plan, fingerprint=FP(), mesh_memory=lambda m: {})
        s.launch_env = {}
        assert IT.needs_fresh(d, env, entries) is not None  # no traced process yet
        TR._write(d / "queue" / "r1.json", {"id": "r1", "plan": str(plan), "env": env, "fresh": False, "t_submit": 0})
        assert s.serve(poll=0.01, max_idle=0.3) == "idle"
        reply = json.loads((d / "done" / "r1.json").read_text())
        assert reply["rc"] == 0, (tmp_path / "u.1.log").read_text()
        rec = M.load("A.1", results)["isolation_reach_test_iso"]
        hit = set(rec["hits"][str(sandbox.repo / IMPL)])
        assert {7, 11, 15} <= hit and 19 not in hit, rec  # at_load, on_pool, on_thread; never
        ok, lines = isolation.judge(sandbox.spec, {"id": "A.1"}, p, M.load("A.1", results), [("A.1", RUN_THREADS)])
        assert ok, lines
        assert IT.needs_fresh(d, env, entries) is None  # this process traced its model's load: it serves the next
        assert IT.needs_fresh(d, env, entries[:1]) is None  # (no isolation run: any process)

        plan2 = tmp_path / "plan2.json"  # an untraced run that uses the held model
        plan2.write_text(json.dumps({"entries": [dict(entries[0], name="w.0", log=str(tmp_path / "w.0.log"))]}))
        TR._write(d / "queue" / "r2.json", {"id": "r2", "plan": str(plan2), "env": {M.TASK_ENV: "B.1",
                  M.RESULTS_ENV: str(results)}, "fresh": False, "t_submit": 1})  # fmt: skip
        assert s.serve(poll=0.01, max_idle=0.3) == "idle"
        assert json.loads((d / "done" / "r2.json").read_text())["rc"] == 0
        st = json.loads((d / IT.STATE).read_text())
        assert st["spent"] and not st["clean"], st
        assert IT.needs_fresh(d, env, entries) is not None
    finally:
        IT.stop()
        W.enable(False)
        W.clear()
        TB.release()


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


TEST2 = f"{TOY}/tests/test_iso_served.py"
TEST2_TEXT = (
    TEST_TEXT.split("\n\n\ndef test_slots")[0].format(mark="True")
    + "\n\n\ndef test_served():\n    assert impl.other(1) == 0\n"
)
RUN2 = RUN.replace(TEST, TEST2)


def test_an_isolation_unit_run_by_gate_unit_counts_at_continue(sandbox):
    """DeepSeek-V4.1 HS.3 (2026-12-05): an isolation unit added to a failed gate and run alone (`gate --unit`, its own
    process) records its hits in its unit record (the delta), and `gate --continue` (every unit kept) judges the hits of
    every kept isolation unit: the first unit's and the added one's."""
    toy(sandbox)
    edit(sandbox, "return x + 1", "return 1 + x")  # reached(): test_iso's test_slots
    edit(sandbox, "return x - 1", "return -1 + x")  # other(): only the added unit's test reaches it
    led = sandbox.tasks(task("A.1", RUN, paths=[TOY]))
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "FAIL" and any(f"not reached: {IMPL}:other" in ln for ln in res.lines), res.summary()

    (sandbox.repo / TEST2).write_text(TEST2_TEXT)
    led = sandbox.tasks(task("A.1", f"{RUN} && {RUN2}", paths=[TOY]))
    units = [u for u, _ in gate_units(led.tasks()["A.1"], led.tasks())]
    assert units == ["A.1#test_iso", "A.1#test_iso_served"], units
    res = run_gate(sandbox.spec, led, "A.1", units=["A.1#test_iso_served"])  # gate A.1 --unit A.1#test_iso_served
    assert res.verdict == "PASS", res.summary()
    rec = stamps.Delta(sandbox.spec.run_dir(run_name(led)), "A.1").get("A.1#test_iso_served")
    hits = rec["metrics"]["isolation_reach_test_iso_served"]
    assert [t.rsplit("/", 1)[-1] for t in hits["tests"]] == ["test_iso_served.py::test_served"]
    assert any(f.endswith(IMPL) and 8 in v for f, v in hits["hits"].items()), hits

    # gate A.1 --continue: the added unit kept (not run again), judged with both units' hits (the first gate's one unit
    # was named A.1, so A.1#test_iso runs here)
    res = run_gate(sandbox.spec, led, "A.1")
    assert res.verdict == "PASS", res.summary()
    assert res.reused == ["A.1#test_iso_served"], res.summary()
    assert any("2 changed function(s)" in ln and "A.1#test_iso, A.1#test_iso_served" in ln for ln in res.lines)


def test_test_files_under_the_model_roots_need_no_reach():
    """F346 (DeepSeek-V4.1 IL.1): a fork's unit test under ttnn/ttnn/bringup/<ns>/ is test code, not serving code."""
    from models.demos.common.bringup.core import isolation as I

    assert I.is_test_code("ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/test_qk_transposed.py")
    assert I.is_test_code("models/demos/x/tt/conftest.py")
    assert I.is_test_code("models/demos/x/tt/test_helpers.py")
    assert not I.is_test_code("ttnn/ttnn/bringup/ds41/indexer_score/indexer_score.py")
    assert not I.is_test_code("models/demos/x/tt/indexer.py")
