# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F313 (2026-12-01, DeepSeek-V4.1): tasks.yaml grows with every task and passed the repo's 500 KB hook (528 KB at
GE.1 / CL.1), so no ledger commit went through. Passed tasks move unchanged into tasks.archive/NNNN.yaml chunks; the
Ledger reads both as one list and writes every task back to the file that holds it. CPU only."""

import yaml

from models.demos.common.bringup.core.chunked import CHUNK_BYTES, REPO_LIMIT_BYTES
from models.demos.common.bringup.core.ledger import Ledger


def task(tid: str, deps=(), pad: int = 0) -> dict:
    return {
        "id": tid,
        "title": f"task {tid} " + "x" * pad,
        "deps": list(deps),
        "gate": {"cmd": f"true {tid}", "metrics": {}},
    }


def make(tmp_path, n: int, pad: int = 0, passed: int = 0) -> Ledger:
    led = Ledger(tmp_path / "ledger")
    ids = [f"T.{i}" for i in range(n)]
    led.write_tasks({"version": 1, "tasks": [task(t, [ids[i - 1]] if i else [], pad) for i, t in enumerate(ids)]})
    for t in ids[:passed]:
        led.update(t, status="PASS")
    return led


def test_archive_keeps_every_task_and_field(tmp_path):
    led = make(tmp_path, 40, pad=200, passed=30)
    before = led.load_spec()
    moved = led.archive_tasks()
    assert moved == [f"T.{i}" for i in range(30)]
    after = led.load_spec()
    assert after == before  # same list, same order (the passed tasks were the first ones here), same top-level keys
    live = yaml.safe_load(led.tasks_path.read_text())
    assert [t["id"] for t in live["tasks"]] == [f"T.{i}" for i in range(30, 40)] and live["version"] == 1
    assert led.archive_files() and led.validate() == []
    assert set(led.archive_files()) <= set(led.record_paths())  # committed with the ledger


def test_archive_chunks_stay_below_the_limit(tmp_path):
    led = make(tmp_path, 120, pad=6000, passed=120)  # ~720 KB of passed tasks
    led.archive_tasks()
    files = led.archive_files()
    assert len(files) >= 3
    assert all(f.stat().st_size <= CHUNK_BYTES + 8 * 1024 for f in files)  # one task may overshoot a chunk a little
    assert len(led.tasks()) == 120


def test_write_tasks_puts_each_task_back_where_it_lives(tmp_path):
    led = make(tmp_path, 10, passed=6)
    led.archive_tasks()
    (arch,) = led.archive_files()
    arch_text = arch.read_text()
    # a new task (the orchestrator's _place_fixes way: load_spec, insert, write_tasks) goes to tasks.yaml
    spec = led.load_spec()
    spec["tasks"].insert(7, task("FIX.1", ["T.5"]))
    spec["tasks"][8]["deps"].append("FIX.1")
    led.write_tasks(spec)
    assert arch.read_text() == arch_text  # untouched archive file is not rewritten
    live_ids = [t["id"] for t in yaml.safe_load(led.tasks_path.read_text())["tasks"]]
    assert "FIX.1" in live_ids and "T.0" not in live_ids
    assert led.task("T.7")["deps"] == ["T.6", "FIX.1"]
    # a change to an archived task (freeze's update_task_def) is written into its archive file
    led.update_task_def("T.2", frozen={"files": {"a.py": "0" * 64}})
    assert "frozen" in led.task("T.2") and "frozen" in arch.read_text()
    assert "T.2" not in [t["id"] for t in yaml.safe_load(led.tasks_path.read_text())["tasks"]]
    assert led.validate() == []


def test_validate_flags_a_tasks_file_over_the_repo_limit(tmp_path):
    led = make(tmp_path, 100, pad=6000)
    assert led.tasks_path.stat().st_size > REPO_LIMIT_BYTES
    errs = led.validate()
    assert any("over the repo's 500 KB limit" in e and "archive-tasks" in e for e in errs)


def test_duplicate_id_across_archive_and_tasks_is_refused(tmp_path):
    led = make(tmp_path, 4, passed=2)
    led.archive_tasks()
    live = yaml.safe_load(led.tasks_path.read_text())
    live["tasks"].append(task("T.0"))
    led.tasks_path.write_text(yaml.safe_dump(live, sort_keys=False))
    assert any("duplicate task id T.0" in e for e in led.validate())


def test_validate_refuses_a_gate_that_only_checks_its_own_report(tmp_path):
    """F314 (DeepSeek-V4.1 C12.1): the gate removes results/<task>_*.md before it runs (F292 / F300), so a gate that
    only does `test -s results/<task>_report.md` can never pass; validate names it."""
    led = Ledger(tmp_path / "ledger")
    bad = task("C.1")
    bad["gate"]["cmd"] = "test -s ledger/results/C.1_report.md"
    good = task("C.2")
    good["gate"]["cmd"] = "scripts/run_safe_pytest.sh t.py && test -s ledger/results/C.2_report.md"
    other = task("C.3")
    other["gate"]["cmd"] = "test -s ledger/results/C.1_report.md"  # another task's report is not removed by C.3's gate
    led.write_tasks({"tasks": [bad, good, other]})
    errs = led.validate()
    assert any(e.startswith("C.1: the gate checks results/C.1_") for e in errs)
    assert not any(e.startswith(("C.2:", "C.3:")) for e in errs)
