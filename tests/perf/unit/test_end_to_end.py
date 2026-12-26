# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Runs the whole session flow against fake_benchmark.py instead of a device binary."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from tests.perf import compare as cmp
from tests.perf import golden as golden_io
from tests.perf import contract, registry, runner, session, update
from tests.perf import __main__ as cli
from tests.perf.registry import Suite
from tests.perf.unit.expect import expect_error  # noqa: F401

FAKE = Path(__file__).with_name("fake_benchmark.py")
METRIC = {"name": "IterationTime", "decl": "unit=s;better=lower;aggregate=min"}
ENV = "wh_n300_civ2"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")
    monkeypatch.setattr(runner, "BINARY_ROOT", tmp_path)
    wrapper = tmp_path / "bench"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE} "$@"\n')
    wrapper.chmod(0o755)
    plan = tmp_path / "plan.json"
    monkeypatch.setenv("FAKE_BENCH_PLAN", str(plan))

    def make(runs, golden_cases=None, policy=cmp.Policy(5, 5)):
        plan.write_text(json.dumps({"metric": METRIC, "runs": runs}))
        suite = Suite(name="fake", binary=wrapper, golden=tmp_path / "golden.json", policy=policy, repetitions=2)
        if golden_cases is not None:
            metrics = {"IterationTime": session.MetricSpec("s", "lower", "min")}
            golden = golden_io.Golden("fake")
            golden.environments[ENV] = golden_io.Environment(metrics=metrics, repetitions=2, cases=golden_cases)
            golden_io.save(golden, suite.golden)
        return suite

    return make, plan


def test_regression_is_retried_with_an_exact_filter_and_fails_when_it_repeats(setup):
    make, plan = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}, "BM/a/k:2/manual_time": {"IterationTime": 1e-6}}
    suite = make([{"BM/a/k:1/manual_time": 1.2e-6, "BM/a/k:2/manual_time": 1e-6}], golden)
    record = session.execute(suite, ENV)
    calls = json.loads(plan.with_suffix(".calls").read_text())
    assert len(calls) == 2 and "--benchmark_filter=^(BM/a/k:1/manual_time)$" in calls[1]
    assert "--benchmark_repetitions=2" in calls[0]
    _, comparison = session.evaluate(record, suite)
    assert {r.case: r.status for r in comparison.results}["BM/a/k:1/manual_time"] == "REGRESSION"
    assert record.context == {"iommu": "on", "aiclk_mhz": "1000"}
    saved = session.Record.load(session.output_dir("fake", ENV) / "measurements.json")
    assert saved.retry == record.retry and saved.cases == record.cases


def test_noise_spike_passes_after_retry(setup):
    make, _ = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}}
    suite = make([{"BM/a/k:1/manual_time": 1.2e-6}, {"BM/a/k:1/manual_time": 1.01e-6}], golden)
    record = session.execute(suite, ENV)
    golden_doc, comparison = session.evaluate(record, suite)
    assert session.failures(record, suite, golden_doc, comparison) == []


def test_broad_shift_is_not_rerun(setup):
    make, plan = setup
    cases = [f"BM/a/k:{i}/manual_time" for i in range(4)]
    golden = {case: {"IterationTime": 1e-6} for case in cases}
    suite = make([{cases[0]: 0.8e-6, cases[1]: 0.8e-6, cases[2]: 1e-6, cases[3]: 1e-6}], golden)
    record = session.execute(suite, ENV)
    assert len(json.loads(plan.with_suffix(".calls").read_text())) == 1
    assert record.retry == {} and record.retry_skipped == 2


def test_update_from_record_writes_confirmed_improvement(setup):
    make, _ = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}, "BM/a/k:2/manual_time": {"IterationTime": 1e-6}}
    suite = make(
        [{"BM/a/k:1/manual_time": 0.8e-6, "BM/a/k:2/manual_time": 1e-6}, {"BM/a/k:1/manual_time": 0.82e-6}], golden
    )
    record = session.execute(suite, ENV)
    golden_doc, comparison = session.evaluate(record, suite)
    session.update_golden(record, suite, golden_doc, comparison, force=False, source="test")
    reloaded = golden_io.load(suite.golden, "fake").environments[ENV]
    assert reloaded.cases["BM/a/k:1/manual_time"] == {"IterationTime": 8.2e-07}
    assert reloaded.cases["BM/a/k:2/manual_time"] == {"IterationTime": 1e-06}
    assert reloaded.provenance["source"] == "test"


def test_first_recording_of_a_new_suite_needs_force_and_report_only_suites_pass_meanwhile(setup, expect_error):
    make, _ = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}], policy=cmp.Policy(5, 5, enforce=False))
    record = session.execute(suite, ENV)
    golden_doc, comparison = session.evaluate(record, suite)
    assert session.failures(record, suite, golden_doc, comparison) == []
    with expect_error(update.UpdateRefused):
        session.update_golden(record, suite, golden_doc, comparison, force=False, source="test")
    session.update_golden(record, suite, golden_doc, comparison, force=True, source="test")
    assert golden_io.load(suite.golden, "fake").environments[ENV].cases == {
        "BM/a/k:1/manual_time": {"IterationTime": 1e-06}
    }


def test_report_only_suite_still_fails_on_benchmark_errors(setup):
    make, _ = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}}
    suite = make([{"BM/a/k:1/manual_time": None}], golden, policy=cmp.Policy(5, 5, enforce=False))
    record = session.execute(suite, ENV)
    golden_doc, comparison = session.evaluate(record, suite)
    assert session.failures(record, suite, golden_doc, comparison) == ["1 ERROR"]


def test_contract_suite_runs_one_process_per_repetition_with_templated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")
    monkeypatch.setattr(runner, "BINARY_ROOT", tmp_path)
    monkeypatch.setenv("DROP_ME", "1")
    binary = tmp_path / "compile_bench"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib\n"
        "assert 'DROP_ME' not in os.environ and pathlib.Path(os.environ['SCRATCH']).is_dir()\n"
        "pathlib.Path(os.environ['TT_PERF_OUTPUT']).write_text(json.dumps({\n"
        "    'context': {'perf.metric.compile_ms': 'unit=ms;better=lower;aggregate=min'},\n"
        "    'benchmarks': [{'name': 'compile/n:3', 'run_type': 'iteration', 'compile_ms': 100 + int(os.environ['SEED'])}],\n"
        "}))\n"
        "print(os.environ['SCRATCH'])\n"
    )
    binary.chmod(0o755)
    suite = Suite(
        name="compile",
        binary=binary,
        golden=tmp_path / "golden.json",
        policy=cmp.Policy(15, 15),
        kind="contract",
        process_repetitions=3,
        env={"SEED": "{rep}", "SCRATCH": "{scratch}"},
        env_unset=("DROP_ME",),
    )
    record = session.execute(suite, ENV)
    assert record.cases == {"compile/n:3": {"compile_ms": 100.0}} and record.repetitions == 3
    scratch = Path((session.output_dir("compile", ENV) / "run_rep0" / "run.log").read_text().strip())
    assert not scratch.exists()


def test_binary_outside_the_build_tree_is_refused(setup, expect_error, tmp_path, monkeypatch):
    make, _ = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    monkeypatch.setattr(runner, "BINARY_ROOT", tmp_path / "build")
    with expect_error(runner.RunError, "outside"):
        session.execute(suite, ENV)


@pytest.mark.parametrize("case_filter, message", [("a\nb", "control characters"), ("a(", "not a valid regex")])
def test_unsafe_case_filters_are_refused(setup, expect_error, case_filter, message):
    make, _ = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    with expect_error(runner.RunError, message):
        session.execute(suite, ENV, case_filter=case_filter)


def test_crashed_rerun_keeps_the_first_run_results(setup):
    make, _ = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}}
    suite = make([{"BM/a/k:1/manual_time": 1.2e-6}, "crash"], golden)
    record = session.execute(suite, ENV)
    assert record.retry == {} and "exited with 3" in record.retry_error
    saved = session.Record.load(session.output_dir("fake", ENV) / "measurements.json")
    assert saved.cases == record.cases and saved.retry_error == record.retry_error
    golden_doc, comparison = session.evaluate(record, suite)
    assert session.failures(record, suite, golden_doc, comparison) == ["1 REGRESSION"]


def test_a_filter_that_matches_nothing_fails_instead_of_passing(setup, expect_error):
    make, _ = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    with expect_error(runner.RunError, "ran no cases"):
        session.execute(suite, ENV, case_filter="no_such_case")


@pytest.mark.parametrize("field", ["repetitions: 0", "process_repetitions: 0"])
def test_suites_must_run_at_least_one_repetition(expect_error, tmp_path, field):
    path = tmp_path / "suites.yaml"
    path.write_text(
        f"s:\n  binary: b\n  golden: g.json\n  {field}\n  policy: {{regression_pct: 5, improvement_pct: 5}}\n"
    )
    with expect_error(registry.RegistryError, "at least one repetition"):
        registry.load(path)


def test_stale_output_from_an_earlier_run_is_not_reused(setup, expect_error, tmp_path):
    make, plan = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    session.execute(suite, ENV)
    # The benchmark now exits cleanly without writing output; the old run.json must not be picked up.
    (tmp_path / "bench").write_text("#!/bin/sh\nexit 0\n")
    with expect_error(runner.RunError, "wrote no output"):
        session.execute(suite, ENV)


def test_malformed_env_template_is_a_clear_error(expect_error, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")
    monkeypatch.setattr(runner, "BINARY_ROOT", tmp_path)
    binary = tmp_path / "bench"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    suite = Suite(
        name="c",
        binary=binary,
        golden=tmp_path / "g.json",
        policy=cmp.Policy(5, 5),
        kind="contract",
        env={"X": "{env[A][0]"},
    )
    with expect_error(runner.RunError, "malformed template"):
        session.execute(suite, ENV)


def test_a_declared_metric_a_case_does_not_report_is_rejected(setup, expect_error):
    make, plan = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    plan.write_text(
        json.dumps({"metric": METRIC, "runs": [{"BM/a/k:1/manual_time": 1e-6}], "unreported_metric": "Other"})
    )
    with expect_error(contract.ContractError, "does not report declared metrics"):
        session.execute(suite, ENV)


def test_output_with_fewer_repetitions_than_requested_is_rejected(setup, expect_error):
    make, plan = setup
    suite = make([{"BM/a/k:1/manual_time": 1e-6}])
    plan.write_text(
        json.dumps({"metric": METRIC, "runs": [{"BM/a/k:1/manual_time": 1e-6}], "ignore_repetitions": True})
    )
    with expect_error(contract.ContractError, "asked for 2 repetitions"):
        session.execute(suite, ENV)


def test_google_benchmark_suites_apply_env_and_env_unset(setup, monkeypatch):
    make, plan = setup
    suite = dataclasses.replace(make([{"BM/a/k:1/manual_time": 1e-6}]), env={"SET_ME": "on"}, env_unset=("DROP_ME",))
    monkeypatch.setenv("DROP_ME", "1")
    plan.write_text(
        json.dumps({"metric": METRIC, "runs": [{"BM/a/k:1/manual_time": 1e-6}], "echo_env": ["SET_ME", "DROP_ME"]})
    )
    record = session.execute(suite, ENV)
    assert record.context["env_SET_ME"] == "on" and record.context["env_DROP_ME"] == "unset"


def test_update_from_run_writes_nothing_when_any_record_is_refused(monkeypatch, tmp_path):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    metrics = {"t": session.MetricSpec("s", "lower", "min")}
    suites = {}
    records = []
    for name, value in (("ok", 0.5), ("bad", 2.0)):
        golden_path = tmp_path / f"{name}.json"
        golden = golden_io.Golden(name)
        golden.environments[ENV] = golden_io.Environment(metrics=metrics, repetitions=2, cases={"a": {"t": 1.0}})
        golden_io.save(golden, golden_path)
        suites[name] = Suite(name=name, binary=tmp_path / "b", golden=golden_path, policy=cmp.Policy(5, 5))
        record = session.Record(name, ENV, "abc", metrics, {"a": {"t": value}}, repetitions=2)
        record.save(tmp_path / f"{name}_measurements.json")
        records.append(tmp_path / f"{name}_measurements.json")
    before = {name: suites[name].golden.read_text() for name in suites}
    monkeypatch.setattr(cli, "load_registry", lambda: suites)
    monkeypatch.setattr(cli, "_download_run", lambda run_id, dest: records)
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")
    assert cli.main(["update", "--from-run", "1"]) == 1
    assert {name: suites[name].golden.read_text() for name in suites} == before


def test_a_case_that_errors_in_the_rerun_keeps_its_first_run_status(setup):
    make, _ = setup
    golden = {"BM/a/k:1/manual_time": {"IterationTime": 1e-6}}
    # The re-run's first repetition looks fine but its second one errors, so it cannot clear the regression.
    suite = make([{"BM/a/k:1/manual_time": 1.2e-6}, {"BM/a/k:1/manual_time": [1e-6, "error_last"]}], golden)
    record = session.execute(suite, ENV)
    assert record.retry == {} and list(record.retry_case_errors) == ["BM/a/k:1/manual_time"]
    golden_doc, comparison = session.evaluate(record, suite)
    assert session.failures(record, suite, golden_doc, comparison) == ["1 REGRESSION"]


def test_confirm_with_run_writes_only_cases_faster_in_both_runs(monkeypatch, tmp_path):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    metrics = {"t": session.MetricSpec("s", "lower", "min")}
    golden_path = tmp_path / "s.json"
    golden = golden_io.Golden("s")
    golden.environments[ENV] = golden_io.Environment(
        metrics=metrics, repetitions=2, cases={"a": {"t": 1.0}, "b": {"t": 1.0}}
    )
    golden_io.save(golden, golden_path)
    suites = {"s": Suite(name="s", binary=tmp_path / "b", golden=golden_path, policy=cmp.Policy(5, 5))}
    runs = {}
    for run_id, values in ((1, {"a": {"t": 0.5}, "b": {"t": 0.5}}), (2, {"a": {"t": 0.6}, "b": {"t": 1.0}})):
        path = tmp_path / f"{run_id}_measurements.json"
        session.Record("s", ENV, "abc", metrics, values, repetitions=2).save(path)
        runs[run_id] = [path]
    monkeypatch.setattr(cli, "load_registry", lambda: suites)
    monkeypatch.setattr(cli, "_download_run", lambda run_id, dest: runs[run_id])
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")

    assert cli.main(["update", "--from-run", "1", "--confirm-with-run", "2", "--suite", "s"]) == 0
    assert golden_io.load(golden_path, "s").environments[ENV].cases == {"a": {"t": 0.5}, "b": {"t": 1.0}}


def test_confirm_with_run_refuses_when_the_other_run_lacks_the_suite(monkeypatch, tmp_path):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    metrics = {"t": session.MetricSpec("s", "lower", "min")}
    golden_path = tmp_path / "s.json"
    golden = golden_io.Golden("s")
    golden.environments[ENV] = golden_io.Environment(metrics=metrics, repetitions=2, cases={"a": {"t": 1.0}})
    golden_io.save(golden, golden_path)
    suites = {"s": Suite(name="s", binary=tmp_path / "b", golden=golden_path, policy=cmp.Policy(5, 5))}
    path = tmp_path / "1_measurements.json"
    session.Record("s", ENV, "abc", metrics, {"a": {"t": 0.5}}, repetitions=2).save(path)
    before = golden_path.read_text()
    monkeypatch.setattr(cli, "load_registry", lambda: suites)
    monkeypatch.setattr(cli, "_download_run", lambda run_id, dest: [path] if run_id == 1 else [])
    monkeypatch.setattr(session, "OUTPUT_ROOT", tmp_path / "generated")

    assert cli.main(["update", "--from-run", "1", "--confirm-with-run", "2"]) == 1
    assert golden_path.read_text() == before
