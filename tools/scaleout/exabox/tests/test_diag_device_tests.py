#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for how run_tests grades a gtest run, against a fake deployment
binary that behaves like the eth tests: it skips its test case unless slow
dispatch is on; and a DIDT runner run, against a fake tests/didt/didt_runner.py."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
REPO_ROOT = TESTS_DIR.parents[3]
sys.path.insert(0, str(SUITE_DIR))

from diag.device_tests import (  # noqa: E402
    DEPLOYMENT_BIN_CANDIDATES,
    DIDT_CONFIGS,
    DIDT_RUNNER,
    DIDT_RUNNERS,
    DRAM_TEST_ENV_KEYS,
    GDDR_TESTS,
    PYTESTS,
    TESTS,
    run_tests,
)
from diag.model import FAIL, PASS, REMOVED, SKIP, Phase  # noqa: E402

# gtest's output for a test that calls GTEST_SKIP(), including the summary that
# lists the skipped test a second time.
FAKE_BINARY = """\
#!/bin/sh
test=MeshDispatchFixture.TensixDeploymentEthernet00LinkUp
echo "[ RUN      ] $test"
if [ -n "$TT_METAL_SLOW_DISPATCH_MODE" ]; then
    echo "[       OK ] $test (10 ms)"
    echo "[  PASSED  ] 1 test."
else
    echo "[  SKIPPED ] $test (10 ms)"
    echo "[  PASSED  ] 0 tests."
    echo "[  SKIPPED ] 1 test, listed below:"
    echo "[  SKIPPED ] $test"
fi
"""


class TestGtestGrading(unittest.TestCase):
    def run_fake(self, names, dry_run=False, env=None, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / DEPLOYMENT_BIN_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_BINARY)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                os.environ.pop("TT_METAL_SLOW_DISPATCH_MODE", None)
                for key in DRAM_TEST_ENV_KEYS:
                    os.environ.pop(key, None)
                os.environ.update(env or {})
                run_tests(tt_metal, names, phase, dry_run=dry_run, logs_dir=tt_metal / "logs", **kwargs)
        return {c.name: c for c in phase.checks}

    def test_check_names_are_the_test_names(self):
        self.assertEqual(list(self.run_fake(["eth_link_up", "eth_bandwidth"])), ["eth_link_up", "eth_bandwidth"])

    def test_eth_tests_run_in_slow_dispatch(self):
        for name, check in self.run_fake(["eth_link_up", "eth_bandwidth"]).items():
            with self.subTest(name):
                self.assertEqual(check.status, PASS, check.details)
                self.assertEqual(check.data["env_overrides"]["TT_METAL_SLOW_DISPATCH_MODE"], "1")
                self.assertEqual(check.data["testcases"]["passed"], 1)

    def test_all_skipped_is_fail(self):
        # eth_link_up as it was before it set slow dispatch: its test skips and
        # gtest exits 0, having tested nothing.
        with mock.patch.dict(TESTS, {"eth_link_up": {"filter": "*TensixDeploymentEthernet*LinkUp"}}):
            check = self.run_fake(["eth_link_up"])["eth_link_up"]
        self.assertEqual(check.status, FAIL)
        self.assertIn("passed=0 failed=0 skipped=1", check.details)


# A pytest that fails one test and writes a result file with a summary, as the ACT screen does.
FAKE_PYTEST = """\
#!/bin/sh
[ -n "$WRITE_RESULT" ] && echo '{"summary": {"details": "hits: chip 26", "hits": [{"chip": 26}]}}' > "$DIAG_RESULT_JSON"
echo "FAILED $1 - AssertionError"
echo "==== 1 failed in 1.00s ===="
exit 1
"""


class TestPytestResult(unittest.TestCase):
    def run_fake(self, write_result):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            pytest_bin = tt_metal / "python_env/bin/pytest"
            pytest_bin.parent.mkdir(parents=True)
            pytest_bin.write_text(FAKE_PYTEST)
            pytest_bin.chmod(0o755)
            target = tt_metal / PYTESTS["gddr_act_c3"]["target"].split("::")[0]
            target.parent.mkdir(parents=True)
            target.touch()
            logs = tt_metal / "logs"
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if write_result:
                    os.environ["WRITE_RESULT"] = "1"
                run_tests(tt_metal, ["gddr_act_c3"], phase, dry_run=False, logs_dir=logs, name_suffix="_after_reset")
            [check] = phase.checks
            return check, (logs / "gddr_act_c3_after_reset.json").exists()

    def test_summary_goes_into_the_check(self):
        check, kept = self.run_fake(write_result=True)
        self.assertTrue(kept)
        self.assertEqual(check.name, "gddr_act_c3_after_reset")
        self.assertEqual(check.status, FAIL)
        self.assertEqual(check.data["summary"]["hits"], [{"chip": 26}])
        self.assertTrue(check.data["result_file"].endswith("logs/gddr_act_c3_after_reset.json"))
        self.assertIn("passed=0 failed=1", check.details)
        self.assertTrue(check.details.endswith("hits: chip 26"))

    def test_no_result_file_leaves_the_check_as_is(self):
        check, kept = self.run_fake(write_result=False)
        self.assertFalse(kept)
        self.assertNotIn("summary", check.data)
        self.assertEqual(check.status, FAIL)


# A pytest that reports the variable a PYTESTS entry sets, then passes.
FAKE_PYTEST_ENV = """\
#!/bin/sh
echo "RETENTION_OUT_DIR=$RETENTION_OUT_DIR"
echo "============================== 1 passed in 0.01s =============================="
"""


class TestPytestEntries(unittest.TestCase):
    def test_env_reaches_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            pytest_bin = tt_metal / "python_env" / "bin" / "pytest"
            pytest_bin.parent.mkdir(parents=True)
            pytest_bin.write_text(FAKE_PYTEST_ENV)
            pytest_bin.chmod(0o755)
            (tt_metal / "fake.py").touch()
            logs_dir = tt_metal / "logs"
            spec = {"target": "fake.py::test_fake", "args": [], "env": {"RETENTION_OUT_DIR": "{logs_dir}"}}
            phase = Phase(name="tests")
            with mock.patch.dict(PYTESTS, {"fake": spec}):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    run_tests(tt_metal, ["fake"], phase, dry_run=False, logs_dir=logs_dir)
            check = phase.checks[0]
            self.assertEqual(check.status, PASS, check.details)
            self.assertEqual(check.data["env_overrides"], {"RETENTION_OUT_DIR": str(logs_dir)})
            self.assertIn(f"RETENTION_OUT_DIR={logs_dir}", (logs_dir / "fake.log").read_text())

    def test_targets_exist_or_report_removed(self):
        # tests/dram was removed from tt-metal: a target that is gone is a SKIP reading <removed>, never a FAIL.
        for name, spec in PYTESTS.items():
            with self.subTest(name):
                if (REPO_ROOT / spec["target"].split("::")[0]).is_file():
                    continue
                phase = Phase(name="tests")
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    run_tests(REPO_ROOT, [name], phase, dry_run=False, logs_dir=Path(tempfile.mkdtemp()))
                (check,) = phase.checks
                self.assertEqual(check.status, SKIP)
                self.assertTrue(check.details.startswith(REMOVED), check.details)
                self.assertEqual(check.data["target"], REMOVED)
                self.assertEqual(check.data["testcases"], REMOVED)


class TestRemovedSteps(unittest.TestCase):
    def test_no_deployment_binary_reports_removed_and_keeps_going(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                run_tests(tt_metal, ["gddr_fast", "eth_link_up", "gddr_act_c3"], phase, False, tt_metal / "logs")
            checks = {c.name: c for c in phase.checks}
        self.assertEqual(list(checks), ["gddr_fast", "eth_link_up", "gddr_act_c3"])
        for name, check in checks.items():
            with self.subTest(name):
                self.assertEqual(check.status, SKIP)
                self.assertTrue(check.details.startswith(REMOVED), check.details)
                self.assertEqual(check.data["command"], REMOVED)
        self.assertEqual(checks["gddr_fast"].data["filter"], REMOVED)

    def test_missing_didt_runner_reports_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                run_tests(tt_metal, ["didt_runner_daily"], phase, False, tt_metal / "logs")
            (check,) = phase.checks
        self.assertEqual(check.status, SKIP)
        self.assertTrue(check.details.startswith(REMOVED), check.details)
        self.assertEqual(check.data["status_json"], REMOVED)


# Stands in for tests/didt/didt_runner.py: FAKE_RUNNER picks what it does. It prints the run dir line and writes
# status.json as the real runner does.
FAKE_RUNNER = """\
import json, os, sys, time
from pathlib import Path

mode = os.environ["FAKE_RUNNER"]
out = Path(sys.argv[sys.argv.index("--out") + 1])
Path(os.environ["FAKE_RUNNER_ARGS"]).write_text(json.dumps(sys.argv[1:]))
if mode == "hang_forever":
    time.sleep(600)
if mode == "no_status":
    sys.exit(0)
run_dir = out / "LOG_2026_11_27_10_00_host_abc"
run_dir.mkdir(parents=True)
print(f"run dir {run_dir}  (32 chips)", flush=True)
steps = {
    "pass": [("nd:minimal", "PASS"), ("nd:ff1", "WARN")],
    "fail": [("nd:minimal", "PASS"), ("nd:ff1", "HANG")],
    "empty": [],
}[mode]
doc = {"steps": [{"key": k, "status": st, "reason": "r"} for k, st in steps]}
(run_dir / "status.json").write_text(json.dumps(doc))
sys.exit(1 if mode == "fail" else 0)
"""


class TestDidtRunnerGrading(unittest.TestCase):
    def run_fake(self, mode, name="didt_runner_daily", spec=None):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            runner = tt_metal / DIDT_RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text(FAKE_RUNNER)
            args_file = tt_metal / "args.json"
            phase = Phase(name="tests")
            specs = {name: spec or DIDT_RUNNERS[name]}
            with mock.patch.dict(
                os.environ, {"FAKE_RUNNER": mode, "FAKE_RUNNER_ARGS": str(args_file)}
            ), mock.patch.dict(DIDT_RUNNERS, specs), mock.patch(
                "diag.device_tests.DIDT_RUNNER_TERM_GRACE_S", 1
            ), redirect_stdout(
                io.StringIO()
            ), redirect_stderr(
                io.StringIO()
            ):
                run_tests(tt_metal, [name], phase, dry_run=False, logs_dir=tt_metal / "out" / "logs")
            args = json.loads(args_file.read_text()) if args_file.is_file() else None
            return {c.name: c for c in phase.checks}[name], args, tt_metal

    def test_pass(self):
        check, args, tt_metal = self.run_fake("pass")
        self.assertEqual(check.status, PASS, check.details)
        self.assertEqual(args, ["--config", "daily", "--out", str(tt_metal / "out" / "didt_runner_daily")])
        self.assertIn("passed=2 failed=0", check.details)
        self.assertTrue(check.data["status_json"].endswith("LOG_2026_11_27_10_00_host_abc/status.json"))
        self.assertEqual((check.data["rc"], check.data["testcases"]["passed"]), (0, 2))
        self.assertTrue(check.data["log_file"].endswith("logs/didt_runner_daily.log"))

    def test_weekly_runs_the_weekly_config(self):
        check, args, _ = self.run_fake("pass", name="didt_runner_weekly")
        self.assertEqual(check.status, PASS, check.details)
        self.assertEqual(args[:2], ["--config", "weekly"])

    def test_failed_screen_is_fail(self):
        check, _, _ = self.run_fake("fail")
        self.assertEqual(check.status, FAIL)
        self.assertIn("passed=1 failed=1", check.details)
        self.assertEqual(check.data["testcases"]["failures"], ["nd:ff1: HANG r"])

    def test_no_status_json_is_fail(self):
        check, _, _ = self.run_fake("no_status")
        self.assertEqual(check.status, FAIL)
        self.assertIn("passed=0 failed=0 no status.json", check.details)

    def test_nothing_ran_is_fail(self):
        check, _, _ = self.run_fake("empty")
        self.assertEqual(check.status, FAIL)
        self.assertIn("passed=0 failed=0", check.details)

    def test_skip_reset_skips_the_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                run_tests(tt_metal, ["didt_runner_daily"], phase, False, tt_metal / "logs", skip_reset=True)
            (check,) = phase.checks
            self.assertEqual((check.name, check.status), ("didt_runner_daily", SKIP))
            self.assertIn("--skip-reset", check.details)
            self.assertFalse((tt_metal / "logs" / "didt_runner_daily.log").exists())

    def test_only_known_configs_start(self):
        for name, spec in DIDT_RUNNERS.items():
            with self.subTest(name):
                self.assertIn(spec["config"], DIDT_CONFIGS)
        with self.assertRaises(KeyError):
            self.run_fake("pass", spec={"config": "weekly --out /tmp/x", "timeout_s": 60})

    def test_timeout_kills_the_runner(self):
        start = time.time()
        check, _, _ = self.run_fake("hang_forever", spec={"config": "daily", "timeout_s": 1})
        self.assertLess(time.time() - start, 60)
        self.assertEqual(check.status, FAIL)
        self.assertIn("timeout after 1 s", check.details)


class TestGddrMbytes(unittest.TestCase):
    run_fake = TestGtestGrading.run_fake

    def test_default_leaves_test_size_unset(self):
        check = self.run_fake(["gddr_fast"], dry_run=True)["gddr_fast"]
        self.assertNotIn("DRAM_TEST_MBYTES", check.data["env_overrides"])
        self.assertEqual(check.data["env_overrides"]["DRAM_TEST_FAST"], "1")

    def test_gddr_mbytes_reaches_gddr_tests_only(self):
        checks = self.run_fake(["gddr_fast", "gddr_full", "eth_link_up"], dry_run=True, gddr_mbytes=1024)
        for name in GDDR_TESTS:
            with self.subTest(name):
                self.assertEqual(checks[name].data["env_overrides"]["DRAM_TEST_MBYTES"], "1024")
                self.assertIn("DRAM_TEST_MBYTES=1024", checks[name].data["command"])
        self.assertNotIn("DRAM_TEST_MBYTES", checks["eth_link_up"].data["env_overrides"])

    def test_ambient_dram_knobs_are_recorded(self):
        env = {"DRAM_TEST_MBYTES": "256", "DRAM_TEST_LOOPS": "3"}
        check = self.run_fake(["gddr_full"], dry_run=True, env=env)["gddr_full"]
        self.assertEqual(check.data["env_overrides"]["DRAM_TEST_MBYTES"], "256")
        self.assertEqual(check.data["env_overrides"]["DRAM_TEST_LOOPS"], "3")

    def test_flag_overrides_ambient(self):
        check = self.run_fake(["gddr_full"], dry_run=True, env={"DRAM_TEST_MBYTES": "256"}, gddr_mbytes=2048)[
            "gddr_full"
        ]
        self.assertEqual(check.data["env_overrides"]["DRAM_TEST_MBYTES"], "2048")


if __name__ == "__main__":
    unittest.main()
