#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for how run_tests grades a gtest run, against a fake deployment
binary that behaves like the eth tests: it skips its test case unless slow
dispatch is on."""

from __future__ import annotations

import io
import os
import shutil
import sys
import json
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
REPO_ROOT = TESTS_DIR.parents[3]
sys.path.insert(0, str(SUITE_DIR))

from diag.device_tests import (  # noqa: E402
    DIDT_CONFIGS,
    DIDT_RUNNER,
    DIDT_RUNNERS,
    DEPLOYMENT_BIN_CANDIDATES,
    DRAM_TEST_ENV_KEYS,
    GDDR_TESTS,
    MEM_BENCH_CANDIDATES,
    MGD,
    PYTESTS,
    TESTS,
    fault_parts,
    name_faults,
    run_tests,
)
from diag.galaxy import format_link_end  # noqa: E402
from diag.model import FAIL, IP_ORDER, PASS, SETUP_ERROR, SKIP, WARN, Phase  # noqa: E402
from diag.verdict import ROWS as VERDICT_ROWS, verdict_lines  # noqa: E402
from diag_runner import overall_status  # noqa: E402

# gtest's output for a test that calls GTEST_SKIP(), including the summary that
# lists the skipped test a second time. With no mesh graph descriptor the suite
# setup throws first, as metal's mesh discovery does on a Galaxy.
FAKE_BINARY = """\
#!/bin/sh
test=MeshDispatchFixture.TensixDeploymentEthernet00LinkUp
[ -z "$TT_MESH_GRAPH_DESC_PATH" ] && echo 'C++ exception with description "Resource busy" thrown in SetUpTestSuite().'
echo "[ RUN      ] $test"
if [ -n "$TT_METAL_SLOW_DISPATCH_MODE" ] && [ -n "$TT_MESH_GRAPH_DESC_PATH" ]; then
    echo "[       OK ] $test (10 ms)"
    echo "[  PASSED  ] 1 test."
else
    echo "test_eth_link_up.cpp:104: Skipped"
    echo "fast dispatch to active ethernet has been removed"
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
                os.environ.pop("TT_MESH_GRAPH_DESC_PATH", None)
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
                self.assertTrue(check.data["env_overrides"]["TT_MESH_GRAPH_DESC_PATH"].endswith(MGD))
                self.assertEqual(check.data["testcases"]["passed"], 1)

    def test_all_skipped_is_fail(self):
        # eth_link_up as it was before it set slow dispatch: its test skips and
        # gtest exits 0, having tested nothing.
        with mock.patch.dict(TESTS, {"eth_link_up": {"filter": "*TensixDeploymentEthernet*LinkUp", "ip": "eth"}}):
            check = self.run_fake(["eth_link_up"])["eth_link_up"]
        self.assertEqual((check.status, check.parts), (FAIL, []))
        self.assertTrue(check.details.startswith("not run: skipped: fast dispatch to active ethernet"), check.details)
        self.assertIn("passed=0 failed=0 skipped=1", check.details)

    def test_a_target_where_nothing_ran_is_fail_not_warn(self):
        import tempfile
        from diag.device_tests import grade

        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "x.log"
            log.write_text("")
            for rc in (0, 1, 4, 5):  # gtest: no test matched; pytest: rc 5 nothing collected, rc 4 conftest import
                status, details = grade(rc, 0, 0, log, "d")
                self.assertEqual(status, FAIL, rc)
                self.assertTrue(details.startswith("not run: no test matched"), details)
            self.assertEqual(grade(0, 3, 0, log, "d")[0], PASS)

    def test_a_suite_setup_that_throws_is_not_run(self):
        check = self.run_fake(["eth_link_up"], env={"TT_MESH_GRAPH_DESC_PATH": ""})["eth_link_up"]
        self.assertEqual(check.status, FAIL)
        self.assertTrue(check.details.startswith("not run: suite setup failed: Resource busy"), check.details)


# A pytest that fails one test and writes a result file with a summary, as the ACT screen does.
FAKE_PYTEST = """\
#!/bin/sh
if [ -n "$NO_NUMPY" ]; then
    echo "ImportError while loading conftest '/src/conftest.py'."
    echo "E   ModuleNotFoundError: No module named 'numpy'"
    exit 4
fi
[ -n "$WRITE_RESULT" ] && echo '{"summary": {"details": "hits: chip 26", "hits": [{"chip": 26}]}}' > "$DIAG_RESULT_JSON"
echo "FAILED $1 - AssertionError"
echo "==== 1 failed in 1.00s ===="
exit 1
"""


class TestPytestResult(unittest.TestCase):
    def run_fake(self, write_result, **environ):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            pytest_bin = tt_metal / "python_env/bin/pytest"
            pytest_bin.parent.mkdir(parents=True)
            pytest_bin.write_text(FAKE_PYTEST)
            pytest_bin.chmod(0o755)
            logs = tt_metal / "logs"
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if write_result:
                    os.environ["WRITE_RESULT"] = "1"
                os.environ.update(environ)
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

    def test_a_conftest_that_fails_to_import_is_not_run(self):
        check, _ = self.run_fake(write_result=False, NO_NUMPY="1")
        self.assertEqual(check.status, FAIL)
        self.assertTrue(check.details.startswith("not run: ModuleNotFoundError: No module named 'numpy'"))
        self.assertEqual(check.parts, [])


# Fault lines as the deployment eth tests log them.
ETH_LOG = """\
2026-11-28 01:00:00.000 | info     | Test | sender device id: 3 (0000:46:00.0, ubb: 2, chip: 6), receiver device id: 7 (0000:c1:00.0, ubb: 4, chip: 1)
2026-11-28 01:00:00.000 | info     | Test |   sender core: (x=0,y=4), receiver core: (x=0,y=5) (QSFP)
2026-11-28 01:00:01.000 | critical | Test | Expected at least: 40 Gbps, got 12.5 Gbps
2026-11-28 01:00:02.000 | info     | Test | sender device id: 3 (0000:46:00.0, ubb: 2, chip: 6), receiver device id: 4 (0000:47:00.0, ubb: 2, chip: 7)
2026-11-28 01:00:02.000 | info     | Test |   sender core: (x=0,y=8), receiver core: (x=0,y=9) (TRACE)
2026-11-28 01:00:03.000 | critical | Test | Failing links:
2026-11-28 01:00:03.000 | critical | Test | \tSender device 4, receiver device 3, sender core (x=0,y=9), receiver core (x=0,y=8), processor 0
2026-11-28 01:00:04.000 | critical | Test | missing links: chip[3 (0000:46:00.0), ubb: 2, chip: 6]: expected 14 links, got 13
"""


class TestFaultParts(unittest.TestCase):
    def test_links_and_chips_are_named(self):
        parts, links = fault_parts(ETH_LOG.splitlines())
        self.assertEqual(len(links), 2)
        self.assertEqual(links[0], f"{format_link_end('0000:46:00.0', 4)} <-> {format_link_end('0000:c1:00.0', 5)}")
        self.assertTrue(links[0].startswith("0000:46:00.0 (UBB2/U6) ch4, "), links[0])
        self.assertEqual(links[1], f"{format_link_end('0000:47:00.0', 9)} <-> {format_link_end('0000:46:00.0', 8)}")
        self.assertEqual(parts[:2], ["0000:46:00.0 (UBB2/U6)", "0000:c1:00.0 (UBB3/U1)"])
        self.assertIn("0000:47:00.0 (UBB2/U7)", parts)

    def test_details_lead_with_the_links_and_hits_add_chips(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "t.log"
            log.write_text(ETH_LOG)
            data = {}
            details, parts = name_faults(log, "rc=1", data, hits=[{"bdf": "0000:41:00.0"}, "junk"])
        self.assertTrue(details.startswith("link 0000:46:00.0"), details)
        self.assertTrue(details.endswith(" rc=1"))
        self.assertEqual(len(data["links"]), 2)
        self.assertEqual(parts[-1], "0000:41:00.0 (UBB2/U1)")

    def test_a_clean_log_names_nothing(self):
        self.assertEqual(fault_parts(ETH_LOG.replace("critical", "info").splitlines()), ([], []))


# mem_bench writing its JSON result; FAKE_ERROR set makes the one benchmark fail.
FAKE_MEM_BENCH = """\
#!/bin/sh
for a in "$@"; do case "$a" in --benchmark_out=*) out="${a#--benchmark_out=}";; esac; done
if [ -n "$FAKE_ERROR" ]; then
    echo '{"benchmarks": [{"name": "b", "error_occurred": true, "error_message": "no device"}]}' > "$out"
else
    echo '{"benchmarks": [{"name": "b", "dev_bw": 24500000000}]}' > "$out"
fi
"""


class TestMemBench(unittest.TestCase):
    def run_fake(self, error=""):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / MEM_BENCH_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_MEM_BENCH)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ, {"FAKE_ERROR": error}), redirect_stdout(io.StringIO()):
                run_tests(tt_metal, ["pcie_read"], phase, dry_run=False, logs_dir=tt_metal / "logs")
        return phase.checks[0]

    def test_bandwidth_is_recorded(self):
        check = self.run_fake()
        self.assertEqual((check.name, check.status, check.ip), ("pcie_read", PASS, "pcie"))
        self.assertEqual(check.data["gbps"], {"b": 24.5})
        self.assertIn("24.5 GB/s", check.details)

    def test_a_benchmark_error_fails(self):
        check = self.run_fake(error="1")
        self.assertEqual(check.status, FAIL)
        self.assertIn("no device", check.details)

    def test_the_all_chip_benches_run_the_deployment_tests_full_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / MEM_BENCH_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_MEM_BENCH)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()):
                run_tests(tt_metal, ["pcie_read_all", "pcie_write_all"], phase, dry_run=False, logs_dir=tt_metal / "l")
        for check, verb in zip(phase.checks, ("Reading", "Writing")):
            with self.subTest(check.name):
                self.assertEqual(check.status, PASS, check.details)
                self.assertIn(" --full ", check.data["command"])
                self.assertNotIn("--device-id", check.data["command"])
                self.assertTrue(check.data["filter"].startswith(f"All MMIO Devices {verb} Host/"), check.data["filter"])
                self.assertIn("all MMIO chips: 24.5 GB/s", check.details)

    def test_missing_binary_is_a_setup_error_not_a_pcie_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                run_tests(Path(tmp), ["pcie_write"], phase, dry_run=False, logs_dir=Path(tmp) / "logs")
        check = phase.checks[0]
        self.assertEqual((check.status, check.cause, check.repair), (SKIP, "", ""))
        self.assertIn("mem_bench is not built", check.data["setup_error"])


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
            logs_dir = tt_metal / "logs"
            spec = {
                "ip": "gddr",
                "target": "fake.py::test_fake",
                "args": [],
                "env": {"RETENTION_OUT_DIR": "{logs_dir}"},
            }
            phase = Phase(name="tests")
            with mock.patch.dict(PYTESTS, {"fake": spec}):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    run_tests(tt_metal, ["fake"], phase, dry_run=False, logs_dir=logs_dir)
            check = phase.checks[0]
            self.assertEqual(check.status, PASS, check.details)
            self.assertEqual(check.data["env_overrides"], {"RETENTION_OUT_DIR": str(logs_dir)})
            self.assertIn(f"RETENTION_OUT_DIR={logs_dir}", (logs_dir / "fake.log").read_text())

    def test_targets_exist(self):
        for name, spec in PYTESTS.items():
            with self.subTest(name):
                self.assertTrue((REPO_ROOT / spec["target"].split("::")[0]).is_file(), spec["target"])

    def test_every_step_names_a_known_ip(self):
        # A spec without "ip" raised KeyError when its check was recorded.
        for name, spec in {**TESTS, **PYTESTS}.items():
            with self.subTest(name):
                self.assertIn(spec.get("ip"), IP_ORDER)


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
not_collected = ("nd:minimal", "FAIL", "does not collect: tests/didt/test_minimal_matmul.py::test_minimal_matmul")
steps = {
    "pass": [("nd:minimal", "PASS"), ("nd:ff1", "WARN")],
    "fail": [("nd:minimal", "PASS"), ("nd:ff1", "HANG")],
    "numeric": [("nd:minimal", "FAIL", "PCC mismatch on 3 chips")],
    "not_collected": [not_collected],
    "some_not_collected": [not_collected, ("nd:ff1", "PASS")],
    "not_collected_and_fail": [not_collected, ("nd:ff1", "FAIL", "PCC mismatch on 3 chips")],
    "killed": [not_collected, ("maxutil:all-devices", "RUN")],
    "empty": [],
}[mode]
doc = {"steps": [{"key": s[0], "status": s[1], "reason": s[2] if len(s) > 2 else "r"} for s in steps]}
(run_dir / "status.json").write_text(json.dumps(doc))
sys.exit(0 if mode in ("pass", "empty") else 1)
"""


class TestDidtRunnerGrading(unittest.TestCase):
    def run_fake(self, mode, name="didt_runner_daily", spec=None, config=None, **kwargs):
        """*config*, when given, replaces the shipped daily.json in the fake tree. *kwargs* go to run_tests."""
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            runner = tt_metal / DIDT_RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text(FAKE_RUNNER)
            configs = tt_metal / "tests/didt/runner_configs"
            shutil.copytree(REPO_ROOT / "tests/didt/runner_configs", configs)
            if config is not None:
                (configs / "daily.json").write_text(json.dumps(config))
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
                run_tests(tt_metal, [name], phase, dry_run=False, logs_dir=tt_metal / "out" / "logs", **kwargs)
            args = json.loads(args_file.read_text()) if args_file.is_file() else None
            if args and args[1].endswith(".json"):  # the config copy goes with the temp tree: keep its text
                args[1] = (args[1], json.loads(Path(args[1]).read_text()))
            return {c.name: c for c in phase.checks}[name], args, tt_metal

    def test_pass(self):
        check, args, tt_metal = self.run_fake("pass")
        self.assertEqual(check.status, PASS, check.details)
        logs = tt_metal / "out" / "logs"
        self.assertEqual(args[0::2], ["--config", "--out"])
        self.assertEqual(
            (args[1][0], args[3]), (str(logs / "didt_runner_daily_config.json"), str(logs.parent / "didt_runner_daily"))
        )
        self.assertIn("passed=2 failed=0", check.details)
        self.assertTrue(check.data["status_json"].endswith("LOG_2026_11_27_10_00_host_abc/status.json"))
        self.assertEqual((check.data["rc"], check.data["testcases"]["passed"]), (0, 2))
        self.assertTrue(check.data["log_file"].endswith("logs/didt_runner_daily.log"))

    def test_on_a_galaxy_a_hang_resets_with_glx_reset_never_tt_smi_r(self):
        # The shipped daily config's pin_core rerun resets a hang with tt-smi -r (right on other systems); the health
        # check runs on a Galaxy, so the runner gets a copy whose hang_reset is tt-smi -glx_reset, all else as shipped.
        shipped = json.loads((REPO_ROOT / "tests/didt/runner_configs/daily.json").read_text())
        _, args, _ = self.run_fake("pass")
        self.assertIsInstance(args[1], tuple, f"the runner got the shipped config: {args}")
        doc = args[1][1]
        self.assertEqual(doc["fallbacks"]["pin_core"]["hang_reset"], {"cmd": "tt-smi -glx_reset", "timeout": 600})
        self.assertNotIn("tt-smi -r", json.dumps(doc))
        doc["fallbacks"]["pin_core"]["hang_reset"] = shipped["fallbacks"]["pin_core"]["hang_reset"]
        self.assertEqual(doc, shipped)

    def test_a_config_that_is_not_for_a_galaxy_keeps_its_hang_reset(self):
        config = json.loads((REPO_ROOT / "tests/didt/runner_configs/daily.json").read_text())
        config["reset"]["cmd"] = "tt-smi -r"
        _, args, _ = self.run_fake("pass", config=config)
        self.assertEqual(args[:2], ["--config", "daily"])

    def test_install_runs_the_install_config(self):
        check, args, _ = self.run_fake("pass", name="didt_runner_install")
        self.assertEqual(check.status, PASS, check.details)
        self.assertEqual(args[:2], ["--config", "install"])
        self.assertNotIn("--mgd", args)

    def test_mgd_reaches_the_runner_as_its_mgd(self):
        # The runner drops an inherited TT_MESH_GRAPH_DESC_PATH, so --mgd is how the caller's descriptor reaches it.
        _, args, _ = self.run_fake("pass", name="didt_runner_install", mgd=Path("/x/custom.textproto"))
        self.assertEqual(args[-2:], ["--mgd", "/x/custom.textproto"])

    def test_weekly_runs_the_weekly_config(self):
        check, args, _ = self.run_fake("pass", name="didt_runner_weekly")
        self.assertEqual(check.status, PASS, check.details)
        self.assertEqual(args[:2], ["--config", "weekly"])

    def test_failed_screen_is_fail(self):
        check, _, _ = self.run_fake("fail")
        self.assertEqual(check.status, FAIL)
        self.assertIn("passed=1 failed=1", check.details)
        self.assertEqual(check.data["testcases"]["failures"], ["nd:ff1: HANG r"])

    def assert_setup_error(self, check):
        """Not a fault of the unit: SKIP with a setup error, so the verdict names it, has no F19 and is never PASS."""
        self.assertEqual(check.status, SKIP, check.details)
        self.assertIn("not every DIDT runner step ran", check.data[SETUP_ERROR])
        phase = Phase(name="tests")
        phase.add(check)
        phase.rollup()
        report = {"phases": {"tests": asdict(phase)}}
        self.assertEqual(overall_status(report), WARN)
        lines = verdict_lines(report)
        self.assertIn(f"Setup error: {check.name}: {check.data[SETUP_ERROR]}", " ".join(lines))
        self.assertFalse([l for l in lines if VERDICT_ROWS["F19"].fault in l or "vdd_min" in l], lines)
        self.assertEqual(lines[-2], "Final verdict: INCOMPLETE (not a fault): 1 stage(s) could not run (setup error)")

    def test_no_status_json_is_a_setup_error(self):
        check, _, _ = self.run_fake("no_status")
        self.assert_setup_error(check)
        self.assertIn("passed=0 failed=0 no status.json", check.details)

    def test_nothing_ran_is_a_setup_error(self):
        check, _, _ = self.run_fake("empty")
        self.assert_setup_error(check)
        self.assertIn("passed=0 failed=0", check.details)

    def test_a_step_that_does_not_collect_is_a_setup_error_not_f19(self):
        check, _, _ = self.run_fake("not_collected")
        self.assert_setup_error(check)
        self.assertIn("passed=0 failed=0 not run: nd:minimal: FAIL does not collect", check.details)
        self.assertEqual(check.data["testcases"]["failures"], [])
        self.assertEqual(check.data["rc"], 1)

    def test_one_step_that_does_not_collect_keeps_the_run_from_passing(self):
        check, _, _ = self.run_fake("some_not_collected")
        self.assert_setup_error(check)
        self.assertEqual((check.data["testcases"]["passed"], len(check.data["testcases"]["not_run"])), (1, 1))

    def test_a_step_the_runner_never_finished_is_a_fail(self):
        # A runner killed mid-step leaves that step in state RUN (tests/didt/runner/checks.py): it ran and never ended.
        check, _, _ = self.run_fake("killed")
        self.assertEqual(check.status, FAIL, check.details)
        self.assertNotIn(SETUP_ERROR, check.data)
        self.assertEqual(check.data["testcases"]["failures"], ["maxutil:all-devices: RUN r"])

    def test_a_numeric_mismatch_stays_an_f19_fail(self):
        for mode, key in (("numeric", "nd:minimal"), ("not_collected_and_fail", "nd:ff1")):
            with self.subTest(mode):
                check, _, _ = self.run_fake(mode)
                self.assertEqual(check.status, FAIL, check.details)
                self.assertNotIn(SETUP_ERROR, check.data)
                self.assertEqual(check.data["testcases"]["failures"], [f"{key}: FAIL PCC mismatch on 3 chips"])
                phase = Phase(name="tests")
                phase.add(check)
                phase.rollup()
                lines = verdict_lines({"phases": {"tests": asdict(phase)}})
                self.assertTrue([l for l in lines if VERDICT_ROWS["F19"].fault in l], lines)
                self.assertTrue([l for l in lines if "vdd_min" in l], lines)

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

    def test_the_runner_runs_inside_a_reset_window(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with mock.patch("diag.device_tests.capture", lambda *a: events.append(a)), mock.patch(
                "diag.device_tests.run_didt_runner", lambda *a, **_kw: events.append("runner")
            ):
                run_tests(Path(tmp), ["didt_runner_daily"], Phase(name="tests"), False, Path(tmp) / "logs")
        reset = ("reset", "didt_runner_daily")
        self.assertEqual(events, [(*reset, "-"), "runner", (*reset, "done")])  # the hang guard waits it out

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


# One testcase passes and one skips; exits with $FAKE_RC (default 0).
FAKE_PARTIAL = """\
#!/bin/sh
echo "[ RUN      ] F.A"
echo "[       OK ] F.A (1 ms)"
echo "[ RUN      ] F.B"
echo "[  SKIPPED ] F.B (1 ms)"
exit ${FAKE_RC:-0}
"""


class TestInstallSettings(unittest.TestCase):
    """What the install tier passes run_tests: the ETH link count, the mesh descriptor and skip grading."""

    run_fake = TestGtestGrading.run_fake

    def run_partial(self, name, rc=0, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / DEPLOYMENT_BIN_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_PARTIAL)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ, {"FAKE_RC": str(rc)}), redirect_stdout(io.StringIO()):
                run_tests(tt_metal, [name], phase, dry_run=False, logs_dir=tt_metal / "logs", **kwargs)
        return phase.checks[0]

    def test_eth_expected_links_reaches_the_eth_tests_only(self):
        checks = self.run_fake(["eth_link_up", "eth_bandwidth", "gddr_full"], dry_run=True, eth_expected_links=10)
        for name in ("eth_link_up", "eth_bandwidth"):
            with self.subTest(name):
                self.assertEqual(checks[name].data["env_overrides"]["ETH_TEST_EXPECTED_LINKS"], "10")
        self.assertNotIn("ETH_TEST_EXPECTED_LINKS", checks["gddr_full"].data["env_overrides"])

    def test_mgd_overrides_the_callers_descriptor(self):
        checks = self.run_fake(
            ["eth_link_up", "gddr_full"],
            dry_run=True,
            env={"TT_MESH_GRAPH_DESC_PATH": "/ambient.textproto"},
            mgd=Path("/x/custom.textproto"),
        )
        for name, check in checks.items():
            with self.subTest(name):
                self.assertEqual(check.data["env_overrides"]["TT_MESH_GRAPH_DESC_PATH"], "/x/custom.textproto")

    def test_a_skipped_testcase_fails_only_with_skipped_fails(self):
        self.assertEqual(self.run_partial("gddr_full").status, PASS)
        check = self.run_partial("gddr_full", skipped_fails=True)
        self.assertEqual(check.status, FAIL)
        self.assertTrue(check.details.startswith("1 testcase(s) skipped"), check.details)
        self.assertEqual(check.parts, [], "a skip is no fault of the unit")

    def test_a_noc_run_that_left_chips_wedged_says_to_reset(self):
        check = self.run_partial("noc_integrity", rc=2)
        self.assertEqual(check.status, FAIL)
        self.assertIn("chips left wedged: reset the boards (tt-smi -glx_reset)", check.details)
        self.assertNotIn("wedged", self.run_partial("gddr_full", rc=2).details)


if __name__ == "__main__":
    unittest.main()
