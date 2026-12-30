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
import signal
import subprocess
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
[ -n "$FAKE_HANG" ] && sleep 30
if [ -n "$FAKE_ERROR" ]; then
    echo '{"benchmarks": [{"name": "b", "error_occurred": true, "error_message": "no device"}]}' > "$out"
else
    echo '{"benchmarks": [{"name": "b", "dev_bw": 24500000000}]}' > "$out"
fi
"""


class TestMemBench(unittest.TestCase):
    def run_fake(self, error="", hang=""):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / MEM_BENCH_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_MEM_BENCH)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with mock.patch.dict(os.environ, {"FAKE_ERROR": error, "FAKE_HANG": hang}), redirect_stdout(io.StringIO()):
                run_tests(tt_metal, ["pcie_read"], phase, dry_run=False, logs_dir=tt_metal / "logs")
        return phase.checks[0]

    def test_a_hung_bench_is_stopped_at_its_limit(self):
        with mock.patch("diag.device_tests.MEM_BENCH_TIMEOUT_S", 1), mock.patch(
            "diag.device_tests.STEP_KILL_GRACE_S", 2
        ):
            t0 = time.monotonic()
            check = self.run_fake(hang="1")
        self.assertLess(time.monotonic() - t0, 20, "the bench was not stopped at its limit")
        self.assertEqual((check.status, check.data["rc"], check.data["timed_out"]), (FAIL, 124, True))
        self.assertIn("timeout after 1 s", check.details)
        self.assertEqual(VERDICT_ROWS["F37"].when(asdict(check)), True)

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
# per-chip lines as tests/didt/runner/steps.py _device_line writes them
no_kernel_3 = "device 3 bdf=0000:04:00.0 tray=1 asic=4: TT_THROW: Kernel file a.cpp doesn't exist in any of the searched paths!"
no_kernel_5 = "device 5 bdf=0000:06:00.0 tray=1 asic=6: TT_THROW: Kernel file b.cpp doesn't exist in any of the searched paths!"
numeric_7 = "device 7 bdf=0000:08:00.0 tray=1 asic=8: 3/20 checks, pattern random"
steps = {
    "pass": [("nd:minimal", "PASS"), ("nd:ff1", "WARN")],
    "fail": [("nd:minimal", "PASS"), ("nd:ff1", "HANG")],
    "numeric": [("nd:minimal", "FAIL", "PCC mismatch on 3 chips")],
    "not_collected": [not_collected],
    "some_not_collected": [not_collected, ("nd:ff1", "PASS")],
    "not_collected_and_fail": [not_collected, ("nd:ff1", "FAIL", "PCC mismatch on 3 chips")],
    "killed": [not_collected, ("maxutil:all-devices", "RUN")],
    "no_kernel": [("nd:minimal", "FAIL", "TT_THROW: Kernel file ttnn/cpp/k.cpp doesn't exist in any of the searched paths!")],
    "no_module": [("nd:minimal", "FAIL", "ModuleNotFoundError: No module named 'tests.tests_common'")],
    "no_kernel_edc": [("nd:minimal", "FAIL", "Kernel file k.cpp doesn't exist; uncorrected GDDR EDC on 2 instance(s)")],
    "one_chip_no_kernel": [("nd:ff1", "FAIL", "failed on 1/32 chips", [no_kernel_3])],
    "chips_no_kernel": [("nd:ff1", "FAIL", "failed on 2/32 chips", [no_kernel_3, no_kernel_5])],
    "chips_no_kernel_and_numeric": [("nd:ff1", "FAIL", "failed on 2/32 chips", [no_kernel_3, numeric_7])],
    "one_chip_no_kernel_edc": [
        ("nd:ff1", "FAIL", "failed on 1/32 chips; uncorrected GDDR EDC on 1 instance(s)", [no_kernel_3])
    ],
    "one_chip_no_kernel_and_hang": [("nd:ff1", "HANG", "hung on 1/32 chips, failed on 1", [no_kernel_3])],
    "empty": [],
}[mode]
doc = {
    "steps": [
        {"key": s[0], "status": s[1], "reason": s[2] if len(s) > 2 else "r", "details": s[3] if len(s) > 3 else []}
        for s in steps
    ]
}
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

    def test_a_step_that_failed_on_a_missing_part_of_the_install_is_a_setup_error_not_f19(self):
        for mode in ("no_kernel", "no_module"):
            with self.subTest(mode):
                check, _, _ = self.run_fake(mode)
                self.assert_setup_error(check)
                self.assertEqual(check.data["testcases"]["failures"], [])

    def test_a_setup_error_named_only_in_the_per_chip_lines_is_a_setup_error(self):
        for mode in ("one_chip_no_kernel", "chips_no_kernel"):
            with self.subTest(mode):
                check, _, _ = self.run_fake(mode)
                self.assert_setup_error(check)
                self.assertIn("Kernel file a.cpp doesn't exist", check.details)

    def test_a_fault_beside_a_setup_error_stays_a_fail(self):
        for mode in (
            "no_kernel_edc",
            "chips_no_kernel_and_numeric",
            "one_chip_no_kernel_edc",
            "one_chip_no_kernel_and_hang",
        ):
            with self.subTest(mode):
                check, _, _ = self.run_fake(mode)
                self.assertEqual(check.status, FAIL, check.details)
                self.assertNotIn(SETUP_ERROR, check.data)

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


# A step that wedges: it writes a line, then neither writes nor exits. HANG_IGNORES_TERM also ignores SIGTERM, as a
# process stuck on a chip may.
FAKE_HANG = """\
#!/usr/bin/env python3
import os, signal, time
if "HANG_IGNORES_TERM" in os.environ:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("[ RUN      ] MeshDispatchFixture.TensixDeploymentEthernet00LinkUp", flush=True)
time.sleep(600)
"""


class TestStepTimeout(unittest.TestCase):
    """A step that never ends is a FAIL after its timeout, and the steps after it still run."""

    def run_hang(self, names, hang, **environ):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / DEPLOYMENT_BIN_CANDIDATES[0]
            pytest_bin = tt_metal / "python_env/bin/pytest"
            for path, text in ((binary, FAKE_BINARY), (pytest_bin, FAKE_PYTEST)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(FAKE_HANG if path == hang(binary, pytest_bin) else text)
                path.chmod(0o755)
            phase = Phase(name="tests")
            start = time.monotonic()
            with mock.patch.dict(os.environ, environ), mock.patch("diag.device_tests.STEP_TIMEOUT_S", 1), mock.patch(
                "diag.device_tests.STEP_KILL_GRACE_S", 1
            ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                os.environ["TT_MESH_GRAPH_DESC_PATH"] = "x"
                with mock.patch.dict(PYTESTS, {"gddr_act_c3": {**PYTESTS["gddr_act_c3"], "timeout_s": 1}}):
                    run_tests(tt_metal, names, phase, dry_run=False, logs_dir=tt_metal / "logs")
            return {c.name: c for c in phase.checks}, time.monotonic() - start

    def test_a_hung_gtest_fails_and_the_next_step_runs(self):
        checks, took = self.run_hang(["eth_link_up", "gddr_act_c3"], lambda gtest, pytest: gtest)
        self.assertLess(took, 30)
        check = checks["eth_link_up"]
        self.assertEqual(check.status, FAIL, check.details)
        self.assertIn("timeout after 1 s", check.details)
        self.assertEqual((check.data["rc"], check.data["timed_out"]), (124, True))
        # The testcase it was in when it hung counts as failed.
        self.assertEqual(check.data["testcases"]["failures"], ["MeshDispatchFixture.TensixDeploymentEthernet00LinkUp"])
        self.assertEqual(checks["gddr_act_c3"].data["timed_out"], False)
        self.assertIn("passed=0 failed=1", checks["gddr_act_c3"].details)

    def test_a_hung_pytest_fails_and_the_next_step_runs(self):
        checks, took = self.run_hang(["gddr_act_c3", "eth_link_up"], lambda gtest, pytest: pytest)
        self.assertLess(took, 30)
        check = checks["gddr_act_c3"]
        self.assertEqual(check.status, FAIL, check.details)
        self.assertFalse(check.details.startswith("not run:"), check.details)
        self.assertIn("timeout after 1 s", check.details)
        self.assertEqual(check.data["rc"], 124)
        self.assertEqual(checks["eth_link_up"].status, PASS, checks["eth_link_up"].details)

    def test_a_step_that_ignores_sigterm_is_killed(self):
        checks, took = self.run_hang(["eth_link_up"], lambda gtest, pytest: gtest, HANG_IGNORES_TERM="1")
        self.assertLess(took, 30)
        check = checks["eth_link_up"]
        self.assertIn("timeout after 1 s", check.details)
        self.assertNotIn("still there", check.details)
        self.assertIn("reset the boards", check.details)

    def test_every_step_has_a_limit_above_its_healthy_run(self):
        from diag.device_tests import STEP_TIMEOUT_S

        for name, spec in {**TESTS, **PYTESTS}.items():
            with self.subTest(name):
                self.assertGreaterEqual(spec.get("timeout_s", STEP_TIMEOUT_S), 30 * 60)


class TestRunStepOutput(unittest.TestCase):
    """run_step_output keeps its deadline whatever the child does with its output."""

    def run_script(self, script, timeout_s=1):
        from diag.device_tests import run_step_output

        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        lines = []
        start = time.monotonic()
        with mock.patch("diag.device_tests.STEP_KILL_GRACE_S", 1):
            rc, note = run_step_output(proc, timeout_s, lines.append)
        return rc, note, lines, time.monotonic() - start

    def test_a_step_that_keeps_logging_still_times_out(self):
        rc, note, lines, took = self.run_script(
            "import time\nwhile True:\n    print('x', flush=True)\n    time.sleep(0.001)"
        )
        self.assertEqual(rc, 124)
        self.assertIn("timeout after 1 s", note)
        self.assertLess(took, 15)
        self.assertTrue(lines)

    def test_output_that_is_not_utf8_is_read_through(self):
        script = "import sys\nsys.stdout.buffer.write(b'bad \\xff\\xfe\\n')\nprint('after', flush=True)"
        rc, note, lines, _ = self.run_script(script, timeout_s=30)
        self.assertEqual((rc, note), (0, ""))
        self.assertEqual(lines[-1], "after\n")

    def test_a_step_that_closes_its_output_and_does_not_exit_times_out(self):
        script = "import os, time\nprint('done', flush=True)\nos.close(1)\ntime.sleep(600)"
        rc, note, lines, took = self.run_script(script)
        self.assertEqual(rc, 124)
        self.assertIn("timeout after 1 s", note)
        self.assertEqual(lines, ["done\n"])
        self.assertLess(took, 15)

    def test_a_timeout_stops_the_steps_children_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            script = (
                "import subprocess, sys, time\n"
                "c = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(c.pid))\n"
                "print('started', flush=True)\n"
                "time.sleep(600)"
            )
            rc, note, _, took = self.run_script(script, timeout_s=2)
            child = int(pid_file.read_text())
        self.assertEqual(rc, 124)
        self.assertLess(took, 15)
        self.assertNotIn("still there", note)
        # Killed; its new parent (init, launchd) reaps it a moment later.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        with self.assertRaises(ProcessLookupError):
            os.kill(child, 0)

    def test_what_a_stopped_step_prints_on_its_way_out_is_kept(self):
        script = (
            "import signal, sys, time\n"
            "def bye(*_):\n    print('backtrace of the hung dispatch', flush=True)\n    sys.exit(1)\n"
            "signal.signal(signal.SIGTERM, bye)\n"
            "print('started', flush=True)\n"
            "time.sleep(600)"
        )
        rc, note, lines, _ = self.run_script(script)
        self.assertEqual(rc, 124)
        self.assertEqual(lines, ["started\n", "backtrace of the hung dispatch\n"])
        self.assertIn("reset the boards", note)

    def test_an_exception_in_the_step_kills_its_group(self):
        from diag.device_tests import step_group_follows_suite

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
        with self.assertRaises(KeyboardInterrupt):
            with step_group_follows_suite(proc):
                raise KeyboardInterrupt
        self.assertEqual(proc.wait(timeout=10), -signal.SIGTERM, "SIGTERM first, so it can close its devices")

    def test_a_sigint_to_the_suite_reaches_the_steps_group_as_sigint_then_interrupts(self):
        from diag.device_tests import step_group_follows_suite

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
        with self.assertRaises(KeyboardInterrupt):
            with step_group_follows_suite(proc):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(5)
        self.assertEqual(proc.wait(timeout=10), -signal.SIGINT, "the step's own SIGINT handling, not a SIGTERM")
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_step_that_ignores_sigterm_is_killed_on_a_cancel(self):
        from diag.device_tests import step_group_follows_suite

        code = (
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(600)"
        )
        proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE)
        proc.stdout.readline()
        with mock.patch("diag.device_tests.STEP_CANCEL_GRACE_S", 1), self.assertRaises(KeyboardInterrupt):
            with step_group_follows_suite(proc):
                raise KeyboardInterrupt
        self.assertEqual(proc.wait(timeout=10), -signal.SIGKILL)

    def test_a_signal_the_suite_ignores_leaves_the_step_alone(self):
        from diag.device_tests import step_group_follows_suite

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
        old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            with step_group_follows_suite(proc):
                os.kill(os.getpid(), signal.SIGHUP)
                time.sleep(0.5)
                self.assertIsNone(proc.poll())
        finally:
            signal.signal(signal.SIGHUP, old)
            proc.kill()
            proc.wait()

    def test_the_exit_code_of_a_finished_step_is_kept(self):
        rc, note, lines, _ = self.run_script("print('a')\nraise SystemExit(3)", timeout_s=30)
        self.assertEqual((rc, note, lines), (3, "", ["a\n"]))


class TestGddrTimeout(unittest.TestCase):
    def test_the_limit_scales_with_test_size_and_loops(self):
        from diag.device_tests import GDDR_TIMEOUT_PER_32MB_S as per, gddr_timeout_s

        self.assertEqual(gddr_timeout_s(100, {}), 100)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "16"}), 100)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "1024"}), 100 + 31 * per)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "33"}), 100 + per)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "64", "DRAM_TEST_LOOPS": "3"}), 100 + 5 * per)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "lots", "DRAM_TEST_LOOPS": "0"}), 100)

    def test_the_knobs_are_read_as_the_test_reads_them(self):
        from diag.device_tests import GDDR_TIMEOUT_PER_32MB_S as per, c_uint, gddr_timeout_s

        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "0x800"}), 100 + 63 * per)
        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "64MB", "DRAM_TEST_LOOPS": "0x2"}), 100 + 3 * per)
        self.assertEqual([c_uint(t) for t in ("010", " 7", "+9", "0", "x", "")], [8, 7, 9, 0, None, None])

    def test_the_limit_stops_at_the_tests_own_size_cap(self):
        from diag.device_tests import GDDR_TIMEOUT_PER_32MB_S as per, gddr_timeout_s

        self.assertEqual(gddr_timeout_s(100, {"DRAM_TEST_MBYTES": "100000"}), 100 + 127 * per)
        self.assertLess(gddr_timeout_s(90 * 60, {"DRAM_TEST_MBYTES": "4096"}), 9 * 3600)

    def test_gddr_mbytes_raises_the_steps_limit(self):
        checks = TestGtestGrading.run_fake(self, ["gddr_full"], dry_run=False, gddr_mbytes=1024)
        from diag.device_tests import GDDR_TIMEOUT_PER_32MB_S

        base = TESTS["gddr_full"]["timeout_s"]
        self.assertEqual(checks["gddr_full"].data["timeout_s"], base + 31 * GDDR_TIMEOUT_PER_32MB_S)


PLACEMENT_FATAL = (
    "2026-12-24 10:54:50.776 | critical |          Always | TT_FATAL: Internal error: SAT placement: mesh 'M0' "
    "(mesh 0) has no PGD grouping and no embeddable MGD fallback (assert.hpp:104)\n"
)


class TestMeshNotPlaced(unittest.TestCase):
    """A step whose mesh could not be placed on the live ETH links never reached the chips: not run, no fault row."""

    def grade_log(self, text, rc, passed, failed):
        from diag.device_tests import grade

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "t.log"
            log_path.write_text(text)
            return grade(rc, passed, failed, log_path, "d")

    def test_a_pytest_that_failed_on_placement_is_not_run(self):
        status, details = self.grade_log(PLACEMENT_FATAL + "FAILED tests/x.py::t\n", 1, 0, 1)
        self.assertEqual(status, FAIL)
        self.assertTrue(details.startswith("not run: the mesh could not be placed"), details)
        self.assertIn("mesh 'M0' (mesh 0) has no PGD grouping and no embeddable MGD fallback)", details)

    def test_a_crash_on_placement_is_not_run(self):
        status, details = self.grade_log(PLACEMENT_FATAL, -6, 0, 0)
        self.assertTrue(details.startswith("not run: the mesh could not be placed"), details)

    def test_a_placement_error_does_not_hide_a_data_error(self):
        compare = "2026-12-24 10:55:01.000 | critical |  Test | chip 3 bank 2: read 0x0 expected 0xff\n"
        self.assertEqual(self.grade_log(PLACEMENT_FATAL + compare, 1, 0, 2), (FAIL, "d"))

    def test_a_step_where_something_passed_is_graded_as_before(self):
        self.assertEqual(self.grade_log(PLACEMENT_FATAL, 1, 3, 1), (FAIL, "d"))

    def test_the_verdict_names_no_hardware_row(self):
        from diag.verdict import row_of

        _, details = self.grade_log(PLACEMENT_FATAL, 1, 0, 1)
        for name in ("gddr_act_c3", "pcie_read_all", "gddr_full"):
            with self.subTest(name):
                self.assertEqual(row_of({"name": name, "status": FAIL, "details": details}), ("", None))


# The ETH tests' link count failing on two chips (as on a Galaxy without its QSFP cables).
FAKE_MISSING_LINKS = """\
#!/bin/sh
echo "[ RUN      ] MeshDispatchFixture.TensixDeploymentEthernet00Bandwidth"
echo "2026-12-24 12:24:16.555 | critical |            Test | missing links: chip[0 (0000:01:00.0), ubb: 1, chip: 1]: expected 10 links, got 4 (common.hpp:824)"
echo "2026-12-24 12:24:16.555 | critical |            Test | missing links: chip[8 (unknown), ubb: 2, chip: 1]: expected 10 links, got 6 (common.hpp:824)"
echo "2026-12-24 12:24:16.555 | critical |            Test | missing links: chip[9 (unknown), ubb: 2, chip: 2]: expected 10 links, got 6 (common.hpp:824)"
echo "[  FAILED  ] MeshDispatchFixture.TensixDeploymentEthernet00Bandwidth (1 ms)"
exit 1
"""


class TestMissingLinks(unittest.TestCase):
    def run_eth(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            tt_metal = Path(tmp)
            binary = tt_metal / DEPLOYMENT_BIN_CANDIDATES[0]
            binary.parent.mkdir(parents=True)
            binary.write_text(FAKE_MISSING_LINKS)
            binary.chmod(0o755)
            phase = Phase(name="tests")
            with redirect_stdout(io.StringIO()):
                run_tests(tt_metal, [name], phase, dry_run=False, logs_dir=tt_metal / "logs")
        return phase.checks[0]

    def test_a_failed_link_count_is_recorded_and_explained(self):
        check = self.run_eth("eth_bandwidth")
        self.assertEqual(check.status, FAIL)
        self.assertEqual(
            check.data["missing_links"],
            [
                {"chip": 0, "bdf": "0000:01:00.0", "expected": 10, "got": 4},
                {"chip": 8, "bdf": "unknown", "expected": 10, "got": 6},
                {"chip": 9, "bdf": "unknown", "expected": 10, "got": 6},
            ],
        )
        self.assertTrue(check.details.startswith("3 chip(s) with fewer than 10 ETH links up (got 4-6): QSFP"))

    def test_the_verdict_says_links_missing_not_bandwidth_low(self):
        from diag.verdict import row_of

        check = asdict(self.run_eth("eth_bandwidth"))
        self.assertEqual(row_of(check)[0], "F36")

    def test_a_non_eth_step_is_left_alone(self):
        check = self.run_eth("gddr_full")
        self.assertNotIn("missing_links", check.data)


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
        self.assertTrue(check.data["skipped_only"])
        self.assertFalse(self.run_partial("gddr_full").data.get("skipped_only"))


if __name__ == "__main__":
    unittest.main()
