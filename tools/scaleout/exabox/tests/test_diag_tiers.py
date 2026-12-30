#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""tiers.py against the places that repeat what it says.

The shell wrappers validate the tier name themselves, before any Python runs,
so a tier added to tiers.py and not to them is a tier nobody can launch. The
docker wrapper also hardcodes which tiers want the sys-triage mounts and the
syseng package, and run_health_check.py its own --tier choices. These tests
fail until they agree.
"""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from fixtures import run_weekly  # noqa: E402
from tiers import DEPRECATED_TIER_ALIASES, INSTALL_BOOTS, MANUAL_ONLY_TIERS, TIERS, select_stages  # noqa: E402

ACCEPTED = set(TIERS) | set(DEPRECATED_TIER_ALIASES)

# A case-statement arm listing the tiers, e.g. `flash|daily|weekly|full|pre_bmc_reboot|light|...)`.
TIER_ARM_RE = re.compile(r"^\s*((?:[a-z_]+\|)+[a-z_]+)\)", re.MULTILINE)


def tier_arms(script: str) -> list[set[str]]:
    text = (SUITE_DIR / script).read_text()
    return [set(m.group(1).split("|")) for m in TIER_ARM_RE.finditer(text) if "daily" in m.group(1)]


class TestDidtRunnerTiers(unittest.TestCase):
    def test_every_tier_with_the_didt_runner_runs_it_after_the_other_device_tests(self):
        for name, tier in TIERS.items():
            didt = [t for t in tier.tests if t.startswith("didt_runner_")]
            if didt:
                with self.subTest(name):
                    self.assertEqual(list(tier.tests[-len(didt) :]), didt)

    def test_daily_runs_the_daily_config_after_the_other_device_tests(self):
        self.assertEqual(TIERS["daily"].tests[-1], "didt_runner_daily")

    def test_weekly_and_full_run_the_weekly_config(self):
        for tier in ("weekly", "full"):
            with self.subTest(tier):
                self.assertIn("didt_runner_weekly", TIERS[tier].tests)
                self.assertNotIn("didt_runner_daily", TIERS[tier].tests)
                self.assertNotIn("didt_matmul_galaxy", TIERS[tier].tests)


class TestInstallTier(unittest.TestCase):
    """install replaces tests/tt_metal/tt_metal/deployment/test_runner.sh: its per-iteration tests on every boot, NOC
    and DIDT once."""

    PER_BOOT = (
        "gddr_full",
        "gddr_retention",
        "gddr_act_c3",
        "eth_link_up",
        "eth_bandwidth",
        "pcie_read_all",
        "pcie_write_all",
    )

    def test_runs_the_deployment_tests(self):
        tier = TIERS["install"]
        self.assertEqual(set(tier.tests), {*self.PER_BOOT, "didt_runner_install"})
        self.assertEqual(tier.tests[-1], "didt_runner_install")

    def test_every_per_boot_test_runs_on_every_boot(self):
        tier = TIERS["install"]
        self.assertEqual(set(tier.retest), set(self.PER_BOOT))
        self.assertEqual(dict(tier.retest_boots), {t: INSTALL_BOOTS for t in self.PER_BOOT})
        self.assertEqual(INSTALL_BOOTS, 5)

    def test_didt_runs_once_after_the_boots(self):
        self.assertNotIn("didt_runner_install", TIERS["install"].retest)
        self.assertTrue(TIERS["install"].didt_last)

    def test_skipped_testcases_fail_install_only(self):
        self.assertEqual({name for name, tier in TIERS.items() if tier.skipped_fails}, {"install"})

    def test_tests_only(self):
        tier = TIERS["install"]
        self.assertEqual((tier.post_test_resets, tier.triage, tier.load_mode), ((), (), ""))
        self.assertFalse(
            tier.eth_status
            or tier.eth_after_reset
            or tier.qsfp_tests
            or tier.sys_triage
            or tier.erisc_debug
            or tier.aer_diff
            or tier.links
            or tier.firmware_reads
        )

    def test_counts_ten_links_per_chip(self):
        self.assertEqual(TIERS["install"].eth_expected_links, 10)
        self.assertEqual({name for name, tier in TIERS.items() if tier.eth_expected_links is not None}, {"install"})

    def test_didt_install_config_exists(self):
        self.assertTrue((SUITE_DIR.parents[3] / "tests" / "didt" / "runner_configs" / "install.json").is_file())


class TestShellWrappersAgree(unittest.TestCase):
    def test_run_diag_accepts_every_tier(self):
        arms = tier_arms("run_diag.sh")
        self.assertEqual(len(arms), 1, arms)
        self.assertEqual(arms[0], ACCEPTED)

    def test_docker_forwards_options_to_the_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}"}
            run = subprocess.run(
                [
                    "bash",
                    str(SUITE_DIR / "run_diag_docker.sh"),
                    "daily",
                    "--tt-smi-path",
                    "/opt/tt-smi",
                    "--dry-run",
                    "-o",
                    tmp,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("forwarded:  --tt-smi-path /opt/tt-smi --dry-run", run.stderr + run.stdout)

    def test_docker_sys_triage_tiers(self):
        # run_diag_docker.sh adds the journal mounts and the BMC credentials
        # only for these (and pre_reboot, the old name of pre_bmc_reboot).
        self.assertEqual(
            {name for name, tier in TIERS.items() if tier.sys_triage},
            {"flash", "full", "pre_bmc_reboot", "post_bmc_reboot"},
        )
        text = (SUITE_DIR / "run_diag_docker.sh").read_text()
        self.assertIn("flash|full|pre_bmc_reboot|pre_reboot|post_bmc_reboot)", text)

    def test_docker_qsfp_tiers(self):
        # run_diag_docker.sh sets WANT_QSFP, which installs the syseng package and
        # warns about missing BMC API credentials, on every tier but these.
        self.assertEqual({name for name, tier in TIERS.items() if not tier.qsfp_tests}, {"flash", "install"})
        text = (SUITE_DIR / "run_diag_docker.sh").read_text()
        self.assertIn("    flash|install) ;;", text)

    def test_only_flash_prints_the_eth_summary(self):
        self.assertEqual({name for name, tier in TIERS.items() if tier.eth_summary}, {"flash"})

    def test_every_tier_but_install_ends_with_the_erisc_debug_dump(self):
        # install runs tests only.
        self.assertEqual({name for name, tier in TIERS.items() if not tier.erisc_debug}, {"install"})

    def test_run_health_check_tier_choices(self):
        # parse_args() builds and parses in one go, so read the call instead.
        tree = ast.parse((SUITE_DIR / "test_infrastructure" / "run_health_check.py").read_text())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and node.args
            if isinstance(node.args[0], ast.Constant) and node.args[0].value == "--tier"
        ]
        self.assertEqual(len(calls), 1, calls)
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords if kw.arg in ("choices", "default")}
        # The fleet harness does not offer the tiers run by hand.
        self.assertEqual(set(kwargs["choices"]), ACCEPTED - MANUAL_ONLY_TIERS)
        self.assertIn(kwargs["default"], TIERS)

    def test_run_health_check_times_out_each_load_tier_on_its_own(self):
        # The galaxy load adds tens of minutes; a load tier left on the default
        # timeout is killed mid-run and loses its report.
        tree = ast.parse((SUITE_DIR / "test_infrastructure" / "run_health_check.py").read_text())
        (node,) = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "TIER_TIMEOUT_MINUTES" for t in n.targets)
        ]
        timeouts = ast.literal_eval(node.value)
        load = {n for n, t in TIERS.items() if t.load_mode}
        load |= {old for old, new in DEPRECATED_TIER_ALIASES.items() if new in load}
        self.assertEqual(set(timeouts), load)
        for old, new in DEPRECATED_TIER_ALIASES.items():
            if new in load:
                self.assertEqual(timeouts[old], timeouts[new], old)


class TestDiagRunnerCli(unittest.TestCase):
    def test_deprecated_alias_reports_new_name(self):
        from diag_runner import run_diag

        for old, new in DEPRECATED_TIER_ALIASES.items():
            with self.subTest(old), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    _rc, report = run_diag(
                        old,
                        input_snapshot=d / "missing.json",
                        output=d / "report.json",
                        snapshot_out=d / "snapshot.json",
                        dry_run=True,
                        skip_reset=True,
                        skip_tests=True,
                        skip_triage=True,
                        skip_qsfp_tests=True,
                        skip_sys_triage=True,
                    )
                self.assertEqual(report["tier"], new)

    def _dry_install(self, tmp: Path, with_rc: bool = False, **kwargs):
        """A dry install run against a fake checkout: the binaries exist, so every test passes on the first boot.
        Returns the report, or (exit code, report) with *with_rc*."""
        from diag.device_tests import DEPLOYMENT_BIN_CANDIDATES
        from diag_runner import run_diag

        binary = tmp / DEPLOYMENT_BIN_CANDIDATES[0]
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\n")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc, report = run_diag(
                "install",
                input_snapshot=tmp / "missing.json",
                output=tmp / "out" / "report.json",
                snapshot_out=tmp / "snapshot.json",
                dry_run=True,
                tt_smi_path="/usr/bin/true",
                tt_metal_path=tmp,
                **kwargs,
            )
        return (rc, report) if with_rc else report

    def _boots_run(self, report: dict) -> dict[str, int]:
        """Boots each test ran on: the first run plus its retest rounds."""
        runs = {c["name"]: 1 for p in ("tests", "didt") for c in report["phases"][p]["checks"]}
        for c in report["phases"].get("retest", {}).get("checks", []):
            base = c["name"].split("_after_reset")[0]
            if base in runs and "_after_reset" in c["name"]:
                runs[base] += 1
        return runs

    def test_install_runs_five_boots(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._dry_install(Path(tmp))
        runs = self._boots_run(report)
        for name in TIERS["install"].retest:
            self.assertEqual(runs[name], 5, name)
        self.assertEqual(runs["didt_runner_install"], 1)
        self.assertNotIn("didt_runner_install", {c["name"] for c in report["phases"]["tests"]["checks"]})
        phases = list(report["phases"])
        self.assertGreater(phases.index("didt"), phases.index("retest"))
        self.assertEqual(report["retest_boots"], {n: 5 for n in TIERS["install"].retest})
        self.assertEqual(report["eth_expected_links"], 10)

    def test_boots_overrides_the_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._dry_install(Path(tmp), boots=3)
        runs = self._boots_run(report)
        self.assertEqual({runs[n] for n in TIERS["install"].retest}, {3})
        self.assertEqual(set(report["retest_boots"].values()), {3})

    def test_one_boot_is_no_retest(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._dry_install(Path(tmp), boots=1)
        retest = report["phases"]["retest"]
        self.assertEqual(retest["status"], "SKIP")
        self.assertEqual([c["name"] for c in retest["checks"]], ["retest"])

    def test_retest_rounds_keep_the_test_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgd = Path(tmp) / "custom.textproto"
            mgd.write_text("")
            report = self._dry_install(Path(tmp), boots=2, gddr_mbytes=1024, eth_expected_links=0, mgd=mgd)
            mgd = str(mgd.resolve())
        for phase, suffix in (("tests", ""), ("retest", "_after_reset")):
            checks = {c["name"]: c for c in report["phases"][phase]["checks"]}
            with self.subTest(phase):
                env = checks[f"gddr_full{suffix}"]["data"]["env_overrides"]
                self.assertEqual((env["DRAM_TEST_MBYTES"], env["TT_MESH_GRAPH_DESC_PATH"]), ("1024", mgd))
                env = checks[f"eth_link_up{suffix}"]["data"]["env_overrides"]
                self.assertEqual((env["ETH_TEST_EXPECTED_LINKS"], env["TT_MESH_GRAPH_DESC_PATH"]), ("0", mgd))
        self.assertEqual(report["mgd"], mgd)

    def test_missing_descriptor_stops_before_the_run(self):
        from diag_runner import DiagConfigError, run_diag

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out" / "r.json"
            with self.assertRaises(DiagConfigError):
                run_diag("install", tt_metal_path=Path(tmp), mgd=Path("missing.textproto"), dry_run=True, output=out)
            self.assertFalse(out.parent.exists(), "the run started before the check")

    def test_a_first_boot_failure_ends_the_boots(self):
        # As test_runner.sh stopped at its first failing iteration: no retest round for the tests that passed.
        from diag.model import Check

        def first_boot(tt_metal, names, phase, *a, **kw):
            for name in names:
                phase.add(Check(name=name, status="FAIL" if name == "gddr_full" else "PASS"))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag_runner.run_tests", first_boot):
            report = self._dry_install(Path(tmp))
        retest = report["phases"]["retest"]
        self.assertEqual((retest["status"], [c["name"] for c in retest["checks"]]), ("SKIP", ["retest"]))
        self.assertIn("gddr_full failed or did not run on the first boot", retest["checks"][0]["details"])

    def test_a_test_that_did_not_run_fails_the_run_and_ends_the_boots(self):
        # A qualification must run every test: a setup error (here mem_bench not built) is no pass.
        from diag.model import Check, setup_error

        def first_boot(tt_metal, names, phase, *a, **kw):
            for name in names:
                missing = name == "pcie_read_all"
                phase.add(setup_error(name, "mem_bench is not built", "pcie") if missing else Check(name, "PASS"))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag_runner.run_tests", first_boot):
            rc, report = self._dry_install(Path(tmp), with_rc=True)
        self.assertEqual((report["overall_status"], rc), ("FAIL", 1))
        self.assertEqual(report["incomplete"], ["pcie_read_all"])
        self.assertIn("pcie_read_all did not run", report["verdict"][-1])
        (check,) = [c for c in report["phases"]["tests"]["checks"] if c["name"] == "pcie_read_all"]
        self.assertEqual(check["status"], "SKIP", "still a setup error, not a fault of the unit")
        retest = report["phases"]["retest"]
        self.assertIn("pcie_read_all failed or did not run on the first boot", retest["checks"][0]["details"])

    def test_a_refused_repeat_boot_reset_fails_the_run(self):
        # The reset gate refusing the reset before boot 2: those boots never ran, so the qualification is no pass.
        from diag.model import Check

        def refused(tt_smi, plan, phase, *a, **kw):
            phase.add(Check(name="reset_1_glx_reset", status="SKIP", details="reset gate: busy"))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag.retest.reset_loop", refused):
            rc, report = self._dry_install(Path(tmp), with_rc=True)
        self.assertEqual((report["overall_status"], rc), ("FAIL", 1))
        self.assertEqual(report["incomplete"], ["retest_reset_ok"])
        (ok,) = [c for c in report["phases"]["retest"]["checks"] if c["name"] == "retest_reset_ok"]
        self.assertIn("reset gate: busy", ok["data"]["setup_error"])

    def test_a_refused_first_reset_fails_the_run_and_ends_the_boots(self):
        # The gate refusing the reset before the first boot's tests: the boot under test was never reset into.
        from diag.model import Check
        from diag.resets import REFUSED

        def refused(tt_smi, plan, phase, *a, **kw):
            phase.add(Check(name="reset_1_glx_reset", status="SKIP", details=f"{REFUSED}reset gate: busy"))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag_runner.reset_loop", refused):
            rc, report = self._dry_install(Path(tmp), with_rc=True)
        self.assertEqual((report["overall_status"], rc), ("FAIL", 1))
        self.assertIn("reset_1_glx_reset", report["incomplete"])
        (check,) = report["phases"]["reset_loop"]["checks"]
        self.assertEqual(check["data"]["setup_error"], "reset refused: reset gate: busy")
        self.assertIn("reset_1_glx_reset failed or did not run", report["phases"]["retest"]["checks"][0]["details"])

    def test_a_failed_snapshot_after_the_first_reset_ends_the_boots(self):
        from diag.model import Check, Phase

        def lost_chip(tt_smi, plan, phase, *a, post_reset_phases=None, **kw):
            phase.add(Check(name="reset_1_glx_reset", status="PASS"))
            snap = Phase(name="snapshot_after_reset_1")
            snap.add(Check(name="pcie_device_count", status="FAIL"))
            snap.rollup()
            post_reset_phases.append((snap.name, snap))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag_runner.reset_loop", lost_chip):
            report = self._dry_install(Path(tmp))
        self.assertIn("pcie_device_count failed or did not run", report["phases"]["retest"]["checks"][0]["details"])

    def test_only_install_fails_an_incomplete_run(self):
        self.assertEqual({name for name, tier in TIERS.items() if tier.incomplete_fails}, {"install"})

    def test_a_failed_first_reset_ends_the_boots(self):
        from diag.model import Check

        def failed_reset(tt_smi, plan, phase, *a, **kw):
            phase.add(Check(name="reset_1_glx_reset", status="FAIL"))

        with tempfile.TemporaryDirectory() as tmp, mock.patch("diag_runner.reset_loop", failed_reset):
            report = self._dry_install(Path(tmp))
        retest = report["phases"]["retest"]
        self.assertEqual(retest["status"], "SKIP")
        self.assertIn("reset_1_glx_reset failed or did not run on the first boot", retest["checks"][0]["details"])

    def test_an_exported_link_count_wins_over_the_tiers(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ETH_TEST_EXPECTED_LINKS": "8"}):
            report = self._dry_install(Path(tmp), boots=1)
            flag = self._dry_install(Path(tmp) / "flag", boots=1, eth_expected_links=0)
        self.assertEqual((report["eth_expected_links"], flag["eth_expected_links"]), (8, 0))
        (check,) = [c for c in report["phases"]["tests"]["checks"] if c["name"] == "eth_link_up"]
        self.assertEqual(check["data"]["env_overrides"]["ETH_TEST_EXPECTED_LINKS"], "8")

    def test_act_reports_go_to_the_run_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._dry_install(Path(tmp), boots=1)
            logs = str((Path(tmp) / "out" / "logs").resolve())
        (check,) = [c for c in report["phases"]["tests"]["checks"] if c["name"] == "gddr_act_c3"]
        self.assertIn(f"STRESS_OUT_DIR={logs}", check["data"]["command"])

    def test_docker_wrapper_feature_probe_still_matches(self):
        # run_diag_docker.sh greps diag_runner.py for this flag to tell an image
        # that predates the sys-triage phase, and drops the phase's flags if it
        # is missing. The parser has to stay in that file for the probe to work.
        self.assertIn("--skip-sys-triage", (SUITE_DIR / "diag_runner.py").read_text())


class TestStageOrder(unittest.TestCase):
    def test_tests_and_end(self):
        t = select_stages(TIERS["weekly"], "gddr_full, eth_link_up,end")
        self.assertEqual((t.resets, t.tests, t.post_test_resets), ((), ("gddr_full", "eth_link_up"), ("-glx_reset",)))
        self.assertEqual((t.retest, t.eth_after_reset), (("gddr_full", "eth_link_up"), False))

    def test_links_stage_runs_on_the_scheduled_tiers(self):
        for name in ("daily", "weekly", "full"):
            with self.subTest(name):
                t = TIERS[name]
                self.assertTrue(t.eth_after_reset)
                self.assertTrue({"eth_link_up", "eth_bandwidth", "pcie_read", "pcie_write"} <= set(t.tests))
        self.assertIn("eth_data_integrity", TIERS["weekly"].tests)
        self.assertEqual(TIERS["full"].retest[1], "gddr_act_all")
        self.assertFalse(TIERS["flash"].eth_after_reset)

    def test_runner_fires_stage_hooks_around_the_eth_stage(self):
        import diag_runner

        calls = []
        hook = lambda h, event, step, status, *a, **k: calls.append((event, step)) or 0  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            d = Path(tmp)
            with mock.patch.object(diag_runner, "call_hook", hook), mock.patch.object(diag_runner, "run_eth_status"):
                diag_runner.run_diag(
                    "flash",
                    input_snapshot=d / "snap.json",
                    output=d / "r.json",
                    snapshot_out=d / "s.json",
                    dry_run=True,
                    hook="h",
                )
        self.assertEqual(
            [c for c in calls if c[0].startswith("stage-")], [("stage-start", "eth"), ("stage-end", "eth")]
        )

    def test_unknown_or_out_of_order_is_refused(self):
        for order in ("bogus", "end,reset", "eth_link_up,gddr_full"):
            with self.subTest(order), self.assertRaises(ValueError):
                select_stages(TIERS["weekly"], order)

    def test_cli_flags_parse(self):
        from diag_runner import build_diag_arg_parser

        a = build_diag_arg_parser().parse_args(
            ["--tier", "weekly", "--stage-order", "reset", "--reset-gate", "gate --x", "--hook", "/h.sh"]
        )
        self.assertEqual((a.stage_order, a.reset_gate, a.hook), ("reset", "gate --x", "/h.sh"))
        self.assertFalse(a.hsc_clear, "the latch clear is opt-in")
        self.assertTrue(build_diag_arg_parser().parse_args(["--tier", "weekly", "--hsc-clear"]).hsc_clear)

    def test_empty_input_snapshot_is_not_judged(self):
        _rc, report = run_weekly("", stage_order="end")
        snap = report["phases"]["snapshot"]["checks"]
        self.assertEqual([c["status"] for c in snap if c["name"] == "snapshot_capture"], ["SKIP"])
        self.assertIn("post_test_reset", report["phases"])

    def test_run_diag_wires_order_gate_and_hook(self):
        import diag_runner

        from diag.model import Check

        def skipped(_tt_smi, _plan, phase, *_a, **_kw):
            phase.add(Check(name="reset_1_glx_reset", status="SKIP", details="reset cannot run: reset gate: busy"))

        pre, post, hook = mock.Mock(side_effect=skipped), mock.Mock(side_effect=skipped), mock.Mock()
        with mock.patch.object(diag_runner, "reset_loop", pre), mock.patch.object(
            diag_runner, "run_post_test_reset", post
        ), mock.patch.object(diag_runner, "call_hook", hook):
            _rc, report = run_weekly(
                tt_smi_path="/usr/bin/true",
                skip_triage=True,  # a caller passes it with --stage-order and still gets the end reset
                skip_qsfp_tests=True,
                skip_sys_triage=True,
                stage_order="reset,end",
                reset_gate="G",
                hook="H",
            )
        self.assertEqual(
            [c.args[:3] for c in hook.call_args_list],
            [
                ("H", "stage-start", "reset"),
                ("H", "stage-end", "reset"),
                ("H", "stage-start", "end"),
                ("H", "stage-end", "end"),
            ],
        )
        self.assertEqual((pre.call_args.kwargs["gate"], pre.call_args.kwargs["hook"]), ("G", "H"))
        self.assertEqual(post.call_args.args[1:], (("-glx_reset",), mock.ANY, True, "G", "H", mock.ANY))
        self.assertEqual([c["name"] for c in report["phases"]["tests"]["checks"]], ["tests"])  # no tests in the order
        self.assertNotIn("retest", report["phases"])
        # A reset phase that only skipped stays SKIP (Phase.rollup), not PASS.
        self.assertEqual([report["phases"][p]["status"] for p in ("reset_loop", "post_test_reset")], ["SKIP", "SKIP"])

    def test_a_phase_of_only_a_setup_error_reads_warn_not_skip(self):
        import diag_runner

        from diag.model import SETUP_ERROR, Check

        def gap(phase, *_a):
            phase.add(
                Check(name="sel_thermal", status="SKIP", details="setup error: no ipmitool", data={SETUP_ERROR: "x"})
            )

        with mock.patch.object(diag_runner, "check_psu_ac"), mock.patch.object(diag_runner, "check_sel_thermal", gap):
            _rc, report = run_weekly(skip_reset=True, skip_tests=True, skip_triage=True, skip_qsfp_tests=True)
        self.assertEqual(report["phases"]["psu_ac"]["status"], "WARN")

    def test_the_end_open_runs_without_the_end_reset_under_skip_reset_or_skip_triage(self):
        import diag_runner

        from diag.end_open import END_FABRIC
        from diag.model import Check

        def opened(_tt_metal, _cfg, phase, *_a, **_kw):
            phase.add(Check(name=END_FABRIC, status="PASS", ip="eth"))

        for label, kw, n_resets in (
            ("default", {}, 1),
            ("--skip-reset", {"skip_reset": True}, 0),
            ("--skip-triage", {"skip_triage": True}, 0),
            ("--skip-triage --stage-order end", {"skip_triage": True, "stage_order": "end"}, 1),
        ):
            with self.subTest(label), mock.patch.object(diag_runner, "run_post_test_reset") as post, mock.patch.object(
                diag_runner, "run_end_open", side_effect=opened
            ) as end, mock.patch.object(diag_runner, "call_hook") as hook:
                _rc, report = run_weekly(
                    tt_smi_path="/usr/bin/true", skip_qsfp_tests=True, skip_sys_triage=True, hook="H", **kw
                )
                self.assertEqual((post.call_count, end.call_count), (n_resets, 1))
                self.assertIn(END_FABRIC, [c["name"] for c in report["phases"]["post_test_reset"]["checks"]])
                self.assertIn(("H", "stage-start", "end"), [c.args[:3] for c in hook.call_args_list])

    def test_reset_only(self):
        t = select_stages(TIERS["weekly"], "reset")
        self.assertEqual(
            (t.resets, t.tests, t.retest, t.post_test_resets, t.eth_status), (TIERS["weekly"].resets, (), (), (), False)
        )


class TestAerTiers(unittest.TestCase):
    def test_every_tier_with_the_galaxy_load_judges_the_aer_errors(self):
        self.assertEqual([n for n, t in TIERS.items() if t.aer_diff], ["daily", "weekly", "full"])
        self.assertTrue(all(TIERS[n].load_mode for n in ("daily", "weekly", "full")))


class TestFirmwareReads(unittest.TestCase):
    def test_every_tier_from_daily_up_reads_the_firmware_once(self):
        self.assertEqual([n for n, t in TIERS.items() if t.firmware_reads], ["daily", "weekly", "full"])

    def test_stage_order_can_name_it(self):
        self.assertTrue(select_stages(TIERS["daily"], "reset,firmware_reads,end").firmware_reads)
        self.assertFalse(select_stages(TIERS["daily"], "reset,end").firmware_reads)

    def test_run_diag_runs_it_in_the_tests_phase_after_the_resets(self):
        import diag_runner
        from diag.model import Check

        seen = []
        fw = Check(name="firmware_reads", status="WARN", details="x", ip="fw")
        with mock.patch.object(diag_runner, "firmware_check", lambda d: seen.append(d) or fw), mock.patch.object(
            diag_runner, "sel_lines", lambda *_: []
        ), mock.patch.object(diag_runner, "sel_power_lines", lambda *_: []), mock.patch.object(
            diag_runner, "collect_fru_info", lambda *_: None
        ), mock.patch.object(
            diag_runner, "read_power", lambda *_a, **_k: {}
        ), mock.patch.object(
            diag_runner.hooks, "capture", lambda *_: None
        ), mock.patch.object(
            diag_runner.hooks.subprocess,
            "run",
            lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""),
        ):
            _rc, report = run_weekly(
                stage_order="firmware_reads", skip_triage=True, skip_sys_triage=True, dry_run=False
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual([c["name"] for c in report["phases"]["tests"]["checks"]], ["firmware_reads"])


if __name__ == "__main__":
    unittest.main()
