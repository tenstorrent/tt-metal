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
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag.busbar import LOAD_TESTS  # noqa: E402
from tiers import DEPRECATED_TIER_ALIASES, TIERS  # noqa: E402

ACCEPTED = set(TIERS) | set(DEPRECATED_TIER_ALIASES)

# A case-statement arm listing the tiers, e.g. `flash|daily|weekly|full|pre_bmc_reboot|light|...)`.
TIER_ARM_RE = re.compile(r"^\s*((?:[a-z_]+\|)+[a-z_]+)\)", re.MULTILINE)


def tier_arms(script: str) -> list[set[str]]:
    text = (SUITE_DIR / script).read_text()
    return [set(m.group(1).split("|")) for m in TIER_ARM_RE.finditer(text) if "daily" in m.group(1)]


class TestDidtRunnerTiers(unittest.TestCase):
    def test_daily_runs_the_daily_config_after_the_other_device_tests(self):
        device = [t for t in TIERS["daily"].tests if t not in LOAD_TESTS]
        self.assertEqual(device[-1], "didt_runner_daily")

    def test_the_didt_runner_runs_right_before_the_galaxy_load(self):
        for name, tier in TIERS.items():
            didt = [i for i, t in enumerate(tier.tests) if t.startswith("didt_runner_")]
            load = [i for i, t in enumerate(tier.tests) if t in LOAD_TESTS]
            if didt and load:
                with self.subTest(name):
                    self.assertEqual(didt[-1] + 1, load[0])

    def test_weekly_and_full_run_the_weekly_config(self):
        for tier in ("weekly", "full"):
            with self.subTest(tier):
                self.assertIn("didt_runner_weekly", TIERS[tier].tests)
                self.assertNotIn("didt_runner_daily", TIERS[tier].tests)


class TestShellWrappersAgree(unittest.TestCase):
    def test_run_diag_accepts_every_tier(self):
        arms = tier_arms("run_diag.sh")
        self.assertEqual(len(arms), 1, arms)
        self.assertEqual(arms[0], ACCEPTED)

    def test_run_diag_docker_accepts_every_tier(self):
        arms = tier_arms("run_diag_docker.sh")
        # The positional form and the case under -t/--tier.
        self.assertEqual(len(arms), 2, arms)
        for arm in arms:
            self.assertEqual(arm, ACCEPTED)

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
        self.assertEqual({name for name, tier in TIERS.items() if not tier.qsfp_tests}, {"flash"})
        text = (SUITE_DIR / "run_diag_docker.sh").read_text()
        self.assertIn("[[ ${TIER} != flash ]]", text)

    def test_only_flash_prints_the_eth_summary(self):
        self.assertEqual({name for name, tier in TIERS.items() if tier.eth_summary}, {"flash"})

    def test_every_tier_ends_with_the_erisc_debug_dump(self):
        self.assertEqual({name for name, tier in TIERS.items() if not tier.erisc_debug}, set())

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
        self.assertEqual(set(kwargs["choices"]), ACCEPTED)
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
        load = {n for n, t in TIERS.items() if t.galaxy_load}
        load |= {old for old, new in DEPRECATED_TIER_ALIASES.items() if new in load}
        self.assertEqual(set(timeouts), load)
        for old, new in DEPRECATED_TIER_ALIASES.items():
            if new in load:
                self.assertEqual(timeouts[old], timeouts[new], old)

    def test_run_health_check_passes_tests_on(self):
        # --tests picks the tests in diag_runner; the entry point only forwards it.
        tree = ast.parse((SUITE_DIR / "test_infrastructure" / "run_health_check.py").read_text())
        flags = {
            n.args[0].value
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant)
        }
        self.assertIn("--tests", flags)
        (call,) = [
            n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "run_diag_subprocess"
        ]
        extra = [kw.value for kw in call.keywords if kw.arg == "extra_args"]
        self.assertEqual(len(extra), 1)
        self.assertIn(
            '"--tests", args.tests',
            ast.get_source_segment(
                (SUITE_DIR / "test_infrastructure" / "run_health_check.py").read_text(), extra[0]
            ).replace("'", '"'),
        )


class TestDiagRunnerCli(unittest.TestCase):
    def test_tier_choices_follow_tiers(self):
        from diag_runner import build_diag_arg_parser

        action = next(a for a in build_diag_arg_parser()._actions if "--tier" in a.option_strings)
        self.assertEqual(list(action.choices), [*TIERS, *DEPRECATED_TIER_ALIASES])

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

    def test_skip_flags_skip_the_retest(self):
        from diag_runner import run_diag

        for flag in ("skip_reset", "skip_tests"):
            with self.subTest(flag), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    _rc, report = run_diag(
                        "weekly",
                        input_snapshot=d / "missing.json",
                        output=d / "report.json",
                        snapshot_out=d / "snapshot.json",
                        dry_run=True,
                        skip_triage=True,
                        skip_qsfp_tests=True,
                        skip_sys_triage=True,
                        # Dry run still resolves tt-smi for the resets it prints.
                        tt_smi_path="/usr/bin/true",
                        **{flag: True},
                    )
                retest = report["phases"]["retest"]
                self.assertEqual(retest["status"], "SKIP")
                self.assertEqual([c["name"] for c in retest["checks"]], ["retest"])

    def test_docker_wrapper_feature_probe_still_matches(self):
        # run_diag_docker.sh greps diag_runner.py for this flag to tell an image
        # that predates the sys-triage phase, and drops the phase's flags if it
        # is missing. The parser has to stay in that file for the probe to work.
        self.assertIn("--skip-sys-triage", (SUITE_DIR / "diag_runner.py").read_text())


if __name__ == "__main__":
    unittest.main()
