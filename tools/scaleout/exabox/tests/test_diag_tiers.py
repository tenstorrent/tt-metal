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
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag import resets  # noqa: E402
from tiers import (
    BUSBAR_STEPS,
    DEPRECATED_TIER_ALIASES,
    TIERS,
    Step,
    busbar_plan,
    select_stages,
    smoke_cut,
    stage_config,
)  # noqa: E402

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

    def test_docker_wrapper_feature_probe_still_matches(self):
        # run_diag_docker.sh greps diag_runner.py for this flag to tell an image
        # that predates the sys-triage phase, and drops the phase's flags if it
        # is missing. The parser has to stay in that file for the probe to work.
        self.assertIn("--skip-sys-triage", (SUITE_DIR / "diag_runner.py").read_text())


def run_weekly(snapshot_text=None, **kw):
    """A dry-run weekly run_diag; the input snapshot is missing unless snapshot_text is given."""
    from diag_runner import run_diag

    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        d = Path(tmp)
        if snapshot_text is not None:
            (d / "snap.json").write_text(snapshot_text)
        kw.setdefault("dry_run", True)
        return run_diag("weekly", input_snapshot=d / "snap.json", output=d / "r.json", snapshot_out=d / "s.json", **kw)


class TestStageConfig(unittest.TestCase):
    def test_each_key_is_read(self):
        cfg = stage_config(
            '{"busbar_steps": [{"name": "mu", "quiet_s": 5, "load": "max_util", "load_s": 60, "env": {"A": "1"}}],'
            ' "end_delay_s": 60, "known_dropped_tray": 3, "i2c_lock": "/run/lock/i2c"}'
        )
        self.assertEqual(cfg["busbar_steps"], (Step("mu", 5, "max_util", 60, {"A": "1"}),))
        self.assertEqual((cfg["end_delay_s"], cfg["known_dropped_tray"], cfg["i2c_lock"]), (60, 3, "/run/lock/i2c"))
        self.assertEqual(stage_config("{}"), {})

    def test_a_part_step_names_a_program_and_its_args(self):
        cfg = stage_config(
            '{"busbar_steps": [{"name": "p", "quiet_s": 0, "load": "part", "load_s": 5, "argv": ["fabric_repro.py", "-x"]}]}'
        )
        self.assertEqual(cfg["busbar_steps"], (Step("p", 0, "part", 5, argv=("fabric_repro.py", "-x")),))
        with self.assertRaises(ValueError):  # the parts plan moved to the caller
            stage_config('{"busbar_parts": "plain"}')

    def test_galaxy_dir_names_the_part_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = '{"name": "p", "quiet_s": 0, "load": "part", "load_s": 5, "argv": ["mine.py"]}'
            with self.assertRaises(ValueError):  # its program is not there
                stage_config(f'{{"galaxy_dir": "{tmp}", "busbar_steps": [{step}]}}')
            (Path(tmp) / "mine.py").write_text("")
            cfg = stage_config(f'{{"galaxy_dir": "{tmp}", "busbar_steps": [{step}]}}')
            self.assertEqual(cfg["galaxy_dir"], str(Path(tmp).resolve()))
            cwd = os.getcwd()
            try:  # a relative dir is made absolute: the parts run from tt_metal, not from here
                os.chdir(Path(tmp).parent)
                rel = stage_config(f'{{"galaxy_dir": "{Path(tmp).name}"}}')["galaxy_dir"]
            finally:
                os.chdir(cwd)
            self.assertEqual(rel, str(Path(tmp).resolve()))
        for bad in ('{"galaxy_dir": 1}', '{"galaxy_dir": "/no/such/dir"}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)

    def test_bad_parts_are_refused(self):
        part = '{"name": "p", "quiet_s": 0, "load": "%s", "load_s": 5, "argv": %s}'
        for bad in (
            '{"busbar_steps": [%s]}' % (part % ("part", "[]")),
            '{"busbar_steps": [%s]}' % (part % ("part", '["no_such.py"]')),
            '{"busbar_steps": [%s]}' % (part % ("part", '["../tiers.py"]')),
            '{"busbar_steps": [%s]}' % (part % ("part", '["fabric_repro.py", 3]')),
            '{"busbar_steps": [%s]}' % (part % ("didt", '["fabric_repro.py"]')),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)

    def test_start_clear_faults_is_a_flag_and_hook_captures_is_gone(self):
        self.assertIs(stage_config('{"start_clear_faults": true}')["start_clear_faults"], True)
        for bad in ('{"start_clear_faults": 1}', '{"start_clear_faults": "yes"}', '{"hook_captures": true}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)

    def test_hang_guard_and_cpld_dump_are_on_by_default_with_an_opt_out(self):
        import diag_runner

        self.assertIs(stage_config('{"hang_guard": false}')["hang_guard"], False)
        for bad in ('{"hang_guard": "no"}', '{"cpld_dump": 1}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)
        got = []
        for cfg in ({}, {"hang_guard": True}, {"hang_guard": False, "cpld_dump": "/x/dump"}):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                diag_runner, "run_event", lambda ev, step, st, outdir, args, bmc=None: got.append(args) or []
            ), mock.patch.object(diag_runner, "CaptureBmc"):
                diag_runner.stage_captures(Path(tmp), cfg, [])("stage-start", "busbar", "-")
        self.assertEqual([a.hang_guard for a in got], [True, True, False])
        self.assertEqual(got[2].cpld_dump, "/x/dump")

    def test_the_ipmitool_key_is_checked_and_reaches_the_capture_args(self):
        import diag_runner

        cfg = stage_config('{"ipmitool": "sudo -n ipmitool"}')
        for bad in ('{"ipmitool": 1}',):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)
        seen = []
        with mock.patch.object(diag_runner, "CaptureBmc", lambda *a: seen.append(a)), mock.patch.object(
            diag_runner, "run_event", lambda ev, st, status, out, args, bmc: seen.append(args) or []
        ), tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "captures").mkdir()
            diag_runner.stage_captures(out, cfg, [])("stage-start", "busbar", "-")
            diag_runner.stage_captures(out, {}, [])("stage-start", "busbar", "-")
        (route, got), (_, none) = seen[:2], seen[2:]
        self.assertEqual(route[0], "sudo -n ipmitool")
        self.assertEqual(got.ipmitool, "sudo -n ipmitool")
        self.assertEqual(none.ipmitool, None, "no key: as before")

    def test_the_run_ends_with_the_end_open_after_the_end_reset(self):
        import diag_runner

        with mock.patch.object(diag_runner, "run_end_open") as end_open:
            run_weekly(stage_config={"end_dbi_wall_s": 3})
        phase, cfg = end_open.call_args.args[2], end_open.call_args.args[1]
        self.assertEqual((phase.name, cfg["end_dbi_wall_s"]), ("post_test_reset", 3))

    def test_smoke_is_given_directly(self):
        self.assertTrue(stage_config('{"smoke": true}')["smoke"])
        self.assertNotIn("smoke", stage_config("{}"))
        with self.assertRaises(ValueError):
            stage_config('{"smoke": "yes"}')

    def test_smoke_cut_keeps_one_pre_test_reset_and_drops_the_retest(self):
        weekly = TIERS["weekly"]
        self.assertGreater(len(weekly.resets), 1)
        self.assertTrue(weekly.retest)
        cut = smoke_cut(weekly)
        self.assertEqual((cut.resets, cut.retest), (weekly.resets[:1], ()))
        self.assertEqual(cut.post_test_resets, weekly.post_test_resets)  # the end reset stays
        self.assertEqual((cut.load_mode, cut.links), (weekly.load_mode, weekly.links))

    def test_a_smoke_run_resets_once_and_skips_the_retest(self):
        import diag_runner

        with mock.patch.object(diag_runner, "reset_loop") as pre, mock.patch.object(
            diag_runner, "run_retest"
        ) as retest:
            run_weekly(stage_config={"smoke": True}, tt_smi_path="/usr/bin/true", skip_triage=True)
            self.assertEqual(len(pre.call_args.args[1]), 1)
            retest.assert_not_called()
            pre.reset_mock()
            run_weekly(tt_smi_path="/usr/bin/true", skip_triage=True)
            self.assertEqual(len(pre.call_args.args[1]), len(TIERS["weekly"].resets))

    def test_unknown_keys_and_bad_values_are_refused(self):
        step = '{"name": "a", "quiet_s": 0, "load": "%s", "load_s": 1}'
        for bad in (
            "[]",
            '{"end_delay": 60}',
            '{"end_delay_s": -1}',
            '{"known_dropped_tray": 5}',
            '{"busbar_steps": [%s]}' % (step % "no_such_load"),
            '{"busbar_steps": [{"name": "a", "load": "didt"}]}',
            '{"busbar_steps": [%s, %s]}' % (step % "didt", step % "didt"),
            '{"busbar_steps": []}',
            '{"end_delay_s": "60"}',
            '{"i2c_lock": 3}',
            '{"busbar_steps": [{"name": "a", "quiet_s": "5", "load": "didt", "load_s": 1}]}',
            '{"busbar_steps": [{"name": "a", "quiet_s": 0, "load": "didt", "load_s": true}]}',
            '{"busbar_steps": [{"name": "a", "quiet_s": 0, "load": ["didt"], "load_s": 1}]}',
            '{"busbar_steps": [{"name": "a", "quiet_s": 0, "load": "didt", "load_s": 1, "env": {"X": 70}}]}',
            '{"busbar_steps": [{"name": "a", "quiet_s": 0, "load": "didt", "load_s": 1, "env": ["X"]}]}',
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)

    def test_a_hook_load_is_hook_and_a_lower_case_name(self):
        step = '{"busbar_steps": [{"name": "a", "quiet_s": 0, "load": "%s", "load_s": 1}]}'
        self.assertEqual(stage_config(step % "hook:heavy_2")["busbar_steps"][0].load, "hook:heavy_2")
        for bad in ("hook:", "hook:Heavy", "hook:a b", "hook:a;b", "heavy"):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(step % bad)

    def test_cli_refuses_a_bad_stage_config_before_any_stage(self):
        import diag_runner

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "c.json").write_text('{"end_delay": 60}')
            argv = ["diag_runner.py", "--tier", "weekly", "--stage-config", str(Path(tmp) / "c.json")]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(diag_runner, "run_diag") as run_diag:
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_:
                    diag_runner.main()
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("end_delay", err.getvalue())
        run_diag.assert_not_called()

    def test_runner_fires_stage_hooks_and_applies_the_config(self):
        import diag_runner

        calls = []
        hook = lambda h, event, step, status, *a, **k: calls.append((event, step)) or 0  # noqa: E731
        cfg = stage_config('{"end_delay_s": 7, "known_dropped_tray": 2, "i2c_lock": "/run/lock/i2c"}')
        logged = []
        self.addCleanup(resets.KNOWN_DROPPED.clear)
        with mock.patch.object(diag_runner, "call_hook", hook), mock.patch.object(
            diag_runner, "Bmc", wraps=diag_runner.Bmc
        ) as bmc, mock.patch.object(diag_runner, "log", logged.append):
            run_weekly(hook="h", tt_smi_path="/usr/bin/true", stage_config=cfg)
        stages = [c for c in calls if c[0].startswith("stage-")]
        want = [(e, s) for s in ("reset", "tests", "busbar", "links", "end") for e in ("stage-start", "stage-end")]
        self.assertEqual(stages, want)
        self.assertEqual(bmc.call_args.args, (True, "/run/lock/i2c"))
        self.assertEqual(resets.KNOWN_DROPPED, {2})
        self.assertIn("end: waiting 7 s after the reset (end_delay_s) (dry)", logged)

    def test_runner_captures_each_event_into_its_output_dir(self):
        import diag_runner

        lines, seen = [], []

        def run_event(event, step, status, outdir, args, bmc):
            seen.append((event, outdir, args.hsc_clear, args.i2c_lock))
            routes.add(bmc)
            return [f"WARN {event}"]

        routes = set()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            diag_runner, "run_event", run_event
        ), mock.patch.object(diag_runner, "CaptureBmc") as route:
            out = Path(tmp)
            (out / "captures").mkdir()
            (out / "captures" / "state.json").write_text('{"run": "the last run"}')
            capture = diag_runner.stage_captures(out, {"i2c_lock": "/run/lock/i2c", "start_clear_faults": True}, lines)
            self.assertFalse((out / "captures" / "state.json").exists(), "a new run starts from no state")
            for event in ("run-start", "stage-start", "load", "other", "reset"):
                capture(event, "busbar", "-")
            with mock.patch.object(diag_runner, "run_event", side_effect=OSError("bus")):
                capture("stage-end", "busbar", "PASS")
        self.assertEqual(seen, [(e, out, True, "/run/lock/i2c") for e in ("run-start", "stage-start", "load", "reset")])
        self.assertEqual(
            lines,
            [
                "WARN run-start",
                "WARN stage-start",
                "WARN load",
                "WARN reset",
                "capture stage-end busbar failed: OSError('bus')",
            ],
        )
        self.assertEqual((route.call_count, routes), (1, {route.return_value}), "one capture route for the run")
        with mock.patch.object(diag_runner, "stage_captures") as stage_captures:
            run_weekly()
        stage_captures.assert_not_called()

    def test_startup_bmc_reads_overlap_and_end_before_the_first_stage(self):
        import diag_runner

        events, real = [], {}

        def slow(name):
            real[name] = getattr(diag_runner, name)

            def read(*a, **k):
                events.append(f"{name} start")
                time.sleep(0.3)
                events.append(f"{name} end")
                return real[name](*a, **k)

            return read

        hook = lambda h, event, step, *a, **k: events.append(f"{event} {step}") or 0  # noqa: E731
        with mock.patch.object(diag_runner, "call_hook", hook), mock.patch.multiple(
            diag_runner,
            sel_lines=slow("sel_lines"),
            read_power=slow("read_power"),
            collect_fru_info=slow("collect_fru_info"),
        ):
            run_weekly()
        first = events.index("stage-start reset")
        self.assertEqual(sorted(events[:3]), ["collect_fru_info start", "read_power start", "sel_lines start"])
        for name in ("sel_lines", "read_power", "collect_fru_info"):
            self.assertLess(events.index(f"{name} end"), first, name)

    def test_captures_append_each_line_to_findings_live_as_it_is_found(self):
        import diag_runner

        def run_event(event, step, status, outdir, args, bmc):
            if event == "stage-end":
                raise OSError("bus")
            return {"after": ["HSC FAIL tray 1: x", "AER WARN 04:00.0"], "reset": ["CHIP DROP tray 2"]}.get(event, [])

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            diag_runner, "run_event", run_event
        ), mock.patch.object(diag_runner, "CaptureBmc"):
            live = Path(tmp) / "captures" / "findings.live"
            live.parent.mkdir()
            live.write_text("an earlier run\n")
            capture = diag_runner.stage_captures(Path(tmp), {}, [])
            self.assertFalse(live.exists(), "a new run starts with none")
            capture("stage-start", "busbar", "-")
            capture("after", "qb", "fail")
            self.assertEqual(  # already there while the run goes on: a killed run keeps them
                live.read_text().splitlines(), ["after\tqb\tHSC FAIL tray 1: x", "after\tqb\tAER WARN 04:00.0"]
            )
            capture("reset", "end", "-")
            capture("stage-end", "end", "PASS")
            self.assertEqual(
                live.read_text().splitlines()[2:],
                ["reset\tend\tCHIP DROP tray 2", "stage-end\tend\tcapture stage-end end failed: OSError('bus')"],
            )

    def test_stage_end_end_runs_the_hook_before_its_capture_and_every_other_event_after(self):
        from diag import common

        def hook_ran(*a, **k):
            seen.append("hook")
            return mock.Mock(returncode=0)

        for event, step, order in (
            ("stage-end", "end", ["hook", "capture"]),
            ("stage-end", "busbar", ["capture", "hook"]),
            ("stage-start", "end", ["capture", "hook"]),
        ):
            seen = []
            with self.subTest(event=event, step=step), tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                common, "CAPTURE", lambda *a: seen.append("capture")
            ), mock.patch.object(common.subprocess, "run", hook_ran):
                common.call_hook("hook.sh", event, step, "-", Path(tmp), False)
            self.assertEqual(seen, order)
        seen = []  # no hook: the capture still runs once
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            common, "CAPTURE", lambda *a: seen.append("capture")
        ):
            common.call_hook(None, "stage-end", "end", "-", Path(tmp), False)
        self.assertEqual(seen, ["capture"])

    def test_each_capture_event_runs_once_per_call_hook_with_or_without_a_hook(self):
        """A guard against regressions: it does not prove the fix, since it also passes on 4734c9cf."""
        import diag_runner
        from diag import common
        from diag.captures import EVENTS

        for hook in ("true", None):
            seen = []
            with self.subTest(hook=hook), mock.patch.object(
                diag_runner, "run_event", lambda e, *a: seen.append(e) or []
            ), mock.patch.object(diag_runner, "CaptureBmc"), mock.patch.object(common, "CAPTURE", None):
                common.CAPTURE = diag_runner.stage_captures(Path(tempfile.mkdtemp()), {}, [])
                for event in common.HOOK_EVENTS:
                    common.call_hook(hook, event, "busbar", "-", Path(tempfile.mkdtemp()), False)
                self.assertEqual(seen, [e for e in common.HOOK_EVENTS if e in (*EVENTS, "load")])

    def test_runner_runs_the_configured_busbar_steps(self):
        import diag_runner

        cfg = stage_config('{"busbar_steps": [{"name": "mu", "quiet_s": 5, "load": "max_util", "load_s": 60}]}')
        with mock.patch.object(diag_runner, "run_busbar") as run_busbar:
            run_weekly(stage_config=cfg)
        self.assertEqual(run_busbar.call_args.args[1], (Step("mu", 5, "max_util", 60),))
        with mock.patch.object(diag_runner, "run_busbar") as run_busbar:
            run_weekly()
        self.assertEqual(run_busbar.call_args.args[1], BUSBAR_STEPS[TIERS["weekly"].load_mode])

    def test_live_end_delay_sleeps_end_delay_s(self):
        import diag_runner

        with mock.patch.object(diag_runner.time, "sleep") as sleep, mock.patch.object(diag_runner, "log"):
            diag_runner.end_delay({"end_delay_s": 7}, False)
            diag_runner.end_delay({}, False)
        sleep.assert_called_once_with(7)

    def test_i2c_lock_names_the_bmc_lock(self):
        from diag.sensors import Bmc

        with mock.patch.dict(os.environ, {"HSC_I2C_LOCK": "/env.lock"}):
            self.assertEqual((Bmc(False, "/x").lock, Bmc(False).lock), ("/x", "/env.lock"))

    def test_end_wall_keys_are_numbers_from_zero(self):
        cfg = stage_config('{"end_dbi_wall_s": 0, "end_noc_wall_s": 2.5}')
        self.assertEqual((cfg["end_dbi_wall_s"], cfg["end_noc_wall_s"]), (0, 2.5))
        for bad in ('{"end_dbi_wall_s": -1}', '{"end_noc_wall_s": "10"}', '{"end_noc_wall_s": true}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)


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
        self.assertTrue({"eth_data_integrity", "noc_integrity"} <= set(TIERS["weekly"].tests))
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
            diag_runner.common, "capture", lambda *_: None
        ), mock.patch.object(
            diag_runner.common.subprocess,
            "run",
            lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""),
        ):
            _rc, report = run_weekly(
                stage_order="firmware_reads", skip_triage=True, skip_sys_triage=True, dry_run=False
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual([c["name"] for c in report["phases"]["tests"]["checks"]], ["firmware_reads"])


# Faults the bus-bar load has caught on real boxes, and where: each row is (fault, any of (where, seconds of it
# needed)). "qb" is a quiet-then-burst cycle's burst, "mix" a CCL-mix chunk, "mix_check" one with its math check on,
# "heavy" the heavy chunk, "all" every part (the step was not logged). Daily must cover each row.
CATCHES = (
    ("tray drop in the first quiet burst, every run", (("qb", 30),)),
    ("tray drop about 15 s into the first burst", (("qb", 15),)),
    ("tray drop in a burst, else in a 2 or 3 min chunk", (("qb", 30), ("mix", 120))),
    ("tray 12 V loss in a chunk", (("mix", 60),)),
    ("wrong math on 8 chips, first check 2.2 min into a 2 min chunk", (("mix_check", 120),)),
    ("wrong math on one chip in chunk 2 (the heavy chunk alone missed it)", (("mix_check", 120),)),
    ("tray drop in CCL-mix chunk 1 (bursts clean)", (("mix", 60),)),
    ("two trays drop in the quiet bursts", (("qb", 30),)),
    ("tray drop 7 min into the stage, step not logged", (("all", 0),)),
    ("tray drop 2:46 into the 3 min chunk", (("mix", 166),)),
    ("tray drop 13 s into chunk 1", (("mix", 13),)),
    ("tray drop 1.4 min into the heavy chunk", (("heavy", 84),)),
    ("chip hang with PCIe errors in the quiet bursts", (("qb", 30),)),
    ("tray drop in a chunk and in a burst", (("qb", 30), ("mix", 60))),
)


def _opt(st: Step, name: str) -> str:
    return st.argv[len(st.argv) - 1 - st.argv[::-1].index(name) + 1]


def covered(steps) -> dict[str, list[float]]:
    """What a plan runs, as CATCHES' "where": seconds of each."""
    by = {st.name: st for st in steps}
    out = {"qb": [], "mix": [], "mix_check": [], "heavy": [], "all": []}
    if "part_qb" in by:
        out["qb"].append(float(_opt(by["part_qb"], "--burst-s")))
    if "part_mix" in by:
        mix = [60 * float(m) for m in _opt(by["part_mix"], "--chunk-min").split(",")]
        out["mix"] += mix
        if _opt(by["part_mix"], "--heavy-check-each") == "1":
            out["mix_check"] += mix
    if "part_heavy" in by:
        out["heavy"].append(60 * float(_opt(by["part_heavy"], "--chunk-min")))
    if {"part_qb", "part_mix", "part_step", "part_heavy"} <= set(by):
        out["all"].append(0)
    return out


class TestBusbarPlan(unittest.TestCase):
    def test_each_tier_covers_every_known_catch(self):
        for mode in ("daily", "weekly", "full"):
            have = covered(BUSBAR_STEPS[mode])
            for fault, anyof in CATCHES:
                with self.subTest(mode=mode, fault=fault):
                    self.assertTrue(any(s >= need for where, need in anyof for s in have[where]))

    def test_daily_is_the_parts_only_with_their_math_checks(self):
        daily = {st.name: st for st in BUSBAR_STEPS["daily"]}
        self.assertEqual(list(daily), ["part_qb", "part_mix", "part_step", "part_heavy"])
        self.assertEqual(_opt(daily["part_step"], "--numeric-every"), "500")
        self.assertEqual(_opt(daily["part_heavy"], "--heavy-check-each"), "1")
        self.assertLessEqual(sum(s.quiet_s + s.load_s for s in daily.values()), 15 * 60)

    def test_every_tier_load_mode_has_a_plan(self):
        self.assertLessEqual({t.load_mode for t in TIERS.values()} - {""}, set(BUSBAR_STEPS))
        self.assertTrue(all(s.quiet_s <= 1 and s.load_s <= 8 for s in BUSBAR_STEPS["smoke"]))  # seconds each

    def test_busbar_plan_picks_smoke_and_appends_the_callers_extra(self):
        extra = '{"name": "x", "quiet_s": 0, "load": "pcie_bw", "load_s": 0}'
        cfg = stage_config(f'{{"busbar_extra": [{extra}]}}')
        self.assertEqual(busbar_plan("daily", {}, False), BUSBAR_STEPS["daily"])
        self.assertEqual(busbar_plan("daily", {}, True), BUSBAR_STEPS["smoke"])
        self.assertEqual(busbar_plan("weekly", cfg, False), (*BUSBAR_STEPS["weekly"], Step("x", 0, "pcie_bw", 0)))
        mine = extra.replace('"x"', '"y"')
        own = stage_config(f'{{"busbar_steps": [{mine}], "busbar_extra": [{extra}]}}')
        self.assertEqual([s.name for s in busbar_plan("full", own, True)], ["y", "x"])

    def test_a_stage_config_load_mode_sets_the_length(self):
        extra = '{"name": "x", "quiet_s": 0, "load": "pcie_bw", "load_s": 0}'
        cfg = stage_config(f'{{"load_mode": "daily", "busbar_extra": [{extra}]}}')
        self.assertEqual(busbar_plan("full", cfg, False), (*BUSBAR_STEPS["daily"], Step("x", 0, "pcie_bw", 0)))
        self.assertEqual(busbar_plan("full", stage_config('{"load_mode": "weekly"}'), False), BUSBAR_STEPS["weekly"])
        self.assertEqual(busbar_plan("daily", cfg, True)[:-1], BUSBAR_STEPS["smoke"])
        smoke_name = f'{{"name": "{BUSBAR_STEPS["smoke"][0].name}", "quiet_s": 0, "load": "pcie_bw", "load_s": 0}}'
        with self.assertRaises(ValueError):  # a smoke run under load_mode still takes the smoke steps' names
            stage_config(f'{{"load_mode": "daily", "busbar_extra": [{smoke_name}]}}')
        for bad in ('"nope"', '""', "1", '["daily"]', "null"):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(f'{{"load_mode": {bad}}}')

    def test_cli_refuses_load_mode_on_a_tier_without_the_bus_bar_stage(self):
        import diag_runner

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "c.json").write_text('{"load_mode": "daily"}')
            argv = ["diag_runner.py", "--tier", "flash", "--stage-config", str(Path(tmp) / "c.json")]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(diag_runner, "run_diag") as run_diag:
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_:
                    diag_runner.main()
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("does not run the bus-bar stage", err.getvalue())
        run_diag.assert_not_called()

    def test_bad_extra_steps_are_refused(self):
        for bad in (
            '{"busbar_extra": []}',
            '{"busbar_extra": [{"name": "x", "quiet_s": 0, "load": "nope", "load_s": 0}]}',
            '{"busbar_extra": [{"name": "x", "quiet_s": -1, "load": "pcie_bw", "load_s": 0}]}',
            '{"busbar_extra": [{"name": "part_qb", "quiet_s": 0, "load": "pcie_bw", "load_s": 0}]}',  # a default name
            '{"busbar_extra": [{"name": "chunk25m", "quiet_s": 0, "load": "pcie_bw", "load_s": 0}]}',  # full's only
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                stage_config(bad)


if __name__ == "__main__":
    unittest.main()
