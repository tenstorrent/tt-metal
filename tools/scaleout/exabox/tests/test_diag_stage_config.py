#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""--stage-config (diag/stage_config.py): each key is checked, and the runner applies it: the bus-bar steps, the
stage hooks, the captures at each event and the end stage's knobs."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from diag import captures, end_open, resets  # noqa: E402
from diag.busbar_plan import BUSBAR_STEPS, Step  # noqa: E402
from diag.stage_config import stage_config  # noqa: E402
from fixtures import run_weekly  # noqa: E402
from tiers import TIERS, smoke_cut  # noqa: E402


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
                captures, "run_event", lambda ev, step, st, outdir, args, bmc=None: got.append(args) or []
            ), mock.patch.object(captures, "Bmc"):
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
        with mock.patch.object(captures, "Bmc", lambda *a: seen.append(a)), mock.patch.object(
            captures, "run_event", lambda ev, st, status, out, args, bmc: seen.append(args) or []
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
            '{"cable_layouts": [{"name": "a", "cables": {"9": [[2, 1]]}}]}',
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
        ) as bmc, mock.patch.object(diag_runner, "log", logged.append), mock.patch.object(
            end_open, "log", logged.append
        ):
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
            captures, "run_event", run_event
        ), mock.patch.object(captures, "Bmc") as route:
            out = Path(tmp)
            (out / "captures").mkdir()
            (out / "captures" / "state.json").write_text('{"run": "the last run"}')
            capture = diag_runner.stage_captures(out, {"i2c_lock": "/run/lock/i2c", "start_clear_faults": True}, lines)
            self.assertFalse((out / "captures" / "state.json").exists(), "a new run starts from no state")
            for event in ("run-start", "stage-start", "load", "other", "reset"):
                capture(event, "busbar", "-")
            with mock.patch.object(captures, "run_event", side_effect=OSError("bus")):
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
            captures, "run_event", run_event
        ), mock.patch.object(captures, "Bmc"):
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
        from diag import hooks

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
                hooks, "CAPTURE", lambda *a: seen.append("capture")
            ), mock.patch.object(hooks.subprocess, "run", hook_ran):
                hooks.call_hook("hook.sh", event, step, "-", Path(tmp), False)
            self.assertEqual(seen, order)
        seen = []  # no hook: the capture still runs once
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            hooks, "CAPTURE", lambda *a: seen.append("capture")
        ):
            hooks.call_hook(None, "stage-end", "end", "-", Path(tmp), False)
        self.assertEqual(seen, ["capture"])

    def test_each_capture_event_runs_once_per_call_hook_with_or_without_a_hook(self):
        """A guard against regressions: it does not prove the fix, since it also passes on 4734c9cf."""
        import diag_runner
        from diag import hooks
        from diag.captures import EVENTS

        for hook in ("true", None):
            seen = []
            with self.subTest(hook=hook), mock.patch.object(
                captures, "run_event", lambda e, *a: seen.append(e) or []
            ), mock.patch.object(captures, "Bmc"), mock.patch.object(hooks, "CAPTURE", None):
                hooks.CAPTURE = diag_runner.stage_captures(Path(tempfile.mkdtemp()), {}, [])
                for event in hooks.HOOK_EVENTS:
                    hooks.call_hook(hook, event, "busbar", "-", Path(tempfile.mkdtemp()), False)
                self.assertEqual(seen, [e for e in hooks.HOOK_EVENTS if e in (*EVENTS, "load")])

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
        with mock.patch.object(end_open.time, "sleep") as sleep, mock.patch.object(end_open, "log"):
            end_open.end_delay({"end_delay_s": 7}, False)
            end_open.end_delay({}, False)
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


if __name__ == "__main__":
    unittest.main()
