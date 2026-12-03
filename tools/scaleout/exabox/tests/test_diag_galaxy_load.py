#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The galaxy load without hardware: the bus-bar plan per mode, every planned flag exists in its program, a step
is judged by its exit, its FAIL lines and its hang, the pair rounds never put a chip in two pairs, the UMD index
follows the sorted BDFs of a fake sysfs, and daily, weekly and full run it in the tests phase after the device
tests, each at its own length."""

from __future__ import annotations

import contextlib
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

sys.path.insert(0, str(TESTS_DIR))

import test_diag_busbar as _tb  # noqa: E402
import tiers  # noqa: E402
from diag import busbar, links  # noqa: E402
from diag import sensors  # noqa: E402
from diag.aer import aer_check, aer_new  # noqa: E402
from diag.device_tests import DIDT_RUNNERS  # noqa: E402
from diag.model import FAIL, PASS, SKIP, Check, Phase  # noqa: E402
from diag.naming import chip, link_end  # noqa: E402


def _steps(mode, **kw):
    return {s.name: s for s in tiers.parts_plan(mode, **kw)}


# A galaxy/ program stand-in that never ends: it starts a child of its own that appends to the --beat file every
# 50 ms, so the beat stops only when the whole process group is gone.
TREE = """import subprocess, sys, time
child = "import sys, time\\nwhile True:\\n    open(sys.argv[1], 'a').write('.')\\n    time.sleep(0.05)"
subprocess.Popen([sys.executable, "-c", child, sys.argv[sys.argv.index("--beat") + 1]])
time.sleep(60)
"""


def _beating(beat: Path) -> bool:
    """Whether something still appends to *beat*."""
    n = beat.stat().st_size
    time.sleep(0.3)
    return beat.stat().st_size != n


class TestPlan(unittest.TestCase):
    def test_order_is_the_same_in_every_mode(self):
        for mode in tiers.BUSBAR_STEPS:
            self.assertEqual([s.name for s in tiers.parts_plan(mode)], list(tiers.PARTS))

    def test_plain_lengths(self):
        p = _steps("plain")
        self.assertEqual(p["qb"].load_s, 180)
        self.assertIn("1,2,3,4", p["mix"].argv)
        self.assertEqual(p["step"].load_s, 100)
        self.assertEqual(p["heavy"].load_s, 100)
        self.assertNotIn("--l1-full", p["mix"].argv)

    def test_full_is_plain_longer(self):
        p, f = _steps("plain"), _steps("full")
        self.assertIn("1,2,3,25", f["mix"].argv)
        self.assertIn("--l1-full", f["mix"].argv)
        self.assertIn("12.5", f["heavy"].argv)
        for name in p:
            self.assertGreaterEqual(f[name].load_s, p[name].load_s, name)

    def test_smoke_caps_each_length(self):
        s = _steps("smoke")
        argv = s["qb"].argv
        self.assertEqual(argv[argv.index("--idle-s") + 1], "2")
        self.assertEqual(argv[argv.index("--burst-s") + 1], "2")
        self.assertLess(sum(x.load_s for x in s.values()), 120)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            tiers.parts_plan("long")

    def test_every_flag_exists_in_its_program(self):
        for mode in tiers.BUSBAR_STEPS:
            for step in tiers.parts_plan(mode):
                src = (busbar.GALAXY_DIR / step.argv[0]).read_text()
                for flag in (a for a in step.argv[1:] if a.startswith("--")):
                    self.assertIn(f'"{flag}"', src, f"{step.name}: {step.argv[0]} has no {flag}")

    def test_no_override_changes_nothing(self):
        for mode in tiers.BUSBAR_STEPS:
            self.assertEqual(tiers.parts_plan(mode, **{k: None for k in tiers.PART_KNOBS}), tiers.parts_plan(mode))
            self.assertTrue(all(s.env is None for s in tiers.parts_plan(mode)))

    def test_heavy_overrides(self):
        h = _steps("plain", heavy_s=40, ops="16k_hifi4", x_s=15, x_ops="8k_fp32_hifi4")["heavy"]
        argv = h.argv
        self.assertEqual(argv[argv.index("--chunk-min") + 1], f"{40 / 60:g}")
        self.assertEqual(argv[-argv[::-1].index("--heavy") :][0], "16k_hifi4")
        self.assertEqual(argv[argv.index("--heavy-x") + 1], "8k_fp32_hifi4")
        self.assertEqual(argv[argv.index("--heavy-x-s") + 1], "15")
        self.assertEqual(h.load_s, 50)

    def test_x_seconds_are_capped_at_the_heavy_seconds(self):
        argv = _steps("full", heavy_s=20, x_s=300)["heavy"].argv
        self.assertEqual(argv[argv.index("--heavy-x-s") + 1], "20")

    def test_x_ops_may_be_none(self):
        argv = _steps("plain", x_ops=",")["heavy"].argv
        self.assertEqual(argv[argv.index("--heavy-x") + 1], "")

    def test_heavy_seconds_override_wins_over_smoke(self):
        self.assertEqual(_steps("smoke", heavy_s=30)["heavy"].load_s, 32)  # 30 s plus smoke's 2 s gap

    def test_heavy_n_gap_and_trays(self):
        s = _steps("plain", heavy_n=4, gap_ms=0, trays="3, 1")
        for name in ("mix", "heavy"):
            argv = s[name].argv
            self.assertEqual(argv[argv.index("--heavy-n") + 1], "4", name)
            self.assertEqual(argv[argv.index("--burst-gap-ms") + 1], "0", name)
            self.assertEqual(argv[argv.index("--trays") + 1], "3,1", name)
        for name in ("qb", "step"):
            argv = s[name].argv
            self.assertEqual(argv[argv.index("--burst-gap-ms") + 1], "0", name)
            self.assertNotIn("--heavy-n", argv)
            self.assertNotIn("--trays", argv)
        self.assertEqual(s["code"], _steps("plain")["code"])

    def test_matmul_throttle_is_an_environment_setting_of_the_load_steps(self):
        s = _steps("plain", mm_throttle=3)
        for name in ("qb", "mix", "step", "heavy"):
            self.assertEqual(s[name].env, {"TT_MM_THROTTLE_PERF": "3"}, name)
        self.assertIsNone(s["code"].env)

    def test_bad_overrides_are_loud(self):
        for kw in (
            {"mm_throttle": 0},
            {"mm_throttle": 6},
            {"trays": "5"},
            {"trays": "1,x"},
            {"trays": ","},
            {"ops": ""},
            {"ops": "16k_hifi2;reboot"},
            {"x_ops": "16k_hifi4,$(id)"},
            {"heavy_s": 0},
            {"heavy_n": 0},
            {"gap_ms": -1},
            {"x_s": -1},
            {"nope": 1},
        ):
            with self.assertRaises(ValueError, msg=str(kw)):
                tiers.parts_plan("plain", **kw)

    def test_every_override_flag_exists_in_its_program(self):
        s = tiers.parts_plan(
            "plain",
            **{
                "heavy_s": 9,
                "ops": "16k_hifi4",
                "x_s": 1,
                "x_ops": "16k_hifi4",
                "heavy_n": 2,
                "gap_ms": 1,
                "trays": "1",
            },
        )
        for step in s:
            src = (busbar.GALAXY_DIR / step.argv[0]).read_text()
            for flag in (a for a in step.argv[1:] if a.startswith("--")):
                self.assertIn(f'"{flag}"', src, f"{step.name}: {step.argv[0]} has no {flag}")

    def _cli(self, tier, *args, parts=None):
        """diag_runner for *tier*; *parts* (the busbar_parts stage config knobs) go in a --stage-config file."""
        with tempfile.TemporaryDirectory() as d:
            cfg = ("--stage-config", str(Path(d, "cfg.json"))) if parts is not None else ()
            if parts is not None:
                Path(d, "cfg.json").write_text(json.dumps({"busbar_parts": {"mode": "plain", **parts}}))
            return subprocess.run(
                [sys.executable, str(SUITE_DIR / "diag_runner.py"), "--tier", tier, *cfg, *args],
                capture_output=True,
                text=True,
            )

    # covered by: tiers.stage_config (busbar_parts knobs, the overrides of the plan) and diag_runner.main (exit 2)
    def test_cli_bad_override_exits_2_before_the_run(self):
        for tier in ("daily", "weekly", "full"):
            for knobs in ({"mm_throttle": 9}, {"trays": "7"}, {"heavy_n": "x"}, {"ops": "a;b"}):
                r = self._cli(tier, parts=knobs)
                self.assertEqual(r.returncode, 2, (tier, knobs))
                self.assertTrue(r.stderr.strip(), (tier, knobs))

    def test_cli_overrides_on_a_tier_without_the_load_are_an_error(self):
        for tier in ("flash", "pre_bmc_reboot", "pre_reboot"):
            r = self._cli(tier, parts={"heavy_s": 40})
            self.assertEqual(r.returncode, 2, tier)
            self.assertIn("does not run the bus-bar stage (tiers: daily, weekly, full)", r.stderr, tier)

    def test_cli_tests_filter_names_only_what_the_tier_runs(self):
        for tier, args, parts in (
            ("weekly", ("--tests", "nope"), None),
            ("flash", ("--tests", "busbar_heavy"), None),  # no bus-bar test in the tier, so no step names either
            ("weekly", ("--tests", "busbar_x"), None),
            ("weekly", ("--tests", ","), None),
            ("weekly", ("--tests", "links"), {"heavy_s": 40}),  # an override without the bus-bar steps
        ):
            r = self._cli(tier, *args, parts=parts)
            self.assertEqual(r.returncode, 2, (tier, args))
            self.assertIn("--tests", r.stderr, (tier, args))
        self.assertIn("it runs: ", self._cli("weekly", "--tests", "nope").stderr)

    def test_select_tests(self):
        weekly, parts = tiers.TIERS["weekly"], tiers.parts_plan("plain")
        t, steps = tiers.select_tests(weekly, "links,busbar_mix", parts)
        self.assertEqual((t.tests, steps), ((), ("mix",)))
        self.assertEqual((t.links, t.load_mode), (True, weekly.load_mode))
        t, steps = tiers.select_tests(weekly, weekly.tests[0], parts)
        self.assertEqual((t.tests, steps, t.load_mode, t.links), ((weekly.tests[0],), (), "", False))
        with self.assertRaisesRegex(ValueError, "busbar_heavy not in this tier"):
            tiers.select_tests(tiers.TIERS["flash"], "busbar_heavy", parts)

    def test_select_tests_keeps_only_the_picked_retests(self):
        weekly = tiers.TIERS["weekly"]
        t, _ = tiers.select_tests(weekly, "busbar")
        self.assertEqual((t.retest, t.retest_boots), ((), ()))
        t, _ = tiers.select_tests(weekly, "gddr_retention,links")
        self.assertEqual((t.retest, t.retest_boots), (("gddr_retention",), (("gddr_retention", 5),)))

    def test_cli_has_no_mode_plan_or_steps(self):
        for args in (("--mode", "plain"), ("--plan",), ("--steps", "qb")):
            r = self._cli("full", *args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn("unrecognized arguments", r.stderr, args)


class TestRunStep(_tb.PartCase):
    """A part step runs its program in its own process group; busbar._run_steps judges it by its exit, its FAIL lines
    and its hang. The program stand-ins sit in PartCase's galaxy directory."""

    def _step(self, body, seconds=5, name="x", env=None, args=()):
        (self.galaxy / "prog.py").write_text(body)
        return tiers.Step(name, 0, "part", seconds, env, ("prog.py", *args))

    def _run(self, *steps):
        return self.run_stage(steps)[1]

    def test_pass(self):
        self.assertEqual(self._run(self._step("print('ok')"))["busbar_x"].status, PASS)

    # covered by: busbar._run_steps (a step's check is busbar_<step>, its log busbar_<step>.log); the links stage's own
    # checks are links.LINKS_PAIR and links.LINKS_SWEEP
    def test_check_and_log_are_named_after_the_test_and_step(self):
        by = self._run(self._step("print('ok')", name="qb"))
        self.assertEqual(by["busbar_qb"].status, PASS)
        self.assertEqual((self.dir / "logs" / "busbar_qb.log").read_text().strip(), "ok")

    def test_rc(self):
        c = self._run(self._step("import sys; print('lost'); sys.exit(3)"))["busbar_x"]
        self.assertEqual((c.status, c.data["rc"]), (FAIL, 3))

    def test_fail_line(self):
        c = self._run(self._step("print('chip 3: NUMERIC FAIL 0000:41:00.0')"))["busbar_x"]
        self.assertEqual(c.status, FAIL)
        self.assertIn("NUMERIC FAIL", c.details)

    def test_hang(self):
        # a hung step is the busbar_hang check (ours ends the stage there: the chip does not answer)
        with mock.patch.multiple(busbar, BRINGUP_S=0.5, HANG_GRACE_S=0):
            by = self._run(self._step("import time; time.sleep(30)", seconds=1))
        self.assertEqual(by[busbar.BUSBAR_HANG].status, FAIL)
        self.assertTrue(json.loads((self.dir / "logs" / "busbar_x.json").read_text())["hung"])

    def _tree_step(self, seconds):
        return self._step(TREE, seconds, args=("--beat", "{out}/beat"))

    def _stopped_beating(self):
        self.assertFalse(_beating(self.dir / "logs" / "x" / "beat"))

    def test_a_hung_step_leaves_nothing_running(self):
        with mock.patch.multiple(busbar, BRINGUP_S=0.5, HANG_GRACE_S=0):
            self.assertIn(busbar.BUSBAR_HANG, self._run(self._tree_step(1)))
        self._stopped_beating()

    def test_an_interrupted_step_leaves_nothing_running(self):
        real = busbar.run_group

        def run(cmd, env, timeout_s, log_path, stop, cwd, grace_s, tick):
            t0 = time.monotonic()

            def interrupted():
                if time.monotonic() - t0 > 0.5:  # the program has started its child
                    raise KeyboardInterrupt

            return real(cmd, env, timeout_s, log_path, stop, cwd, grace_s, interrupted)

        with mock.patch.object(busbar, "run_group", run), self.assertRaises(KeyboardInterrupt):
            self._run(self._tree_step(30))
        self._stopped_beating()

    def test_step_env_reaches_the_program(self):
        step = self._step("import os; print(os.environ['TT_MM_THROTTLE_PERF'])", env={"TT_MM_THROTTLE_PERF": "4"})
        self.assertEqual(self._run(step)["busbar_x"].status, PASS)
        self.assertEqual((self.dir / "logs" / "busbar_x.log").read_text().strip(), "4")

    def _dry(self, steps):
        phase = Phase(name="busbar")
        busbar.run_busbar(self.dir, steps, phase, sensors.Bmc(), None, True, self.dir / "logs")
        return phase

    def test_dry_run_shows_the_env(self):
        c = self._dry(tiers.parts_plan("smoke", mm_throttle=2)).checks[0]
        self.assertEqual(c.data["env"], {"TT_MM_THROTTLE_PERF": "2"})

    def test_dry_run(self):
        phase = self._dry(tiers.parts_plan("smoke"))
        self.assertEqual({c.status for c in phase.checks}, {SKIP})
        self.assertEqual([c.name for c in phase.checks], [f"busbar_{n}" for n in tiers.PARTS])
        self.assertFalse((self.dir / "logs" / "qb").exists())  # nothing ran

    def test_a_failed_part_does_not_end_the_phase(self):
        body = (
            "import sys, time; sys.argv[1].endswith('qb') and (time.sleep(30) if 'hang' in sys.argv else sys.exit(1))"
        )
        want = [f"busbar_{n}" for n in tiers.PARTS]
        steps = lambda *flag: [  # noqa: E731
            tiers.Step(n, 0, "part", 1, None, ("prog.py", "{out}", *flag)) for n in tiers.PARTS
        ]
        (self.galaxy / "prog.py").write_text(body)
        by = self.run_stage(steps())[1]  # a plain failure ends nothing and is no link fault
        self.assertEqual([n for n in by if n in want], want)
        self.assertEqual(by["busbar_qb"].status, FAIL)
        self.assertNotIn(busbar.BUSBAR_LINK_FAULT, by)
        self.assertNotIn(busbar.BUSBAR_HANG, by)
        # a hang is a link fault for the links stage (diag_runner reads BUSBAR_HANG); ours ends the stage at the chip
        with mock.patch.multiple(busbar, BRINGUP_S=0.5, HANG_GRACE_S=0):
            by = self.run_stage(steps("hang"))[1]
        self.assertEqual(by[busbar.BUSBAR_HANG].status, FAIL)

    # covered by: tiers.select_tests (the steps named) and diag_runner.run_diag (it runs only those)
    def test_run_busbar_runs_only_the_steps_named(self):
        parts = tiers.parts_plan("smoke")
        _, picked = tiers.select_tests(tiers.TIERS["daily"], "busbar_heavy", parts)
        phase = self._dry(tuple(s for s in parts if s.name in picked))
        self.assertEqual([c.name for c in phase.checks], ["busbar_heavy"])


class TestLinks(unittest.TestCase):
    def setUp(self):  # a 2x3 grid, two channels per link
        self.links = {c: {} for c in range(6)}
        for i, (a, b) in enumerate([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]):
            for ch in (2 * i, 2 * i + 1):
                self.links[a][ch] = [b, ch + 20]
                self.links[b][ch + 20] = [a, ch]

    def test_rounds_cover_every_pair_once(self):
        rounds = links.pairs(self.links)
        got = sorted((a, b) for r in rounds for a, b, _ in r)
        self.assertEqual(got, sorted([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]))
        for r in rounds:
            chips = [c for a, b, _ in r for c in (a, b)]
            self.assertEqual(len(chips), len(set(chips)))
        self.assertLessEqual(len(rounds), 4)

    def test_channels_are_the_low_chips(self):
        rounds = links.pairs(self.links)
        ch = {(a, b): c for r in rounds for a, b, c in r}
        self.assertEqual(ch[(0, 1)], [0, 1])
        self.assertEqual(ch[(1, 2)], [2, 3])
        self.assertEqual(ch[(0, 3)], [8, 9])

    def test_umd_index_is_the_sorted_rank(self):
        with tempfile.TemporaryDirectory() as d:
            for bdf, n in (("0000:c1:00.0", 16), ("0000:01:00.0", 0), ("0000:81:00.0", 24), ("0000:00:01.0", None)):
                dev = Path(d, "bus/pci/devices", bdf)
                dev.mkdir(parents=True)
                if n is not None:
                    (dev / "tenstorrent").mkdir()
                    (dev / "tenstorrent" / f"tenstorrent!{n}").mkdir()
            self.assertEqual(links.umd_index(["c1:00.0", "0000:81:00.0"], Path(d)), [2, 1])
            self.assertIsNone(links.umd_index(["0000:41:00.0"], Path(d)))

    def _run_links(self, fault, reset):
        """run_links with discovery and the pair test stubbed; *reset* is the sweep's reset callback."""
        phase = Phase(name="links")
        with mock.patch.object(links, "pair_test", return_value=False) as pt:
            links.run_links(
                Path("/tt"), phase, Path("/tmp"), links.PAIR_S, links.SWEEP_S, fault, reset, False,
                find=lambda _: {"bdfs": {}, "links": {}},
            )  # fmt: skip
        return phase, pt

    def test_sweep_only_after_a_fault(self):
        for fault, want in ((False, 0), (True, 1)):
            resets = []
            _, pt = self._run_links(fault, lambda: resets.append(1) or [])
            self.assertEqual(len(resets), want)
            self.assertEqual(pt.call_count, 1 + want)

    # covered by: links.run_links (SweepSkipped is the reset's refusal; a reset that left chips missing is a SKIP too)
    def test_no_sweep_when_no_reset_ran(self):
        def refused():
            raise links.SweepSkipped("reset failed")

        phase, pt = self._run_links(True, refused)
        self.assertEqual(pt.call_count, 1)
        sweep = [c for c in phase.checks if c.name == "links_sweep"]
        self.assertEqual([(c.status, c.details) for c in sweep], [(SKIP, "sweep skipped: reset failed")])
        phase, pt = self._run_links(True, lambda: ["0000:01:00.0 (UBB1/U1)"])  # a chip did not come back
        self.assertEqual(pt.call_count, 1)
        sweep = [c for c in phase.checks if c.name == "links_sweep"]
        self.assertEqual([c.status for c in sweep], [SKIP])
        self.assertIn("missing after tt-smi -glx_reset", sweep[0].details)

    def test_the_sweep_tests_the_links_found_after_the_reset(self):
        before = {"bdfs": {0: "0000:01:00.0"}, "links": {}}
        after = {"bdfs": {0: "0000:01:00.0", 1: "0000:41:00.0"}, "links": {}}
        tested = []

        def fake_pair_test(phase, out, name, seconds, disc, tt_metal, dry_run, sys_root, cap_s=None, max_rounds=None):
            tested.append((name, seconds, cap_s, disc))
            return False

        with mock.patch.object(links, "pair_test", fake_pair_test):
            links.run_links(
                Path("/tt"), Phase(name="links"), Path("/tmp"), links.PAIR_S, links.SWEEP_S, True, lambda: [], False,
                find=mock.Mock(side_effect=[before, after]),
            )  # fmt: skip
        # the sweep: PAIR_S per pair like the pair test, SWEEP_S for the whole sweep
        self.assertEqual(
            tested,
            [
                (links.LINKS_PAIR, links.PAIR_S, None, before),
                (links.LINKS_SWEEP, links.PAIR_S, links.SWEEP_S, after),
            ],
        )

    def test_a_failed_rediscovery_fails_the_sweep(self):
        phase = Phase(name="links")
        find = mock.Mock(side_effect=[{"bdfs": {}, "links": {}}, RuntimeError("no chips")])
        with mock.patch.object(links, "pair_test", return_value=False) as pt:
            links.run_links(
                Path("/tt"), phase, Path("/tmp"), links.PAIR_S, links.SWEEP_S, True, lambda: [], False, find=find
            )
        self.assertEqual(pt.call_count, 1)
        sweep = [c for c in phase.checks if c.name == "links_sweep"]
        self.assertEqual([c.status for c in sweep], [FAIL])
        self.assertIn("UMD discovery failed", sweep[0].details)

    def test_a_fault_sweeps_even_when_the_first_discovery_failed(self):
        after = {"bdfs": {0: "0000:01:00.0"}, "links": {}}
        for fault, want in ((False, []), (True, [links.LINKS_SWEEP])):
            phase, resets, tested = Phase(name="links"), [], []
            find = mock.Mock(side_effect=[RuntimeError("chips unreadable"), after])
            with mock.patch.object(links, "pair_test", lambda phase, out, name, *a, **kw: tested.append(name) or False):
                links.run_links(
                    Path("/tt"), phase, Path("/tmp"), links.PAIR_S, links.SWEEP_S, fault,
                    lambda: resets.append(1) or [], False, find=find,
                )  # fmt: skip
            self.assertEqual((tested, len(resets)), (want, len(want)))
            self.assertEqual([(c.name, c.status) for c in phase.checks], [("links_pair", FAIL)])

    def test_no_pair_found_is_skip_never_pass(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            phase = Phase(name="links")
            disc = {"bdfs": {0: "0000:01:00.0"}, "links": {}}
            self.assertFalse(links.pair_test(phase, Path(d), "pair", 1, disc, Path(d)))
        c = phase.checks[0]
        self.assertEqual((c.status, c.data["pairs"]), (SKIP, 0))
        self.assertIn("no link tested", c.details)

    def test_pair_programs_do_not_get_the_whole_box_mesh_descriptor(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(
            links.os.environ, {"TT_MESH_GRAPH_DESC_PATH": "/torus.textproto", "KEEP_ME": "1"}
        ), mock.patch.object(links.subprocess, "Popen") as popen:
            links._start_pair(Path(d), "01:00.0-41:00.0", [0, 8], 10, Path(d))
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("TT_MESH_GRAPH_DESC_PATH", env)
        self.assertEqual((env["TT_VISIBLE_DEVICES"], env["KEEP_ME"]), ("0,8", "1"))

    def test_hung_probes_share_one_budget_and_leave_nothing_running(self):
        bdfs = [f"0000:0{a}:00.0" for a in range(1, 7)]
        disc = {"bdfs": dict(enumerate(bdfs)), "links": {c: {0: [c ^ 1, 0]} for c in range(6)}}  # 3 pairs, 1 round
        with tempfile.TemporaryDirectory() as d:
            for n, bdf in enumerate(bdfs):
                Path(d, "bus/pci/devices", bdf, "tenstorrent", f"tenstorrent!{n}").mkdir(parents=True)
            Path(d, "fabric_repro.py").write_text(TREE)
            phase = Phase(name="links")
            with mock.patch.object(links, "GALAXY_DIR", Path(d)), mock.patch.object(
                links, "OP_TIMEOUT_S", 0
            ), mock.patch.object(links, "COMPILE_S", 0), mock.patch.object(
                links, "resolve_triage_python", return_value=sys.executable
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                t0 = time.monotonic()
                self.assertTrue(links.pair_test(phase, Path(d), "pair", 1, disc, Path(d), sys_root=Path(d)))
                took = time.monotonic() - t0
            self.assertLess(took, 2.5)  # one 1 s budget for the round, not one per probe
            self.assertEqual([f["why"] for f in phase.checks[0].data["failed"]], ["hung"] * 3)
            beats = sorted(Path(d, "pair").glob("*.beat"))
            self.assertEqual(len(beats), 3)
            for beat in beats:
                self.assertFalse(_beating(beat), beat.name)

    def _sweep_reset(self, reset_fails=False, reset_refused=False, skip_reset=False, **kw):
        return self._run_load(reset_fails=reset_fails, reset_refused=reset_refused, skip_reset=skip_reset, **kw)["why"]

    def _run_load(
        self,
        tier="full",
        reset_fails=False,
        reset_refused=False,
        skip_reset=False,
        busbar_fails=True,
        skip_tests=False,
        skip_triage=True,
        live_aer=False,
        tests=None,
        busbar_stub=None,
    ):
        """run_diag on *tier* with its device tests, bus-bar and links stages stubbed: ``order`` is what ran, in
        order ("didt" for the DIDT runner), ``device`` the names run_tests got, in order, ``didt_skip_reset`` the
        skip_reset the DIDT runner got, ``steps`` the names of the bus-bar steps it was given, ``mode`` the
        length they belong to, ``fault`` whether the links stage was told of a bus-bar fault, ``why`` what its
        reset callback gave after a failed pair test (the chips still missing, or the refusal; the real
        _links_reset over a glx_reset that fails, is refused or is fine) and ``report`` the run's report.
        *live_aer*: not a dry run, so the AER window opens (stubbed, its calls in ``aer``) and the resets, FRU read
        and triage tools are stubbed too."""
        import diag_runner
        from diag import resets

        got = {
            "order": [],
            "device": [],
            "didt_skip_reset": None,
            "mode": None,
            "steps": None,
            "fault": None,
            "why": None,
            "aer": [],
        }

        class FakeWindow:
            def __init__(self):
                got["aer"].append("open")

            def mark(self):
                got["aer"].append("mark")

            def rebase(self):
                got["aer"].append("rebase")

            def check(self):
                got["aer"].append("check")
                return Check(name="pcie_aer_delta", status=PASS, ip="pcie")

        def fake_tests(tt_metal, names, phase, dry_run, logs_dir, skip_reset=False):
            didt = all(n in DIDT_RUNNERS for n in names)
            got["order"].append("didt" if didt else "device")
            got["device"] += names
            if didt:
                got["didt_skip_reset"] = skip_reset

        def fake_busbar(tt_metal, steps, phase, bmc, hook, dry_run, logs_dir, gdir=None, **over):
            got["order"].append("busbar")
            got["steps"] = tuple(s.name for s in steps)
            got["mode"] = next((m for m in tiers.BUSBAR_STEPS if all(s in tiers.default_steps(m) for s in steps)), None)
            if busbar_stub:
                return busbar_stub(phase)
            name = busbar.BUSBAR_LINK_FAULT if busbar_fails else "busbar_qb"
            phase.add(Check(name=name, status=FAIL if busbar_fails else PASS, ip="eth"))

        def fake_loop(tt_smi, flags, phase, dry_run, **kw):
            if reset_refused:
                phase.add(Check(name="reset_links_glx", status=SKIP, details="reset gate refused it"))
            else:
                phase.add(Check(name="reset_links_glx", status=FAIL if reset_fails else PASS, details=""))

        def fake_links(tt_metal, phase, out, pair_s, sweep_s, fault, reset, dry_run, max_rounds=None):
            got["order"].append("links")
            phase.add(Check(name="links_pair", status=FAIL, details="pair 00-01 failed", ip="eth"))
            got["fault"] = fault
            try:
                got["why"] = reset()
            except links.SweepSkipped as e:
                got["why"] = str(e)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            diag_runner, "run_tests", fake_tests
        ), mock.patch.object(diag_runner, "run_links", fake_links), mock.patch.object(
            diag_runner, "run_busbar", fake_busbar
        ), mock.patch.object(
            diag_runner, "resolve_tt_smi", return_value="tt-smi"
        ), mock.patch.object(
            resets, "resolve_tt_smi", return_value="tt-smi"
        ), mock.patch.object(
            diag_runner, "reset_loop", fake_loop
        ), mock.patch.object(
            diag_runner,
            "recount_chips",
            return_value=(31, ["0000:01:00.0 (UBB1/U1)"]) if reset_fails else (32, []),
        ), mock.patch.object(
            diag_runner, "collect_fru_info"
        ), mock.patch.object(
            diag_runner, "run_triage"
        ), mock.patch.object(
            diag_runner, "AerWindow", FakeWindow
        ), contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(
            io.StringIO()
        ):
            d = Path(tmp)
            _rc, got["report"] = diag_runner.run_diag(
                tier,
                dry_run=not live_aer,
                input_snapshot=d / "missing.json",
                skip_tests=skip_tests,
                skip_triage=skip_triage,
                skip_eth_status=True,
                skip_qsfp_tests=True,
                skip_sys_triage=True,
                output=d / "report.json",
                snapshot_out=d / "snapshot.json",
                skip_reset=skip_reset,
                tests=tests,
            )
        return got

    # covered by: diag_runner.run_diag (the bus-bar and links stages are phases of their own after the tests)
    def test_load_runs_in_the_tests_phase_after_the_device_tests(self):
        for tier in ("daily", "weekly", "full"):
            with self.subTest(tier=tier):
                got = self._run_load(tier)
                self.assertEqual(got["order"], ["device", "didt", "busbar", "links"])
                self.assertEqual(got["device"], list(tiers.TIERS[tier].tests))
                self.assertIs(got["didt_skip_reset"], False)
                phases = got["report"]["phases"]
                self.assertIn(busbar.BUSBAR_LINK_FAULT, [c["name"] for c in phases["busbar"]["checks"]])
                self.assertIn("links_pair", [c["name"] for c in phases["links"]["checks"]])
                self.assertLess(list(phases).index("tests"), list(phases).index("busbar"))
                self.assertLess(list(phases).index("busbar"), list(phases).index("links"))

    def test_each_tier_runs_the_load_at_its_own_length(self):
        for tier, mode in (("daily", "smoke"), ("light", "smoke"), ("weekly", "plain"), ("full", "full")):
            with self.subTest(tier=tier):
                self.assertEqual(self._run_load(tier)["mode"], mode)

    def test_a_tier_without_the_load_runs_none_of_it(self):
        for tier in ("flash", "pre_bmc_reboot", "post_bmc_reboot"):
            with self.subTest(tier=tier):
                got = self._run_load(tier)
                self.assertEqual(got["order"], [])
                self.assertFalse({"busbar", "links"} & set(got["report"]["phases"]))

    def test_aer_counts_across_each_reset_and_is_judged_last(self):
        # the DIDT runner (it resets the galaxy), the sweep's reset, the post-test reset
        resets = ["mark", "rebase"] * 3
        for skip_triage, events in (
            (False, ["open", *resets, "check"]),
            (True, ["open", *resets[:4], "check"]),  # no post-test reset, the verdict all the same
        ):
            with self.subTest(skip_triage=skip_triage):
                got = self._run_load(live_aer=True, skip_triage=skip_triage)
                self.assertEqual(got["aer"], events)
                self.assertEqual(list(got["report"]["phases"])[-1], "pcie_aer")
                triage = [c["name"] for c in got["report"]["phases"]["triage"]["checks"]]
                self.assertNotIn("pcie_aer_delta", triage)

    # covered by: diag_runner.run_diag (the window opens on a tier with aer_diff, which ours also gives weekly)
    def test_no_aer_phase_without_a_window(self):
        self.assertNotIn("pcie_aer", self._run_load("daily", live_aer=True)["report"]["phases"])  # no aer_diff
        self.assertIn("pcie_aer", self._run_load("weekly", live_aer=True)["report"]["phases"])
        self.assertNotIn("pcie_aer", self._run_load("full")["report"]["phases"])  # a dry run opens none

    def test_sigterm_is_an_exit_that_runs_the_cleanups(self):
        import diag_runner

        with self.assertRaises(SystemExit) as e:
            diag_runner._exit_on_sigterm(signal.SIGTERM, None)
        self.assertEqual(e.exception.code, 128 + signal.SIGTERM)

    def test_a_bus_bar_fault_makes_the_links_test_sweep(self):
        self.assertTrue(self._run_load(busbar_fails=True)["fault"])
        self.assertFalse(self._run_load(busbar_fails=False)["fault"])

    # covered by: diag_runner.run_diag (--skip-tests puts a SKIP check in the tests, busbar and links phases)
    def test_skip_tests_skips_the_load(self):
        got = self._run_load(skip_tests=True)
        self.assertEqual(got["order"], [])
        phases = got["report"]["phases"]
        self.assertEqual([c["name"] for c in phases["tests"]["checks"]], ["tests"])
        self.assertEqual([(c["name"], c["status"]) for c in phases["busbar"]["checks"]], [("busbar", SKIP)])
        self.assertEqual([(c["name"], c["status"]) for c in phases["links"]["checks"]], [("links", SKIP)])

    def _disc(self):
        bdfs = {0: "0000:01:00.0", 1: "0000:02:00.0", 2: "0000:c1:00.0"}  # tray 1 U1, tray 1 U2, tray 3 U1
        return {"bdfs": bdfs, "links": {0: {0: [1, 4], 1: [1, 5]}, 1: {4: [0, 0], 5: [0, 1]}}}

    def test_link_ends_are_named_by_tray_port_asic_and_bdf(self):
        got = links.link_ends(self._disc(), 0, 1, [1])
        self.assertEqual(
            got,
            [
                {
                    "a": {"bdf": "0000:01:00.0", "tray": 1, "asic": 1, "channel": 1, "port": got[0]["a"]["port"]},
                    "b": {"bdf": "0000:02:00.0", "tray": 1, "asic": 2, "channel": 5, "port": got[0]["b"]["port"]},
                }
            ],
        )

    def test_eth_status_links_name_their_ends(self):
        from diag.eth_status import EthLink, judge_eth_status
        from diag.galaxy import UBB_ETH_PORT_OF, expected_bdf

        asic, ch = next(iter(UBB_ETH_PORT_OF))
        bdf = expected_bdf(2, asic)
        row = dict(dev=0, noc="1-1", channel=ch, port="Up", link="Down", heartbeat="Down", rx="Up")
        row.update(retrain=0, crc=0, uncorr=0, err_stat=0)
        checks = {c.name: c for c in judge_eth_status({(0, "1-1"): EthLink(**row)}, None, None, {0: bdf}, 31)}
        report = {
            "phases": {
                "eth": {"checks": [asdict(checks[n]) for n in ("eth_status_links_down", "eth_status_heartbeat")]}
            }
        }
        links.name_chips(report)
        want = [{"a": link_end(bdf, ch)}]
        self.assertEqual(want[0]["a"]["tray"], 2)
        self.assertRegex(want[0]["a"]["port"], r"^(QSFP|[A-Z_]+) P\d+$")
        for c in report["phases"]["eth"]["checks"]:
            self.assertEqual((c["bdf"], c["tray"], c["asic"], c["link_ends"]), ([bdf], [2], [asic], want), c["name"])

    def test_count_fail_names_only_the_missing_chip(self):
        from diag.galaxy import expected_bdf
        from diag.snapshot_checks import pcie_enum_check

        bdfs = [expected_bdf(t, a) for t in range(1, 5) for a in range(1, 9)]
        c = pcie_enum_check([{"board_info": {"bus_id": b}} for b in bdfs[1:]])
        report = {"phases": {"snapshot": {"checks": [asdict(c)]}}}
        links.name_chips(report)
        got = report["phases"]["snapshot"]["checks"][0]
        self.assertEqual((got["status"], got["bdf"], got["tray"], got["asic"]), (FAIL, [bdfs[0]], [1], [1]))

    # covered by: links.name_chips (reads a check's parts as well as its blamed_chips)
    def test_every_chip_blaming_check_names_exactly_the_bad_chip(self):
        from diag.eth_status import PcieFunction, pcie_gate_check
        from diag.galaxy import expected_bdf, parse_bdf_physical
        from diag.snapshot_checks import validate_snapshot

        bad = "0000:41:00.0"

        def dev(bdf):
            _, asic = parse_bdf_physical(bdf)
            board = {"bus_id": bdf, "dram_status": True, "pcie_width": "8" if asic == 6 else "1"}
            smbus = {"ENABLED_GDDR": "0xff", "HARVESTING_STATE": "0x0", "ASIC_LOCATION": hex(asic)}
            telem = {"asic_temperature": "45.0", "power": "120.0", "current": "90.0", "voltage": "0.75"}
            return {
                "board_info": board,
                "telemetry": telem,
                "limits": {"thm_limit": "100"},
                "smbus_telem": {**smbus, "DDR_STATUS": "0x55555555"},
            }

        devs = [dev(expected_bdf(t, a)) for t in range(1, 5) for a in range(1, 9)]
        i = next(i for i, d in enumerate(devs) if d["board_info"]["bus_id"] == bad)
        devs[i]["board_info"].update(dram_status=False, pcie_width="4")
        devs[i]["telemetry"]["asic_temperature"] = "101.0"
        devs[i]["smbus_telem"].update(
            ENABLED_GDDR="0x7f", HARVESTING_STATE="0x5", ASIC_LOCATION="0x3", DDR_STATUS="0x0"
        )
        phase = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, phase)
        checks = [asdict(c) for c in phase.checks]
        checks.append(asdict(pcie_gate_check([PcieFunction(bad, 0xFFFF, 0)])))
        checks.append(asdict(pcie_gate_check([PcieFunction(bad, None, None)])))
        checks.append(asdict(aer_check({bad: {"fatal": 1}, "0000:42:00.0": {"corr": 1}}, 1.0)))
        report = {"phases": {"all": {"checks": checks}}}
        links.name_chips(report)
        named = {}
        for c in checks:
            self.assertIn((c["bdf"], c["tray"], c["asic"]), (([], [], []), ([bad], [2], [1])), c["name"])
            if c["bdf"]:
                named.setdefault(c["name"], []).append(c["status"])
        self.assertEqual(
            {n: sorted(set(v)) for n, v in named.items()},
            {
                "dram_status": [FAIL],
                "enabled_gddr_full": [FAIL],
                "harvesting_state": [FAIL],
                "asic_location_per_ubb": [FAIL],
                "physical_vs_fw_location": [FAIL],
                "gddr_training_per_channel": [FAIL],
                "gddr_bist_per_channel": [FAIL],
                "pcie_lane_width": [FAIL],
                "asic_thermal_precheck": [FAIL],
                "c8_telemetry": ["WARN"],
                "eth_status_pcie_gate": [FAIL, "WARN"],
                "pcie_aer_delta": [FAIL],
            },
        )

    def test_report_checks_name_their_chips_and_link_ends(self):
        ends = links.link_ends(self._disc(), 0, 1, [0])
        report = {
            "phases": {
                "links": {
                    "checks": [
                        {
                            "name": "links_pair",
                            "status": "FAIL",
                            "details": "01:00.0-02:00.0 (channels 0): hung",
                            "data": {"failed": [{"pair": "01:00.0-02:00.0", "ends": ends}], "link_ends": ends},
                        },
                        {"name": "x", "status": "PASS", "details": "at 04:00.0 on 0000:c1:00.0", "data": {}},
                        {
                            "name": "dram",
                            "status": "FAIL",
                            "details": "",
                            "data": {"blamed_chips": [chip("0000:c1:00.0")]},
                        },
                        {"name": "old", "status": "FAIL", "details": "", "data": {"failed_chips": ["0000:c1:00.0"]}},
                        {"name": "none", "status": "PASS", "details": "", "data": {}},
                    ]
                }
            }
        }
        before = json.loads(json.dumps(report))
        links.name_chips(report)
        a, x, dram, old, none = report["phases"]["links"]["checks"]
        self.assertEqual((a["bdf"], a["tray"], a["asic"]), (["0000:01:00.0", "0000:02:00.0"], [1, 1], [1, 2]))
        self.assertEqual(a["link_ends"], ends)
        self.assertEqual((x["bdf"], x["link_ends"]), ([], []))  # a BDF or time in the text names nothing
        self.assertEqual((dram["bdf"], dram["tray"], dram["asic"]), (["0000:c1:00.0"], [3], [1]))
        self.assertEqual(old["bdf"], [])  # only blamed_chips and link_ends name chips
        self.assertEqual((none["bdf"], none["tray"], none["asic"], none["link_ends"]), ([], [], [], []))
        for old, new in zip(before["phases"]["links"]["checks"], report["phases"]["links"]["checks"]):
            self.assertEqual(old, {k: new[k] for k in old})  # only keys were added

    def test_failed_pair_check_carries_the_link_ends(self):
        phase = Phase(name="links")
        with tempfile.TemporaryDirectory() as d:  # no tt-kmd nodes under d: every pair fails to open
            self.assertTrue(links.pair_test(phase, Path(d), "pair", 1, self._disc(), Path(d), sys_root=Path(d)))
        data = phase.checks[0].data
        self.assertEqual([e["a"]["tray"] for e in data["link_ends"]], [1, 1])
        self.assertEqual(data["link_ends"], [e for f in data["failed"] for e in f["ends"]])

    def test_sweep_reset_says_why_it_skips(self):
        self.assertEqual(self._sweep_reset(), [])
        # a chip that did not come back (the reset failed) is named; a refusal by the reset gate is SweepSkipped
        self.assertEqual(self._sweep_reset(reset_fails=True), ["0000:01:00.0 (UBB1/U1)"])
        self.assertEqual(self._sweep_reset(reset_refused=True), "reset gate refused it")

    def test_skip_reset_skips_only_the_reset_never_the_sweep(self):
        got = self._run_load(skip_reset=True, live_aer=True, skip_triage=False)
        self.assertIsNone(got["why"])  # the sweep runs (no reset gives None), on the unit as it is
        # and no reset ran: not the DIDT runner's (it is skipped), not the sweep's, not the post-test one
        self.assertEqual(got["aer"], ["open", "check"])
        self.assertIs(got["didt_skip_reset"], True)
        resets = [c["name"] for c in got["report"]["phases"]["tests"]["checks"] if "reset" in c["name"]]
        self.assertEqual(resets, [])

    def test_a_hang_still_arms_the_sweep_when_a_later_bus_bar_step_raises(self):
        def stub(phase):
            phase.add(Check(name=busbar.BUSBAR_HANG, status=FAIL, ip="asic", data={"hung": True}))
            raise RuntimeError("a later step blew up")

        self.assertTrue(self._run_load(busbar_stub=stub)["fault"])

    def test_a_numeric_fault_or_a_raised_step_does_not_arm_the_sweep(self):
        def numeric(phase):
            phase.add(Check(name=busbar.BUSBAR_NUMERIC, status=FAIL, ip="asic", data={"log": "/nonexistent"}))

        def raises(phase):
            raise RuntimeError("blew up")

        self.assertFalse(self._run_load(busbar_stub=numeric)["fault"])
        self.assertFalse(self._run_load(busbar_stub=raises)["fault"])

    def _grid_disc(self):
        return {"bdfs": {i: f"0000:{i + 1:02x}:00.0" for i in range(6)}, "links": self.links}

    def _pair_test(self, wait, tick=0, **kw):
        """pair_test over the grid with the pair programs faked: *wait(timeout)* is each program's p.wait, and each wait
        moves the clock *tick* s on; returns the failed flag, the phase's check and the timeouts wait got."""
        now, timeouts = [0.0], []

        class P:
            pid = 1

            def wait(self, timeout=None):
                timeouts.append(timeout)
                now[0] += tick
                return wait(timeout)

            def poll(self):
                return 0

        phase = Phase(name="links")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(
            links, "umd_index", return_value=[0, 1]
        ), mock.patch.object(links, "_start_pair", return_value=P()), mock.patch.object(
            links, "kill_process_group"
        ), mock.patch.object(
            links.time, "monotonic", lambda: now[0]
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            failed = links.pair_test(phase, Path(d), "sweep", 10, self._grid_disc(), Path(d), **kw)
        return failed, phase.checks[0], timeouts

    def test_pair_test_cap_reports_pairs_not_reached_never_a_pass(self):
        rounds = links.pairs(self.links)
        self.assertGreater(len(rounds), 1)
        failed, c, _ = self._pair_test(lambda t: 0, cap_s=0)
        self.assertFalse(failed)
        self.assertEqual((c.status, len(c.data["not_reached"])), (SKIP, sum(len(r) for r in rounds)))
        self.assertIn("not reached in the 0 s cap", c.details)
        failed, c, _ = self._pair_test(lambda t: 0)  # no cap: every round runs
        self.assertEqual((failed, c.status, c.data["not_reached"]), (False, PASS, []))
        # the first round takes 400 s, past the 300 s cap: the rest are not reached
        failed, c, _ = self._pair_test(lambda t: 0, tick=400, cap_s=300)
        self.assertEqual((failed, c.status), (False, SKIP))
        self.assertEqual(len(c.data["not_reached"]), sum(len(r) for r in rounds[1:]))

    def test_pair_test_a_failed_pair_is_a_fail_even_when_the_cap_cut_rounds(self):
        failed, c, _ = self._pair_test(lambda t: 4, tick=400, cap_s=300)
        self.assertTrue(failed)
        self.assertEqual((c.status, c.data["failed"][0]["why"]), (FAIL, "data mismatch"))
        self.assertTrue(c.data["not_reached"])
        self.assertIn("not reached in the 300 s cap", c.details)

    def test_pair_test_waits_one_limit_per_round_and_calls_a_late_pair_hung(self):
        def hang(t):
            if t:
                raise subprocess.TimeoutExpired("p", t)
            return 0

        failed, c, timeouts = self._pair_test(hang)
        self.assertTrue(failed)
        self.assertEqual({f["why"] for f in c.data["failed"]}, {"hung"})
        self.assertEqual(max(t for t in timeouts if t is not None), links.PAIR_S + links.OP_TIMEOUT_S + links.COMPILE_S)

    # covered by: busbar.link_fault (the tail of the log), busbar._run_steps (the 40-line tail, only a step that is
    # not ok can fault) and diag_runner.run_diag (a busbar_hang check arms the sweep, as a hung flag did)
    def test_link_fault_counts_ccl_errors_and_the_op_timeout_hang_line(self):
        def fault(*lines):
            tail = "\n".join(lines).splitlines()[-busbar.TAIL_LINES :]  # what _run_steps hands over
            return busbar.link_fault(tail, Path("/nonexistent/rows.jsonl"))

        hang = "TT_THROW TIMEOUT: device timeout, potential hang detected, the device is unrecoverable"
        self.assertTrue(fault(hang))  # the step exited with an error after the op timeout
        self.assertFalse(fault("2026 | info | device timeout, potential hang detected"))  # a log line, not an error
        self.assertFalse(fault("a plain error"))
        self.assertFalse(fault(*[hang] + ["x"] * 40))  # older than the last 40 lines
        self.assertTrue(fault("RuntimeError: all_gather failed on erisc"))  # a CCL error in the tail
        self.assertTrue(fault("x | critical | erisc 3 stuck"))
        self.assertTrue(fault("Timed out while waiting for active ethernet core"))
        self.assertFalse(fault("x | warning | fabric RuntimeError retried"))  # a warning line never counts

    # covered by: busbar.link_fault
    def test_link_fault_reads_the_verify_rows_but_not_a_numeric_fault_spread_by_the_all_gather(self):
        def fault(*chips, later=()):
            with tempfile.TemporaryDirectory() as d:
                rows = [
                    {
                        "event": "verify",
                        "k": k,
                        "chips": {str(i): {"bad_parts": b, "mismatched": len(b)} for i, b in enumerate(c)},
                    }
                    for k, c in enumerate((chips, later))
                    if c
                ]
                (Path(d) / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                return busbar.link_fault(["fine"], Path(d) / "rows.jsonl")

        self.assertTrue(fault(["h3"], [], []))  # a CCL mismatch alone
        self.assertFalse(fault(["heavy", "h3"], ["h3"]))  # the chip with its own fault also has h3: numeric, not CCL
        self.assertFalse(fault(["heavy", "h3"], []))
        self.assertTrue(fault(["h3"], ["h3-ref"]))  # CCL parts only, no chip-local fault anywhere
        self.assertFalse(fault(["heavy"], ["h3"], ["h3-ref"]))  # h3-only beside a local fault: its spread
        self.assertFalse(fault(["heavy"], []))
        self.assertFalse(
            fault(["h3"], [], later=([], ["heavy"]))
        )  # a chip-local fault in a later chunk spreads the earlier h3 too
        self.assertFalse(
            fault(["h3"], later=(["heavy"],))
        )  # the same chip's h3 in one chunk, its own fault in the next
        self.assertTrue(fault(["h3"], later=(["h3-ref"],)))

    # covered by: tiers.select_tests (bus-bar steps are named by the tier's own: busbar_<step>, busbar for all)
    def test_tests_filter_runs_only_the_named_tests(self):
        names = lambda mode: tuple(s.name for s in tiers.default_steps(mode))  # noqa: E731
        got = self._run_load("weekly", tests="links")
        self.assertEqual(got["order"], ["links"])
        got = self._run_load("weekly", tests="busbar_burst1")
        self.assertEqual((got["order"], got["steps"]), (["busbar"], ("burst1",)))
        got = self._run_load(
            "full", tests="busbar_chunk25m, busbar_burst1,links"
        )  # spaces allowed, the tier's order kept
        self.assertEqual((got["order"], got["steps"]), (["busbar", "links"], ("burst1", "chunk25m")))
        self.assertEqual(got["mode"], "full")  # the load length is still the tier's
        got = self._run_load("daily", tests="busbar")
        self.assertEqual((got["order"], got["steps"]), (["busbar"], names("smoke")))
        device = next(t for t in tiers.TIERS["weekly"].tests if t not in DIDT_RUNNERS)
        got = self._run_load("weekly", tests=device)
        self.assertEqual((got["order"], got["device"]), (["device"], [device]))
        self.assertEqual(self._run_load("weekly")["steps"], names("plain"))  # no filter: every step


class TestTierAndAer(unittest.TestCase):
    def test_daily_weekly_and_full_end_with_the_load_at_their_own_length(self):
        # covered by: diag_runner.run_diag (the bus-bar stage, then links, run after the device tests: a fixed order)
        for name, mode in (("daily", "smoke"), ("weekly", "plain"), ("full", "full")):
            t = tiers.TIERS[name]
            self.assertTrue(t.links, name)
            self.assertEqual(t.load_mode, mode, name)
        self.assertEqual([n for n, t in tiers.TIERS.items() if t.load_mode], ["daily", "weekly", "full"])
        self.assertEqual([n for n, t in tiers.TIERS.items() if t.links], ["daily", "weekly", "full"])

    def test_full_is_weekly_with_act_all_the_full_load_aer_eth_status_and_sys_triage(self):
        full, weekly = tiers.TIERS["full"], tiers.TIERS["weekly"]

        def act_c3(names):
            return tuple("gddr_act_c3" if t == "gddr_act_all" else t for t in names)

        as_weekly = replace(
            full,
            tests=act_c3(full.tests),
            retest=act_c3(full.retest),
            load_mode="plain",
            eth_status=False,
            sys_triage=False,
        )
        self.assertEqual(as_weekly, weekly)
        self.assertIn("gddr_act_all", full.tests)
        self.assertTrue(full.aer_diff and full.eth_status and full.sys_triage)
        # ours also judges AER on weekly (a superset of the full-only AER of the tier this was written against)
        self.assertEqual([n for n, t in tiers.TIERS.items() if t.aer_diff], ["weekly", "full"])

    def _validate_with(self, **changes):
        changes = {"retest": (), "retest_boots": (), **changes}
        changed = {**tiers.TIERS, "full": replace(tiers.TIERS["full"], **changes)}
        with mock.patch.object(tiers, "TIERS", changed):
            tiers._validate()

    # covered by: diag_runner.run_diag (the phase order is fixed: tests, retest, busbar, links) and tiers._validate (a
    # load is a load_mode and links, never a name in a tier's tests)
    def test_the_load_runs_last_in_its_own_order(self):
        device = tuple(t for t in tiers.TIERS["full"].tests if t not in ("busbar", "links"))
        for tests in (("busbar", "links", *device), (*device, "links", "busbar"), ("busbar", "gddr_full", "links")):
            with self.subTest(tests=tests):
                with self.assertRaisesRegex(ValueError, "unknown test 'busbar'|unknown test 'links'"):
                    self._validate_with(tests=tests)
        self._validate_with(tests=device)
        self._validate_with(tests=())

    def test_load_mode_goes_with_the_load(self):
        for mode in (None, "long"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unknown load_mode"):
                self._validate_with(load_mode=mode)
        # covered by: tiers.Tier.load_mode (the mode is the load's own switch: "" is no load)
        self._validate_with(tests=("gddr_full",), load_mode="")

    def test_aer_data_holds_only_the_diff(self):
        c = aer_check(aer_new({"0000:01:00.0": {"corr": 0}}, {"0000:01:00.0": {"corr": 1}}), 1.0)
        self.assertEqual(set(c.data), {"hours", "new", "flagged", "missing", "blamed_chips"})


if __name__ == "__main__":
    unittest.main()
