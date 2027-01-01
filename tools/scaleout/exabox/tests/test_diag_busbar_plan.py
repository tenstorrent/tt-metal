#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The bus-bar plan (diag/busbar_plan.py): every load_mode covers the faults the load has caught on real boxes, and a
stage config's steps and load_mode take the place of the tier's own."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag.busbar_plan import BUSBAR_STEPS, Step, busbar_plan  # noqa: E402
from diag.stage_config import stage_config  # noqa: E402
from tiers import TIERS  # noqa: E402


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
        self.assertEqual([_opt(daily["part_heavy"], o) for o in ("--l1-read-s", "--math-same-s")], ["8", "10"])
        self.assertLessEqual(sum(s.quiet_s + s.load_s for s in daily.values()), 15 * 60)

    def test_every_tier_load_mode_has_a_plan(self):
        self.assertLessEqual({t.load_mode for t in TIERS.values()} - {""}, set(BUSBAR_STEPS))
        self.assertTrue(all(s.quiet_s <= 1 and s.load_s <= 10 for s in BUSBAR_STEPS["smoke"]))  # seconds each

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
