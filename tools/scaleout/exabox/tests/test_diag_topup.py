# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The load top-up retune of the pre-ramp (carried from the hc2 tests-integration PR): off by default, runs when switched on."""
from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

GALAXY_DIR = Path(__file__).resolve().parent.parent / "health_check_test_suite" / "galaxy"
sys.path.insert(0, str(GALAXY_DIR))

sys.path.insert(0, str(GALAXY_DIR.parent))

import chunk_sched  # noqa: E402
import load_line  # noqa: E402
from tiers import parts_plan  # noqa: E402


def _topup_class():
    """chunk_load.py runs its program at import, so the TopUp class is read out of its source."""
    tree = ast.parse((GALAXY_DIR / "chunk_load.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TopUp")
    ns: dict = {}
    exec(compile(ast.Module([node], []), "chunk_load.py", "exec"), ns)  # noqa: S102
    return ns["TopUp"]


def _files(d, watts=300.0, amps=100.0, tdp=400.0, tdc=200.0):
    """C8 telemetry and limits files for one chip at 0000:01:00.0 (the formats load_line reads)."""
    tel, lim = Path(d) / "tel", Path(d) / "lim"
    tel.write_text("".join(f"{t} 0000:01:00.0 p {int(watts * 1e6)} i {int(amps * 1e3)}\n" for t in range(0, 40)))
    lim.write_text(f"0000:01:00.0 {int(tdp * 1e6)} {int(tdc * 1e3)}\n")
    return tel, lim


class TopUpOptionTests(unittest.TestCase):
    def test_parser_has_the_topup_options(self):
        src = (GALAXY_DIR / "chunk_load.py").read_text()
        for opt in ("--topup-telem", "--topup-limits", "--topup-gain", "--pre-ramp-s", "--pre-warm-s"):
            self.assertIn(f'"{opt}"', src)

    def test_caller_turns_it_off_unless_fleet_topup_is_1(self):
        src = (GALAXY_DIR / "chunk_load.py").read_text()
        self.assertIn('on=os.environ.get("FLEET_TOPUP", "0") == "1"', src)

    def test_off_by_default(self):
        top = _topup_class()(None, None, None, [], (4, 8), 10, on=False)
        self.assertEqual(top.why, "off by default (FLEET_TOPUP=1 turns it on)")
        self.assertEqual(top.plan(0, 1)["why"], top.why)
        self.assertIn("top-up off: off by default", chunk_sched.topup_text(top.info()))

    def test_on_without_files_says_why(self):
        top = _topup_class()(None, None, None, [], (4, 8), 10, on=True)
        self.assertEqual(top.why, "no C8 telemetry or limits file given")

    def test_plan_picks_a_chip_below_its_limit_when_on(self):
        TopUp = _topup_class()
        with tempfile.TemporaryDirectory() as d:
            tel, lim = _files(d)
            ttnn = mock.MagicMock()
            top = TopUp(
                ttnn,
                mock.MagicMock(),
                mock.MagicMock(),
                [{"pci": "0000:01:00.0", "metal": 0}],
                (1, 1),
                10,
                str(tel),
                str(lim),
                1.0,
                True,
            )
            self.assertIsNone(top.why)
            info = top.plan(0.0, 39.0)
        self.assertGreaterEqual(info["measured"], 1)
        self.assertEqual(top.why, None)
        self.assertTrue(top.plan_ or top.subs)

    def test_topup_plan_gives_extra_ops_to_a_chip_below_its_limit(self):
        with tempfile.TemporaryDirectory() as d:
            tel, lim = _files(d)
            r, picked = load_line.topup_plan(load_line.c8_rows(str(tel)), load_line.c8_limits(str(lim)), 0, 39, 10)
        self.assertEqual(len(picked), 1)
        self.assertTrue(1 <= picked[0]["extra"] <= 10)
        self.assertEqual(r["at_limit"], 0)

    def test_topup_plan_leaves_a_chip_at_its_limit_alone(self):
        with tempfile.TemporaryDirectory() as d:
            tel, lim = _files(d, watts=399.0, amps=199.0)
            _, picked = load_line.topup_plan(load_line.c8_rows(str(tel)), load_line.c8_limits(str(lim)), 0, 39, 10)
        self.assertEqual(picked, [])

    def test_sched_runs_pre_done_between_the_two_pre_ramp_laps_when_on(self):
        rows, seen = [], []
        t = [0.0]

        def clock():
            t[0] += 0.5
            return t[0]

        chunk_sched.run(
            [],
            0.0,
            lambda k, i: 0,
            lambda: None,
            lambda *a, **k: None,
            lambda **kw: rows.append(kw),
            clock=clock,
            sleep=lambda s: None,
            pre_s=2.0,
            warm_s=1.0,
            pre_done=lambda a, b: seen.append((a, b)) or {"why": None, "chips": [{"bdf": "b", "extra": 3}]},
        )
        self.assertEqual(len(seen), 1)
        end = next(r for r in rows if r.get("event") == "preramp_end")
        self.assertEqual(end["topup"]["chips"][0]["extra"], 3)

    def test_sched_row_has_no_topup_key_without_pre_done(self):
        rows = []
        t = [0.0]

        def clock():
            t[0] += 0.5
            return t[0]

        chunk_sched.run(
            [],
            0.0,
            lambda k, i: 0,
            lambda: None,
            lambda *a, **k: None,
            lambda **kw: rows.append(kw),
            clock=clock,
            sleep=lambda s: None,
            pre_s=1.0,
            warm_s=1.0,
        )
        self.assertNotIn("topup", next(r for r in rows if r.get("event") == "preramp_end"))

    def test_topup_text_names_each_chip(self):
        s = chunk_sched.topup_text(
            {
                "chips": [{"bdf": "01:00.0", "tray": 1, "extra": 4, "power_w": 300, "tdp_w": 400}],
                "at_limit": 0,
                "measured": 1,
                "steps": 10,
            }
        )
        self.assertIn("top-up on 1 chip(s)", s)
        self.assertIn("01:00.0 (tray 1) +4", s)


class BusbarPartsTopUpTests(unittest.TestCase):
    """The top-up options reach the bus-bar parts that run heavy ops, and only when asked for."""

    def _loads(self, **knobs):
        return {s.name: s for s in parts_plan("plain", **knobs) if s.argv and s.argv[0] == "chunk_load.py"}

    def test_no_topup_option_by_default(self):
        for st in self._loads().values():
            for opt in ("--pre-ramp-s", "--pre-warm-s", "--topup-telem", "--topup-limits"):
                self.assertNotIn(opt, st.argv)

    def test_mix_and_heavy_get_the_pre_ramp_and_the_c8_files(self):
        base = self._loads()
        loads = self._loads(pre_ramp_s=40, pre_warm_s=30, topup_telem="c8_telemetry.txt", topup_limits="c8_limits.txt")
        for name, st in loads.items():
            a = st.argv
            for opt, want in (
                ("--pre-ramp-s", "40"),
                ("--pre-warm-s", "30"),
                ("--topup-telem", "c8_telemetry.txt"),
                ("--topup-limits", "c8_limits.txt"),
            ):
                self.assertEqual(a[a.index(opt) + 1], want, (name, opt))
            self.assertEqual(st.load_s, base[name].load_s + 70)  # the pre-ramp and its warm-up are part of the step

    def test_pre_ramp_alone_passes_no_c8_files(self):
        for st in self._loads(pre_ramp_s=40).values():
            self.assertIn("--pre-ramp-s", st.argv)
            self.assertNotIn("--topup-telem", st.argv)


if __name__ == "__main__":
    unittest.main()
