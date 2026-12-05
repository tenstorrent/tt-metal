# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""diag_runner's own bus-bar option --trays maps to the busbar_parts knob trays."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite"))

import diag_runner  # noqa: E402
import tiers  # noqa: E402

LOADED = next(n for n, t in tiers.TIERS.items() if t.load_mode == "full")


def _steps(*argv):
    ap = diag_runner.build_diag_arg_parser()
    args = ap.parse_args(["--tier", LOADED, *argv])
    cfg = tiers.stage_config(diag_runner._with_trays(args, tiers.TIERS[LOADED]))
    return args, cfg


def _flat(steps):
    return [a for s in steps for a in s.argv]


class RunnerOptionTests(unittest.TestCase):
    def test_the_option_is_in_the_runners_own_parser(self):
        text = (Path(diag_runner.__file__)).read_text()
        self.assertIn('"--trays"', text)
        self.assertTrue(any("--trays" in a.option_strings for a in diag_runner.build_diag_arg_parser()._actions))

    def test_the_option_sets_the_parts(self):
        _, cfg = _steps("--trays", "1,2")
        flat = _flat(cfg["busbar_steps"])
        self.assertIn("--trays", flat)
        self.assertEqual(flat[flat.index("--trays") + 1], "1,2")

    def test_the_option_keeps_the_tiers_other_steps_and_part_names(self):
        _, cfg = _steps("--trays", "1,2")
        names = [st.name for st in cfg["busbar_steps"]]
        self.assertEqual(names, [st.name for st in tiers.default_steps(LOADED)])
        self.assertIn("part_heavy", names)
        self.assertTrue({s.name for s in tiers.BUSBAR_STEPS[LOADED]} <= set(names))

    def test_no_option_leaves_the_config_alone(self):
        args = diag_runner.build_diag_arg_parser().parse_args(["--tier", LOADED])
        self.assertEqual(json.loads(diag_runner._with_trays(args, tiers.TIERS[LOADED])), {})

    def test_a_tier_without_a_load_refuses_it(self):
        quiet = next(n for n, t in tiers.TIERS.items() if not t.load_mode)
        args = diag_runner.build_diag_arg_parser().parse_args(["--tier", quiet, "--trays", "1"])
        with self.assertRaises(ValueError):
            diag_runner._with_trays(args, tiers.TIERS[quiet])


if __name__ == "__main__":
    unittest.main()
