# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""diag_runner's own bus-bar options (--heavy-s, --heavy-n, --heavy-x-s, --burst-gap-ms, --trays) map to busbar_parts knobs."""
from __future__ import annotations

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
    cfg = tiers.stage_config(diag_runner._with_cli_knobs(args, tiers.TIERS[LOADED]))
    return args, cfg


def _flat(steps):
    return [a for s in steps for a in s.argv]


class RunnerOptionTests(unittest.TestCase):
    def test_the_options_are_in_the_runners_own_parser(self):
        text = (Path(diag_runner.__file__)).read_text()
        for opt in ("--heavy-s", "--heavy-n", "--heavy-x-s", "--burst-gap-ms", "--trays"):
            self.assertIn(f'"{opt}"', text)
            self.assertTrue(any(opt in a.option_strings for a in diag_runner.build_diag_arg_parser()._actions))

    def test_the_options_set_the_parts(self):
        _, cfg = _steps("--heavy-s", "7", "--heavy-n", "3", "--heavy-x-s", "2", "--burst-gap-ms", "9", "--trays", "1,2")
        flat = _flat(cfg["busbar_steps"])
        for opt, v in (("--heavy-n", "3"), ("--heavy-x-s", "2"), ("--burst-gap-ms", "9"), ("--trays", "1,2")):
            self.assertIn(opt, flat)
            self.assertEqual(flat[flat.index(opt) + 1], v)
        heavy = next(st for st in cfg["busbar_steps"] if st.name == "heavy")
        self.assertEqual(heavy.argv[heavy.argv.index("--chunk-min") + 1], "0.116667")  # 7 s

    def test_no_option_leaves_the_config_alone(self):
        args, _ = _steps()
        self.assertEqual(diag_runner._cli_knobs(args), {})

    def test_a_tier_without_a_load_refuses_them(self):
        quiet = next(n for n, t in tiers.TIERS.items() if not t.load_mode)
        args = diag_runner.build_diag_arg_parser().parse_args(["--tier", quiet, "--heavy-s", "5"])
        with self.assertRaises(ValueError):
            diag_runner._with_cli_knobs(args, tiers.TIERS[quiet])


if __name__ == "__main__":
    unittest.main()
