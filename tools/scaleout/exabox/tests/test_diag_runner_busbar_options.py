# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""diag_runner's own bus-bar option --trays adds --trays to each part step of the caller's busbar_steps."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite"))

import diag_runner  # noqa: E402
from diag.stage_config import with_trays  # noqa: E402

LOADED = next(n for n, t in diag_runner.TIERS.items() if t.load_mode)
STEPS = [
    {"name": "burst", "quiet_s": 1, "load": "didt", "load_s": 5},
    {"name": "part_heavy", "quiet_s": 1, "load": "part", "load_s": 5, "argv": ["fabric_repro.py", "--x"]},
]


def _with_trays(cfg, *argv):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
    args = diag_runner.build_diag_arg_parser().parse_args(["--tier", LOADED, "--stage-config", f.name, *argv])
    try:
        return json.loads(with_trays(args.stage_config, args.trays))
    finally:
        Path(f.name).unlink()


class RunnerOptionTests(unittest.TestCase):
    def test_the_option_is_in_the_runners_own_parser(self):
        self.assertTrue(any("--trays" in a.option_strings for a in diag_runner.build_diag_arg_parser()._actions))

    def test_the_option_goes_to_the_part_steps_only(self):
        steps = _with_trays({"busbar_steps": STEPS}, "--trays", "1,2")["busbar_steps"]
        self.assertEqual(steps[1]["argv"], ["fabric_repro.py", "--x", "--trays", "1,2"])
        self.assertNotIn("argv", steps[0])

    def test_the_option_reaches_the_extra_part_steps_too(self):
        cfg = _with_trays({"busbar_extra": STEPS}, "--trays", "3")
        self.assertEqual(cfg["busbar_extra"][1]["argv"], ["fabric_repro.py", "--x", "--trays", "3"])

    def test_no_option_leaves_the_config_alone(self):
        self.assertEqual(_with_trays({"busbar_steps": STEPS}), {"busbar_steps": STEPS})

    def test_no_part_step_refuses_it(self):
        with self.assertRaises(ValueError):
            _with_trays({"busbar_steps": STEPS[:1]}, "--trays", "1")
        with self.assertRaises(ValueError):
            _with_trays({}, "--trays", "1")

    def test_a_bad_tray_refuses_it(self):
        with self.assertRaises(ValueError):
            _with_trays({"busbar_steps": STEPS}, "--trays", "5")


if __name__ == "__main__":
    unittest.main()
