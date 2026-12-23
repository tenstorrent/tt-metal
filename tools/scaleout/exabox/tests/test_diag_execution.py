#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the diag suite's command line as run_health_check.py launches it."""

from __future__ import annotations

import ast
import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
TI_DIR = TESTS_DIR.parent / "health_check_test_suite" / "test_infrastructure"
sys.path.insert(0, str(TI_DIR))

from utils import diag_execution  # noqa: E402

EXTRA = ["--telemetry-source", "deployed=localhost:8080"]


class RunDiagSubprocessTest(unittest.TestCase):
    def command(self, launch_mode: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(diag_execution, "_execute", return_value=(0, "", None)) as execute:
                diag_execution.run_diag_subprocess("daily", 60, Path(tmp), launch_mode=launch_mode, extra_args=EXTRA)
        return execute.call_args.args[0]

    def test_extra_args_end_the_slurm_command(self) -> None:
        cmd = self.command("slurm")
        self.assertEqual(cmd[1:4], [str(diag_execution.default_diag_runner()), "--tier", "daily"])
        self.assertEqual(cmd[-2:], EXTRA)

    def test_extra_args_end_the_orchestration_command(self) -> None:
        cmd = self.command("orchestration")
        self.assertEqual(cmd[:3], ["bash", str(diag_execution.default_run_diag_script()), "daily"])
        self.assertEqual(cmd[-2:], EXTRA)

    def test_run_health_check_passes_only_parameters_it_takes(self) -> None:
        tree = ast.parse((TI_DIR / "run_health_check.py").read_text())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "run_diag_subprocess"
        ]
        self.assertTrue(calls)
        params = set(inspect.signature(diag_execution.run_diag_subprocess).parameters)
        for call in calls:
            self.assertLessEqual({k.arg for k in call.keywords}, params)


if __name__ == "__main__":
    unittest.main()
