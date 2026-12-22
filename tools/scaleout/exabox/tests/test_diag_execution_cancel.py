#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for how the runner ends the diag suite on a timeout and on a SIGTERM to itself."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "health_check_test_suite" / "test_infrastructure"))

from utils import diag_execution  # noqa: E402
from utils.diag_execution import EXIT_CANCELLED, _execute  # noqa: E402

# A suite whose leader and child both ignore SIGTERM, so only the SIGKILL ends it.
STUBBORN_SUITE = "trap '' TERM; echo started; sleep 60 & wait"


def _live_members(pgid: int) -> list[int]:
    live = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            live.append(int(stat.parent.name))
    return live


def _sigterm_self_after(seconds: float, sig: int = signal.SIGTERM) -> threading.Timer:
    timer = threading.Timer(seconds, os.kill, (os.getpid(), sig))
    timer.start()
    return timer


class ExecuteTest(unittest.TestCase):
    def setUp(self) -> None:
        self._prev = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        self._prev_int = signal.signal(signal.SIGINT, signal.default_int_handler)
        self._tmp = tempfile.TemporaryDirectory()
        self.results = Path(self._tmp.name)

    def tearDown(self) -> None:
        signal.signal(signal.SIGTERM, self._prev)
        signal.signal(signal.SIGINT, self._prev_int)
        self._tmp.cleanup()

    def _assert_group_gone(self, output: str) -> None:
        self.assertIn("started", output)
        # Killed orphans stay zombies until init reaps them; only live members count.
        deadline = time.monotonic() + 2
        while _live_members(self._pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(_live_members(self._pgid), [])

    def _run(self, script: str, timeout_s: int) -> tuple[int, str]:
        real_popen = diag_execution.subprocess.Popen

        def popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            self._pgid = proc.pid
            return proc

        with mock.patch.object(diag_execution.subprocess, "Popen", popen):
            code, output, _ = _execute(["bash", "-c", script], dict(os.environ), timeout_s, self.results)
        return code, output

    def test_normal_exit_keeps_the_code_and_restores_the_handler(self) -> None:
        code, output = self._run("echo started; exit 1", timeout_s=30)
        self.assertEqual(code, 1)
        self.assertIn("started", output)
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_sigterm_to_the_runner_kills_the_suite_and_reports_cancelled(self) -> None:
        with mock.patch.object(diag_execution, "_CANCEL_GRACE_SECONDS", 1):
            timer = _sigterm_self_after(1.0)
            code, output = self._run(STUBBORN_SUITE, timeout_s=60)
            timer.cancel()
        self.assertEqual(code, EXIT_CANCELLED)
        self._assert_group_gone(output)
        # Later SIGTERMs must not cut the cancelled run's reporting short.
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)

    def test_sigint_to_the_runner_is_a_cancel_too(self) -> None:
        with mock.patch.object(diag_execution, "_CANCEL_GRACE_SECONDS", 1):
            timer = _sigterm_self_after(1.0, signal.SIGINT)
            code, output = self._run(STUBBORN_SUITE, timeout_s=60)
            timer.cancel()
        self.assertEqual(code, EXIT_CANCELLED)
        self._assert_group_gone(output)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.SIG_IGN)

    def test_sigterm_while_a_timed_out_suite_is_killed_reports_cancelled(self) -> None:
        with mock.patch.object(diag_execution, "_TERM_GRACE_SECONDS", 4), mock.patch.object(
            diag_execution, "_CANCEL_GRACE_SECONDS", 1
        ):
            # The 1 s timeout fires first; the SIGTERM lands inside its 4 s kill grace.
            timer = _sigterm_self_after(2.5)
            started = time.monotonic()
            code, output = self._run(STUBBORN_SUITE, timeout_s=1)
            timer.cancel()
        self.assertEqual(code, EXIT_CANCELLED)
        self._assert_group_gone(output)
        self.assertLess(time.monotonic() - started, 15)

    def test_extra_args_reach_the_suite_command(self) -> None:
        runner = self.results / "diag_runner.py"
        runner.write_text("")
        with mock.patch.object(diag_execution, "_execute", return_value=(0, "", self.results)) as execute:
            diag_execution.run_diag_subprocess(
                "daily",
                60,
                self.results,
                diag_runner=runner,
                extra_args=["--telemetry-source", "deployed=localhost:8080"],
            )
        cmd = execute.call_args.args[0]
        self.assertEqual(cmd[-2:], ["--telemetry-source", "deployed=localhost:8080"])


if __name__ == "__main__":
    unittest.main()
