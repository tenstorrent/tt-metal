#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Dispatch log analyzer: a test that started and never reported a result must not pass."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

EXABOX_DIR = Path(__file__).resolve().parent.parent
if str(EXABOX_DIR) not in sys.path:
    sys.path.insert(0, str(EXABOX_DIR))

from analyze_dispatch_results import analyze_log_file  # noqa: E402

PASSING_TEST = """\
[1,0]<stdout>:[ RUN      ] Suite.First
[1,0]<stdout>:[       OK ] Suite.First (12 ms)
"""


def analyze(log: str):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "dispatch.log"
        path.write_text(log)
        return analyze_log_file(str(path))


class UnfinishedTests(unittest.TestCase):
    def test_crash_after_a_passing_test_fails_the_run(self):
        analysis = analyze(PASSING_TEST + "[1,0]<stdout>:[ RUN      ] Suite.Second\nSegmentation fault\n")

        self.assertEqual(analysis.tests_incomplete, {"Suite.Second"})
        self.assertEqual(analysis.status, "FAILED")

    def test_test_finished_on_only_one_of_two_ranks_fails_the_run(self):
        log = (
            "[1,0]<stdout>:[ RUN      ] Suite.First\n"
            "[1,1]<stdout>:[ RUN      ] Suite.First\n"
            "[1,0]<stdout>:[       OK ] Suite.First (12 ms)\n"
        )

        analysis = analyze(log)

        self.assertEqual(analysis.tests_incomplete, {"Suite.First"})
        self.assertEqual(analysis.status, "FAILED")

    def test_every_kind_of_result_counts_as_finished(self):
        log = PASSING_TEST + (
            "[ RUN      ] Suite.Skipped\n"
            "[  SKIPPED ] Suite.Skipped (0 ms)\n"
            "[ RUN      ] Params/Suite.Fails/0\n"
            "[  FAILED  ] Params/Suite.Fails/0, where GetParam() = (1, 2) (3 ms)\n"
            "[  FAILED  ] 1 test, listed below:\n"
            "[  FAILED  ] Params/Suite.Fails/0, where GetParam() = (1, 2)\n"
        )

        self.assertEqual(analyze(log).tests_incomplete, set())

    def test_failure_summary_lines_do_not_stand_in_for_a_missing_result(self):
        log = (
            "[1,0]<stdout>:[ RUN      ] Suite.Second\n"
            "[1,1]<stdout>:[ RUN      ] Suite.Second\n"
            "[1,0]<stdout>:[  FAILED  ] Suite.Second (3 ms)\n"
            "[1,0]<stdout>:[  FAILED  ] Suite.Second\n"
        )

        self.assertEqual(analyze(log).tests_incomplete, {"Suite.Second"})


if __name__ == "__main__":
    unittest.main()
