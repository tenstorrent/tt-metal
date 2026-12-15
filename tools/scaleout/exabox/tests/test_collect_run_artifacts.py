#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for which of a run's files the launcher attaches to its JIRA ticket."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "health_check_test_suite" / "test_infrastructure"))

from run_health_check import collect_run_artifacts  # noqa: E402


class CollectRunArtifactsTest(unittest.TestCase):
    def test_everything_but_the_telemetry_recording_is_attached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for name in (
                "diag_report.json",
                "logs/reset_1_r.log",
                "logs/telemetry_n1.prom",
                "telemetry/markers.jsonl",
                "telemetry/raw/deployed.prom.jsonl.gz",
            ):
                (results / name).parent.mkdir(parents=True, exist_ok=True)
                (results / name).write_text("x")

            files, names = collect_run_artifacts(results, node="n1", slurm_job_id="42")

            self.assertEqual(
                [p.relative_to(results).as_posix() for p in files],
                ["diag_report.json", "logs/reset_1_r.log", "logs/telemetry_n1.prom"],
            )
        self.assertEqual(len(names), 1 + len(files))
        self.assertEqual(names[0], "n1-42.log")

    def test_no_results_directory_attaches_only_the_job_log(self) -> None:
        self.assertEqual(collect_run_artifacts(None, node="n1", slurm_job_id="42"), ([], ["n1-42.log"]))


if __name__ == "__main__":
    unittest.main()
