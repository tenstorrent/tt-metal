#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ship_manual_runs: finished manual runs become discarded health-check CSVs, sent once."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent / "health_check_test_suite" / "test_infrastructure"))

import ship_manual_runs as shipper  # noqa: E402
from analyze_health_check_results import CHECKS_COLS, RUNS_COLS  # noqa: E402

DAY = time.strftime("%Y-%m-%d", time.gmtime())
RUN = "120000Z-alice.AbCd12"
HOST = "bh-glx-120-a06u02"


def report(**overrides) -> dict:
    r = {
        "tier": "flash",
        "started_utc": f"{DAY}T12:00:00+00:00",
        "ended_utc": f"{DAY}T12:01:05.987654+00:00",
        "overall_status": "FAIL",
        "phases": {
            "snapshot": {
                "status": "FAIL",
                "checks": [
                    {"name": "pcie_enum_count", "status": "FAIL", "data": {"actual": 24, "expected": 32}, "ip": "pcie"}
                ],
            },
        },
    }
    r.update(overrides)
    return r


class ShipManualRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = self.tmp / "store"
        self.store.mkdir()
        self.key = self.tmp / "key"
        self.key.write_text("dummy")
        self.db = self.tmp / "state" / "shipped.db"
        for name, value in (("STORE", self.store), ("KEY_FILE", self.key), ("SFTP_HOST", "sftp"), ("SFTP_USER", "w")):
            patcher = mock.patch.object(shipper, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sent = []

    def write_run(self, rep, *, root=None, run=RUN, ended=True, age=0) -> Path:
        d = (root or self.store) / HOST / DAY / run
        d.mkdir(parents=True)
        path = d / "diag_report.json"
        path.write_text(rep if isinstance(rep, str) else json.dumps(rep))
        (d / "console.log").write_text("[wrap] results on this host: FAIL\n" if ended else "running\n")
        os.utime(path, (time.time() - age, time.time() - age))
        return d

    def cycle(self, ledger, send=None):
        with mock.patch("sys.stdout"):  # analyze() prints a line per run
            return shipper.cycle(ledger, time.time(), send=send or self.sent.append)

    def statuses(self, ledger):
        return dict(ledger.db.execute("SELECT run_key, status FROM processed_runs"))

    def test_csvs_follow_the_schema_and_are_discarded(self):
        with mock.patch("sys.stdout"):
            run_id, overall, paths = shipper.write_csvs(report(), self.tmp, HOST, DAY, RUN)
        self.assertTrue(run_id.startswith(f"{HOST}:manual-{DAY.replace('-', '')}T120000Z-"))
        self.assertEqual([p.name.rsplit(".", 2)[1] for p in paths], ["runs", "checks"])
        with open(paths[0], newline="") as f:
            (row,) = csv.DictReader(f)
        self.assertEqual(list(row), RUNS_COLS)
        self.assertEqual((row["discard"], row["discard_reason"]), ("1", "manual-run"))
        self.assertEqual(row["timestamp"], f"{DAY}T12:01:05Z")  # the run's time, not now
        self.assertEqual(overall, row["overall_status"])
        with open(paths[1], newline="") as f:
            self.assertEqual(list(next(csv.DictReader(f))), CHECKS_COLS)

    def test_job_id_is_stable_per_run(self):
        self.assertEqual(shipper.job_id(HOST, DAY, RUN), shipper.job_id(HOST, DAY, RUN))
        self.assertNotEqual(shipper.job_id(HOST, DAY, RUN), shipper.job_id(HOST, DAY, "120001Z-a.AbCd12"))

    def test_ships_a_finished_run_once_across_restarts(self):
        self.write_run(report())
        self.assertTrue(self.cycle(shipper.Ledger(self.db)))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.sent[0]), 2)
        restarted = shipper.Ledger(self.db)
        self.assertTrue(self.cycle(restarted))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(restarted.keys(), {f"{HOST}/{DAY}/{RUN}"})

    def test_waits_for_running_checks_and_skips_dry_runs(self):
        self.write_run(report(), run="120000Z-a.running", ended=False)
        self.write_run(report(), run="120000Z-a.killed", ended=False, age=shipper.SETTLE_SECONDS + 60)
        self.write_run(report(dry_run=True), run="120000Z-a.dryrun")
        ledger = shipper.Ledger(self.db)
        self.cycle(ledger)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(
            self.statuses(ledger),
            {f"{HOST}/{DAY}/120000Z-a.killed": "uploaded", f"{HOST}/{DAY}/120000Z-a.dryrun": "skipped_dry_run"},
        )

    def test_half_written_report_waits_then_is_marked_corrupt(self):
        self.write_run('{"phases": ', run="120000Z-a.partial")
        self.write_run('{"phases": ', run="120000Z-a.broken", age=shipper.BROKEN_AFTER_SECONDS + 1)
        ledger = shipper.Ledger(self.db)
        self.cycle(ledger)
        self.assertEqual(self.statuses(ledger), {f"{HOST}/{DAY}/120000Z-a.broken": "corrupt"})

    def test_ignores_symlinks_and_old_days(self):
        outside = self.write_run(report(), root=self.tmp / "elsewhere")
        (self.store / "bh-glx-120-a07u02").symlink_to(outside.parent.parent)
        linked = self.write_run(report(), run="120000Z-a.linked")
        (linked / "diag_report.json").unlink()
        (linked / "diag_report.json").symlink_to(outside / "diag_report.json")
        old = self.store / HOST / "2000-01-01" / RUN
        old.mkdir(parents=True)
        (old / "diag_report.json").write_text(json.dumps(report()))
        ledger = shipper.Ledger(self.db)
        self.cycle(ledger)
        self.assertEqual(self.sent, [])
        self.assertEqual(ledger.keys(), set())

    def test_unreadable_store_fails_the_cycle(self):
        self.write_run(report())
        ledger = shipper.Ledger(self.db)
        with mock.patch.object(shipper, "STORE", self.tmp / "not-mounted"):
            self.assertFalse(self.cycle(ledger))
        self.assertEqual(self.sent, [])
        self.assertTrue(self.cycle(ledger))  # mounted again
        self.assertEqual(len(self.sent), 1)

    def test_failed_upload_is_retried_and_missing_key_queues(self):
        self.write_run(report())
        ledger = shipper.Ledger(self.db)

        def fail(_paths):
            raise OSError("connection reset")

        self.assertFalse(self.cycle(ledger, send=fail))
        self.assertEqual(ledger.keys(), set())
        self.key.unlink()
        self.assertFalse(self.cycle(ledger))
        self.assertEqual(ledger.keys(), set())
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
