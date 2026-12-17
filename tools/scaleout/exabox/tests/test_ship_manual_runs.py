#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ship_manual_runs: finished manual runs become discarded health-check CSVs, sent once."""

from __future__ import annotations

import csv
import errno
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

    def test_configure_needs_every_infra_setting(self):
        env = {"DIAG_LOG_STORE": "/runs", "STATE_DIR": "/st", "SFTP_KEY_FILE": "/k", "SFTP_HOST": "h", "SFTP_USER": "u"}
        for name in env:
            with self.assertRaises(SystemExit) as caught:
                shipper.configure({k: v for k, v in env.items() if k != name})
            self.assertIn(name, str(caught.exception))
        with mock.patch.multiple(shipper, STORE=None, STATE_DB=None, KNOWN_HOSTS=None, KEY_FILE=None):
            shipper.configure({**env, "LOOKBACK_DAYS": "3"})
            self.assertEqual(
                (shipper.STORE, shipper.STATE_DB, shipper.KNOWN_HOSTS),
                (Path("/runs"), Path("/st/shipped.db"), Path("/st/known_hosts")),
            )
            self.assertEqual(shipper.LOOKBACK_DAYS, 3)
        shipper.LOOKBACK_DAYS = 7  # configure() sets module state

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

    def test_follows_no_symlinks_and_skips_old_days(self):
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
        # the symlinked host dir and old day are never scanned; the symlinked report is recorded, not followed
        self.assertEqual(self.statuses(ledger), {f"{HOST}/{DAY}/120000Z-a.linked": "corrupt"})

    def test_unshippable_reports_are_recorded_not_skipped_forever(self):
        fifo = self.write_run(report(), run="120000Z-a.fifo")
        (fifo / "diag_report.json").unlink()
        os.mkfifo(fifo / "diag_report.json")  # would block a plain open() forever
        self.write_run(report(phases={"x": {"checks": [{"details": "y" * 200}]}}), run="120000Z-a.huge")
        ledger = shipper.Ledger(self.db)
        with mock.patch.object(shipper, "MAX_REPORT_BYTES", 150):
            self.assertTrue(self.cycle(ledger))
        self.assertEqual(self.sent, [])
        self.assertEqual(set(self.statuses(ledger).values()), {"corrupt"})
        self.assertEqual(len(ledger.keys()), 2)

    def test_deeply_nested_report_is_corrupt_and_the_rest_still_ship(self):
        self.write_run("[" * 1_000_000, run="110000Z-a.deep", age=shipper.BROKEN_AFTER_SECONDS + 1)  # RecursionError
        self.write_run(report())
        ledger = shipper.Ledger(self.db)
        self.assertTrue(self.cycle(ledger))
        self.assertEqual(
            self.statuses(ledger), {f"{HOST}/{DAY}/110000Z-a.deep": "corrupt", f"{HOST}/{DAY}/{RUN}": "uploaded"}
        )

    def test_unreadable_console_log_falls_back_on_report_age(self):
        d = self.write_run(report(), ended=False, age=shipper.SETTLE_SECONDS + 60)
        (d / "console.log").chmod(0)
        self.addCleanup((d / "console.log").chmod, 0o644)
        self.assertTrue(self.cycle(shipper.Ledger(self.db)))
        self.assertEqual(len(self.sent), 1)

    def test_unreadable_store_fails_the_cycle(self):
        self.write_run(report())
        ledger = shipper.Ledger(self.db)
        with mock.patch.object(shipper, "STORE", self.tmp / "not-mounted"):
            self.assertFalse(self.cycle(ledger))
        self.assertEqual(self.sent, [])
        self.assertTrue(self.cycle(ledger))  # mounted again
        self.assertEqual(len(self.sent), 1)

    def test_report_io_error_fails_the_cycle_but_ships_the_rest(self):
        bad = self.write_run(report(), run="110000Z-a.stale")  # sorts first
        self.write_run(report(), run="120000Z-a.fine")
        real_open = os.open

        def flaky_open(path, *args, **kwargs):
            if str(path) == str(bad / "diag_report.json"):
                raise OSError(errno.ESTALE, "Stale file handle")
            return real_open(path, *args, **kwargs)

        ledger = shipper.Ledger(self.db)
        with mock.patch.object(shipper.os, "open", flaky_open):
            self.assertFalse(self.cycle(ledger))
        self.assertEqual(ledger.keys(), {f"{HOST}/{DAY}/120000Z-a.fine"})
        self.assertTrue(self.cycle(ledger))  # readable again: shipped, cycle succeeds
        self.assertEqual(len(self.sent), 2)

    def test_permission_denied_is_counted_not_failed(self):
        self.write_run(report())
        other = self.store / "bh-glx-120-a01u02"  # sorts before HOST
        other.mkdir()
        other.chmod(0)
        self.addCleanup(other.chmod, 0o755)
        if os.access(other, os.R_OK):
            self.skipTest("running as root: permissions are not enforced")
        ledger = shipper.Ledger(self.db)
        self.assertTrue(self.cycle(ledger))  # one user's chmod must not freeze last_success
        self.assertEqual(ledger.keys(), {f"{HOST}/{DAY}/{RUN}"})
        self.assertEqual(shipper.UNREADABLE._value.get(), 1)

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
