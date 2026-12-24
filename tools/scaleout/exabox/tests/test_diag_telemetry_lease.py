#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the collection-rate lease the recording holds on a collector,
against a fake of tt-telemetry 0.9.0's /api/collection-rate."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
for _path in (SUITE_DIR, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from diag import telemetry_lease, telemetry_record  # noqa: E402
from diag.model import PASS, SKIP, WARN, Phase  # noqa: E402
from diag.telemetry_lease import Lease  # noqa: E402
from diag.telemetry_record import Source  # noqa: E402
from telemetry_fakes import API, FakeRate, free_port, wait_for  # noqa: E402


def lease_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(summary: dict) -> tuple[str, str]:
    phase = Phase(name="telemetry_recording", gates=False)
    telemetry_lease.add_check(phase, summary)
    (only,) = phase.checks
    return only.status, only.details


class _Quiet(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "telemetry"
        self.out.mkdir()
        self.addCleanup(telemetry_record.stop)
        for cm in (
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
            mock.patch.object(telemetry_lease, "RENEW_S", 0.05),
            mock.patch.object(telemetry_lease, "RETRY_S", 0.05),
        ):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)
        self.halt = threading.Event()
        self.addCleanup(self.halt.set)

    def lease(self, port: int, interval_ms: int = 100) -> Lease:
        return Lease("deployed", "127.0.0.1", port, interval_ms, self.halt, self.out / "lease.jsonl")

    def finish(self, lease: Lease) -> dict:
        self.halt.set()
        lease.join(5)
        lease.end()
        return {"leases": {"deployed": lease.summary()}}


class LeaseTest(_Quiet):
    def test_holds_the_lease_until_halted_then_ends_it(self) -> None:
        with FakeRate() as fake:
            lease = self.lease(fake.port)
            self.assertTrue(lease.begin())
            self.assertEqual(fake.effective_ms(), 100)
            lease.start()
            self.assertTrue(wait_for(lambda: lease.stats.renewed >= 3))
            summary = self.finish(lease)
            self.assertEqual(fake.leases, {})

        stats = summary["leases"]["deployed"]
        self.assertEqual((stats["granted"], stats["lost"], stats["failed"]), (1, 0, 0))
        self.assertTrue(stats["ended"])
        self.assertEqual(stats["configured_interval_ms"], 5000)
        self.assertEqual(stats["effective_seen"], [100])
        self.assertEqual(
            stats["left_at_end"], {"configured_interval_ms": 5000, "effective_interval_ms": 5000, "leases": 0}
        )
        ops = lease_log(self.out / "lease.jsonl")
        self.assertEqual(ops[0]["op"], "grant")
        self.assertEqual(ops[-1]["op"], "end")
        self.assertEqual({o["op"] for o in ops[1:-1]}, {"renew"})
        self.assertEqual({o["id"] for o in ops}, {1})
        self.assertEqual({o["status"] for o in ops}, {200})
        status, details = check(summary)
        self.assertEqual(status, PASS)
        self.assertIn("127.0.0.1", details)
        self.assertIn("left at 5000 ms with 0 leases", details)

    def test_a_lease_the_collector_lost_is_taken_again(self) -> None:
        with FakeRate() as fake:
            lease = self.lease(fake.port)
            lease.begin()
            lease.start()
            fake.restart()
            self.assertTrue(wait_for(lambda: lease.stats.granted == 2))
            self.assertEqual(fake.effective_ms(), 100)
            summary = self.finish(lease)
            self.assertEqual(fake.leases, {})

        stats = summary["leases"]["deployed"]
        self.assertEqual((stats["lost"], stats["granted"]), (1, 2))
        self.assertTrue(stats["ended"])
        self.assertEqual(stats["left_at_end"]["effective_interval_ms"], 5000)
        ops = [(o["op"], o["status"]) for o in lease_log(self.out / "lease.jsonl")]
        self.assertIn(("renew", 404), ops)
        self.assertEqual(ops[ops.index(("renew", 404)) + 1], ("grant", 200))
        status, details = check(summary)
        self.assertEqual(status, WARN)
        self.assertIn("lost 1x and taken again", details)

    def test_keeps_its_lease_through_requests_that_fail(self) -> None:
        with FakeRate() as fake:
            lease = self.lease(fake.port)
            lease.begin()
            fake.status = 503
            lease.start()
            self.assertTrue(wait_for(lambda: lease.stats.failed >= 2))
            fake.status = None
            self.assertTrue(wait_for(lambda: lease.stats.renewed >= 1))
            summary = self.finish(lease)

        stats = summary["leases"]["deployed"]
        self.assertEqual((stats["granted"], stats["lost"]), (1, 0))
        self.assertEqual(stats["last_error"], "busy")
        self.assertEqual({o["id"] for o in lease_log(self.out / "lease.jsonl")}, {1})
        self.assertEqual(check(summary)[0], WARN)

    def test_a_collector_without_the_api_is_asked_once_and_skipped(self) -> None:
        with FakeRate(api=False) as fake:
            lease = self.lease(fake.port)
            self.assertFalse(lease.begin())
            lease.start()
            lease.join(1)
            self.assertFalse(lease.is_alive())
            summary = self.finish(lease)
            self.assertEqual(fake.requests, [("POST", API)])

        stats = summary["leases"]["deployed"]
        self.assertTrue(stats["unsupported"])
        self.assertFalse(stats["ended"])
        status, details = check(summary)
        self.assertEqual(status, SKIP)
        self.assertIn("before 0.9.0", details)

    def test_an_interval_it_does_not_take_is_asked_once_and_warns(self) -> None:
        with FakeRate() as fake:
            lease = self.lease(fake.port, interval_ms=10)
            self.assertFalse(lease.begin())
            lease.start()
            lease.join(1)
            summary = self.finish(lease)
            self.assertEqual(fake.requests, [("POST", API)])

        self.assertFalse(lease.stats.unsupported)
        status, details = check(summary)
        self.assertEqual(status, WARN)
        self.assertIn("from 20 to 5000", details)

    def test_no_collector_is_skipped_and_asked_again_only_once_a_renewal_period(self) -> None:
        lease = self.lease(free_port())
        with mock.patch.object(telemetry_lease, "RENEW_S", 10.0):
            self.assertFalse(lease.begin())
            lease.start()
            time.sleep(0.5)
            summary = self.finish(lease)
        # One quick retry, in case the collector was starting; then one every RENEW_S.
        self.assertEqual([o["op"] for o in lease_log(self.out / "lease.jsonl")], ["grant", "grant"])
        self.assertFalse(summary["leases"]["deployed"]["answered"])
        self.assertEqual(check(summary)[0], SKIP)


class RecorderTest(_Quiet):
    def test_the_recording_collects_at_the_leased_interval_and_ends_the_lease(self) -> None:
        with FakeRate() as fake, mock.patch.object(telemetry_lease, "SETTLE_S", 0.0):
            telemetry_record.start(self.out, [Source("deployed", "127.0.0.1", fake.port)], lease_ms=100)
            # At the configured 5 s this would take 25 s.
            self.assertTrue(wait_for(lambda: fake.requests.count(("GET", "/metrics")) >= 6, timeout_s=3.0))
            summary = telemetry_record.stop()
            self.assertEqual(fake.leases, {})
            requests = list(fake.requests)

        self.assertEqual(requests[0], ("POST", API))
        self.assertEqual(requests[-1], ("DELETE", API))
        self.assertEqual(summary["sources"]["deployed"]["interval_ms"], 100.0)
        leased = summary["leases"]["deployed"]
        self.assertTrue(leased["ended"])
        self.assertEqual(leased["interval_ms"], 100)
        self.assertEqual(check(summary)[0], PASS)
        recording = json.loads((self.out / "recording.json").read_text())
        self.assertEqual(recording["leases"]["deployed"]["left_at_end"]["leases"], 0)
        self.assertEqual([o["op"] for o in lease_log(self.out / "lease.jsonl")][-1], "end")

    def test_a_start_that_fails_partway_ends_the_leases_it_took(self) -> None:
        no_thread = mock.patch.object(telemetry_record._Poller, "start", side_effect=RuntimeError("no thread"))
        with FakeRate() as fake, mock.patch.object(telemetry_lease, "SETTLE_S", 0.0), no_thread:
            with self.assertRaises(RuntimeError):
                telemetry_record.start(self.out, [Source("deployed", "127.0.0.1", fake.port)], lease_ms=100)
            self.assertIsNone(telemetry_record.active())
            self.assertEqual(fake.leases, {})
        ops = [o["op"] for o in lease_log(self.out / "lease.jsonl")]
        self.assertEqual((ops[0], ops[-1]), ("grant", "end"))

    def test_a_source_whose_name_cannot_be_looked_up_costs_only_its_own_recording(self) -> None:
        with FakeRate() as fake, mock.patch.object(telemetry_lease, "SETTLE_S", 0.0):
            telemetry_record.start(
                self.out, [Source("deployed", "127.0.0.1", fake.port), Source("bad", "foo..bar", 1)], lease_ms=100
            )
            self.assertTrue(wait_for(lambda: ("GET", "/metrics") in fake.requests))
            summary = telemetry_record.stop()
            self.assertEqual(fake.leases, {})

        self.assertTrue(summary["leases"]["deployed"]["ended"])
        self.assertEqual(summary["leases"]["bad"]["granted"], 0)
        self.assertTrue(summary["sources"]["bad"]["failed"])
        self.assertTrue(summary["sources"]["deployed"]["polls_ok"])

    def test_no_lease_unless_asked(self) -> None:
        with FakeRate() as fake:
            telemetry_record.start(self.out, [Source("deployed", "127.0.0.1", fake.port)])
            self.assertTrue(wait_for(lambda: ("GET", "/metrics") in fake.requests))
            summary = telemetry_record.stop()
            self.assertNotIn(API, {path for _, path in fake.requests})

        self.assertEqual(summary["leases"], {})
        phase = Phase(name="telemetry_recording", gates=False)
        telemetry_lease.add_check(phase, summary)
        self.assertEqual(phase.checks, [])


if __name__ == "__main__":
    unittest.main()
