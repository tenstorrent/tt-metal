#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the telemetry recorder: the poller against a fake /metrics,
the markers, the source specs, and the recording as part of a run, where it is
on from the command line and off for a programmatic run_diag()."""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import tempfile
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

import diag_runner  # noqa: E402
from diag import telemetry_files, telemetry_lease, telemetry_record  # noqa: E402
from diag.model import PASS, SKIP, WARN, Phase  # noqa: E402
from diag.telemetry_record import Source, resolve_sources  # noqa: E402
from telemetry_fakes import CLOCK, INFO, TEMP, FakeProm, FakeRate, body, free_port, raw_records, wait_for  # noqa: E402


def data_records(path: Path) -> list[dict]:
    return [r for r in raw_records(path) if r["type"] != "_poll"]


class _Recording(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "telemetry"
        self.addCleanup(telemetry_record.stop)
        for cm in (redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)

    def start(self, port: int, name: str = "fast"):
        return telemetry_record.start(self.out, [Source(name, "127.0.0.1", port)])

    def check(self, summary: dict) -> tuple[str, str]:
        phase = Phase(name="telemetry_recording", gates=False)
        telemetry_record.add_source_checks(phase, summary)
        return phase.checks[0].status, phase.checks[0].details


class PollTest(_Recording):
    def test_first_poll_is_the_dump_and_later_ones_what_changed_stamped_with_the_cycle(self) -> None:
        with FakeProm(lambda n: body(1000 + 50 * n, temp=41.5 if n < 2 else 42.0, resets=int(n >= 3))) as fake:
            self.start(fake.port)
            self.assertTrue(wait_for(lambda: fake.requests >= 5))
            summary = telemetry_record.stop()

        self.assertEqual(set(fake.paths), {"/metrics"})
        records = raw_records(self.out / "raw" / "fast.prom.jsonl.gz")
        data = [r for r in records if r["type"] != "_poll"]
        polls = [r for r in records if r["type"] == "_poll"]
        self.assertEqual(data[0]["type"], "initial")
        initial = {leaf["path"]: leaf for leaf in data[0]["data"]}
        self.assertEqual(initial[TEMP]["value"], 41.5)
        self.assertEqual(initial[TEMP]["unit"], "C")
        self.assertEqual(initial[TEMP]["labels"], {"hostname": "h", "tray": "1", "chip": "0", "unit": "C"})
        self.assertEqual(initial[INFO]["value"], "0.7.6")
        self.assertEqual({leaf["last_changed_ms"] for leaf in data[0]["data"]}, {1000.0})
        self.assertEqual([(leaf["path"], leaf["value"]) for leaf in data[1]["data"]], [(CLOCK, 1050)])
        self.assertEqual({leaf["path"]: leaf["value"] for leaf in data[2]["data"]}, {CLOCK: 1100, TEMP: 42.0})
        self.assertEqual({leaf["last_changed_ms"] for leaf in data[2]["data"]}, {1100.0})
        self.assertEqual(len(polls), summary["sources"]["fast"]["polls_ok"])
        self.assertEqual(polls[0]["series"], 6)
        self.assertEqual(polls[2]["cycle_ms"], 1100.0)

        fast = summary["sources"]["fast"]
        self.assertEqual(fast["raw_file"], "raw/fast.prom.jsonl.gz")
        self.assertEqual(fast["interval_ms"], 50.0)
        self.assertEqual(fast["cycles"], fast["polls_ok"] - 1)
        self.assertEqual(fast["cycles_between_polls"], 0)
        self.assertEqual(fast["counters_first"], {"h/telemetry/tt_reset_count": 0})
        self.assertEqual(fast["counters_last"], {"h/telemetry/tt_reset_count": 1})
        self.assertEqual(fast["connects"], 1)
        self.assertEqual(summary["leases"], {})
        status, details = self.check(summary)
        self.assertEqual(status, PASS)
        self.assertIn("polls of /metrics", details)
        self.assertIn("tt_reset_count 0->1", details)

    def test_series_that_go_and_come_back_are_removals_then_new(self) -> None:
        def render(n: int) -> bytes:
            return body(
                1000 + 50 * n,
                chip=n not in (2, 3),
                version="0.7.7" if n >= 3 else "0.7.6",
                temp=40.0 if n >= 4 else 41.5,
            )

        with FakeProm(render) as fake:
            self.start(fake.port)
            self.assertTrue(wait_for(lambda: fake.requests >= 6))
            telemetry_record.stop()

        data = data_records(self.out / "raw" / "fast.prom.jsonl.gz")
        # Poll 2 loses the chip, 3 changes the version, 4 brings the chip back.
        self.assertEqual(
            [r["type"] for r in data[:7]], ["initial", "update", "update", "removals", "update", "new", "update"]
        )
        removals = next(r for r in data if r["type"] == "removals")
        self.assertEqual(removals["data"], {"paths": [TEMP]})
        info = next(leaf for r in data if r["type"] == "update" for leaf in r["data"] if leaf["path"] == INFO)
        self.assertEqual(info["value"], "0.7.7")
        new = next(r for r in data if r["type"] == "new")
        self.assertEqual(
            [(leaf["path"], leaf["value"], leaf["last_changed_ms"]) for leaf in new["data"]], [(TEMP, 40.0, 1200.0)]
        )

        telemetry_files.build(self.out)
        with gzip.open(self.out / "changes.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["path"] == TEMP]
        self.assertEqual([r["kind"] for r in rows], ["initial", "removed", "new"])
        self.assertEqual(
            [(r["tray"], r["chip"], r["metric"]) for r in rows[:1]], [("1", "0", "tt_asic_temperature_celsius")]
        )
        self.assertEqual(float(rows[-1]["t_ms"]), 1200.0)
        manifest = json.loads((self.out / "MANIFEST.json").read_text())
        self.assertEqual(manifest["sources"]["fast"]["series_at_end"], 6)
        self.assertEqual(manifest["chips"], 1)

    def test_a_failed_poll_is_an_outage_and_the_next_one_writes_the_state_whole(self) -> None:
        with mock.patch.object(telemetry_record, "BACKOFF_S", (0.05,)), FakeProm(
            lambda n: body(1000 + 50 * n), status=lambda n: 503 if n == 2 else 200
        ) as fake:
            self.start(fake.port)
            # A sixth request means the fifth answer has been written.
            self.assertTrue(wait_for(lambda: fake.requests >= 6))
            summary = telemetry_record.stop()

        types = [r["type"] for r in data_records(self.out / "raw" / "fast.prom.jsonl.gz")]
        self.assertEqual(types[:5], ["initial", "update", "_disconnected", "initial", "update"])
        fast = summary["sources"]["fast"]
        self.assertEqual(fast["failed_polls"], 1)
        self.assertEqual([d["reason"] for d in fast["disconnects"]], ["HTTP 503: busy"])
        status, details = self.check(summary)
        self.assertEqual(status, WARN)
        self.assertIn("1 failed polls", details)
        self.assertIn("1 outages", details)

        telemetry_files.build(self.out)
        gaps = json.loads((self.out / "gaps.json").read_text())["sources"]["fast"]
        self.assertEqual(len(gaps["disconnects"]), 1)
        self.assertIn("end_ms", gaps["disconnects"][0])

    def test_a_collector_that_is_not_there_is_skipped(self) -> None:
        port = free_port()
        with mock.patch.object(telemetry_record, "BACKOFF_S", (0.05,)):
            t0 = time.monotonic()
            self.start(port)
            self.assertLess(time.monotonic() - t0, telemetry_record.READY_TIMEOUT_S / 2)
            time.sleep(0.2)
            summary = telemetry_record.stop()
        fast = summary["sources"]["fast"]
        self.assertEqual(fast["polls_ok"], 0)
        self.assertGreater(fast["polls"], 1)
        status, details = self.check(summary)
        self.assertEqual(status, SKIP)
        self.assertIn(f"127.0.0.1:{port}: no collector answered", details)

    def test_stalls_are_counted_but_do_not_warn(self) -> None:
        # The collector's cycles stop for 400 ms, over 3 intervals of 50 ms, between polls 3 and 4.
        with FakeProm(lambda n: body(1000 + 50 * n + (400 if n >= 4 else 0))) as fake:
            self.start(fake.port)
            self.assertTrue(wait_for(lambda: fake.requests >= 6))
            summary = telemetry_record.stop()
        self.assertEqual(summary["sources"]["fast"]["stalls"], 1)
        status, details = self.check(summary)
        self.assertEqual(status, PASS)
        self.assertIn("1 stalls", details)

    def test_polls_land_once_per_cycle(self) -> None:
        interval = 50

        def render(_n: int) -> bytes:
            now_ms = time.time() * 1000
            return body(int(now_ms // interval * interval), interval_ms=interval)

        with FakeProm(render) as fake:
            self.start(fake.port)
            time.sleep(1.5)
            summary = telemetry_record.stop()
        fast = summary["sources"]["fast"]
        cycles = 1500 / interval
        # Generous bounds: this runs on shared machines.
        self.assertGreater(fast["cycles"], 0.6 * cycles)
        self.assertLess(fast["polls_ok"], 1.6 * cycles)
        self.assertLessEqual(fast["cycles_between_polls"], 0.15 * cycles)

    def test_stop_returns_promptly_between_polls(self) -> None:
        with FakeProm(lambda n: body(int(time.time() * 1000), interval_ms=5000)) as fake:
            self.start(fake.port)
            t0 = time.monotonic()
            summary = telemetry_record.stop()
            self.assertLess(time.monotonic() - t0, 2.0)
        self.assertFalse(summary["sources"]["fast"]["still_running"])

    def test_a_second_recording_in_the_same_directory_replaces_the_first(self) -> None:
        with FakeProm(lambda n: body(1000 + 50 * n)) as fake:
            self.start(fake.port, name="first")
            self.assertTrue(wait_for(lambda: fake.requests >= 2))
            telemetry_record.stop()
            telemetry_files.build(self.out)
            (self.out / "lease.jsonl").write_text("{}\n")
            seen = fake.requests
            self.start(fake.port, name="second")
            self.assertTrue(wait_for(lambda: fake.requests >= seen + 2))
            telemetry_record.stop()

        self.assertEqual([p.name for p in (self.out / "raw").iterdir()], ["second.prom.jsonl.gz"])
        markers = [json.loads(line) for line in (self.out / "markers.jsonl").read_text().splitlines()]
        self.assertEqual([(m["name"], m["edge"]) for m in markers], [("recording", "start"), ("recording", "end")])
        self.assertEqual(list(json.loads((self.out / "recording.json").read_text())["sources"]), ["second"])
        for stale in ("lease.jsonl", "MANIFEST.json", "changes.csv.gz"):
            self.assertFalse((self.out / stale).exists(), stale)


class MarkerTest(_Recording):
    def test_markers_carry_the_phase_they_fall_in(self) -> None:
        telemetry_record.start(self.out, [])
        telemetry_record.mark("phase", "tests", edge="start")
        telemetry_record.mark("test", "eth_link_up", edge="start", filter="*LinkUp")
        telemetry_record.mark("test", "eth_link_up", edge="end", status="PASS", rc=0)
        telemetry_record.mark("phase", "tests", edge="end", status="PASS")
        telemetry_record.mark("reset", "reset_1_r", edge="start", flag="-r")
        telemetry_record.stop()

        markers = [json.loads(line) for line in (self.out / "markers.jsonl").read_text().splitlines()]
        self.assertEqual(
            [(m["kind"], m["name"], m.get("edge"), m.get("phase")) for m in markers],
            [
                ("run", "recording", "start", None),
                ("phase", "tests", "start", None),
                ("test", "eth_link_up", "start", "tests"),
                ("test", "eth_link_up", "end", "tests"),
                ("phase", "tests", "end", None),
                ("reset", "reset_1_r", "start", None),
                ("run", "recording", "end", None),
            ],
        )
        self.assertEqual(markers[2]["filter"], "*LinkUp")
        self.assertEqual(markers[3]["rc"], 0)
        times = [m["t_ms"] for m in markers]
        self.assertEqual(times, sorted(times))

    def test_mark_without_a_recording_does_nothing(self) -> None:
        self.assertIsNone(telemetry_record.active())
        telemetry_record.mark("phase", "tests", edge="start")
        self.assertIsNone(telemetry_record.stop())
        self.assertFalse(self.out.exists())


class ParseTest(unittest.TestCase):
    def test_source_specs(self) -> None:
        self.assertEqual(Source.parse("fast=localhost:18095"), Source("fast", "localhost", 18095))
        for bad in ("localhost:18095", "fast=localhost", "fast=:18095", "fast=localhost:port", "a/b=localhost:1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Source.parse(bad)

    def test_sources_default_to_the_deployed_collector_and_must_be_unique(self) -> None:
        self.assertEqual(resolve_sources(None), [Source("deployed", "localhost", 18080)])
        self.assertEqual(resolve_sources([]), [Source("deployed", "localhost", 18080)])
        self.assertEqual([s.name for s in resolve_sources(["x=h:1", "y=h:2"])], ["x", "y"])
        with self.assertRaisesRegex(ValueError, "unique: a"):
            resolve_sources(["a=h:1", "a=h:2"])


class RunDiagTest(_Recording):
    def run_diag(self, **kwargs) -> tuple[int, dict]:
        snapshot = self.out.parent / "snapshot.json"
        snapshot.write_text("{}")
        with (
            mock.patch.object(telemetry_record, "BACKOFF_S", (0.05,)),
            mock.patch.object(telemetry_lease, "SETTLE_S", 0.0),
            mock.patch.object(diag_runner, "validate_snapshot", return_value=None),
        ):
            return diag_runner.run_diag(
                "daily",
                dry_run=True,
                skip_reset=True,
                skip_tests=True,
                skip_triage=True,
                skip_qsfp_tests=True,
                skip_sys_triage=True,
                input_snapshot=snapshot,
                output=self.out.parent / "diag_report.json",
                **kwargs,
            )

    def test_the_run_records_every_phase_and_the_recording_does_not_gate(self) -> None:
        gone = free_port()
        with FakeRate() as fake:
            rc, report = self.run_diag(
                record_telemetry=True,
                telemetry_sources=[f"fast=127.0.0.1:{fake.port}", f"gone=127.0.0.1:{gone}"],
            )
            self.assertEqual(fake.leases, {})

        phase = report["phases"]["telemetry_recording"]
        self.assertFalse(phase["gates"])
        self.assertEqual(phase["status"], PASS)
        self.assertEqual(
            [(c["name"], c["status"]) for c in phase["checks"]],
            [
                ("telemetry_fast", PASS),
                ("telemetry_gone", SKIP),
                ("telemetry_lease_fast", PASS),
                ("telemetry_lease_gone", SKIP),
            ],
        )
        self.assertEqual(phase["checks"][2]["data"]["interval_ms"], telemetry_lease.DEFAULT_MS)
        unrecorded_rc, unrecorded = self.run_diag()
        self.assertEqual(report["overall_status"], unrecorded["overall_status"])
        self.assertEqual(rc, unrecorded_rc)

        markers = [json.loads(line) for line in (self.out / "markers.jsonl").read_text().splitlines()]
        phases = [(m["name"], m["edge"]) for m in markers if m["kind"] == "phase"]
        expected = [p for p in report["phases"] if p != "telemetry_recording"]
        self.assertEqual(expected[0], "snapshot")
        self.assertEqual(expected[-1], "erisc_debug")
        self.assertEqual(phases, [(p, e) for p in expected for e in ("start", "end")])
        self.assertTrue((self.out / "raw" / "fast.prom.jsonl.gz").is_file())
        self.assertTrue((self.out / "recording.json").is_file())
        # Only the recording is kept; the files to read are built on demand.
        self.assertFalse((self.out / "changes.csv.gz").exists())

    def test_a_run_that_raises_still_stops_its_recording(self) -> None:
        begin = diag_runner._begin

        def interrupted(name: str) -> float:
            if name == "tests":
                raise KeyboardInterrupt
            return begin(name)

        with FakeRate() as fake, mock.patch.object(diag_runner, "_begin", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.run_diag(record_telemetry=True, telemetry_sources=[f"fast=127.0.0.1:{fake.port}"])
            self.assertIsNone(telemetry_record.active())
            self.assertEqual(fake.leases, {})
        markers = [json.loads(line) for line in (self.out / "markers.jsonl").read_text().splitlines()]
        self.assertEqual([markers[-1][k] for k in ("kind", "name", "edge")], ["run", "recording", "end"])
        self.assertTrue((self.out / "recording.json").is_file())

    def test_a_programmatic_run_records_only_when_asked(self) -> None:
        _rc, report = self.run_diag()
        self.assertNotIn("telemetry_recording", report["phases"])
        self.assertEqual(list(report["phases"])[-1], "erisc_debug")
        self.assertFalse(self.out.exists())


class CliTest(unittest.TestCase):
    def main_kwargs(self, *argv: str) -> dict:
        with mock.patch.object(sys, "argv", ["diag_runner.py", "--tier", "daily", *argv]), mock.patch.object(
            diag_runner, "run_diag", return_value=(0, {})
        ) as run_diag:
            self.assertEqual(diag_runner.main(), 0)
        return run_diag.call_args.kwargs

    def test_the_cli_records_with_a_lease_unless_told_not_to(self) -> None:
        kwargs = self.main_kwargs()
        self.assertTrue(kwargs["record_telemetry"])
        self.assertIsNone(kwargs["telemetry_sources"])
        self.assertEqual(kwargs["telemetry_lease_ms"], telemetry_lease.DEFAULT_MS)

        kwargs = self.main_kwargs(
            "--no-telemetry-record", "--telemetry-lease", "0", "--telemetry-source", "deployed=localhost:8080"
        )
        self.assertFalse(kwargs["record_telemetry"])
        self.assertEqual(kwargs["telemetry_sources"], ["deployed=localhost:8080"])
        self.assertEqual(kwargs["telemetry_lease_ms"], 0)

    def test_bad_values_are_refused_before_anything_runs(self) -> None:
        parser = diag_runner.build_diag_arg_parser()
        for argv in (["--telemetry-lease", "10"], ["--telemetry-lease", "fast"], ["--telemetry-source", "localhost:1"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["--tier", "daily", *argv])


if __name__ == "__main__":
    unittest.main()
