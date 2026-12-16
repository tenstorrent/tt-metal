#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the files built from a telemetry recording: the change log
and its splits, the state at the start and the end, the gaps, and a summary
per phase."""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag import telemetry_files  # noqa: E402

T = 1_763_470_000_000.0


def leaf(name: str, value, path: str, last_changed_ms: float, kind: str = "double", unit: str = "") -> dict:
    return {
        "type": kind,
        "value": value,
        "unit": unit,
        "unit_full": unit,
        "last_changed_ms": last_changed_ms,
        "labels": {},
        "path": path,
        "name": name,
    }


def temp(chip: int, value: float, t: float) -> dict:
    return leaf("tt_asic_temperature_celsius", value, f"h1/tray1/chip{chip}/tt_asic_temperature_celsius", t, unit="C")


def resets(value: int, t: float) -> dict:
    return leaf("tt_reset_count", value, "h1/telemetry/tt_reset_count", t, "uint")


def restarts(value: int, t: float) -> dict:
    return leaf("tt_child_collector_restart_count", value, "h1/telemetry/tt_child_collector_restart_count", t, "uint")


def interval_s(value: int) -> dict:
    return leaf(
        "tt_telemetry_collection_interval_seconds",
        value,
        "h1/telemetry/tt_telemetry_collection_interval_seconds",
        T - 9e5,
        "uint",
    )


def ipmi() -> dict:
    return leaf("tt_ipmi_service_healthy", True, "h1/tt_ipmi_service_healthy", T - 9e5, "bool")


def message(kind: str, recv_ms: float, *leaves: dict) -> dict:
    return {"recv_ms": recv_ms, "type": kind, "data": list(leaves)}


def poll(recv_ms: float, cycle_ms: float, series: int) -> dict:
    return {
        "recv_ms": recv_ms,
        "type": "_poll",
        "ms": 5.0,
        "bytes": 100 * series,
        "series": series,
        "cycle_ms": cycle_ms,
    }


def marker(t_ms: float, kind: str, name: str, edge: str, **details) -> dict:
    return {"t_ms": t_ms, "kind": kind, "name": name, "edge": edge, **details}


def write_raw(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def read_csv(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def make_recording(root: Path) -> None:
    """Two sources around one reset from T+2000 to T+3000.

    deployed: 5 s interval; its polls fail after its first update, and the next
    one that answers brings one value changed and chip 1 gone. fast: 100 ms
    interval under the 0.9.0 name; silent on the chips from T+1950 to T+3400,
    its reset and child restart counts rising during the silence.
    """
    chips = (temp(0, 40.0, T - 1000), temp(1, 41.0, T - 1000))
    write_raw(
        root / "raw" / "deployed.prom.jsonl.gz",
        [
            message("initial", T + 10, interval_s(5), resets(0, T - 9e5), *chips, ipmi()),
            poll(T + 10, T - 1000, 5),
            message("update", T + 1500, temp(0, 42.0, T + 1490)),
            poll(T + 1500, T + 1490, 5),
            {"recv_ms": T + 4000, "type": "_disconnected", "reason": "HTTP 503: busy"},
            message("initial", T + 5010, interval_s(5), resets(1, T + 3100), temp(0, 43.0, T + 4900), ipmi()),
            poll(T + 5010, T + 4900, 4),
        ],
    )
    interval_ms = leaf(
        "tt_telemetry_collection_interval_milliseconds",
        100,
        "h1/telemetry/tt_telemetry_collection_interval_milliseconds",
        T,
        "uint",
    )
    fast = [message("initial", T + 20, interval_ms, resets(0, T - 9e5), restarts(0, T - 9e5), temp(0, 40.0, T - 500))]
    t = T + 100
    value = 40.0
    while t < T + 6000:
        if not (T + 1950 < t < T + 3400):
            value += 0.25
            fast.append(message("update", t + 5, temp(0, value, t)))
        if t == T + 3100:
            fast.append(message("update", t + 5, resets(1, t), restarts(1, t)))
        fast.append(poll(t + 5, t, 4))
        t += 100
    write_raw(root / "raw" / "fast.prom.jsonl.gz", fast)
    markers = [
        marker(T + 1, "run", "recording", "start"),
        marker(T + 1000, "phase", "reset_loop", "start"),
        marker(T + 2000, "reset", "reset_1_r", "start", phase="reset_loop", flag="-r"),
        marker(T + 3000, "reset", "reset_1_r", "end", phase="reset_loop", flag="-r", rc=0),
        marker(T + 3500, "phase", "reset_loop", "end", status="PASS"),
        marker(T + 3600, "phase", "tests", "start"),
        marker(T + 5800, "phase", "tests", "end", status="PASS"),
        marker(T + 6000, "run", "recording", "end"),
    ]
    (root / "markers.jsonl").write_text("".join(json.dumps(m) + "\n" for m in markers))
    recording = {
        "started_ms": T,
        "ended_ms": T + 6000,
        "sources": {
            "deployed": {"address": "localhost:18080", "interval_ms": 5000.0},
            "fast": {"address": "localhost:18095", "interval_ms": 100.0},
        },
    }
    (root / "recording.json").write_text(json.dumps(recording))


class BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_recording(self.root)
        self.manifest = telemetry_files.build(self.root)

    def test_changes_hold_every_value_in_arrival_order(self) -> None:
        rows = read_csv(self.root / "changes.csv.gz")
        self.assertEqual(list(rows[0]), list(telemetry_files.CHANGE_COLUMNS))
        recv = [float(r["recv_ms"]) for r in rows]
        self.assertEqual(recv, sorted(recv))
        deployed = [(r["kind"], r["metric"], r["chip"], r["value"]) for r in rows if r["source"] == "deployed"]
        self.assertIn(("update", "tt_asic_temperature_celsius", "0", "42.0"), deployed)
        # After the outage: what changed, what went away, and nothing that stayed the same.
        self.assertIn(("resync", "tt_asic_temperature_celsius", "0", "43.0"), deployed)
        self.assertIn(("resync", "tt_reset_count", "", "1"), deployed)
        self.assertIn(("removed", "tt_asic_temperature_celsius", "1", ""), deployed)
        self.assertEqual([k for k, m, _c, _v in deployed if m == "tt_ipmi_service_healthy"], ["initial"])
        self.assertIn(("initial", "tt_ipmi_service_healthy", "", "true"), deployed)
        self.assertEqual(self.manifest["changes"], len(rows))

    def test_rows_split_by_metric_and_by_chip(self) -> None:
        temps = read_csv(self.root / "by_metric" / "tt_asic_temperature_celsius.csv.gz")
        self.assertTrue(temps and all(r["path"].endswith("tt_asic_temperature_celsius") for r in temps))
        chip0 = read_csv(self.root / "by_chip" / "tray1_chip0.csv.gz")
        self.assertEqual({r["metric"] for r in chip0}, {"tt_asic_temperature_celsius"})
        host = read_csv(self.root / "by_chip" / "host.csv.gz")
        self.assertIn("tt_reset_count", {r["metric"] for r in host})
        self.assertEqual(self.manifest["chips"], 2)

    def test_initial_and_final_state(self) -> None:
        with gzip.open(self.root / "initial_state.json.gz", "rt") as f:
            initial = json.load(f)
        with gzip.open(self.root / "final_state.json.gz", "rt") as f:
            final = json.load(f)
        chip1 = "h1/tray1/chip1/tt_asic_temperature_celsius"
        self.assertEqual(initial["deployed"]["series"][chip1]["value"], 41.0)
        self.assertNotIn(chip1, final["deployed"]["series"])
        self.assertEqual(final["fast"]["series"]["h1/telemetry/tt_reset_count"]["value"], 1)

    def test_gaps_name_the_outage_and_the_reset_silence(self) -> None:
        gaps = json.loads((self.root / "gaps.json").read_text())
        outage = gaps["sources"]["deployed"]["disconnects"]
        self.assertEqual(len(outage), 1)
        self.assertEqual(outage[0]["duration_ms"], 1010.0)
        self.assertEqual(outage[0]["reason"], "HTTP 503: busy")
        self.assertEqual(gaps["sources"]["fast"]["interval_ms"], 100.0)
        # The only stretch without a change is the first part of the silence:
        # the reset count arrives in the middle of it. Polls are not changes.
        stalls = gaps["sources"]["fast"]["stalls"]
        self.assertEqual(stalls, [{"start_ms": T + 1905, "end_ms": T + 3105, "duration_ms": 1200.0}])
        (reset,) = gaps["resets"]
        self.assertEqual((reset["name"], reset["phase"], reset["duration_ms"]), ("reset_1_r", "reset_loop", 1000.0))
        fast = reset["sources"]["fast"]
        self.assertEqual(fast["last_chip_reading_before_ms"], T + 1905)
        self.assertEqual(fast["first_chip_reading_after_ms"], T + 3405)
        self.assertEqual(fast["chip_gap_ms"], 1500.0)
        self.assertEqual(fast["chip_readings_during"], 0)
        self.assertEqual((fast["reset_count_before"], fast["reset_count_after"]), (0, 1))
        self.assertEqual((fast["restart_count_before"], fast["restart_count_after"]), (0, 1))

    def test_phase_summaries_include_the_value_at_the_start(self) -> None:
        summary = json.loads((self.root / "phases" / "01_reset_loop" / "summary.json").read_text())
        self.assertEqual((summary["phase"], summary["status"], summary["duration_s"]), ("reset_loop", "PASS", 2.5))
        self.assertEqual(
            [(m["name"], m["edge"]) for m in summary["markers"]], [("reset_1_r", "start"), ("reset_1_r", "end")]
        )
        t = summary["sources"]["fast"]["tt_asic_temperature_celsius"]
        # 42.25 when the phase starts, ten changes up to 44.75 before the
        # silence and one, 45.0, after it.
        self.assertEqual(t["changes"], 11)
        self.assertEqual(t["series_changed"], 1)
        self.assertEqual((t["min"], t["max"]), (42.25, 45.0))
        self.assertTrue((self.root / "phases" / "02_tests" / "summary.json").is_file())

    def test_a_phase_the_run_never_ended_lasts_to_the_end_of_the_capture(self) -> None:
        # Killed during the tests phase: neither it nor the recording has an end marker.
        markers = telemetry_files.read_markers(self.root / "markers.jsonl")
        kept = [m for m in markers if not (m["edge"] == "end" and m["name"] in ("tests", "recording"))]
        (self.root / "markers.jsonl").write_text("".join(json.dumps(m) + "\n" for m in kept))
        telemetry_files.build(self.root)
        summary = json.loads((self.root / "phases" / "02_tests" / "summary.json").read_text())
        # fast's last poll arrives at T+5905, after 24 temperature changes since the phase began.
        self.assertEqual((summary["status"], summary["end_ms"]), ("", T + 5905))
        self.assertEqual(summary["sources"]["fast"]["tt_asic_temperature_celsius"]["changes"], 24)

    def test_manifest_and_readme_describe_the_files(self) -> None:
        manifest = json.loads((self.root / "MANIFEST.json").read_text())
        paths = {f["path"]: f for f in manifest["files"]}
        for name in (
            "changes.csv.gz",
            "gaps.json",
            "README.md",
            "initial_state.json.gz",
            "final_state.json.gz",
            "markers.jsonl",
            "raw/deployed.prom.jsonl.gz",
            "phases/01_reset_loop/summary.json",
        ):
            self.assertIn(name, paths)
        self.assertEqual(paths["changes.csv.gz"]["rows"], manifest["changes"])
        self.assertEqual([p["phase"] for p in manifest["phases"]], ["reset_loop", "tests"])
        self.assertEqual(manifest["sources"]["deployed"]["disconnects"], 1)
        readme = (self.root / "README.md").read_text()
        for name in ("changes.csv.gz", "gaps.json", "by_metric", "by_chip", "lease.jsonl", "recording.json"):
            self.assertIn(name, readme)

    def test_a_recording_cut_off_mid_line_still_builds(self) -> None:
        raw = self.root / "raw" / "fast.prom.jsonl.gz"
        with gzip.open(raw, "rt") as f:
            text = f.read()
        with gzip.open(raw, "wt") as f:
            f.write(text[: len(text) - 40])
        manifest = telemetry_files.build(self.root)
        self.assertGreater(manifest["changes"], 0)
        gaps = json.loads((self.root / "gaps.json").read_text())
        self.assertEqual(gaps["sources"]["fast"]["unparsed_lines"], 1)

    def test_a_recording_killed_mid_run_keeps_what_was_flushed(self) -> None:
        # A killed run leaves the gzip stream as of the recorder's last flush, without its end.
        raw = self.root / "raw" / "fast.prom.jsonl.gz"
        with gzip.open(raw, "rt") as f:
            kept = f.readlines()[:30]
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as f:
            f.write("".join(kept).encode())
            f.flush()
            raw.write_bytes(buf.getvalue())
        cut = telemetry_files.build(self.root)
        gaps = json.loads((self.root / "gaps.json").read_text())
        self.assertTrue(gaps["sources"]["fast"]["truncated"])
        self.assertEqual((cut["sources"]["fast"]["truncated"], cut["sources"]["deployed"]["truncated"]), (True, False))
        self.assertLess(cut["changes"], self.manifest["changes"])
        # Nothing before the cut is lost: the same lines in a whole stream give the same rows.
        write_raw(raw, [json.loads(line) for line in kept])
        whole = telemetry_files.build(self.root)
        self.assertFalse(whole["sources"]["fast"]["truncated"])
        self.assertEqual(cut["changes"], whole["changes"])

    def test_cli_rebuilds_from_the_directory(self) -> None:
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(telemetry_files.main([str(self.root)]), 0)
        self.assertEqual(json.loads(out.getvalue())["changes"], self.manifest["changes"])


class PhaseSpanTest(unittest.TestCase):
    def test_a_phase_without_an_end_ends_where_the_next_one_starts(self) -> None:
        spans = telemetry_files.phase_spans(
            [
                marker(T, "phase", "a", "start"),
                marker(T + 10, "phase", "b", "start"),
                marker(T + 20, "phase", "b", "end", status="PASS"),
            ]
        )
        self.assertEqual([(s.name, s.end_ms, s.status) for s in spans], [("a", T + 10, ""), ("b", T + 20, "PASS")])


if __name__ == "__main__":
    unittest.main()
