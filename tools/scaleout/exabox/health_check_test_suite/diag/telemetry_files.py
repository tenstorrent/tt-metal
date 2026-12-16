# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Turns a telemetry recording into the files a person reads.

The input is what the recorder wrote: raw/<source>.prom.jsonl.gz,
markers.jsonl and recording.json. The output goes next to it; README_TEXT
below describes every file. A run records only the input, so build the files
where they are wanted, from health_check_test_suite/:

    python3 -m diag.telemetry_files <output-dir>/telemetry
"""
from __future__ import annotations

import bisect
import csv
import gzip
import heapq
import json
import math
import re
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .telemetry_record import STALL_INTERVALS

SCHEMA_VERSION = 1
_TRAY_RE = re.compile(r"^tray(\d+)$")
_CHIP_RE = re.compile(r"^chip(\d+)$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]")
_RESTARTS = "tt_child_collector_restart_count"
# Gone in tt-telemetry 0.9.0, where a reset shows only as a restart of the child.
_RESETS = "tt_reset_count"
_INTERVAL_MS = ("tt_telemetry_collection_interval_milliseconds", "tt_telemetry_collection_interval_ms")

CHANGE_COLUMNS = ("recv_ms", "t_ms", "source", "kind", "host", "tray", "chip", "metric", "value", "unit", "path")
BY_METRIC_COLUMNS = ("recv_ms", "t_ms", "source", "kind", "host", "tray", "chip", "value", "unit", "path")
BY_CHIP_COLUMNS = ("recv_ms", "t_ms", "source", "kind", "metric", "value", "unit", "path")

README_TEXT = """\
# Telemetry recorded during this health check

What changed in the tt-telemetry readings while the health check ran, with
markers for what the run was doing. Times are milliseconds since the Unix
epoch, UTC. `MANIFEST.json` lists the sources, the phases and every file with
its size.

## Sources

A source is one tt-telemetry collector; `deployed` is the one every host runs.
For the run each source is leased a shorter collection interval (see
`lease.jsonl`) and its Prometheus endpoint, `/metrics`, is polled once per
collection cycle, half a cycle after the collector says the last one ended.
Each poll is compared with the one before it, so the recording holds what
changed. Prometheus text carries neither paths nor change times: each series'
path is rebuilt from its labels the way the collector lays paths out, and a
change is stamped with the end of the collector's latest cycle (its
`tt_last_update_timestamp`) in the poll that saw it. A cycle that both began
and ended between two polls is not seen, only its outcome.

## Files

- `raw/<source>.prom.jsonl.gz`: what the recorder kept, one JSON object per
  line: `recv_ms` (when the poll's reply arrived), `type` and `data`.
  `initial` holds every series as first seen; `update`, `new` and `removals`
  what changed since. Each poll adds a `_poll` line (`ms` the request took,
  `bytes`, `series`, `changes`, and `cycle_ms`, the collector's latest cycle
  end); a poll that failed adds a `_disconnected` line.
- `changes.csv.gz`: one row per value, in arrival order. Columns:
  - `recv_ms`: when the poll carrying it arrived.
  - `t_ms`: the end of the collector cycle that saw the value change.
  - `source`, `host`, `tray`, `chip` (empty for host-wide metrics), `metric`,
    `value`, `unit`, `path` (the collector's full name for the series).
  - `kind`: `initial` for the first poll, `update` for a change, `new` for a
    series that appeared, `removed` for one that went away, and `resync` for a
    value that differed in the first poll after a failed one.
- `by_metric/<metric>.csv.gz`: the rows of one metric, every chip.
- `by_chip/tray<T>_chip<C>.csv.gz`: the rows of one chip, every metric;
  `by_chip/host.csv.gz` holds the host-wide ones.
- `initial_state.json.gz` and `final_state.json.gz`: every series of every
  source as of its first poll and as of the end of the recording.
- `markers.jsonl`: what the run was doing, one JSON object per line: `kind`
  (`run`, `phase`, `reset`, `test` or `snapshot`), `name`, `edge` (`start`
  or `end`), `t_ms`, and for everything inside a phase, that `phase`.
- `gaps.json`: stretches without data. Per source: `disconnects` (polls
  failed), `stalls` (no change for over {stall} collection intervals),
  `collector_restarts` (the collector's own child restart counter rose) and
  `truncated` (the capture stops short, as a run killed while recording leaves
  it; everything before the cut is in the files). Per
  reset in `markers.jsonl`: for each source, the last chip reading before the
  reset began, the first after it ended, and the collector's reset and child
  restart counts either side.
- `phases/<NN>_<phase>/summary.json`: per source and metric, over that phase:
  how many changes, over how many series, and the minimum, maximum and mean of
  the values seen, the value each series had at the start of the phase
  included. Rows are placed in a phase by `recv_ms`. A phase the run never
  ended, as in a run killed during it, lasts until the next phase starts or the
  capture ends.
- `lease.jsonl`: every request for the shorter interval and the collector's
  reply.
- `recording.json`: the recorder's own account: per source, the polls, how
  long they took, the collector cycles they saw and an estimate of those that
  fell between two polls, bytes and the CPU its thread used; per lease, how
  long it was held and what the collector was left at.
"""


def _value_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


def _numeric(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


@dataclass
class Row:
    recv_ms: float
    t_ms: float
    source: str
    kind: str
    host: str
    tray: int | None
    chip: int | None
    metric: str
    value: object
    unit: str
    path: str

    @property
    def on_chip(self) -> bool:
        return self.tray is not None or self.chip is not None


def parse_path(path: str) -> tuple[str, int | None, int | None]:
    """``host/tray1/chip3/tt_asic_temperature_celsius`` -> (host, 1, 3)."""
    parts = path.split("/")
    tray = chip = None
    for part in parts[1:]:
        if tray is None and (m := _TRAY_RE.match(part)):
            tray = int(m.group(1))
        elif chip is None and (m := _CHIP_RE.match(part)):
            chip = int(m.group(1))
    return parts[0], tray, chip


@dataclass
class SourceTrack:
    """What one source's recording said, beyond the rows themselves."""

    name: str
    interval_ms: float | None = None
    first_dump_ms: float | None = None
    initial: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)
    message_times: list = field(default_factory=list)
    chip_message_times: list = field(default_factory=list)
    disconnects: list = field(default_factory=list)
    counter_changes: dict = field(default_factory=dict)
    unparsed: int = 0
    truncated: bool = False


def _lines(raw_path: Path, track: SourceTrack) -> Iterator[str]:
    """The lines of a raw capture, as far as it reads. A run killed while recording
    never writes the end of the gzip stream; the recorder's flushes leave
    everything before the cut readable."""
    with gzip.open(raw_path, "rt") as f:
        try:
            yield from f
        except (EOFError, zlib.error, gzip.BadGzipFile):
            track.truncated = True


def read_source(name: str, raw_path: Path, track: SourceTrack) -> Iterator[Row]:
    """The rows of one raw capture, in arrival order, filling in ``track``."""
    open_gap = None
    for line in _lines(raw_path, track):
        try:
            rec = json.loads(line)
        except ValueError:
            # The last line of a capture cut off by a killed run.
            track.unparsed += 1
            continue
        kind, recv = rec.get("type"), rec.get("recv_ms", 0.0)
        if kind == "_disconnected":
            open_gap = {"start_ms": recv, "reason": rec.get("reason", "")}
            continue
        if kind not in ("initial", "new", "update", "removals"):
            continue
        track.message_times.append(recv)
        if kind == "initial" and open_gap is not None:
            open_gap["end_ms"] = recv
            open_gap["duration_ms"] = round(recv - open_gap["start_ms"], 1)
            track.disconnects.append(open_gap)
            open_gap = None
        rows = list(_rows_of(name, kind, rec.get("data"), recv, track))
        if any(r.on_chip and r.kind != "removed" for r in rows):
            track.chip_message_times.append(recv)
        yield from rows
    if open_gap is not None:
        track.disconnects.append(open_gap)


def _rows_of(name: str, kind: str, data, recv: float, track: SourceTrack) -> Iterator[Row]:
    if kind == "removals":
        for path in data["paths"]:
            leaf = track.state.pop(path, None)
            if leaf is not None:
                yield _row(name, "removed", {**leaf, "value": None}, recv, t_ms=recv)
        return
    resync = kind == "initial" and track.first_dump_ms is not None
    if kind == "initial" and not resync:
        track.first_dump_ms = recv
    seen = set()
    for leaf in data:
        path = leaf["path"]
        seen.add(path)
        before = track.state.get(path)
        track.state[path] = leaf
        if kind == "initial" and not resync:
            track.initial[path] = leaf
        _follow(track, leaf, recv)
        if resync and before is not None and before.get("value") == leaf.get("value"):
            continue
        yield _row(name, "resync" if resync else kind, leaf, recv)
    if resync:
        for path in sorted(set(track.state) - seen):
            leaf = track.state.pop(path)
            yield _row(name, "removed", {**leaf, "value": None}, recv, t_ms=recv)


def _follow(track: SourceTrack, leaf: dict, recv: float) -> None:
    name, value = leaf.get("name"), leaf.get("value")
    if name in (_RESTARTS, _RESETS) and isinstance(value, (int, float)):
        changes = track.counter_changes.setdefault(name, [])
        if not changes or changes[-1][1] != value:
            changes.append((recv, value))
    elif name in _INTERVAL_MS and isinstance(value, (int, float)) and value > 0:
        track.interval_ms = float(value)
    elif name == "tt_telemetry_collection_interval_seconds" and isinstance(value, (int, float)) and value > 0:
        track.interval_ms = track.interval_ms or float(value) * 1000.0


def _row(source: str, kind: str, leaf: dict, recv: float, t_ms: float | None = None) -> Row:
    path = leaf.get("path", "")
    host, tray, chip = parse_path(path)
    return Row(
        recv_ms=recv,
        t_ms=t_ms if t_ms is not None else leaf.get("last_changed_ms") or recv,
        source=source,
        kind=kind,
        host=host,
        tray=tray,
        chip=chip,
        metric=leaf.get("name") or path.rsplit("/", 1)[-1],
        value=leaf.get("value"),
        unit=leaf.get("unit") or "",
        path=path,
    )


class _CsvSet:
    """Gzipped CSV files opened as their first row arrives."""

    def __init__(self, root: Path, columns: tuple[str, ...]) -> None:
        self.root = root
        self.columns = columns
        self.files: dict[str, tuple] = {}
        self.rows: dict[str, int] = {}

    def write(self, name: str, values: list) -> None:
        if name not in self.files:
            self.root.mkdir(parents=True, exist_ok=True)
            f = gzip.open(self.root / f"{name}.csv.gz", "wt", newline="", compresslevel=6)
            w = csv.writer(f)
            w.writerow(self.columns)
            self.files[name] = (f, w)
            self.rows[name] = 0
        self.files[name][1].writerow(values)
        self.rows[name] += 1

    def close(self) -> None:
        for f, _w in self.files.values():
            f.close()


@dataclass
class PhaseSpan:
    number: int
    name: str
    start_ms: float
    end_ms: float
    status: str = ""
    markers: list = field(default_factory=list)


def read_markers(path: Path) -> list[dict]:
    markers = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return markers
    for line in lines:
        try:
            markers.append(json.loads(line))
        except ValueError:
            continue
    return markers


def phase_spans(markers: list[dict]) -> list[PhaseSpan]:
    """The phases, numbered in the order they started. A phase without an end, as in
    a run killed during it, ends where the next one starts; the last such phase is
    left open (``end_ms`` infinite) for ``build`` to end with the capture."""
    spans: dict[str, PhaseSpan] = {}
    for m in markers:
        if m.get("kind") != "phase":
            continue
        name = m.get("name", "")
        if m.get("edge") == "start" and name not in spans:
            spans[name] = PhaseSpan(len(spans) + 1, name, m["t_ms"], math.inf)
        elif m.get("edge") == "end" and name in spans:
            spans[name].end_ms = m["t_ms"]
            spans[name].status = m.get("status", "")
    for m in markers:
        if m.get("kind") in ("reset", "test", "snapshot") and m.get("phase") in spans:
            spans[m["phase"]].markers.append({k: m[k] for k in ("kind", "name", "edge", "t_ms") if k in m})
    ordered = sorted(spans.values(), key=lambda s: s.number)
    for span, following in zip(ordered, ordered[1:]):
        if span.end_ms == math.inf:
            span.end_ms = following.start_ms
    return ordered


class _PhaseStats:
    """Per phase, source and metric: changes, series, min, max and mean."""

    def __init__(self, spans: list[PhaseSpan]) -> None:
        self.spans = spans
        self.stats: list[dict] = [{} for _ in spans]

    def _entry(self, i: int, source: str, metric: str) -> dict:
        return (
            self.stats[i]
            .setdefault(source, {})
            .setdefault(
                metric, {"changes": 0, "series": set(), "n": 0, "sum": 0.0, "min": None, "max": None, "values": set()}
            )
        )

    def _value(self, e: dict, value) -> None:
        x = _numeric(value)
        if x is None:
            if value is not None and len(e["values"]) < 50:
                e["values"].add(str(value))
            return
        e["n"] += 1
        e["sum"] += x
        e["min"] = x if e["min"] is None else min(e["min"], x)
        e["max"] = x if e["max"] is None else max(e["max"], x)

    def seed(self, i: int, current: dict) -> None:
        for (source, _path), (metric, value) in current.items():
            self._value(self._entry(i, source, metric), value)

    def add(self, i: int, row: Row) -> None:
        e = self._entry(i, row.source, row.metric)
        e["changes"] += 1
        e["series"].add(row.path)
        if row.kind != "removed":
            self._value(e, row.value)

    def summaries(self) -> list[dict]:
        out = []
        for span, per_source in zip(self.spans, self.stats):
            sources = {}
            for source, metrics in sorted(per_source.items()):
                sources[source] = {
                    metric: {
                        "changes": e["changes"],
                        "series_changed": len(e["series"]),
                        "min": e["min"],
                        "max": e["max"],
                        "mean": round(e["sum"] / e["n"], 6) if e["n"] else None,
                        **({"values": sorted(e["values"])} if e["values"] else {}),
                    }
                    for metric, e in sorted(metrics.items())
                }
            out.append(
                {
                    "number": span.number,
                    "phase": span.name,
                    "status": span.status,
                    "start_ms": span.start_ms,
                    "end_ms": span.end_ms,
                    "duration_s": round((span.end_ms - span.start_ms) / 1000.0, 3),
                    "markers": span.markers,
                    "sources": sources,
                }
            )
        return out


def _counter_at(changes: list[tuple[float, float]], t: float):
    """The counter's value as of ``t``, from its (recv_ms, value) changes."""
    i = bisect.bisect_right([c[0] for c in changes], t)
    return changes[i - 1][1] if i else None


def reset_gaps(markers: list[dict], tracks: dict[str, SourceTrack]) -> list[dict]:
    """Per reset: how long each source went without a chip reading around it."""
    starts: dict[tuple, dict] = {}
    resets = []
    for m in markers:
        if m.get("kind") != "reset":
            continue
        key = (m.get("phase"), m.get("name"))
        if m.get("edge") == "start":
            starts[key] = m
        elif m.get("edge") == "end" and key in starts:
            s = starts.pop(key)
            resets.append(
                {
                    "name": m["name"],
                    "phase": m.get("phase"),
                    "flag": m.get("flag"),
                    "rc": m.get("rc"),
                    "start_ms": s["t_ms"],
                    "end_ms": m["t_ms"],
                }
            )
    for r in resets:
        r["duration_ms"] = round(r["end_ms"] - r["start_ms"], 1)
        r["sources"] = {}
        for name, track in tracks.items():
            times = track.chip_message_times
            i = bisect.bisect_left(times, r["start_ms"])
            j = bisect.bisect_right(times, r["end_ms"])
            before = times[i - 1] if i else None
            after = times[j] if j < len(times) else None
            during = j - i
            resets_changes = track.counter_changes.get(_RESETS, [])
            restarts = track.counter_changes.get(_RESTARTS, [])
            # Counters are published on the cycle after they change: read them a little later.
            settle_ms = 3 * (track.interval_ms or 5000.0)
            r["sources"][name] = {
                "last_chip_reading_before_ms": before,
                "first_chip_reading_after_ms": after,
                "chip_readings_during": during,
                "chip_gap_ms": round(after - before, 1) if before is not None and after is not None else None,
                "reset_count_before": _counter_at(resets_changes, r["start_ms"]),
                "reset_count_after": _counter_at(resets_changes, r["end_ms"] + settle_ms),
                # The child is back once the chips are read again, which can be well after the reset.
                "restart_count_before": _counter_at(restarts, r["start_ms"]),
                "restart_count_after": _counter_at(restarts, (after if after is not None else r["end_ms"]) + settle_ms),
            }
    return resets


def _stalls(track: SourceTrack) -> list[dict]:
    if not track.interval_ms:
        return []
    limit = STALL_INTERVALS * track.interval_ms
    times = track.message_times
    return [
        {"start_ms": a, "end_ms": b, "duration_ms": round(b - a, 1)} for a, b in zip(times, times[1:]) if b - a > limit
    ]


def _restarts(track: SourceTrack) -> list[dict]:
    changes = track.counter_changes.get(_RESTARTS, [])
    return [{"recv_ms": b[0], "from": a[1], "to": b[1]} for a, b in zip(changes, changes[1:])]


def _write_json_gz(path: Path, data) -> None:
    with gzip.open(path, "wt", compresslevel=6) as f:
        json.dump(data, f, separators=(",", ":"))


def _state_json(track: SourceTrack, leaves: dict, as_of: float | None) -> dict:
    return {
        "as_of_ms": as_of,
        "series": {
            path: {k: leaf.get(k) for k in ("name", "value", "unit", "type", "labels", "last_changed_ms")}
            for path, leaf in sorted(leaves.items())
        },
    }


def build(out_dir: Path) -> dict:
    """Write every file the README describes from what is in ``out_dir``. Returns the manifest."""
    t0 = time.monotonic()
    recording = {}
    try:
        recording = json.loads((out_dir / "recording.json").read_text())
    except (OSError, ValueError):
        pass
    markers = read_markers(out_dir / "markers.jsonl")
    spans = phase_spans(markers)
    raw_files = sorted((out_dir / "raw").glob("*.prom.jsonl.gz"))
    names = [f.name.removesuffix(".prom.jsonl.gz") for f in raw_files]
    recorded = recording.get("sources", {})
    tracks = {n: SourceTrack(n, interval_ms=recorded.get(n, {}).get("interval_ms")) for n in names}
    streams = [read_source(n, f, tracks[n]) for n, f in zip(names, raw_files)]

    changes = _CsvSet(out_dir, CHANGE_COLUMNS)
    by_metric = _CsvSet(out_dir / "by_metric", BY_METRIC_COLUMNS)
    by_chip = _CsvSet(out_dir / "by_chip", BY_CHIP_COLUMNS)
    stats = _PhaseStats(spans)
    current: dict[tuple, tuple] = {}
    opened = 0
    active: int | None = None
    try:
        for row in heapq.merge(*streams, key=lambda r: r.recv_ms):
            while opened < len(spans) and spans[opened].start_ms <= row.recv_ms:
                stats.seed(opened, current)
                active = opened
                opened += 1
            if active is not None and row.recv_ms >= spans[active].end_ms:
                active = None
            tray = "" if row.tray is None else row.tray
            chip = "" if row.chip is None else row.chip
            value = _value_text(row.value)
            changes.write(
                "changes",
                [
                    row.recv_ms,
                    row.t_ms,
                    row.source,
                    row.kind,
                    row.host,
                    tray,
                    chip,
                    row.metric,
                    value,
                    row.unit,
                    row.path,
                ],
            )
            by_metric.write(
                _SAFE_NAME_RE.sub("_", row.metric),
                [row.recv_ms, row.t_ms, row.source, row.kind, row.host, tray, chip, value, row.unit, row.path],
            )
            by_chip.write(
                f"tray{row.tray}_chip{row.chip}" if row.on_chip else "host",
                [row.recv_ms, row.t_ms, row.source, row.kind, row.metric, value, row.unit, row.path],
            )
            if active is not None:
                stats.add(active, row)
            if row.kind == "removed":
                current.pop((row.source, row.path), None)
            else:
                current[(row.source, row.path)] = (row.metric, row.value)
        while opened < len(spans):
            stats.seed(opened, current)
            opened += 1
    finally:
        changes.close()
        by_metric.close()
        by_chip.close()
    capture_end = max(
        [m.get("t_ms", 0.0) for m in markers] + [t.message_times[-1] for t in tracks.values() if t.message_times],
        default=0.0,
    )
    for span in spans:
        if span.end_ms == math.inf:
            span.end_ms = capture_end

    for summary in stats.summaries():
        d = out_dir / "phases" / f"{summary['number']:02d}_{_SAFE_NAME_RE.sub('_', summary['phase'])}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(summary, indent=1))

    _write_json_gz(
        out_dir / "initial_state.json.gz",
        {n: _state_json(t, t.initial, t.first_dump_ms) for n, t in tracks.items()},
    )
    _write_json_gz(
        out_dir / "final_state.json.gz",
        {n: _state_json(t, t.state, t.message_times[-1] if t.message_times else None) for n, t in tracks.items()},
    )
    gaps = {
        "stall_intervals": STALL_INTERVALS,
        "sources": {
            n: {
                "interval_ms": t.interval_ms,
                "messages": len(t.message_times),
                "disconnects": t.disconnects,
                "stalls": _stalls(t),
                "collector_restarts": _restarts(t),
                "unparsed_lines": t.unparsed,
                "truncated": t.truncated,
            }
            for n, t in tracks.items()
        },
        "resets": reset_gaps(markers, tracks),
    }
    (out_dir / "gaps.json").write_text(json.dumps(gaps, indent=1))
    (out_dir / "README.md").write_text(README_TEXT.format(stall=STALL_INTERVALS))

    rows = {
        str((group.root / f"{name}.csv.gz").relative_to(out_dir)): n
        for group in (changes, by_metric, by_chip)
        for name, n in group.rows.items()
    }
    files = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            rel = str(p.relative_to(out_dir))
            entry = {"path": rel, "bytes": p.stat().st_size}
            if rel in rows:
                entry["rows"] = rows[rel]
            files.append(entry)
    times = [t for tr in tracks.values() for t in tr.message_times]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_s": round(time.monotonic() - t0, 3),
        "recording": {k: recording.get(k) for k in ("started_ms", "ended_ms")},
        "first_message_ms": min(times) if times else None,
        "last_message_ms": max(times) if times else None,
        "sources": {
            n: {
                "address": recorded.get(n, {}).get("address"),
                "interval_ms": t.interval_ms,
                "messages": len(t.message_times),
                "series_at_start": len(t.initial),
                "series_at_end": len(t.state),
                "disconnects": len(t.disconnects),
                "truncated": t.truncated,
            }
            for n, t in tracks.items()
        },
        "phases": [
            {"number": s.number, "phase": s.name, "status": s.status, "start_ms": s.start_ms, "end_ms": s.end_ms}
            for s in spans
        ],
        "changes": changes.rows.get("changes", 0),
        "metrics": len(by_metric.rows),
        "chips": len([n for n in by_chip.rows if n != "host"]),
        "bytes": sum(f["bytes"] for f in files),
        "files": files,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    manifest = build(Path(argv[0]))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
