# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Recording of tt-telemetry for the length of a run.

Each source is a tt-telemetry collector. One thread per source polls its
Prometheus endpoint, ``/metrics``, once per collection cycle and keeps what
changed (see ``telemetry_prom``) in ``raw/<source>.prom.jsonl.gz``: ``initial``,
then ``update``, ``new`` and ``removals``, each stamped with the time it
arrived. ``mark()`` writes the phase, reset and test boundaries to
``markers.jsonl``, which is what lets the readings be read against what the run
was doing at the time. ``telemetry_files`` turns a recording into the files a
person reads.

Recording never reaches the verdict. A collector that cannot be reached, or
polls that fail, cost only their own data, and the run's non-gating
``telemetry_recording`` phase says so.
"""
from __future__ import annotations

import copy
import gzip
import http.client
import json
import re
import shutil
import socket
import statistics
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Sequence

from . import telemetry_lease, telemetry_prom
from .common import log
from .model import PASS, SKIP, WARN, Check, Phase

# The collector every exabox host runs. Its port depends on the deployment, so
# the fleet launcher names it with --telemetry-source.
DEFAULT_SOURCES = ("deployed=localhost:18080",)
# A poll that has not finished in this long has failed.
POLL_TIMEOUT_S = 10.0
# How often to poll a collector that has not said what its interval is.
DEFAULT_POLL_MS = 1000.0
# How long start() waits for each source's first poll, so that the run's first
# phase is recorded from its start.
READY_TIMEOUT_S = 15.0
BACKOFF_S = (1.0, 2.0, 5.0, 10.0)
# A gzip member is only readable up to its last flush, so this bounds what a
# killed run loses.
FLUSH_EVERY_S = 2.0
# A gap between collector cycles longer than this many collection intervals is a stall.
STALL_INTERVALS = 3

_SOURCE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# Leaves the recorder follows while it records, for its own summary.
_COUNTERS = ("tt_reset_count", "tt_child_collector_restart_count")
# 0.9.0 names it ..._milliseconds; other builds call it ..._ms.
_INTERVAL_MS = ("tt_telemetry_collection_interval_milliseconds", "tt_telemetry_collection_interval_ms")
_INTERVAL_S = "tt_telemetry_collection_interval_seconds"
# When the collector last finished a collection cycle, in ms since the epoch.
_LAST_UPDATE = "tt_last_update_timestamp"


def now_ms() -> float:
    return round(time.time() * 1000.0, 1)


@dataclass(frozen=True)
class Source:
    name: str
    host: str
    port: int

    @classmethod
    def parse(cls, spec: str) -> Source:
        name, sep, addr = spec.strip().partition("=")
        host, colon, port = addr.rpartition(":")
        if not (sep and colon and host and port.isdigit() and _SOURCE_NAME_RE.match(name)):
            raise ValueError(f"telemetry source {spec!r} is not NAME=HOST:PORT (NAME: letters, digits, _ and -)")
        return cls(name=name, host=host, port=int(port))

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    def __str__(self) -> str:
        return f"{self.name}={self.address}"


def _pct(ordered: list, p: float) -> float | None:
    return ordered[min(len(ordered) - 1, int(p / 100.0 * len(ordered)))] if ordered else None


def resolve_sources(specs: Sequence[str] | None) -> list[Source]:
    """``specs``, else the deployed collector."""
    sources = [Source.parse(s) for s in specs or DEFAULT_SOURCES]
    names = [s.name for s in sources]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"telemetry source names must be unique: {', '.join(dupes)}")
    return sources


@dataclass
class PollStats:
    polls: int = 0
    failed_polls: int = 0
    connects: int = 0
    messages: dict = field(default_factory=dict)
    readings: int = 0
    unparsed: int = 0
    bytes_received: int = 0
    first_message_ms: float | None = None
    last_message_ms: float | None = None
    max_message_gap_ms: float = 0.0
    stalls: int = 0
    # What the collector says its interval is: some builds publish only seconds.
    reported_interval_ms: float | None = None
    reported_interval_s: float | None = None
    disconnects: list = field(default_factory=list)
    last_error: str = ""
    failed: str = ""
    counters_first: dict = field(default_factory=dict)
    counters_last: dict = field(default_factory=dict)
    cpu_s: float = 0.0
    # Polls that found the same collection cycle as the poll before.
    polls_without_cycle: int = 0
    request_ms: list = field(default_factory=list)
    cycle_gaps_ms: list = field(default_factory=list)

    @property
    def interval_ms(self) -> float | None:
        if self.reported_interval_ms:
            return self.reported_interval_ms
        return self.reported_interval_s * 1000.0 if self.reported_interval_s else None

    def summary(self) -> dict:
        # Copies: a poller that outlived stop()'s join may still be adding to them.
        out = {
            f.name: copy.copy(getattr(self, f.name))
            for f in fields(self)
            if f.name not in ("request_ms", "cycle_gaps_ms")
        }
        requests, gaps = sorted(self.request_ms), sorted(self.cycle_gaps_ms)
        typical = statistics.median(gaps) if gaps else None
        out.update(
            interval_ms=self.interval_ms,
            polls_ok=len(requests),
            request_ms={
                "p50": _pct(requests, 50),
                "p99": _pct(requests, 99),
                "max": requests[-1] if requests else None,
            },
            cycles=len(gaps),
            cycle_gap_ms={"p50": typical, "p99": _pct(gaps, 99), "max": gaps[-1] if gaps else None},
            # Cycles that began and ended between two polls, judged by how many typical gaps fit in
            # each gap; a gap long enough to be a stall is the collector's, not the poller's.
            cycles_between_polls=sum(max(0, round(g / typical) - 1) for g in gaps if g <= STALL_INTERVALS * typical)
            if typical
            else 0,
        )
        return out


class _Poller(threading.Thread):
    """Polls one source's ``/metrics`` for the length of the recording, once per
    collection cycle: half a cycle after the collector says its last cycle ended,
    so that each poll lands between two cycles despite jitter on either side."""

    def __init__(self, source: Source, raw_path: Path, halt: threading.Event) -> None:
        super().__init__(name=f"telemetry-{source.name}", daemon=True)
        self.source = source
        self.raw_path = raw_path
        self.stats = PollStats()
        # Set after the first poll, whether it worked or not.
        self.settled = threading.Event()
        self._halt = halt
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._out = None
        self._last_flush = 0.0
        self._differ = telemetry_prom.Differ()
        # Whether the file holds the collector's current state: false until the first poll that
        # works, and again after one that fails, so that the next one writes it whole.
        self._synced = False
        self._cycle_ms: float | None = None
        self._idle_polls = 0

    def run(self) -> None:
        failures = 0
        try:
            with gzip.open(self.raw_path, "wb", compresslevel=6) as out:
                self._out = out
                while not self._halt.is_set():
                    if self._poll():
                        failures = 0
                        delay = self._next_poll_s()
                    else:
                        delay = BACKOFF_S[min(failures, len(BACKOFF_S) - 1)]
                        failures += 1
                    self.settled.set()
                    self._halt.wait(max(delay, 0.001))
        except Exception as e:  # a full disk, say: this source stops, the run does not
            self.stats.failed = repr(e)
            log(f"telemetry {self.source}: recording stopped: {e!r}")
        finally:
            self._close()
            self.stats.cpu_s = round(time.thread_time(), 3)
            self.settled.set()

    def interrupt(self) -> None:
        """Unblock a request in progress, so the thread sees the halt at once."""
        with self._lock:
            sock = self._conn.sock if self._conn is not None else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _next_poll_s(self) -> float:
        period_s = (self.stats.interval_ms or DEFAULT_POLL_MS) / 1000.0
        if self._cycle_ms is None:
            return period_s
        if self._idle_polls == 0:
            target = self._cycle_ms / 1000.0 + 1.5 * period_s
            return min(max(target - time.time(), 0.0), 2 * period_s)
        # The cycle due has not ended: look again soon, then once a period until one does.
        return period_s / 2 if self._idle_polls == 1 else period_s

    def _get(self) -> bytes:
        while True:
            with self._lock:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.source.host, self.source.port, timeout=POLL_TIMEOUT_S)
                conn = self._conn
            fresh = conn.sock is None
            self.stats.connects += fresh
            try:
                conn.request("GET", "/metrics")
                resp = conn.getresponse()
                body = resp.read()
            except (OSError, http.client.HTTPException):
                self._close()
                # A kept-alive connection the collector had closed gets one more try on a new one.
                if fresh or self._halt.is_set():
                    raise
                continue
            if resp.status != 200:
                raise http.client.HTTPException(f"HTTP {resp.status}: {body[:300].decode(errors='replace').strip()}")
            return body

    def _close(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def _poll(self) -> bool:
        st = self.stats
        st.polls += 1
        start = time.perf_counter()
        try:
            body = self._get()
        except (OSError, http.client.HTTPException) as e:
            if self._halt.is_set():
                return False
            st.failed_polls += 1
            st.last_error = str(e) if type(e) is http.client.HTTPException else repr(e)
            if self._synced:
                self._synced = False
                self._differ.reset()
                t = now_ms()
                st.disconnects.append({"t_ms": t, "reason": st.last_error})
                self._write({"recv_ms": t, "type": "_disconnected", "reason": st.last_error})
                log(f"telemetry {self.source}: poll failed ({st.last_error}); retrying")
            return False
        recv = now_ms()
        took_ms = round((time.perf_counter() - start) * 1000.0, 2)
        st.request_ms.append(took_ms)
        st.bytes_received += len(body)
        diff = self._differ.diff(body)
        st.unparsed += diff.unparsed

        cycle = self._follow(diff.new + diff.changed)
        if cycle is not None and (self._cycle_ms is None or cycle > self._cycle_ms):
            if self._cycle_ms is not None:
                gap = cycle - self._cycle_ms
                st.cycle_gaps_ms.append(gap)
                if st.interval_ms and gap > STALL_INTERVALS * st.interval_ms:
                    st.stalls += 1
            self._cycle_ms = cycle
            self._idle_polls = 0
            t_ms = cycle
        else:
            st.polls_without_cycle += 1
            self._idle_polls += 1
            t_ms = recv

        def leaves(pairs):
            return [
                {
                    "path": s.path,
                    "name": s.name,
                    "value": v,
                    "type": s.kind,
                    "unit": s.unit,
                    "labels": s.labels,
                    "last_changed_ms": t_ms,
                }
                for s, v in pairs
            ]

        if diff.first:
            self._write_data(recv, "initial", leaves(diff.new))
            self._synced = True
        else:
            if diff.new:
                self._write_data(recv, "new", leaves(diff.new))
            if diff.changed:
                self._write_data(recv, "update", leaves(diff.changed))
            if diff.removed:
                self._write_data(recv, "removals", {"paths": diff.removed})
        self._write(
            {
                "recv_ms": recv,
                "type": "_poll",
                "ms": took_ms,
                "bytes": len(body),
                "series": diff.samples,
                "changes": len(diff.new) + len(diff.changed) + len(diff.removed),
                "cycle_ms": self._cycle_ms,
            }
        )
        if st.last_message_ms is not None:
            st.max_message_gap_ms = max(st.max_message_gap_ms, recv - st.last_message_ms)
        else:
            st.first_message_ms = recv
        st.last_message_ms = recv
        return True

    def _follow(self, pairs: list) -> float | None:
        """Notes what the recorder follows among the values that changed; returns the
        collector's last cycle end when that was one of them."""
        st = self.stats
        cycle = None
        for series, value in pairs:
            name = series.name
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if name == _LAST_UPDATE:
                cycle = float(value)
            elif name in _COUNTERS:
                st.counters_first.setdefault(series.path, value)
                st.counters_last[series.path] = value
            elif name in _INTERVAL_MS and value > 0:
                st.reported_interval_ms = float(value)
            elif name == _INTERVAL_S and value > 0:
                st.reported_interval_s = float(value)
        return cycle

    def _write_data(self, recv: float, kind: str, data) -> None:
        self._write({"recv_ms": recv, "type": kind, "data": data})
        self.stats.messages[kind] = self.stats.messages.get(kind, 0) + 1
        if isinstance(data, list):
            self.stats.readings += len(data)

    def _write(self, record: dict) -> None:
        self._out.write(json.dumps(record, separators=(",", ":")).encode() + b"\n")
        now = time.monotonic()
        if now - self._last_flush >= FLUSH_EVERY_S:
            self._out.flush()
            self._last_flush = now


class Recorder:
    """Records every source into ``out_dir`` until stop(). With ``lease_ms`` every
    source collects that often until stop() (see telemetry_lease)."""

    def __init__(self, out_dir: Path, sources: Sequence[Source], lease_ms: int | None = None) -> None:
        self.out_dir = out_dir
        self.sources = list(sources)
        self.lease_ms = lease_ms
        self._leases: list[telemetry_lease.Lease] = []
        self.started_ms: float | None = None
        self.marker_error = ""
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._phase = ""
        self._markers = None
        self._pollers: list[_Poller] = []

    def start(self) -> None:
        # One directory holds one recording: what an earlier run left in it would mix with this one.
        if (self.out_dir / "markers.jsonl").exists():
            shutil.rmtree(self.out_dir)
        raw_dir = self.out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        self._markers = (self.out_dir / "markers.jsonl").open("w", buffering=1)
        self.started_ms = now_ms()
        if self.lease_ms:
            self._lease()
        for source in self.sources:
            poller = _Poller(source, raw_dir / f"{source.name}.prom.jsonl.gz", self._halt)
            poller.start()
            self._pollers.append(poller)
        deadline = time.monotonic() + READY_TIMEOUT_S
        for poller in self._pollers:
            poller.settled.wait(max(0.0, deadline - time.monotonic()))
        for poller in self._pollers:
            st = poller.stats
            log(
                f"telemetry {poller.source}: "
                + ("polling /metrics" if st.first_message_ms else f"no answer yet ({st.last_error or 'no reply'})")
            )
        self.mark("run", "recording", edge="start", sources=[str(s) for s in self.sources])

    def _lease(self) -> None:
        for source in self.sources:
            lease = telemetry_lease.Lease(
                source.name, source.host, source.port, self.lease_ms, self._halt, self.out_dir / "lease.jsonl"
            )
            if lease.begin():
                log(f"telemetry {source}: leased {self.lease_ms} ms (lease {lease.lease_id})")
            else:
                log(f"telemetry {source}: no {self.lease_ms} ms lease ({lease.stats.last_error})")
            lease.start()
            self._leases.append(lease)
        if any(lease.lease_id is not None for lease in self._leases):
            time.sleep(telemetry_lease.SETTLE_S)

    def mark(self, kind: str, name: str, edge: str | None = None, **details) -> None:
        with self._lock:
            if self._markers is None:
                return
            if kind == "phase" and edge == "start":
                self._phase = name
            record = {"t_ms": now_ms(), "kind": kind, "name": name}
            if edge:
                record["edge"] = edge
            if kind != "phase" and self._phase:
                record["phase"] = self._phase
            record.update(details)
            if kind == "phase" and edge == "end":
                self._phase = ""
            try:
                self._markers.write(json.dumps(record, default=str) + "\n")
            except (OSError, ValueError) as e:
                self.marker_error = repr(e)

    def stop(self, join_timeout_s: float = 10.0) -> dict:
        """Stop every poller and lease and write ``recording.json``. Returns its contents."""
        self.mark("run", "recording", edge="end")
        self._halt.set()
        for poller in self._pollers:
            poller.interrupt()
        for poller in self._pollers:
            poller.join(join_timeout_s)
        for lease in self._leases:
            lease.join(join_timeout_s)
            lease.end()
        try:
            if self._markers is not None:
                self._markers.close()
        except OSError as e:
            self.marker_error = self.marker_error or repr(e)
        summary = {
            "started_ms": self.started_ms,
            "ended_ms": now_ms(),
            "marker_error": self.marker_error,
            "sources": {
                p.source.name: {
                    "address": p.source.address,
                    "raw_file": str(p.raw_path.relative_to(self.out_dir)),
                    "raw_bytes": p.raw_path.stat().st_size if p.raw_path.exists() else 0,
                    "still_running": p.is_alive(),
                    **p.stats.summary(),
                }
                for p in self._pollers
            },
            "leases": {lease.source_name: lease.summary() for lease in self._leases},
        }
        try:
            (self.out_dir / "recording.json").write_text(json.dumps(summary, indent=2))
        except OSError as e:
            summary["summary_error"] = repr(e)
        return summary


_active: Recorder | None = None


def start(out_dir: Path, sources: Sequence[Source], lease_ms: int | None = None) -> Recorder:
    global _active
    recorder = Recorder(out_dir, sources, lease_ms)
    try:
        recorder.start()
    except BaseException:
        # A lease taken before the failure would otherwise be renewed for the rest of the run.
        recorder.stop()
        raise
    _active = recorder
    return recorder


def active() -> Recorder | None:
    return _active


def mark(kind: str, name: str, edge: str | None = None, **details) -> None:
    """Note a boundary in the recording. Does nothing when nothing is recording."""
    recorder = _active
    if recorder is not None:
        recorder.mark(kind, name, edge, **details)


def stop() -> dict | None:
    global _active
    recorder, _active = _active, None
    return recorder.stop() if recorder is not None else None


def add_source_checks(phase: Phase, summary: dict) -> None:
    """One check per source: SKIP for one that never answered, WARN for one whose
    polls failed or whose recording stopped, else PASS. Stalls are counted in
    ``details`` but never WARN: at a 100 ms lease the collector's own CPU limit
    makes a few in every run."""
    for name, s in summary["sources"].items():
        check_name = f"telemetry_{name}"
        if not s["polls_ok"]:
            phase.add(
                Check(
                    name=check_name,
                    status=SKIP,
                    details=f"{s['address']}: no collector answered ({s['failed'] or s['last_error'] or 'no reply'})",
                    data=s,
                    ip="other",
                )
            )
            continue
        req = s["request_ms"]
        interval = f"{s['interval_ms']:.0f} ms" if s["interval_ms"] else "unknown"
        parts = [
            f"{s['address']}: {s['polls_ok']} polls of /metrics (p50 {req['p50']:.0f} ms, p99 {req['p99']:.0f} ms), "
            f"{s['cycles']} collector cycles seen, {s['cycles_between_polls']} between polls, "
            f"{s['readings']} readings, interval {interval}"
        ]
        if s["stalls"]:
            parts.append(f"{s['stalls']} stalls")
        for path, last in s["counters_last"].items():
            first = s["counters_first"].get(path, last)
            parts.append(f"{path.rsplit('/', 1)[-1]} {first:g}->{last:g}")
        problems = []
        if s["failed_polls"]:
            problems.append(f"{s['failed_polls']} failed polls")
        if s["disconnects"]:
            problems.append(f"{len(s['disconnects'])} outages")
        if s["failed"]:
            problems.append(f"recording stopped: {s['failed']}")
        phase.add(
            Check(
                name=check_name,
                status=WARN if problems else PASS,
                details=", ".join(parts + problems),
                data=s,
                ip="other",
            )
        )
