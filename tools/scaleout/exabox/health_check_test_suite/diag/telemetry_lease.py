# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A faster collection interval on each recorded collector, for the length of a run.

tt-telemetry 0.9.0 and later lend a faster interval through
``/api/collection-rate``: a lease of an interval for a duration, after which the
collector goes back to its configured interval by itself. The recorder takes one
on each source before its first poll, renews it every ``RENEW_S`` for another
``DURATION_S`` and ends it when recording stops, so a run that dies leaves the
collector faster for at most ``DURATION_S``. A renewal the collector no longer
knows, as after a restart, is followed at once by a new lease. Every request and
its reply go to ``lease.jsonl``.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .common import log
from .model import PASS, SKIP, WARN, Check, Phase

# What a run leases unless told otherwise (--telemetry-lease).
DEFAULT_MS = 100
# The shortest interval tt-telemetry lends.
MIN_MS = 20
API = "/api/collection-rate"
DURATION_S = 60
RENEW_S = 20.0
# After a request that got no answer, while the lease still has most of its time.
RETRY_S = 2.0
TIMEOUT_S = 5.0
# The collector publishes its new interval at the end of its first cycle at it.
SETTLE_S = 0.5

_LOG_LOCK = threading.Lock()


def now_ms() -> float:
    return round(time.time() * 1000.0, 1)


@dataclass
class LeaseStats:
    interval_ms: int
    granted: int = 0
    renewed: int = 0
    # Renewals answered 404: the collector no longer held the lease.
    lost: int = 0
    failed: int = 0
    last_error: str = ""
    # Whether any request got an HTTP answer at all.
    answered: bool = False
    # No /api/collection-rate at all: a collector before 0.9.0.
    unsupported: bool = False
    # A request asking again would not change: no API, or an interval it does not take.
    gave_up: bool = False
    first_granted_ms: float | None = None
    ended_ms: float | None = None
    ended: bool = False
    configured_interval_ms: float | None = None
    effective_seen: list = field(default_factory=list)
    left_at_end: dict = field(default_factory=dict)


class Lease(threading.Thread):
    """Holds a lease of ``interval_ms`` on one collector from begin() to end()."""

    def __init__(
        self, name: str, host: str, port: int, interval_ms: int, halt: threading.Event, log_path: Path
    ) -> None:
        super().__init__(name=f"telemetry-lease-{name}", daemon=True)
        self.source_name = name
        self.host, self.port = host, port
        self.stats = LeaseStats(interval_ms=interval_ms)
        self.lease_id: int | None = None
        self._halt = halt
        self._log_path = log_path

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    def begin(self) -> bool:
        """Asks for the first lease; returns whether the collector gave it."""
        return self._grant()

    def run(self) -> None:
        delay = RENEW_S if self.lease_id is not None else RETRY_S
        while not self.stats.gave_up and not self._halt.wait(delay):
            renewed = self._renew()
            delay = RETRY_S if not renewed and self.lease_id is not None else RENEW_S

    def end(self) -> None:
        """Ends the lease and notes what the collector is left at."""
        status, reply = None, {}
        if self.lease_id is not None:
            status, reply, error = self._call("end", "DELETE", f"{API}?id={self.lease_id}")
            # 404: it had already gone, run out or with a restart.
            self.stats.ended = status in (200, 404)
            if self.stats.ended:
                self.lease_id = None
            else:
                self._failed(error)
        if self.stats.granted and status != 200:
            status, reply, _ = self._call("state", "GET", API)
        if status == 200:
            self.stats.left_at_end = {
                "configured_interval_ms": reply.get("configured_interval_ms"),
                "effective_interval_ms": reply.get("effective_interval_ms"),
                "leases": len(reply.get("leases") or []),
            }
        self.stats.ended_ms = now_ms()

    def summary(self) -> dict:
        s = self.stats
        held = None
        if s.first_granted_ms is not None and s.ended_ms is not None:
            held = round((s.ended_ms - s.first_granted_ms) / 1000.0, 1)
        return {"address": self.address, "held_s": held, **asdict(s)}

    def _grant(self) -> bool:
        status, reply, error = self._call(
            "grant", "POST", API, {"interval_ms": self.stats.interval_ms, "duration_s": DURATION_S}
        )
        if status == 200 and isinstance(reply.get("id"), int):
            self.lease_id = reply["id"]
            self.stats.granted += 1
            if self.stats.first_granted_ms is None:
                self.stats.first_granted_ms = now_ms()
            self._note(reply)
            return True
        self.stats.unsupported = status == 404
        self.stats.gave_up = status in (400, 404)
        self._failed(error)
        return False

    def _renew(self) -> bool:
        if self.lease_id is None:
            return self._grant()
        body = {"interval_ms": self.stats.interval_ms, "duration_s": DURATION_S, "id": self.lease_id}
        status, reply, error = self._call("renew", "POST", API, body)
        if status == 200:
            self.stats.renewed += 1
            self._note(reply)
            return True
        if status == 404:
            self.stats.lost += 1
            log(f"telemetry {self.source_name}={self.address}: lease {self.lease_id} is gone; asking for a new one")
            self.lease_id = None
            return self._grant()
        self._failed(error)
        return False

    def _note(self, reply: dict) -> None:
        self.stats.configured_interval_ms = reply.get("configured_interval_ms", self.stats.configured_interval_ms)
        effective = reply.get("effective_interval_ms")
        if effective is not None and effective not in self.stats.effective_seen:
            self.stats.effective_seen.append(effective)

    def _failed(self, error: str) -> None:
        self.stats.failed += 1
        self.stats.last_error = error

    def _call(self, op: str, method: str, target: str, body: dict | None = None) -> tuple[int | None, dict, str]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=TIMEOUT_S)
        start = time.perf_counter()
        status, reply, error = None, {}, ""
        try:
            data = None if body is None else json.dumps(body).encode()
            conn.request(method, target, body=data, headers={"Content-Type": "application/json"} if data else {})
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
            self.stats.answered = True
            try:
                parsed = json.loads(raw) if raw else {}
            except ValueError:
                parsed = {}
            reply = parsed if isinstance(parsed, dict) else {}
            if status != 200:
                error = str(reply.get("error") or raw[:200].decode(errors="replace").strip() or f"HTTP {status}")
        except (OSError, http.client.HTTPException, ValueError) as e:  # ValueError: a host IDNA cannot encode
            error = repr(e)
        finally:
            conn.close()
        record = {
            "t_ms": now_ms(),
            "source": self.source_name,
            "op": op,
            "status": status,
            "ms": round((time.perf_counter() - start) * 1000.0, 1),
            "id": reply.get("id", self.lease_id),
            "effective_interval_ms": reply.get("effective_interval_ms"),
            "leases": reply.get("leases"),
        }
        if error:
            record["error"] = error
        with _LOG_LOCK:
            try:
                with self._log_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError:
                pass
        return status, reply, error


def add_check(phase: Phase, summary: dict) -> None:
    """One check per leased source: PASS for a lease held from the start to the
    end and ended; SKIP for a collector with no lease to give, because none
    answered or it predates 0.9.0; WARN for one refused, lost, failing or left
    to run out."""
    for name, s in (summary.get("leases") or {}).items():
        check_name = f"telemetry_lease_{name}"
        if not s["granted"]:
            if s["unsupported"]:
                status, why = SKIP, "no /api/collection-rate (tt-telemetry before 0.9.0)"
            elif not s["answered"]:
                status, why = SKIP, s["last_error"] or "no reply"
            else:
                status, why = WARN, s["last_error"]
            phase.add(
                Check(
                    name=check_name,
                    status=status,
                    details=f"{s['address']}: no {s['interval_ms']} ms lease: {why}",
                    data=s,
                    ip="other",
                )
            )
            continue
        parts = [f"{s['address']}: {s['interval_ms']} ms for {s['held_s'] or 0:.0f}s, {s['renewed']} renewals"]
        left = s["left_at_end"]
        if left:
            parts.append(f"left at {left['effective_interval_ms']} ms with {left['leases']} leases")
        problems = []
        if s["lost"]:
            problems.append(f"lost {s['lost']}x and taken again")
        if s["failed"]:
            problems.append(f"{s['failed']} failed requests ({s['last_error']})")
        if not s["ended"]:
            problems.append(f"not ended: it runs out within {DURATION_S}s")
        phase.add(
            Check(
                name=check_name,
                status=WARN if problems else PASS,
                details=", ".join(parts + problems),
                data=s,
                ip="other",
            )
        )
