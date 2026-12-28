#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fake tt-telemetry collectors for the telemetry recording tests: a /metrics
that renders each response the way tt-telemetry does, and a 0.9.0 collector
that also keeps collection-rate leases."""

from __future__ import annotations

import gzip
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

API = "/api/collection-rate"
HELP = {
    "bool": "Boolean metric from Tenstorrent",
    "uint": "Unsigned integer metric from Tenstorrent",
    "double": "Floating-point metric from Tenstorrent",
    "string": "String metric from Tenstorrent (value stored in label)",
}
TEMP = "h/tray1/chip0/tt_asic_temperature_celsius"
CLOCK = "h/telemetry/tt_last_update_timestamp"
INFO = "h/telemetry/tt_telemetry_info"


def body(
    cycle_ms: int, temp: float = 41.5, chip: bool = True, version: str = "0.7.6", interval_ms: int = 50, resets: int = 0
) -> bytes:
    """A /metrics body as tt-telemetry renders it: bools, uints, doubles, then strings."""
    out = ["# Tenstorrent Telemetry Metrics\n# Generated at: Tue Nov 24 12:00:00 2026\n\n"]

    def family(name: str, kind: str, *lines: str) -> None:
        out.append(f"# HELP {name} {HELP[kind]}\n# TYPE {name} gauge\n")
        out.extend(f"{line}\n\n" for line in lines)

    family("tt_driver_initialized", "bool", 'tt_driver_initialized{hostname="h"} 1')
    family("tt_last_update_timestamp", "uint", f'tt_last_update_timestamp{{hostname="h"}} {cycle_ms}')
    family(
        "tt_telemetry_collection_interval_ms",
        "uint",
        f'tt_telemetry_collection_interval_ms{{hostname="h"}} {interval_ms}',
    )
    family("tt_reset_count", "uint", f'tt_reset_count{{hostname="h"}} {resets}')
    if chip:
        family(
            "tt_asic_temperature_celsius",
            "double",
            f'tt_asic_temperature_celsius{{hostname="h",tray="1",chip="0",unit="C"}} {temp!r}',
        )
    family("tt_telemetry_info", "string", f'tt_telemetry_info{{hostname="h",value="{version}",version="{version}"}} 1')
    return "".join(out).encode()


class _Server:
    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Handler(BaseHTTPRequestHandler):
    # Keeps connections alive, as cpp-httplib does.
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def send(self, code: int, data: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class FakeProm(_Server):
    """A /metrics endpoint. Request n, counting from 0, gets render(n), or an
    error when status(n) is not 200."""

    def __init__(self, render, status=lambda n: 200) -> None:
        self.render, self.status = render, status
        self.requests = 0
        self.paths: list[str] = []
        lock = threading.Lock()
        outer = self

        class Handler(_Handler):
            def do_GET(self) -> None:
                with lock:
                    n = outer.requests
                    outer.requests += 1
                    outer.paths.append(self.path)
                code = outer.status(n)
                data = outer.render(n) if code == 200 else b"busy"
                self.send(code, data, "text/plain; version=0.0.4; charset=utf-8")

        super().__init__(Handler)


class FakeRate(_Server):
    """/api/collection-rate and /metrics of one collector configured at
    ``configured_ms``. With ``api`` False it is a collector before 0.9.0;
    ``status``, when set, answers every lease request with that error."""

    def __init__(self, configured_ms: int = 5000, api: bool = True) -> None:
        self.configured_ms = configured_ms
        self.api = api
        self.status: int | None = None
        # id -> (interval_ms, expiry on the monotonic clock)
        self.leases: dict[int, tuple[int, float]] = {}
        self.next_id = 1
        self.requests: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(_Handler):
            def _handle(self, method: str) -> None:
                url = urlparse(self.path)
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with outer._lock:
                    outer.requests.append((method, url.path))
                if url.path == "/metrics" and method == "GET":
                    self.send(200, outer.metrics(), "text/plain; version=0.0.4; charset=utf-8")
                elif url.path == API and outer.api:
                    code, doc = outer.lease_request(method, parse_qs(url.query).get("id", [None])[0], data)
                    self.send(code, json.dumps(doc).encode(), "application/json")
                else:
                    self.send(404, b"Not Found", "text/plain")

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def do_DELETE(self) -> None:
                self._handle("DELETE")

        super().__init__(Handler)

    def restart(self) -> None:
        """What a restart of the collector does: every lease gone, ids from 1 again."""
        with self._lock:
            self.leases.clear()
            self.next_id = 1

    def effective_ms(self) -> int:
        now = time.monotonic()
        with self._lock:
            for i in [i for i, (_, expiry) in self.leases.items() if expiry <= now]:
                del self.leases[i]
            return min([self.configured_ms] + [ms for ms, _ in self.leases.values()])

    def state(self) -> dict:
        effective = self.effective_ms()
        now = time.monotonic()
        with self._lock:
            leases = [{"id": i, "interval_ms": ms, "remaining_s": round(e - now)} for i, (ms, e) in self.leases.items()]
        return {"configured_interval_ms": self.configured_ms, "effective_interval_ms": effective, "leases": leases}

    def lease_request(self, method: str, lease_id: str | None, data: bytes) -> tuple[int, dict]:
        if self.status is not None:
            return self.status, {"error": "busy"}
        self.effective_ms()
        if method == "GET":
            return 200, self.state()
        if method == "DELETE":
            with self._lock:
                if lease_id is None:
                    self.leases.clear()
                elif self.leases.pop(int(lease_id), None) is None:
                    return 404, {"error": f"no lease {lease_id}"}
            return 200, self.state()
        try:
            request = json.loads(data)
        except ValueError:
            return 400, {"error": "not JSON"}
        interval, duration, i = request.get("interval_ms"), request.get("duration_s"), request.get("id")
        if not isinstance(interval, int) or not 20 <= interval <= self.configured_ms:
            return 400, {"error": f"interval_ms must be from 20 to {self.configured_ms}"}
        if not isinstance(duration, int) or not 1 <= duration <= 3600:
            return 400, {"error": "duration_s must be from 1 to 3600"}
        with self._lock:
            if i is not None and i not in self.leases:
                return 404, {"error": f"no lease {i}"}
            if i is None:
                if len(self.leases) >= 16:
                    return 429, {"error": "too many leases"}
                i, self.next_id = self.next_id, self.next_id + 1
            self.leases[i] = (interval, time.monotonic() + duration)
        return 200, {**self.state(), "id": i}

    def metrics(self) -> bytes:
        effective = self.effective_ms()
        cycle_ms = int(time.time() * 1000) // effective * effective
        families = [
            ("tt_last_update_timestamp", cycle_ms),
            ("tt_telemetry_collection_interval_milliseconds", effective),
            ("tt_child_collector_restart_count", 0),
        ]
        return "".join(
            f"# HELP {name} {HELP['uint']}\n# TYPE {name} gauge\n{name}{{hostname=\"h\"}} {value}\n\n"
            for name, value in families
        ).encode()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def raw_records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]
