#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Send manual tt-diagnose runs to Snowflake, marked discard=1, discard_reason=manual-run.

People run tt-diagnose on shared hosts that can't hold the Data team's SFTP key, so this
runs somewhere that can. Every POLL_SECONDS it finds finished runs from the last
LOOKBACK_DAYS, writes their .runs.csv and .checks.csv with analyze(), uploads them, and
records each run in a SQLite ledger so it is sent once.

Configured by the deployment, through the environment:
  DIAG_LOG_STORE   where tt-diagnose writes its runs, as <host>/<date>/<run>/ (read-only is enough)
  STATE_DIR        a persistent, writable directory for the ledger and the SFTP host key
  SFTP_KEY_FILE    the Data team's SFTP private key
  SFTP_HOST        the SFTP server
  SFTP_USER        the SFTP login
  POLL_SECONDS     default 300
  LOOKBACK_DAYS    default 7
  METRICS_PORT     Prometheus metrics, default 9110
"""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analyze_health_check_results import analyze
from prometheus_client import Counter, Gauge, start_http_server
from utils.report import normalize_health_report
from utils.sftp_upload import upload_files_sftp

REQUIRED = ("DIAG_LOG_STORE", "STATE_DIR", "SFTP_KEY_FILE", "SFTP_HOST", "SFTP_USER")
# Set from the environment by configure(); see the module docstring.
STORE = STATE_DB = KNOWN_HOSTS = KEY_FILE = None
SFTP_HOST = SFTP_USER = ""
POLL_SECONDS = 300
LOOKBACK_DAYS = 7
METRICS_PORT = 9110
SETTLE_SECONDS = 60  # ship a run with no end marker once its report is this old: its wrapper was killed
BROKEN_AFTER_SECONDS = 600  # stop waiting for a half-written report
MAX_REPORT_BYTES = 16 * 1024 * 1024  # the store is user-writable

# The run layout tt-diagnose writes, and tt-diagnose --last reads:
# <host>/<UTC date>/<HHMMSS>Z-<user>.<random>, and the wrapper's last console.log line.
HOST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
RUN_RE = re.compile(r"(\d{2})(\d{2})(\d{2})Z-.+\.[^.]+")
ENDED_MARKER = b"[wrap] results on this host:"

log = logging.getLogger("ship_manual_runs")

CREDENTIALS = Gauge("tt_health_check_sftp_shipper_credentials_configured", "1 when the SFTP key is mounted")
LAST_OK = Gauge("tt_health_check_sftp_shipper_last_success_timestamp_seconds", "End of the last cycle with no errors")
SHIPPED = Counter("tt_health_check_sftp_shipper_runs", "Runs handled, by outcome", ["outcome"])
ERRORS = Counter("tt_health_check_sftp_shipper_upload_errors", "Failed uploads")
UNREADABLE = Gauge("tt_health_check_sftp_shipper_unreadable_runs", "Runs skipped last cycle for lack of permission")


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.execute("PRAGMA journal_mode=DELETE")  # the PVC is NFS: no WAL
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS processed_runs (run_key TEXT PRIMARY KEY, status TEXT NOT NULL,"
            " run_id TEXT NOT NULL DEFAULT '', overall_status TEXT NOT NULL DEFAULT '', processed_at REAL NOT NULL)"
        )

    def keys(self) -> set[str]:
        return {k for (k,) in self.db.execute("SELECT run_key FROM processed_runs")}

    def record(self, key: str, status: str, run_id: str = "", overall: str = "") -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO processed_runs VALUES (?, ?, ?, ?, ?)",
                (key, status, run_id, overall, time.time()),
            )
        SHIPPED.labels(status).inc()


def read_file(path: Path, limit: int, tail: bool = False) -> tuple[bytes, float] | None:
    """Read a regular file without following symlinks: users can write anywhere in the store.

    Returns None for a missing file. With tail, returns the last `limit` bytes. Raises
    ValueError for a symlink, a non-regular file (O_NONBLOCK keeps a FIFO from hanging us)
    or, unless tail, one over limit; raises OSError on any other I/O error, so an unreadable
    run isn't mistaken for one that hasn't written its report yet.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return None
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{path} is a symlink") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path} is not a regular file")
        if st.st_size > limit and not tail:
            raise ValueError(f"{path} is over {limit} bytes")
        os.lseek(fd, max(0, st.st_size - limit), os.SEEK_SET)
        return os.read(fd, limit), st.st_mtime
    finally:
        os.close(fd)


def subdirs(path: Path, pattern: re.Pattern[str]) -> list[os.DirEntry[str]]:
    """Matching subdirectories, not following symlinks. Raises on I/O errors other than
    the directory having been removed mid-scan."""
    try:
        entries = list(os.scandir(path))
    except FileNotFoundError:
        return []
    return sorted(
        (e for e in entries if pattern.fullmatch(e.name) and e.is_dir(follow_symlinks=False)), key=lambda e: e.name
    )


def finished_runs(store: Path, done: set[str], now: float):
    """Yield (key, host, day, run, report) for each run to ship, (status, key) for each run
    to record without shipping, and ("unreadable", path, error) for whatever couldn't be
    read. An unreadable run is retried next cycle; the rest are still yielded."""
    cutoff = (datetime.fromtimestamp(now, timezone.utc) - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    try:
        hosts = subdirs(store, HOST_RE)
    except OSError as exc:
        yield ("unreadable", str(store), exc)
        return
    for host in hosts:
        try:
            days = [d for d in subdirs(Path(host.path), DAY_RE) if d.name >= cutoff]
        except OSError as exc:
            yield ("unreadable", host.path, exc)
            continue
        for day in days:
            try:
                runs = subdirs(Path(day.path), RUN_RE)
            except OSError as exc:
                yield ("unreadable", day.path, exc)
                continue
            for run in runs:
                key = f"{host.name}/{day.name}/{run.name}"
                if key in done:
                    continue
                try:
                    item = check_run(Path(run.path), key, host.name, day.name, run.name, now)
                except OSError as exc:
                    yield ("unreadable", key, exc)
                    continue
                if item:
                    yield item


def check_run(path: Path, key: str, host: str, day: str, run: str, now: float):
    """What to do with one run: ship it, record it without shipping, or None to wait."""
    try:
        got = read_file(path / "diag_report.json", MAX_REPORT_BYTES)
    except ValueError as exc:  # never shippable: record it rather than skip it forever
        log.warning("%s: %s", key, exc)
        return ("corrupt", key)
    if got is None:
        return None
    raw, mtime = got
    age = now - mtime
    try:
        report = json.loads(raw)
        if not isinstance(report, dict):
            raise ValueError("not an object")
    except (ValueError, RecursionError):
        return ("corrupt", key) if age > BROKEN_AFTER_SECONDS else None
    try:  # only a hint that the run finished: if it can't be read, fall back on the report's age
        console = read_file(path / "console.log", 8192, tail=True)
    except (OSError, ValueError):
        console = None
    if not (console and ENDED_MARKER in console[0]) and age < SETTLE_SECONDS:
        return None  # still running
    if report.get("dry_run"):
        return ("skipped_dry_run", key)
    return (key, host, day, run, report)


def run_timestamp(report: dict, day: str, run: str) -> str:
    for field in ("ended_utc", "started_utc"):
        text = str(report.get(field) or "").replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    h, m, s = RUN_RE.fullmatch(run).groups()
    return f"{day}T{h}:{m}:{s}Z"


def job_id(host: str, day: str, run: str) -> str:
    """Stable per run, and never a number, so it can't collide with a Slurm job id."""
    digest = hashlib.sha256(f"{host}/{day}/{run}".encode()).hexdigest()[:8]
    return f"manual-{day.replace('-', '')}T{run[:7]}-{digest}"


def write_csvs(report: dict, out: Path, host: str, day: str, run: str) -> tuple[str, str, list[Path]]:
    """The run's two CSVs, as the scheduled health check writes them, with discard forced."""
    normalized = normalize_health_report(report)
    paths = analyze(
        normalized,
        str(out),
        host,
        job_id(host, day, run),
        discard=1,
        discard_reason="manual-run",
        timestamp=run_timestamp(normalized, day, run),
    )
    with open(paths[0], newline="") as f:  # the .runs.csv: one row
        row = next(csv.DictReader(f))
    return row["run_id"], row["overall_status"], [Path(p) for p in paths]


def upload(paths: list[Path]) -> None:
    upload_files_sftp(paths, SFTP_USER, SFTP_HOST, str(KEY_FILE), str(KNOWN_HOSTS))


def cycle(ledger: Ledger, now: float, send=upload) -> bool:
    """One pass. False if anything is left to retry."""
    has_key = KEY_FILE.is_file() and bool(SFTP_HOST and SFTP_USER)
    CREDENTIALS.set(int(has_key))
    if not os.access(STORE, os.R_OK | os.X_OK):  # a missing mount must not look like "nothing to ship"
        log.error("cannot read %s", STORE)
        return False
    ok, denied = True, 0
    for item in finished_runs(STORE, ledger.keys(), now):
        if item[0] == "unreadable":
            log.warning("cannot read %s: %s", item[1], item[2])
            # A user's permissions in the store would fail every cycle for days and drown the
            # alert, so count them instead. Storage errors (EIO, ESTALE, ...) fail the cycle.
            if getattr(item[2], "errno", None) in (errno.EACCES, errno.EPERM):
                denied += 1
            else:
                ok = False
            continue
        if len(item) == 2:
            ledger.record(item[1], item[0])
            continue
        key, host, day, run, report = item
        if not has_key:
            return False  # leave everything queued until the Secret is synced
        with tempfile.TemporaryDirectory() as tmp:
            try:
                run_id, overall, paths = write_csvs(report, Path(tmp), host, day, run)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                log.warning("cannot convert %s: %s", key, exc)
                ledger.record(key, "corrupt")
                continue
            try:
                send(paths)
            except Exception as exc:  # paramiko raises many types
                log.warning("upload of %s failed: %s", key, exc)
                ERRORS.inc()
                return False
        ledger.record(key, "uploaded", run_id, overall)
        log.info("uploaded %s as %s (%s)", key, run_id, overall)
    UNREADABLE.set(denied)
    return ok


def configure(env=os.environ) -> None:
    global STORE, STATE_DB, KNOWN_HOSTS, KEY_FILE, SFTP_HOST, SFTP_USER, POLL_SECONDS, LOOKBACK_DAYS, METRICS_PORT
    missing = [name for name in REQUIRED if not env.get(name)]
    if missing:
        raise SystemExit(f"ship_manual_runs: set {', '.join(missing)}")
    STORE, KEY_FILE = Path(env["DIAG_LOG_STORE"]), Path(env["SFTP_KEY_FILE"])
    STATE_DB, KNOWN_HOSTS = Path(env["STATE_DIR"]) / "shipped.db", Path(env["STATE_DIR"]) / "known_hosts"
    SFTP_HOST, SFTP_USER = env["SFTP_HOST"], env["SFTP_USER"]
    POLL_SECONDS = int(env.get("POLL_SECONDS", POLL_SECONDS))
    LOOKBACK_DAYS = int(env.get("LOOKBACK_DAYS", LOOKBACK_DAYS))
    METRICS_PORT = int(env.get("METRICS_PORT", METRICS_PORT))


def main() -> None:
    configure()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("paramiko").setLevel(logging.WARNING)  # one line per upload is enough
    start_http_server(METRICS_PORT)
    ledger = Ledger(STATE_DB)
    while True:
        try:
            if cycle(ledger, time.time()):
                LAST_OK.set_to_current_time()
        except Exception:
            log.exception("cycle failed")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
