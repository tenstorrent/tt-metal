# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt-run's connection to the native launcher guard and its rank report protocol."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from contextlib import suppress
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Optional

from loguru import logger


class Category(IntEnum):
    """A rank report code's hundreds digit."""

    ROCE = 1
    TCP = 2
    SYSTEM = 3
    DEPENDENCY = 4
    PROGRAM = 5
    LAUNCH = 6
    CHECKPOINT = 7


class ReportCode(IntEnum):
    """What tt-run-rank reports. Mirrors mpi_rank_report.hpp."""

    ROCE_NO_RDMA_PORT = 101
    ROCE_NO_UCX = 102
    ROCE_NO_UCX_PML = 103
    ROCE_MEMLOCK = 104
    PROGRAM_FAILED = 501
    PROGRAM_SIGNALED = 502
    JOB_STOP_REQUESTED = 503
    RANK_NEVER_CHECKED = 601
    LAUNCH_TIMEOUT = 602
    PROGRAM_STARTED = 701
    APPLICATION_CHECKPOINT = 703


class CheckpointState(IntEnum):
    REACHED = 0
    ENTERED = 1
    COMPLETED = 2


@dataclass(frozen=True)
class RankReport:
    """A rank's report: from its guard (one JSON line per report), else from its stop line ("[rank R] E<code> ...")."""

    code: int  # a ReportCode, or a newer one this tt-run does not know
    rank: int
    host: str
    exit_code: int = 1
    signal: int = 0
    detail: str = ""
    message: str = ""
    checkpoint_state: Optional[CheckpointState] = None
    checkpoint_id: Optional[int] = None

    @property
    def category(self) -> Optional[Category]:
        return Category(self.code // 100) if self.code // 100 in Category._value2member_map_ else None

    @classmethod
    def from_json(cls, line: str) -> Optional["RankReport"]:
        try:
            d = json.loads(line)
            if not isinstance(d, dict):
                return None
            integer_fields = ("version", "code", "rank", "exit_code", "signal", "checkpoint_state")
            if any(type(d[key]) is not int for key in integer_fields if key in d) or d.get("version", 1) != 1:
                return None
            code = d["code"]
            checkpoint_id = d.get("checkpoint_id")
            if "checkpoint_id" in d and (
                code != ReportCode.APPLICATION_CHECKPOINT
                or type(checkpoint_id) is not int
                or not 0 <= checkpoint_id <= 0xFFFFFFFF
            ):
                return None
            return cls(
                code,
                d["rank"],
                str(d["host"]),
                d.get("exit_code", 1),
                d.get("signal", 0),
                str(d.get("detail", "")),
                str(d.get("message", "")),
                CheckpointState(d["checkpoint_state"]) if code // 100 == Category.CHECKPOINT else None,
                checkpoint_id,
            )
        except (ValueError, KeyError, TypeError):
            return None

    @classmethod
    def from_stop_line(cls, m: re.Match) -> "RankReport":
        coded = re.match(r"E(\d+) ", m["reason"])
        code = int(coded[1]) if coded else ReportCode.PROGRAM_FAILED
        rank = int(m["rank"]) if m["rank"].isdigit() else -1
        death = re.fullmatch(r"was killed by signal (\d+) \(SIG[^)]*\)", m["reason"])
        if death:
            return cls(ReportCode.PROGRAM_SIGNALED, rank, m["host"], int(m["code"]), int(death[1]), message=m["reason"])
        return cls(code, rank, m["host"], int(m["code"]), message=m["reason"])


# A current wrapper emits JSON. Older wrappers announce startup in text. A frame the wrapper already published
# through the guard's PMIx channel is printed with _PUBLISHED_PREFIX: the guard delivers that one on its stdout, so
# tt-run must not decode it from stderr as well.
_REPORT_PREFIX = "[tt-run-rank] report "
_PUBLISHED_PREFIX = "[tt-run-rank] PMIx report "
_UP_LINE = re.compile(r"\[rank (\d+)\] up \(on (\S+), pid \d+\)")


class LauncherGuard:
    def __init__(self):
        self.input = None
        self._lock = threading.Lock()
        self._process = None
        self._reader = None

    def start(self, args: list[str], drain_fd: int, env: dict[str, str], on_report: Callable[[RankReport], None]):
        # The guard drains launcher stderr if tt-run dies. Losing the last reader would stop prterun with SIGPIPE.
        try:
            self._process = subprocess.Popen(
                [*args, "--drain-fd", str(drain_fd)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=True,
                pass_fds=(drain_fd,),
                env=env,
            )
        except OSError as e:
            logger.warning(f"[tt-run] could not start the tt-run-guard: {e}")
            return
        self.input = self._process.stdin
        self._reader = threading.Thread(target=self._read_reports, args=(on_report,), daemon=True)
        self._reader.start()

    def _read_reports(self, on_report):
        for line in self._process.stdout:
            if (report := RankReport.from_json(line)) is not None:
                on_report(report)

    def read_wrapper_report(self, line: str) -> Optional[RankReport]:
        """Decode one wrapper frame, forwarding any checkpoint to the startup guard. A frame the wrapper published
        through PMIx is left alone: the guard already delivered it."""
        if _PUBLISHED_PREFIX in line:
            return None
        _, prefix, frame = line.partition(_REPORT_PREFIX)
        report = RankReport.from_json(frame) if prefix else None
        if report is not None and report.category == Category.CHECKPOINT:
            self._write((frame.rstrip("\n") + "\n").encode())
        return report

    def relay_legacy_start(self, line: str):
        if up := _UP_LINE.search(line):
            frame = dict(
                version=1,
                code=ReportCode.PROGRAM_STARTED,
                rank=int(up[1]),
                host=up[2],
                exit_code=0,
                checkpoint_state=CheckpointState.REACHED,
            )
            self._write((json.dumps(frame) + "\n").encode())

    def _write(self, data: bytes):
        with self._lock, suppress(OSError):
            if self.input is not None:
                self.input.write(data)
                self.input.flush()

    def close_input(self, *, done: bool = False):
        with self._lock:
            if self.input is not None:
                if done:
                    with suppress(OSError):
                        self.input.write(b"done\n")
                with suppress(OSError):
                    self.input.close()
                self.input = None

    def finish(self, timeout: float):
        """Signal normal teardown and drain every report before the caller classifies the job."""
        if self.input is None:
            return  # no guard, or it took ownership of a still-running job
        self.close_input(done=True)
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(timeout=timeout)
        self._process.stdout.close()
