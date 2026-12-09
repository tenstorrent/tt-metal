# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""tt-run's connection to the native launcher guard and its rank report protocol."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Optional

from loguru import logger


class Category(IntEnum):
    """A rank report code's hundreds digit."""

    TCP = 2
    SYSTEM = 3
    DEPENDENCY = 4
    PROGRAM = 5
    LAUNCH = 6
    CHECKPOINT = 7


class ReportCode(IntEnum):
    """What tt-run-rank reports. Mirrors mpi_rank_report.hpp."""

    PROGRAM_FAILED = 501
    PROGRAM_SIGNALED = 502
    LAUNCH_TIMEOUT = 602
    MPI_INIT_TIMEOUT = 603
    PROGRAM_STARTED = 701
    MPI_INITIALIZATION = 702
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
            if not isinstance(d, dict) or d.get("version", 1) != 1:
                return None
            code = int(d["code"])
            checkpoint_id = d.get("checkpoint_id")
            if "checkpoint_id" in d and (
                code != ReportCode.APPLICATION_CHECKPOINT
                or type(checkpoint_id) is not int
                or not 0 <= checkpoint_id <= 0xFFFFFFFF
            ):
                return None
            return cls(
                code,
                int(d["rank"]),
                str(d["host"]),
                int(d.get("exit_code", 1)),
                int(d.get("signal", 0)),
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
        return cls(code, rank, m["host"], int(m["code"]), message=m["reason"])


# A current wrapper emits JSON. Older wrappers announce startup in text.
_REPORT_PREFIX = "[tt-run-rank] report "
_UP_LINE = re.compile(r"\[rank (\d+)\] up \(on (\S+), pid \d+\)")


class LauncherGuard:
    def __init__(self):
        self.input_fd: Optional[int] = None
        self._lock = threading.Lock()
        self._process = None
        self._reader = None

    def start(self, args: list[str], drain_fd: int, env: dict[str, str], on_report: Callable[[RankReport], None]):
        # The guard drains launcher stderr if tt-run dies. Losing the last reader would stop prterun with SIGPIPE.
        read_fd, write_fd = os.pipe()
        try:
            self._process = subprocess.Popen(
                [*args, "--drain-fd", str(drain_fd)],
                stdin=read_fd,
                stdout=subprocess.PIPE,
                start_new_session=True,
                pass_fds=(drain_fd,),
                env=env,
            )
        except OSError as e:
            os.close(write_fd)
            logger.warning(f"[tt-run] could not start the tt-run-guard: {e}")
            return
        finally:
            os.close(read_fd)
        self.input_fd = write_fd
        self._reader = threading.Thread(target=self._read_reports, args=(on_report,), daemon=True)
        self._reader.start()

    def _read_reports(self, on_report):
        for line in self._process.stdout:
            if (report := RankReport.from_json(line)) is not None:
                on_report(report)

    def relay_checkpoint(self, line: str) -> bool:
        _, prefix, frame = line.partition(_REPORT_PREFIX)
        if prefix and (report := RankReport.from_json(frame)) is not None and report.category == Category.CHECKPOINT:
            self._write((frame.rstrip("\n") + "\n").encode())
            return True
        return False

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
        with self._lock:
            if self.input_fd is not None:
                try:
                    os.write(self.input_fd, data)
                except OSError:
                    pass  # the guard has exited

    def close_input(self, *, done: bool = False):
        with self._lock:
            if self.input_fd is not None:
                if done:
                    try:
                        os.write(self.input_fd, b"done\n")
                    except OSError:
                        pass
                os.close(self.input_fd)
                self.input_fd = None

    def finish(self, timeout: float):
        """Signal normal teardown and drain every report before the caller classifies the job."""
        if self.input_fd is None:
            return  # no guard, or it took ownership of a still-running job
        self.close_input(done=True)
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(timeout=timeout)
        self._process.stdout.close()
