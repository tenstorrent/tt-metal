# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Start, supervise and collect the result of one tt-run launch."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from loguru import logger

from . import TT_RUN_PREFIX, prrte
from .guard import Category, LauncherGuard, RankReport, ReportCode
from . import transport as transports
from .transport import RoceTransport

# --- timeouts --------------------------------------------------------------------------------------------------------
# default 120, override TT_RUN_STOP_GRACE_S: how long the ranks get to exit after a stop before tt-run forces the job
# (SIGINT to prterun: SIGTERM, then SIGKILL 250 ms later). There is no job clock unless tt-run --job-timeout is given.
STOP_GRACE_S = 120.0
# fixed: SIGKILL this long after tt-run signals a process to end it (a forced launcher with SIGINT; a leftover or a
# lingering prterun with SIGTERM).
KILL_GRACE_S = 10.0
# fixed: one call of the signal tool (tt-run-guard --uri), which asks prterun to signal every rank.
SIGNAL_HELPER_TIMEOUT_S = 5.0
# fixed: how long tt-run waits for the launcher's stderr to drain after it exits.
LAUNCHER_STDERR_DRAIN_S = 2.0
# fixed: `mpirun --version`, run to tell Open MPI's major version.
MPI_VERSION_PROBE_TIMEOUT_S = 10.0

# --- exit codes ------------------------------------------------------------------------------------------------------
PRTE_TIMEOUT_EXIT_CODE = 241  # a job stopped at tt-run's --job-timeout, or by PRRTE's own --timeout (its code)
LAUNCH_TIMEOUT_EXIT_CODE = 242  # a rank did not start its program or finish its reported MPI initialization

# --- signals ---------------------------------------------------------------------------------------------------------
# Signals at tt-run passed on to every rank unchanged (the job goes on); SIGTSTP also pauses tt-run. A stop (SIGINT,
# SIGTERM) reaches the ranks as SIGTERM; SIGHUP is logged and the job keeps running.
PASSED_SIGNALS = (
    signal.SIGQUIT,
    signal.SIGUSR1,
    signal.SIGUSR2,
    signal.SIGALRM,
    signal.SIGTSTP,
    signal.SIGCONT,
    signal.SIGWINCH,
)

# The ones prterun forwards to every rank itself (PRRTE 3.0.8): sent to prterun when job control is not available.
LAUNCHER_FORWARDED_SIGNALS = (signal.SIGUSR1, signal.SIGUSR2, signal.SIGALRM, signal.SIGTSTP, signal.SIGCONT)

# Set before MPI_Init so it adds nothing to the environment: adding races Tracy's getenv threads (tt-metal #64717).
MPI_INIT_PRESET_ENV = {"PMIX_MCA_psec": "native", "IPATH_NO_BACKTRACE": "1", "HFI_NO_BACKTRACE": "1"}
# The launch host's Open MPI version (its token, e.g. 5.0.7rc2), forwarded to every rank as TT_RUN_LAUNCH_MPI:
# tt-run-rank compares it with its own host's libmpi and warns on a mismatch (a mixed install is unsupported).
LAUNCH_MPI_VERSION_ENV = "TT_RUN_LAUNCH_MPI"

# Open MPI aborts a job that sees both a TCP include and exclude list (exit 14); the launch line's wins over the env's.
_TCP_IF_PAIR = (("btl_tcp_if_include", "btl_tcp_if_exclude"), ("btl_tcp_if_exclude", "btl_tcp_if_include"))

# The line a rank's tt-run-rank prints when the rank fails: tt-run names the rank and returns its code. "the job goes on"
# under --on-peer-exit notify.
_STOP_LINE = re.compile(
    r"\[rank (?P<rank>\S+)\] (?P<reason>.*?) \(on (?P<host>\S+), pid (?P<pid>\d+)\); "
    r"(?P<then>stopping the job|the job goes on) \(exit (?P<code>\d+)\)"
)


# tt-run-rank's hard warning when its host's Open MPI differs from the launch host's (TT_RUN_LAUNCH_MPI).
_MPI_MISMATCH = "WARNING: this host runs Open MPI v"


def _pidfd_syscall(number: int, *args) -> int:
    """Fallback for Python builds without the Linux pidfd wrappers (x86-64 and aarch64)."""
    import ctypes

    result = ctypes.CDLL(None, use_errno=True).syscall(number, *args)
    if result < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


def _pidfd_open(pid: int) -> int:
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _pidfd_syscall(434, pid, 0)  # SYS_pidfd_open


def _pidfd_send_signal(pidfd: int, sig: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(pidfd, sig)
    else:
        _pidfd_syscall(424, pidfd, int(sig), None, 0)  # SYS_pidfd_send_signal


# Store the original working directory at module load time to preserve it
# across mpirun process launches (critical for SLURM/sbatch environments)
ORIGINAL_CWD = Path.cwd().resolve()

# The tools/scaleout executables tt-run runs, and where a build puts them (an install puts them in its bin, on PATH).
TT_RUN_RANK_EXECUTABLE = "tt-run-rank"
TT_RUN_GUARD_EXECUTABLE = "tt-run-guard"
SCALEOUT_BUILD_DIR = Path("build") / "tools" / "scaleout"


def find_scaleout_executable(name: str) -> Optional[Path]:
    """A tools/scaleout executable from the build tree (TT_METAL_HOME, the launch directory, ./build), else the installed
    one on PATH (an install has no build tree); None when there is neither."""
    roots = [Path(os.environ["TT_METAL_HOME"])] if os.environ.get("TT_METAL_HOME") else []
    for root in roots + [ORIGINAL_CWD, Path(".")]:
        candidate = root / SCALEOUT_BUILD_DIR / name
        if os.access(candidate, os.X_OK):
            return candidate.resolve()
    installed = shutil.which(name)
    return Path(installed) if installed else None


def find_tt_run_rank_executable() -> Optional[str]:
    """tt-run-rank: the wrapper every rank runs in; None when there is none."""
    path = find_scaleout_executable(TT_RUN_RANK_EXECUTABLE)
    return str(path) if path else None


def find_tt_run_guard_executable() -> Optional[str]:
    path = find_scaleout_executable(TT_RUN_GUARD_EXECUTABLE)
    return str(path) if path else None


def default_stop_grace_s() -> float:
    """STOP_GRACE_S, or TT_RUN_STOP_GRACE_S when it is a finite number of seconds above 0 (else a warning)."""
    raw = os.environ.get("TT_RUN_STOP_GRACE_S")
    if raw is None:
        return STOP_GRACE_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value > 0:
        return value
    logger.warning(
        f"{TT_RUN_PREFIX} TT_RUN_STOP_GRACE_S={raw!r} is not a number of seconds above 0; using {STOP_GRACE_S:g}"
    )
    return STOP_GRACE_S


def _child_environment(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.pop("TT_RUN_STOP_GRACE_S", None)
    return env


def find_signal_helper() -> Tuple[Optional[str], str]:
    """(tt-run-guard, "") to signal the job with, or (None, why not)."""
    path = find_tt_run_guard_executable()
    return (path, "") if path else (None, f"no {TT_RUN_GUARD_EXECUTABLE} in {SCALEOUT_BUILD_DIR} or on PATH")


@functools.lru_cache(maxsize=None)
def _get_openmpi_version_token(mpi_launcher: str) -> str:
    """The launcher's Open MPI version as printed (e.g. ``5.0.7rc2``), "" if unknown; what tt-run-rank compares with."""
    try:
        proc = subprocess.run(
            [mpi_launcher, "--version"], capture_output=True, text=True, timeout=MPI_VERSION_PROBE_TIMEOUT_S
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""
    m = re.search(r"\(Open MPI\)\s+v?(\S+)", proc.stdout or "")
    return m.group(1) if m else ""


def github_annotation(level: str, title: str, message: str) -> None:
    """Under GitHub Actions, promote tt-run's verdict to a workflow annotation (`::error` / `::warning`) on stdout, so
    the failing rank, its host and the cause show on the run's summary page without opening the log."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    esc = lambda s: s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    title = esc(title).replace(":", "%3A").replace(",", "%2C")
    print(f"::{level} title={title}::{esc(message)}", flush=True)


class LaunchedJob:
    """Owns one MPI launcher for the life of a job: starts it in its own session, turns signals at tt-run into a
    graceful stop or passes them on, and on exit ends what the launcher left and sweeps its leftovers."""

    prterun_tool_uri = staticmethod(prrte.prterun_tool_uri)
    describe_rank_failure = staticmethod(prrte.describe_rank_failure)
    remove_stale_launcher_leftovers = staticmethod(prrte.remove_stale_launcher_leftovers)

    @staticmethod
    def preset_env(cmd: List[str]) -> Dict[str, str]:
        """MPI_INIT_PRESET_ENV plus the launch host's MPI version (LAUNCH_MPI_VERSION_ENV) when the launcher says it."""
        env = dict(MPI_INIT_PRESET_ENV)
        version = _get_openmpi_version_token(cmd[0]) if prrte.is_mpi_launcher(cmd[0]) else ""
        if version:
            env[LAUNCH_MPI_VERSION_ENV] = version
        return env

    @staticmethod
    def with_mpi_init_preset_env(cmd: List[str]) -> List[str]:
        """The launch line with preset_env forwarded to every rank (-x, before the first app context, so every
        context and every host gets it), unless the line already sets it."""
        extra = []
        for key, value in LaunchedJob.preset_env(cmd).items():
            if not any(a == key or a.startswith(f"{key}=") for a in cmd):
                extra += ["-x", f"{key}={value}"]
        return cmd[:1] + extra + cmd[1:] if extra else cmd

    @staticmethod
    def launch_env(cmd: List[str], base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """The environment for the launcher: os.environ with MPI_INIT_PRESET_ENV preset, minus an OMPI_MCA_ TCP-interface
        variable that contradicts the one the launch line sets (the command line wins). Says so when it drops one."""
        env = _child_environment(base)
        for key, value in LaunchedJob.preset_env(cmd).items():  # with -x on the line: both are needed (tt-metal #64717)
            env.setdefault(key, value)
        env["LD_LIBRARY_PATH"] = transports.active.library_path(
            env.get("LD_LIBRARY_PATH", "")
        )  # --roce-home's, for mpirun
        for key in ("pml", "btl"):  # tt-run's --transport puts them on the line; the environment does not override it
            var = f"OMPI_MCA_{key}"
            if prrte.has_mca_param(cmd, key) and var in env:
                logger.warning(
                    f"{TT_RUN_PREFIX} {var}={env[var]} in the environment is ignored: the launch line sets {key} "
                    "(tt-run --transport, or --mpi-args)"
                )
                env.pop(var)
        for on_line, opposite in _TCP_IF_PAIR:
            var = f"OMPI_MCA_{opposite}"
            if prrte.has_mca_param(cmd, on_line) and var in env:
                logger.warning(
                    f"{TT_RUN_PREFIX} the launch line sets {on_line} and the environment sets {var}={env[var]}; Open MPI "
                    f"refuses both, so {var} is dropped for this job"
                )
                env.pop(var)
        return env

    @staticmethod
    def _is_peer_failure(m: re.Match) -> bool:
        """A stop line whose reason is MPI reporting a failed peer: the consequence of another rank's death."""
        return "MPI_ERR_PROC_FAILED" in m["reason"]

    @staticmethod
    def _wait_gone(pidfds: List[int], timeout_s: float, wake_fd: Optional[int] = None) -> None:
        """Block until every process has exited (its pidfd is readable; a zombie counts), timeout_s has passed, or
        wake_fd is readable (a signal at tt-run). No polling."""
        fds = list(pidfds)
        end = time.monotonic() + timeout_s
        while fds and time.monotonic() < end:
            left = max(0.0, end - time.monotonic())  # read once: a second read can be past the end
            ready, _, _ = select.select(fds + ([wake_fd] if wake_fd is not None else []), [], [], left)
            if wake_fd is not None and wake_fd in ready:
                return
            fds = [fd for fd in fds if fd not in ready]

    @staticmethod
    def _alive(pidfd: int) -> bool:
        """Whether the process behind a pidfd is still running (its pidfd turns readable when it exits)."""
        return not select.select([pidfd], [], [], 0)[0]

    def _watch(self, pids: List[int]) -> Dict[int, int]:
        """The pidfd of each of these processes (opened once, kept for the job), so every wait and signal reaches that
        process and never another one that reuses its pid. A pid that cannot be opened (gone, or not a process this
        tt-run can address: a thread, another pid namespace) is left alone: never waited for, never signalled."""
        out = {}
        for pid in pids:
            if pid not in self._pidfds and pid not in self._unwatchable:
                try:
                    self._pidfds[pid] = _pidfd_open(pid)
                except ProcessLookupError:
                    # Already exited and reaped: the kernel opens no pidfd (ESRCH), so it is skipped quietly. No
                    # liveness check is made first, since the open is that check, atomically; a zombie never gets here
                    # because _survivors leaves zombies out.
                    continue
                except OSError as e:
                    self._unwatchable.add(pid)
                    logger.warning(
                        f"{TT_RUN_PREFIX} cannot watch pid {pid} ({e.strerror}): it is left alone, never signalled"
                    )
                    continue
            if pid in self._pidfds:
                out[pid] = self._pidfds[pid]
        return out

    def _close_pidfds(self) -> None:
        for fd in self._pidfds.values():
            os.close(fd)
        self._pidfds.clear()

    @staticmethod
    def _still_running(pid: int) -> bool:
        """Whether a process (not tt-run's child) is still running; a zombie counts as ended."""
        try:
            with open(f"/proc/{pid}/stat") as fh:
                return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False

    def __init__(
        self,
        cmd: List[str],
        cwd: Path,
        job_timeout: Optional[float] = None,
        env: Optional[Dict[str, str]] = None,
        direct: bool = False,
        launch_timeout: Optional[float] = None,
        expected_ranks: Optional[int] = None,
        on_checkpoint: Optional[Callable[[RankReport], None]] = None,
        *,
        stop_grace: Optional[float] = None,
    ):
        self.on_checkpoint = on_checkpoint
        self.cmd = cmd
        self.cwd = cwd
        # The guard uses one deadline for program startup and any pending MPI initialization.
        self.launch_timeout = launch_timeout
        self.expected_ranks = expected_ranks
        self.launch_report: Optional[RankReport] = None
        self._mismatch_said: set = set()
        self.env = env  # the launcher's environment (default tt-run's own)
        # One process run without MPI (the offline Phase 1): tt-run signals it itself, not through PRRTE job control.
        self.direct = direct
        self.proc = None
        self.sid = -1
        self.pgid = -1
        self.forwarded: List[int] = []  # stop signals tt-run received (SIGINT/SIGTERM), first one decides the code
        self._stops_handled = 0  # of those, the ones wait() has acted on
        self.passed: List[int] = []  # other signals tt-run received, not yet passed on to the ranks (PASSED_SIGNALS)
        self.hangups = 0  # SIGHUPs received (a closed terminal): the job goes on
        self._hangups_said = 0
        self._guard = LauncherGuard()
        self.ended: List[int] = []  # ranks the teardown had to end itself (the launcher should have)
        self._pidfds: Dict[int, int] = {}  # leftovers' pidfds: every wait and signal goes through them (no pid reuse)
        self._unwatchable: set = set()  # leftovers whose pidfd could not be opened: left alone
        self._previous_handlers: dict = {}
        self._teardown = contextlib.ExitStack()
        self._abort_seen = False  # prterun announced a rank's MPI_Abort (the prrte#2815 guard arms on this)
        self._stderr_tail: List[str] = []  # the launcher's last stderr lines: prterun's failure banners
        self._pump: Optional[threading.Thread] = None
        self.grace = default_stop_grace_s() if stop_grace is None else stop_grace
        self._helper: Optional[str] = None
        self._helper_why = ""
        self.t0 = time.monotonic()
        self.stop_t0: Optional[float] = None  # when the first stop signal arrived
        self.stop_sent = False  # the ranks were sent SIGTERM through PRRTE job control
        self.forced_why = ""  # set once tt-run forced the job down (SIGINT to the launcher, its kill path)
        self._kill_at: Optional[float] = None  # SIGKILL the launcher then if it is still up (a force, an MPI_Abort)
        self._handed_over = False  # tt-run failed with the job running; the guard stops it
        self._wake_lock = threading.Lock()
        self._wake_fd: Optional[int] = None  # the write end of wait()'s wakeup pipe, while wait() runs
        self.rank_stop: Optional[re.Match] = None  # the rank that failed (its wrapper's stop line)
        self._reports: List[RankReport] = []  # what the ranks reported, through the guard
        # Why the job is stopping, once it is: "signal" (at tt-run), "rank" (a rank stopped it; its code is the job's)
        # or "timeout" (tt-run's --job-timeout).
        self.stop_reason: Optional[str] = None
        self.job_timeout = job_timeout  # tt-run's --job-timeout: a graceful stop at this many seconds
        if prrte.is_mpi_launcher(self.cmd[0]):
            self.cmd = self.with_mpi_init_preset_env(self.cmd)

    def __enter__(self) -> "LaunchedJob":
        self.remove_stale_launcher_leftovers()  # before launch: clear a prior killed job's /dev/shm + session-dir leak
        self._helper, self._helper_why = find_signal_helper()
        # A prterun launcher starts with SIGTERM blocked (it keeps it so; its ranks start with it unblocked): a SIGTERM
        # sent to every process at once must not start its kill path. tt-run forces it with SIGINT instead.
        shield = prrte.is_mpi_launcher(self.cmd[0])
        if shield and find_tt_run_rank_executable() is None:
            logger.warning(
                f"{TT_RUN_PREFIX} no tt-run-rank: workloads run unwrapped and cannot report rank checkpoints"
            )
        if shield and self._helper is None:
            logger.warning(
                f"{TT_RUN_PREFIX} {self._helper_why}: the job runs without the launcher guard, so a stop is "
                "forced instead of graceful. Build tools/scaleout to get it back."
            )
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}) if shield else None
        try:
            # Own only the launcher's stderr (stdout, the bulk of rank output, stays inherited) so a pump thread can
            # watch for prterun's MPI_ABORT banner; the thread re-emits every line, so owning the pipe swallows nothing.
            self.proc = subprocess.Popen(
                self.cmd,
                cwd=self.cwd,
                env=self.launch_env(self.cmd, self.env),
                start_new_session=True,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",  # a byte that is not UTF-8 must not end the pump (and with it the drain)
                bufsize=1,
            )
        finally:
            if previous_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        # Register the teardown NOW, right after Popen, so even if the setup below raises (a Ctrl-C before the handlers
        # exist, os.getsid, signal.signal) the job is still ended: on failure the launcher is handed to the guard (or
        # forced) and the stack closed before re-raising; __exit__ does the same on the normal path. ExitStack runs
        # callbacks LIFO, so the teardown reads: end the survivors (with tt-run's handlers still installed), restore
        # the handlers, sweep this job's leftovers (its launcher is gone by now, so its session dir too), release the
        # guard.
        try:
            self._teardown.callback(self._guard.finish, KILL_GRACE_S)  # release the guard last
            self._start_guard()
            self._pump = threading.Thread(target=self._pump_stderr, daemon=True)
            self._pump.start()  # any startup reports must reach the guard
            self._teardown.callback(self.remove_stale_launcher_leftovers)
            self._teardown.callback(self._restore_handlers)  # before the sweep, after the survivors are ended
            self._teardown.callback(self._end_survivors)
            # Capture the session and process group WHILE the launcher is alive, so the sweep can find its ranks
            # even if it re-sessioned or was reaped before we look.
            try:
                self.sid, self.pgid = os.getsid(self.proc.pid), os.getpgid(self.proc.pid)
            except (ProcessLookupError, OSError):
                self.sid = self.pgid = self.proc.pid
            self._previous_handlers = {s: signal.signal(s, self._relay) for s in (signal.SIGINT, signal.SIGTERM)}
            self._previous_handlers.update({s: signal.signal(s, self._pass) for s in PASSED_SIGNALS})
            self._previous_handlers[signal.SIGHUP] = signal.signal(signal.SIGHUP, self._hangup)
        except BaseException as e:
            # The launcher is already running: do not leave it (and its ranks) behind if __enter__ fails.
            if self.proc.poll() is None:
                self._launcher_left_running(type(e))
            self._teardown.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None and self.proc is not None and self.proc.poll() is None:
            self._launcher_left_running(exc_type)
        self._teardown.close()

    def _launcher_left_running(self, exc_type) -> None:
        """tt-run failed with the job running: hand it to the guard (a graceful stop), else force the
        launcher (SIGINT, then SIGKILL KILL_GRACE_S later)."""
        if self._guard.input is not None:
            logger.error(
                f"{TT_RUN_PREFIX} tt-run failed ({exc_type.__name__}) with the job still running; its guard stops the "
                f"job: SIGTERM to every rank, then the force after {self.grace:g} s"
            )
            self._guard.close_input()
            self._handed_over = True
            return
        logger.warning(f"{TT_RUN_PREFIX} the launcher (pid {self.proc.pid}) is still running at teardown; forcing it")
        self.forced_why = f"tt-run failed ({exc_type.__name__})"
        for sig in (signal.SIGINT, signal.SIGKILL):
            try:
                self.proc.send_signal(sig)
                self.proc.wait(timeout=KILL_GRACE_S)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue

    def _wake(self) -> None:
        """Wake wait() (from the stderr pump: a rank's stop line, a rank's MPI_Abort)."""
        with self._wake_lock:
            if self._wake_fd is not None:
                try:
                    os.write(self._wake_fd, b"\0")
                except OSError:
                    pass  # the pipe is full: wait() is waking anyway

    def _pump_stderr(self) -> None:
        """Re-emit the launcher's stderr, keep its last lines, and note an MPI_Abort banner or a rank's stop line."""
        try:
            for line in self.proc.stderr:
                try:
                    sys.stderr.write(line)
                except (OSError, ValueError):
                    pass  # tt-run's own stderr is gone (a closed terminal): keep draining the launcher's
                self._stderr_tail.append(line)
                del self._stderr_tail[:-400]
                if self._guard.relay_checkpoint(line):
                    continue
                if prrte.MPI_ABORT_BANNER in line:
                    self._abort_seen = True
                    self._wake()
                if "[rank " in line:
                    m = _STOP_LINE.search(line)
                    if m:
                        self._rank_stopped(m)
                        self._wake()
                    if self.launch_timeout and self.expected_ranks:
                        self._guard.relay_legacy_start(line)
                    if _MPI_MISMATCH in line:
                        h = re.search(r"\(on (\S+)\)", line)
                        host = h.group(1) if h else "a host"
                        if host not in self._mismatch_said:
                            self._mismatch_said.add(host)
                            logger.warning(
                                f"{TT_RUN_PREFIX} MPI versions differ across the job's hosts ({host}: see the line above): "
                                "a mixed Open MPI install is unsupported; the job goes on"
                            )
                            github_annotation("warning", f"tt-run: mixed Open MPI install on {host}", line.strip())
        except OSError:
            pass

    def launcher_stderr(self) -> str:
        """The launcher's last stderr lines, once its pipe is drained."""
        if self._pump is not None:
            self._pump.join(timeout=LAUNCHER_STDERR_DRAIN_S)
        return "".join(self._stderr_tail)

    def _rank_stopped(self, m: re.Match) -> None:
        """A rank stopped the job: the stop grace now applies. A stop for a failed peer is only a symptom, so the
        dead rank's own line replaces it."""
        if self.rank_stop is not None and not (self._is_peer_failure(self.rank_stop) and not self._is_peer_failure(m)):
            return
        replaced = self.rank_stop is not None
        self.rank_stop = m
        if replaced or m["then"] != "stopping the job":
            return  # notify: the rank failed, the job goes on
        if self.stop_t0 is None:
            self.stop_reason = "rank"
            self.stop_t0 = time.monotonic()
            self.stop_sent = True
            if self.proc is not None and self.proc.poll() is not None:
                return  # read after the launcher exited (the drain): the job is already over
            if RankReport.from_stop_line(m).category is Category.ROCE and isinstance(transports.active, RoceTransport):
                logger.info(
                    f"{TT_RUN_PREFIX} {m['host']} cannot carry RoCE ({m['reason']}): its rank stopped the RoCE launch "
                    "before any program ran; the job runs again over TCP"
                )
                return
            logger.warning(
                f"{TT_RUN_PREFIX} rank {m['rank']} on {m['host']} stopped the job ({m['reason']}): its wrapper sends "
                f"SIGTERM to every rank; waiting up to {self.grace:g} s for them to exit (Ctrl-C to force)"
            )

    def _start_guard(self) -> None:
        """Start tt-run-guard next to a prterun launcher, in its own session: it stops the job if tt-run dies."""
        if not (self.direct or prrte.is_mpi_launcher(self.cmd[0])):
            return
        check_startup = bool(self.launch_timeout and self.expected_ranks)
        guard = find_tt_run_guard_executable()
        if guard is None:
            if check_startup:
                logger.warning(f"{TT_RUN_PREFIX} --launch-timeout requires a built tt-run-guard")
            else:
                logger.debug(f"{TT_RUN_PREFIX} no tt-run-guard: the job is not guarded against tt-run being killed")
            return
        args = [guard, str(self.proc.pid)]
        if self._helper and not self.direct:
            args.append(self._helper)
        args.extend(["--stop-grace", f"{self.grace:g}"])
        if check_startup and find_tt_run_rank_executable() is not None:
            args.extend(["--launch-timeout", str(self.launch_timeout), "--expected-ranks", str(self.expected_ranks)])
        self._guard.start(args, self.proc.stderr.fileno(), _child_environment(), self._handle_rank_report)

    def _handle_rank_report(self, report: RankReport) -> None:
        if report.code in (ReportCode.LAUNCH_TIMEOUT, ReportCode.MPI_INIT_TIMEOUT):
            self.launch_report = report
            self._wake()
        elif report.category == Category.CHECKPOINT:
            if self.on_checkpoint is not None:
                try:
                    self.on_checkpoint(report)
                except Exception:
                    logger.exception("Checkpoint callback failed; disabling it for this launch")
                    self.on_checkpoint = None
        else:
            self._reports.append(report)

    @property
    def reports(self) -> List[RankReport]:
        """What the ranks reported: through the guard, else the failed rank's stop line."""
        if self._reports:
            return list(self._reports)
        return [RankReport.from_stop_line(self.rank_stop)] if self.rank_stop is not None else []

    def _relay(self, signum, frame) -> None:
        # Only record it: the first stop signal makes wait() send SIGTERM to every rank, a second one makes it force.
        # The original signal is kept for the exit-code contract (128 + it).
        self.forwarded.append(signum)

    def _hangup(self, signum, frame) -> None:
        # Only record it: the job goes on; wait() says so once.
        self.hangups += 1

    def _pass(self, signum, frame) -> None:
        # Only record it: wait() passes it on to every rank (PASSED_SIGNALS).
        self.passed.append(signum)

    def _pass_on(self) -> None:
        """Pass the signals tt-run received since the last poll on to every rank, in order (a burst of one signal, a
        window being resized, goes once). After SIGTSTP tt-run pauses itself too, as Ctrl-Z expects."""
        pending = []
        while self.passed:  # one by one: a signal handled meanwhile is appended, never lost
            signum = self.passed.pop(0)
            if signum in pending and signum not in (signal.SIGTSTP, signal.SIGCONT):
                continue  # a burst (a window being resized) goes once; a pause and a resume keep their order
            pending.append(signum)
        for i, signum in enumerate(pending):
            if len(self.forwarded) > self._stops_handled:
                self.passed[:0] = pending[i:]  # a stop arrived: it goes first, these after it
                return
            if i > 0 and pending[i - 1] == signum:
                continue
            name = signal.Signals(signum).name
            why = self._signal_ranks(signum)
            if why and signum in LAUNCHER_FORWARDED_SIGNALS:
                try:
                    self.proc.send_signal(signum)  # prterun forwards this one to every rank itself
                    logger.info(f"{TT_RUN_PREFIX} {name} received: passed it on to all ranks through the launcher")
                except ProcessLookupError:
                    pass
            elif why:
                logger.warning(f"{TT_RUN_PREFIX} {name} received, could not pass it on to the ranks: {why}")
                continue
            else:
                logger.info(f"{TT_RUN_PREFIX} {name} received: passed it on to all ranks")
            if signum == signal.SIGTSTP:
                logger.warning(f"{TT_RUN_PREFIX} the job is paused; fg or bg resumes it (the ranks get SIGCONT)")
                self._pause_self()

    def _pass_to(self, leftovers: Dict[int, int]) -> float:
        """Pass the signals tt-run received on to these processes directly (through their pidfds): the job's leftovers
        once the launcher has returned, when there is no job control left to reach them through. Returns the seconds
        tt-run was paused."""
        pending, self.passed[:] = list(self.passed), []
        paused = 0.0
        pids = [
            pid for pid in leftovers if self._parent(pid) not in leftovers
        ]  # as the ranks got it, not their children
        for i, signum in enumerate(pending):
            if i > 0 and pending[i - 1] == signum:
                continue
            # The launcher is gone, so their process group is orphaned and the kernel drops a SIGTSTP: pause with SIGSTOP.
            send = signal.SIGSTOP if signum == signal.SIGTSTP else signum
            for pid in pids:
                try:
                    _pidfd_send_signal(leftovers[pid], send)
                except ProcessLookupError:
                    pass
            if pids:
                name = signal.Signals(signum).name
                logger.info(
                    f"{TT_RUN_PREFIX} {name} received: passed it on to the {len(pids)} process(es) still exiting"
                )
            if signum == signal.SIGTSTP:
                t = time.monotonic()
                self._pause_self()
                paused += time.monotonic() - t
        return paused

    @staticmethod
    def _parent(pid: int) -> int:
        """The parent pid of a process, or 0 when it is gone."""
        try:
            with open(f"/proc/{pid}/stat") as f:
                return int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return 0

    @staticmethod
    def _pause_self() -> None:
        """Pause tt-run as Ctrl-Z would have without the handler; the shell's fg / bg sends SIGCONT."""
        os.kill(os.getpid(), signal.SIGSTOP)

    def _begin_stop(self, reason: str, said: str, then: str) -> None:
        """Stop the job: SIGTERM to every rank on every host through PRRTE job control (prterun does not abort, no
        SIGKILL follows), then the stop grace. If it cannot be sent, force at once."""
        self.stop_reason, self.stop_t0 = reason, time.monotonic()
        why = self._signal_ranks(signal.SIGTERM)
        if why:
            self._force(f"{said}, could not reach prterun: {why}", 0)
            return
        self.stop_sent = True
        logger.warning(
            f"{TT_RUN_PREFIX} {said}: sent SIGTERM to all ranks; waiting up to {self.grace:g} s for them to exit{then}"
        )

    def _signal_ranks(self, signum: int) -> str:
        """``signum`` to every rank on every host through PRRTE job control. Returns "" when sent, else why not."""
        if self.direct:  # one process, no launcher between: signal it (its tt-run-rank passes it on)
            try:
                self.proc.send_signal(signum)
            except ProcessLookupError:
                pass
            return ""
        if self._helper is None:
            return self._helper_why
        uri = self.prterun_tool_uri(self.proc.pid)
        if uri is None:
            return f"no rendezvous file for prterun pid {self.proc.pid}"
        try:
            r = subprocess.run(
                [self._helper, "--uri", uri, "--signal", str(int(signum))],
                env=_child_environment(),
                capture_output=True,
                text=True,
                timeout=SIGNAL_HELPER_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"the signal tool timed out after {SIGNAL_HELPER_TIMEOUT_S:.0f} s"
        except OSError as e:
            return f"the signal tool could not run: {e}"
        if r.returncode != 0:
            return f"the signal tool exited {r.returncode}: {(r.stderr or r.stdout).strip()[-200:]}"
        return ""

    def _force(self, why: str, elapsed: float) -> None:
        """PRRTE's kill path: SIGINT to the launcher (every rank on every host gets SIGTERM, then SIGKILL 250 ms
        later). Said once, with what it means for the devices."""
        self.forced_why = why
        self._kill_at = time.monotonic() + KILL_GRACE_S
        logger.error(
            f"{TT_RUN_PREFIX} job forced down after {elapsed:.0f} s ({why}): the launcher killed every rank (SIGTERM, "
            f"then SIGKILL 250 ms later) without a graceful shutdown, so devices may be left unhealthy. Run tt-smi -r "
            f"on every host of the job before the next run."
        )
        try:
            self.proc.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass

    def _restore_handlers(self) -> None:
        for s, h in self._previous_handlers.items():
            signal.signal(s, h)

    def wait(self) -> int:
        """Wait for the launcher and return its code (a signal death as 128 + it), acting only on events: a signal at
        tt-run, a rank's stop line or MPI_Abort, the --job-timeout, the grace running out."""
        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_r, False)
        os.set_blocking(wake_w, False)
        with self._wake_lock:
            self._wake_fd = wake_w
        previous_wakeup = signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)  # every handled signal wakes it
        previous_chld = signal.signal(signal.SIGCHLD, lambda *_: None)  # so does the launcher's exit
        try:
            return self._wait(wake_r)
        finally:
            signal.signal(signal.SIGCHLD, previous_chld)
            signal.set_wakeup_fd(previous_wakeup)
            with self._wake_lock:
                self._wake_fd = None
            os.close(wake_r)
            os.close(wake_w)

    def _wait(self, wake_r: int) -> int:
        while True:
            rc = self.proc.poll()
            if rc is not None:
                return 128 - rc if rc < 0 else rc
            now = time.monotonic()
            # A stop first, each one counted (two Ctrl-Cs in one wake force), then the signals passed on.
            while len(self.forwarded) > self._stops_handled:
                self._stops_handled += 1
                name = signal.Signals(self.forwarded[self._stops_handled - 1]).name
                if self.stop_t0 is None:
                    self._begin_stop("signal", f"{name} received", " (Ctrl-C again to force)")
                elif not self.forced_why:
                    first = self._stops_handled == 1  # the job was already stopping because a rank stopped it
                    why = f"{name} received while the job was stopping" if first else f"second {name}"
                    self._force(why, now - self.stop_t0)
            if self.passed:
                self._pass_on()
            if self.hangups > self._hangups_said:
                self._hangups_said = self.hangups
                logger.warning(
                    f"{TT_RUN_PREFIX} SIGHUP received (the terminal closed?): the job keeps running under tt-run "
                    f"(pid {os.getpid()}); stop it with kill -INT {os.getpid()}"
                )
            if self.launch_report is not None and self.stop_t0 is None:
                self._begin_stop("launch", self.launch_report.message, ", then forcing")
            if self.job_timeout is not None and self.stop_t0 is None and now - self.t0 >= self.job_timeout:
                self._begin_stop(
                    "timeout", f"the job reached its --job-timeout of {self.job_timeout:g} s", ", then forcing"
                )
            if self.stop_sent and not self.forced_why and now - self.stop_t0 >= self.grace:
                self._force(f"ranks did not exit within {self.grace:g} s", now - self.stop_t0)
            if self._abort_seen and self._kill_at is None:
                self._kill_at = now + KILL_GRACE_S
            if self._kill_at is not None and now >= self._kill_at:
                if self.forced_why:
                    logger.error(
                        f"{TT_RUN_PREFIX} the launcher (pid {self.proc.pid}) did not exit {KILL_GRACE_S:.0f} s after "
                        "the force; killing it (SIGKILL)"
                    )
                else:
                    logger.error(
                        f"{TT_RUN_PREFIX} the launcher (pid {self.proc.pid}) is still up {KILL_GRACE_S:.0f} s after a "
                        "rank's MPI_Abort (openpmix/prrte#2815); killing it (SIGKILL)"
                    )
                try:
                    self.proc.kill()
                except ProcessLookupError:
                    pass
                rc = self.proc.wait()
                if not self.forced_why:  # a rank aborted and the launcher had to be ended: the abort's code, else 1
                    m = re.search(r"Errorcode: (-?\d+)", "".join(self._stderr_tail))
                    return int(m.group(1)) % 256 or 1 if m else 1
                return 128 - rc if rc < 0 else rc
            # Sleep until the next deadline, or until something happens.
            deadlines = [self._kill_at]
            if self.job_timeout is not None and self.stop_t0 is None:
                deadlines.append(self.t0 + self.job_timeout)
            if self.stop_sent and not self.forced_why:
                deadlines.append(self.stop_t0 + self.grace)
            deadlines = [d for d in deadlines if d is not None]
            select.select([wake_r], [], [], max(0.0, min(deadlines) - now) if deadlines else None)
            try:
                while os.read(wake_r, 512):
                    pass
            except BlockingIOError:
                pass

    def _survivors(self) -> List[int]:
        """Live pids of this job on this host — session id catches the ranks, process group catches a re-sessioned
        launcher — excluding this harness and the launcher itself. Best effort: /proc is racy."""
        out = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as fh:
                    fields = fh.read().rsplit(")", 1)[1].split()
                pgrp, session = int(fields[2]), int(fields[3])  # after comm: state ppid pgrp session ...
                pid = int(d)
                if fields[0] == "Z":
                    continue  # already exited, only waiting for its parent to reap it: not a survivor
                if (session == self.sid or pgrp == self.pgid) and pid != os.getpid() and pid != self.proc.pid:
                    out.append(pid)
            except (OSError, IndexError, ValueError):
                continue
        return out

    def _end_survivors(self) -> None:
        """End what the launcher left on this host: wait the grace after a clean finish (none after a stop), then
        SIGTERM, then SIGKILL KILL_GRACE_S later.

        TODO(https://github.com/tenstorrent/tt-metal/issues/66310): this sweeps the launch host only. On other hosts a
        rank whose daemon died is stopped by its tt-run-rank wrapper; a cross-host reaper for the rest is that issue
        (not part of the rank side, https://github.com/tenstorrent/tt-metal/pull/64546)."""
        if self._handed_over:
            return  # the guard is stopping the job; its ranks are not leftovers
        failed = self.proc is not None and self.proc.returncode not in (None, 0)
        stopping = self.forwarded or self.forced_why or self.stop_sent or self._abort_seen or failed
        settle_s = 0.0 if stopping else self.grace
        if not self._survivors():
            return  # nothing of the job is left: no pidfd is opened at all
        try:
            self._end_watched(stopping, settle_s)
        finally:
            self._close_pidfds()

    def _end_watched(self, stopping, settle_s: float) -> None:
        """_end_survivors' body, on the leftovers' pidfds (see _watch)."""
        survivors = self._watch(self._survivors())
        if survivors and settle_s:
            logger.warning(
                f"{TT_RUN_PREFIX} {len(survivors)} process(es) of the job still running on {socket.gethostname()} "
                f"after the launcher returned; waiting up to {settle_s:g} s (--stop-grace) for them to exit "
                "(Ctrl-C to end them now)"
            )
            wake_r, wake_w = os.pipe()
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            previous_wakeup = signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)  # every handled signal wakes it
            settle_t0 = time.monotonic()
            deadline = settle_t0 + settle_s
            try:
                # Let a rank still in its exit path leave on its own. Only a stop (Ctrl-C, SIGTERM) ends the wait
                # early; any other signal goes on to these processes, as it would have to the ranks, and the wait goes
                # on (a Ctrl-Z pauses its clock too).
                while survivors and not self.forwarded and time.monotonic() < deadline:
                    self._wait_gone(list(survivors.values()), deadline - time.monotonic(), wake_r)
                    try:
                        while os.read(wake_r, 512):
                            pass
                    except BlockingIOError:
                        pass
                    survivors = {p: fd for p, fd in self._watch(self._survivors()).items() if self._alive(fd)}
                    deadline += self._pass_to(survivors)
            finally:
                signal.set_wakeup_fd(previous_wakeup)
                os.close(wake_r)
                os.close(wake_w)
            settle_s = time.monotonic() - settle_t0  # what it waited, for the message below
            stopping = stopping or self.forwarded
            survivors = {p: fd for p, fd in self._watch(self._survivors()).items() if self._alive(fd)}
        if not survivors:
            return
        detail = "\n".join(self._describe(pid) for pid in survivors)
        if stopping:
            # The job was already being stopped or had failed. Ranks the launcher had not finished reaping are
            # expected cleanup, not a leak — end them, but do not cry "leak".
            logger.warning(
                f"{TT_RUN_PREFIX} ending {len(survivors)} straggler(s) the launcher left on "
                f"{socket.gethostname()} after a signalled teardown:\n{detail}"
            )
        else:
            # A clean launcher exit that still left ranks alive is the genuine anomaly.
            logger.critical(
                f"{TT_RUN_PREFIX} the launcher exited cleanly while {len(survivors)} process(es) of its job were "
                f"still alive on {socket.gethostname()} after {settle_s:.0f}s — a leak (the launcher should have "
                f"torn the job down itself). Ending them:\n{detail}"
            )
        self.ended = list(survivors)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for fd in survivors.values():
                try:
                    _pidfd_send_signal(fd, sig)  # this process, never another that reuses its pid
                except ProcessLookupError:
                    pass
            self._wait_gone(list(survivors.values()), KILL_GRACE_S)
            survivors = {p: fd for p, fd in survivors.items() if self._alive(fd)}
            if not survivors:
                return

    @staticmethod
    def _describe(pid: int) -> str:
        """One diagnostic line for a leaked pid — what it is and where it is stuck — best effort over racy /proc."""

        def read(path: str) -> str:
            try:
                with open(path) as fh:
                    return fh.read()
            except OSError:
                return "?"

        cmd = read(f"/proc/{pid}/cmdline").replace("\0", " ").strip() or "?"
        wchan = read(f"/proc/{pid}/wchan").strip()  # the kernel function it is blocked in ("0" if runnable)
        try:
            state = read(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()[0]  # R/S/D/Z, after the comm field
        except (IndexError, ValueError):
            state = "?"
        return f"  pid {pid} state={state} wchan={wchan} cmd={cmd}"


def run_launcher(
    cmd: List[str],
    cwd: Path,
    job_timeout: Optional[float] = None,
    prrte_timeout: bool = False,
    env: Optional[Dict[str, str]] = None,
    direct: bool = False,
    launch_timeout: Optional[float] = None,
    expected_ranks: Optional[int] = None,
    *,
    on_checkpoint: Optional[Callable[[RankReport], None]] = None,
    stop_grace: Optional[float] = None,
) -> int:
    """Run the launcher until the job is gone and return its code: the failing rank's, 128 + a signal at tt-run,
    241 at a timeout, never 0 with a rank left alive. Logs one `job end:` line. prrte_timeout: --mpi-args set PRRTE's
    own --timeout (its 241 is then that timeout, not a rank's code). env: the launcher's environment (default tt-run's
    own). direct: cmd is one process, not an MPI launcher (the offline Phase 1); it is stopped and signalled directly.
    on_checkpoint receives decoded guard checkpoints on the report reader thread. It must return promptly.
    """
    with LaunchedJob(
        cmd, cwd, job_timeout, env, direct, launch_timeout, expected_ranks, on_checkpoint, stop_grace=stop_grace
    ) as job:
        rc = job.wait()
    # __exit__ has torn the job down (handlers restored, leftover ranks ended, shm swept). Classify the result,
    # say it once, and end with one summary line every run has.
    elapsed, origin, message = time.monotonic() - job.t0, "", ""
    launcher_stderr = job.launcher_stderr()  # drained first: a rank's stop line may be the last thing it wrote
    roce = [r for r in job.reports if r.category is Category.ROCE]
    # A stop at tt-run or a launch/job deadline takes priority over the RoCE fallback.
    if (
        roce
        and not job.forwarded
        and job.stop_reason not in ("launch", "timeout")
        and isinstance(transports.active, RoceTransport)
    ):
        raise RoceTransport.Unusable("; ".join(sorted({f"{r.host}: {r.message}" for r in roce})))
    if job.stop_reason == "launch":
        rc, cause = LAUNCH_TIMEOUT_EXIT_CODE, "launch-timeout"
        outcome = "forced" if job.forced_why else "stopped"
        if job.launch_report.code == ReportCode.MPI_INIT_TIMEOUT:
            logger.error(f"{TT_RUN_PREFIX} {job.launch_report.message}. tt-run returns {rc}.")
        else:
            hosts = re.search(r"(?:--host|-host|-H)\s+(\S+)", " ".join(cmd))
            logger.error(
                f"{TT_RUN_PREFIX} the launch did not complete: ranks {job.launch_report.detail} never started "
                f"(hosts of the job: {hosts.group(1) if hosts else 'the rankfile'}). A host's MPI daemon came up but "
                f"never finished launching, or the program could not be started there. Check that host's ssh login, "
                f"its Open MPI/PMIx install and version, and the checkout and Python environment there. "
                f"tt-run returns {rc}."
            )
    elif job.stop_reason == "timeout":  # tt-run stopped the job at its --job-timeout
        rc, cause = PRTE_TIMEOUT_EXIT_CODE, "--timeout"
        outcome = "forced" if job.forced_why else "stopped"
        if not job.forced_why:
            logger.warning(
                f"{TT_RUN_PREFIX} job stopped at its --job-timeout of {job.job_timeout:g} s: every rank was sent SIGTERM "
                f"and exited. tt-run returns {rc}."
            )
    elif job.rank_stop is not None and not job.forwarded:  # a rank failed: its code, and it is named
        m = job.rank_stop
        r, host, pid, reason, code = m["rank"], m["host"], m["pid"], m["reason"], m["code"]
        rc, origin, cause = int(code), f"rank {r} on {host}", "rank failure"
        if job.forced_why:
            outcome, others = "forced", "the other ranks did not all exit in time and were killed"
        elif m["then"] == "the job goes on":
            outcome, others = "failed", "the other ranks went on (--on-peer-exit notify)"
        else:
            outcome, others = "failed", "the other ranks were sent SIGTERM and exited"
        message = f"rank {r} on {host} (pid {pid}): {reason}; {others}. tt-run returns {rc}."
        logger.error(f"{TT_RUN_PREFIX} {message}")
    elif job.forwarded:  # stopped at tt-run: the code is the stop's, whatever the ranks died of
        rc = 128 + job.forwarded[0]
        cause = signal.Signals(job.forwarded[0]).name
        outcome = "forced" if job.forced_why else "stopped"
    elif rc == PRTE_TIMEOUT_EXIT_CODE and prrte_timeout:  # PRRTE's own --timeout (from --mpi-args) killed every rank
        logger.error(
            f"{TT_RUN_PREFIX} job forced down after {elapsed:.0f} s (PRRTE --timeout from --mpi-args): the launcher killed "
            "every rank (SIGTERM, then SIGKILL 250 ms later) without a graceful shutdown, so devices may be left "
            f"unhealthy. Run tt-smi -r on every host of the job before the next run. tt-run returns {rc}."
        )
        outcome, cause = "forced", "--timeout"
    elif rc != 0 or prrte.DAEMON_LOST_BANNER in launcher_stderr:  # prterun exits 0 after losing a daemon
        rc = rc or 1
        message, origin = LaunchedJob.describe_rank_failure(launcher_stderr, rc)
        logger.error(f"{TT_RUN_PREFIX} {message}")
        outcome, cause = "failed", "rank failure"
    elif job.ended:  # the launcher reported success but left ranks alive -> a failure (logged as a leak)
        rc, outcome, cause = 1, "failed", "leak"
    else:
        outcome, cause = "clean", "none"
    line = f"{TT_RUN_PREFIX} job end: outcome={outcome} exit={rc} cause={cause} elapsed={elapsed:.1f}s"
    line += f" origin={origin}" if origin else ""
    {"clean": logger.info, "stopped": logger.warning}.get(outcome, logger.error)(line)
    if outcome != "clean":
        github_annotation(
            "error" if outcome in ("failed", "forced") else "warning",
            f"tt-run: job {outcome} ({cause}" + (f", {origin}" if origin else "") + ")",
            line[len(TT_RUN_PREFIX) + 1 :] + (f": {message}" if message else ""),
        )
    return rc
