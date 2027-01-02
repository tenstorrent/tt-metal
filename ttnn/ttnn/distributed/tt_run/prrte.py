# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PRRTE launcher discovery, session cleanup, and failure diagnostics."""

from __future__ import annotations

import glob
import os
import re
import shutil
import signal
import socket
import stat
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

from loguru import logger

from . import TT_RUN_PREFIX


def _plain_mpirun_beside(launcher: str) -> Optional[str]:
    """Return the ``mpirun`` executable installed beside ``launcher`` (after resolving symlinks), or ``None``.

    ``mpirun-ulfm`` is a symlink to the ULFM-capable ``mpirun`` (tenstorrent/ompi .deb and current Docker
    images), but older Docker images shipped it as a shell wrapper that execs the sibling ``mpirun`` with
    ``--with-ft ulfm``. In both layouts the plain launcher of that Open MPI installation is ``<resolved dir>/mpirun``.
    """
    try:
        resolved = Path(launcher).resolve(strict=True)
    except OSError:
        return None
    candidate = resolved.with_name("mpirun")
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def default_mpi_launcher() -> str:
    """Get the MPI launcher executable for the current PATH.

    ``mpirun-ulfm`` on ``PATH`` locates the ULFM-capable Open MPI installation that tt-metal links against, but
    the launcher returned is that installation's plain ``mpirun``, never the ``mpirun-ulfm`` wrapper itself.

    Such a wrapper adds ``--with-ft ulfm``, which makes PRRTE treat the job as recoverable: a rank killed by a
    signal (SIGABRT from ``TT_FATAL``, SIGSEGV, ...) no longer aborts the job, surviving ranks keep waiting, and
    ``mpirun`` can exit 0 even when every rank crashed, so a failing CI step reports success
    (https://github.com/tenstorrent/tt-metal/issues/57698). Nothing later on the command line can turn that
    mode off again. Programs that recover from rank failures themselves can opt in with
    ``--mpi-args "--with-ft ulfm"``.

    Falls back to ``mpirun-ulfm`` itself when no sibling ``mpirun`` exists, and to ``mpirun`` when neither is found.
    """
    ulfm_launcher = shutil.which("mpirun-ulfm")
    if not ulfm_launcher:
        logger.warning(f"{TT_RUN_PREFIX} mpirun-ulfm not found in PATH, falling back to mpirun")
        return "mpirun"

    plain_launcher = _plain_mpirun_beside(ulfm_launcher)
    if plain_launcher is None:
        logger.warning(
            f"{TT_RUN_PREFIX} No mpirun found next to {ulfm_launcher}; launching with it directly. "
            "If it enables ULFM (--with-ft ulfm), crashed ranks may not be reflected in tt-run's exit code."
        )
        return ulfm_launcher
    return plain_launcher


def has_mca_param(mpi_args: List[str], param_name: str) -> bool:
    """Return True if --mca/-mca specifies a given MCA parameter."""
    i = 0
    while i < len(mpi_args):
        arg = mpi_args[i]

        if arg in ("--mca", "-mca"):
            if i + 1 < len(mpi_args):
                mca_key = mpi_args[i + 1]
                if mca_key == param_name or mca_key.startswith(f"{param_name}="):
                    return True
                i += 3
                continue
            i += 1
            continue

        if arg.startswith("--mca=") or arg.startswith("-mca="):
            mca_key = arg.split("=", 1)[1]
            if mca_key == param_name or mca_key.startswith(f"{param_name}="):
                return True

        i += 1

    return False


def is_mpi_launcher(executable: str) -> bool:
    return os.path.basename(executable).startswith(("mpirun", "prterun", "mpiexec"))


# fixed: an unmapped /dev/shm segment younger than this may be a starting job's, so the sweep leaves it.
SHM_MIN_STALE_AGE_S = 30.0

# The names a launcher's PRRTE session directory starts with: mpirun execs prterun, or prte when Open MPI was built
# against an external PRRTE.
PRRTE_LAUNCHERS = ("prterun", "prte")

# prterun's banner after a rank's MPI_Abort; a prterun still up KILL_GRACE_S later is killed (openpmix/prrte#2815).
MPI_ABORT_BANNER = "MPI_ABORT was invoked"

# prterun's banner when a host's daemon died: prterun still exits 0, so tt-run fails the job itself.
DAEMON_LOST_BANNER = "PRTE has lost communication with a remote daemon"

# prterun's banner when a daemon came up but could not run the program there (the checkout, the environment or the
# build is missing on that host).
_EXEC_FAILED = re.compile(
    r"unable to launch the specified application as it (lacked permissions to execute|could not access or execute)"
    r" an executable: Executable: (\S+) Node: (\S+) while attempting to start process rank (\d+)"
)
# prted's own line when it cannot start on a host (a library or the binary missing there): shown instead of the
# generic daemon-lost text, since no rank ever ran.
_DAEMON_START_ERRORS = (
    "error while loading shared libraries",
    "command not found",
    "No such file or directory",
    "Permission denied",
)

_KILLED_OTHERS = (
    "the launcher then killed the other ranks (SIGTERM, then SIGKILL 250 ms later), so devices may be left unhealthy"
)


def _owned(path: str) -> bool:
    """Whether ``path`` is this user's own entry, not a symlink: the only kind tt-run reads or removes in a shared
    directory (/tmp, /dev/shm)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return st.st_uid == os.getuid() and not stat.S_ISLNK(st.st_mode)


def _host_names() -> List[str]:
    """This host's names as PRRTE writes them in its session directory: without the domain (its default), and full."""
    full = socket.gethostname()
    return sorted({full.split(".")[0], full})


def prterun_tool_uri(prterun_pid: int) -> Optional[str]:
    """prterun's PMIx URI for tools (the first line of its rendezvous file), or None. Only this user's own
    directory and file count, so another user cannot redirect the stop."""
    uid = os.getuid()
    found = []
    for host in _host_names():  # this host's: TMPDIR may be shared storage
        for t in PRRTE_LAUNCHERS:
            found += glob.glob(f"{tempfile.gettempdir()}/{t}.{host}.{prterun_pid}.{uid}/pmix.*.tool.{prterun_pid}")
    for f in found:
        if not (_owned(os.path.dirname(f)) and _owned(f)):
            continue
        try:
            with open(f) as fh:
                uri = fh.readline().strip()
        except OSError:
            continue
        if uri:
            return uri
    return None


def describe_rank_failure(launcher_stderr: str, rc: int) -> Tuple[str, str]:
    """(message, origin) for a job a rank failed, read from prterun's own banner (its line wrapping undone):
    which rank, on which host when prterun says, how it ended, and what happened to the other ranks."""
    t = re.sub(r"\s+", " ", launcher_stderr)
    tail = f"{_KILLED_OTHERS} — run tt-smi -r on every host of the job. tt-run returns {rc}."
    if DAEMON_LOST_BANNER in t:
        h = re.search(r"Remote daemon: \S+ on node (\S+)", t)
        where = h.group(1) if h else "a remote host"
        daemon = re.compile(rf"^{re.escape(where)}:\s+(?:bash:\s+)?(?:\S*/)?prted:\s+")
        start_error = next(
            (
                line
                for line in launcher_stderr.splitlines()
                if h and daemon.match(line) and any(e in line for e in _DAEMON_START_ERRORS)
            ),
            None,
        )
        if h and not start_error and rc == 127:
            # SSH can forward the loader error without a host prefix, immediately before PRRTE's banner.
            before_banner = launcher_stderr.partition(DAEMON_LOST_BANNER)[0].rstrip("\r\n- \t")
            last_line = before_banner.rsplit("\n", 1)[-1]
            if last_line.startswith("prted: error while loading shared libraries:"):
                start_error = last_line
        if start_error:
            return (
                f"host {where} cannot take part: its MPI daemon could not start ({start_error!r}). No rank ran. "
                f"Install Open MPI and PMIx on {where} at the same version as the launch host, or fix PATH and "
                f"LD_LIBRARY_PATH for ssh logins there. tt-run returns {rc}.",
                f"daemon on {where}",
            )
        return (
            f"the launcher lost its daemon on {where} and ended the job (the ranks there were stopped by their "
            f"wrappers); {tail}",
            f"daemon on {where}",
        )
    x = _EXEC_FAILED.search(t)
    if x:
        why, exe, node, rank = x.groups()
        return (
            f"host {node} cannot take part: the program could not be started there ({exe}: {why}) while starting "
            f"rank {rank}. No rank ran there and the launcher stopped the job. Sync the checkout, the build "
            f"(tt-run-rank) and the Python environment on {node}. tt-run returns {rc}.",
            f"rank {rank} on {node}",
        )
    m = re.search(r"MPI_ABORT was invoked on rank (\d+) .*?Errorcode: (-?\d+)", t)
    if m:
        h = re.search(rf"process rank {m.group(1)} with PID \d+ on node (\S+) calling", t)
        where = f" on {h.group(1)}" if h else ""
        return (
            f"rank {m.group(1)}{where} called MPI_Abort (error code {m.group(2)}); {tail}",
            f"rank {m.group(1)}{where}",
        )
    m = re.search(r"process rank (\d+) with PID (\d+) on node (\S+) exited on signal (\d+)", t)
    if m:
        r, pid, host, n = m.groups()
        try:
            name = signal.Signals(int(n)).name
        except ValueError:
            name = "unknown signal"
        return f"rank {r} on {host} (pid {pid}) was killed by signal {n} ({name}); {tail}", f"rank {r} on {host}"
    m = re.search(r"process rank (\d+) with PID (\d+) on node (\S+) exiting improperly", t)
    if m:
        r, pid, host = m.groups()
        return f"rank {r} on {host} (pid {pid}) exited without calling MPI_Finalize; {tail}", f"rank {r} on {host}"
    m = re.search(r"The first process to do so was: Process name: \[[^\]]*,(\d+)\] Exit code: (-?\d+)", t)
    if m:
        return f"rank {m.group(1)} exited with code {m.group(2)}; {tail}", f"rank {m.group(1)}"
    return (
        f"a rank failed (launcher exit {rc}) but its banner was not recognised; see the launcher output above. "
        f"tt-run returns {rc}.",
        "",
    )


def remove_stale_launcher_leftovers() -> int:
    """Remove this user's leftovers of a killed job: unmapped /dev/shm segments older than
    SHM_MIN_STALE_AGE_S and PRRTE session directories whose launcher is gone."""
    host, uid, removed, now = socket.gethostname(), os.getuid(), 0, time.time()
    # Open MPI /dev/shm segments that no live process maps.
    mine = glob.glob(f"/dev/shm/sm_segment.{host}.{uid}.*")
    if mine:
        mapped = set()
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/maps") as fh:
                    for line in fh:
                        if "sm_segment." in line:
                            mapped.add(line.rsplit(" ", 1)[1].strip())
            except OSError:
                continue
        for seg in mine:
            if seg in mapped or not _owned(seg):
                continue
            try:
                # Uncertain ownership: a just-created segment may be a concurrent same-user job's that has not
                # mapped it yet (shm_open and mmap are not atomic). Sweep only one that has sat unmapped past
                # SHM_MIN_STALE_AGE_S, i.e. long enough that it cannot be mid-startup — a genuine leak, not a race.
                if now - os.path.getmtime(seg) < SHM_MIN_STALE_AGE_S:
                    continue
                os.unlink(seg)
                removed += 1
            except OSError:
                pass
    # PRRTE session directories whose launcher pid is dead (prterun.<host>.<pid>.<uid>).
    tmp, hosts = tempfile.gettempdir(), _host_names()
    dirs = [d for t in PRRTE_LAUNCHERS for h in hosts for d in glob.glob(f"{tmp}/{t}.{h}.*.{uid}")]
    for d in dirs:  # this host's only: TMPDIR may be shared storage, where another host's job is alive
        if not _owned(d) or not os.path.isdir(d):
            continue
        try:
            pid = int(d.rsplit(".", 2)[-2])
        except (ValueError, IndexError):
            continue
        if os.path.exists(f"/proc/{pid}"):
            continue  # the launcher is still alive: a live job owns this directory
        shutil.rmtree(d, ignore_errors=True)
        if not os.path.exists(d):
            removed += 1
    if removed:
        logger.info(
            f"[tt-run] removed {removed} stale launcher leftover(s) of this user (shm segments / PRRTE session dirs)"
        )
    return removed
