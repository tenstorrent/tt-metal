#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt-run - MPI process launcher for TT-Metal and TTNN distributed applications."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import functools
import math
import os
import re
import select
import glob
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from enum import Enum, IntEnum
from typing import Callable, Dict, List, Literal, NamedTuple, Optional, Tuple, Union

import click
import yaml
from loguru import logger
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

# Constants. Timeouts are in seconds; "default" means it can be overridden (and says how), "fixed" means it cannot.

# --- timeouts --------------------------------------------------------------------------------------------------------
# default 120, override TT_RUN_STOP_GRACE_S: how long the ranks get to exit after a stop before tt-run forces the job
# (SIGINT to prterun: SIGTERM, then SIGKILL 250 ms later). There is no job clock unless tt-run --job-timeout is given.
STOP_GRACE_S = 120.0
# fixed: SIGKILL this long after tt-run signals a process to end it (a forced launcher with SIGINT; a leftover or a
# lingering prterun with SIGTERM).
KILL_GRACE_S = 10.0
# fixed: one call of the signal tool (tt-run-rank --uri), which asks prterun to signal every rank.
SIGNAL_HELPER_TIMEOUT_S = 5.0
# fixed: an unmapped /dev/shm segment younger than this may be a starting job's, so the sweep leaves it.
SHM_MIN_STALE_AGE_S = 30.0
# fixed: how long tt-run waits for the launcher's stderr to drain after it exits.
LAUNCHER_STDERR_DRAIN_S = 2.0
# fixed: `mpirun --version`, run to tell Open MPI's major version.
MPI_VERSION_PROBE_TIMEOUT_S = 10.0

# --- exit codes ------------------------------------------------------------------------------------------------------
PRTE_TIMEOUT_EXIT_CODE = 241  # a job stopped at tt-run's --job-timeout, or by PRRTE's own --timeout (its code)
LAUNCH_TIMEOUT_EXIT_CODE = 242  # a rank did not start its program or finish its reported MPI initialization
LAUNCH_TIMEOUT_S = 120.0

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

# --- the ranks' environment ------------------------------------------------------------------------------------------
# default, override LD_LIBRARY_PATH ({home} is the launch directory).
DEFAULT_LD_LIBRARY_PATH = "{home}/build/lib"

# default, override --tracy "-t <port>": rank r's Tracy server listens on this + r.
DEFAULT_TRACY_BASE_PORT = 8087

# Set before MPI_Init so it adds nothing to the environment: adding races Tracy's getenv threads (tt-metal #64717).
MPI_INIT_PRESET_ENV = {"PMIX_MCA_psec": "native", "IPATH_NO_BACKTRACE": "1", "HFI_NO_BACKTRACE": "1"}
# The launch host's Open MPI version (its token, e.g. 5.0.7rc2), forwarded to every rank as TT_RUN_LAUNCH_MPI:
# tt-run-rank compares it with its own host's libmpi and warns on a mismatch (a mixed install is unsupported).
LAUNCH_MPI_VERSION_ENV = "TT_RUN_LAUNCH_MPI"

# Open MPI aborts a job that sees both a TCP include and exclude list (exit 14); the launch line's wins over the env's.
_TCP_IF_PAIR = (("btl_tcp_if_include", "btl_tcp_if_exclude"), ("btl_tcp_if_exclude", "btl_tcp_if_include"))

# The names a launcher's PRRTE session directory starts with: mpirun execs prterun, or prte when Open MPI was built
# against an external PRRTE (a --roce-home install can be).
PRRTE_LAUNCHERS = ("prterun", "prte")

# Environment variable that carries the Factory System Descriptor (FSD) path. tt-run sets this per-rank from
# --factory-system-descriptor (managed the same way as TT_METAL_MOCK_CLUSTER_DESC_PATH: set explicitly in
# get_rank_environment() and blocklisted from parent-env passthrough). It is propagated to both Phase 1
# (generate_rank_bindings) and Phase 2 (the workload binary), where it is consumed via RTOptions
# (RunTimeOptions::get_factory_system_descriptor_path()).
FACTORY_SYSTEM_DESCRIPTOR_ENV_VAR = "TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH"

# Environment variable prefixes that should be automatically passed through to MPI processes
ENV_PASSTHROUGH_PREFIXES = (
    "TT_",  # TT-Metal/TTNN variables
    "ARCH_",  # Architecture variables (e.g., ARCH_NAME)
    "WH_",  # Wormhole-specific variables (e.g., WH_ARCH_YAML)
    "TTNN_",  # TTNN-specific variables (e.g., TTNN_CONFIG_OVERRIDES)
    "RELIABILITY_MODE",  # Fabric reliability mode: the one rtoptions env var without a TT_ prefix
    "DEEPSEEK_",  # DeepSeek model vars (e.g., DEEPSEEK_V3_HF_MODEL, DEEPSEEK_V3_CACHE)
    "MESH_",  # Mesh config (e.g., MESH_DEVICE)
)

# Environment variables that should NOT be passed through even if they match ENV_PASSTHROUGH_PREFIXES.
# These are either:
# 1. Explicitly managed by tt-run and derived from rank bindings (not parent environment)
# 2. Should only be set via rank binding env_overrides (e.g., TT_VISIBLE_DEVICES)
#
# TT_VISIBLE_DEVICES: Controls which PCIe devices are visible to a process. This must be set
# per-rank via env_overrides in rank bindings to ensure each MPI process sees only its assigned
# devices. Passing through from the parent environment would override per-rank device assignments
# configured by cluster descriptors and rank bindings, causing incorrect device visibility.
# See: tech_reports/Programming_Multiple_Meshes/Programming_Multiple_Meshes.md Section 5.2
#      scripts/scaleout/README_generate_cluster_descriptors.md
#
# Note: TT_METAL_HOME, TT_METAL_RUNTIME_ROOT, and TT_METAL_CACHE are NOT blocklisted because
# they are read from the parent environment (with fallbacks) and should be passed through to
# support NFS-based distributed workloads where all MPI ranks share the same python_venv.
ENV_BLOCKLIST = frozenset(
    {
        # Managed by tt-run - values derived from rank bindings, not parent environment
        "TT_MESH_ID",  # Mesh identifier from rank binding
        "TT_MESH_HOST_RANK",  # Host rank within mesh from rank binding
        "TT_MESH_GRAPH_DESC_PATH",  # Path to mesh graph descriptor from config
        "TT_RUN_ORIGINAL_CWD",  # Always set to ORIGINAL_CWD by tt-run
        "TT_RUN_RANK",  # Global MPI world rank from rank binding
        "TT_RUN_SUBCONTEXT_ID",  # Set when using merged rank-bindings mapping
        "TT_RUN_SUBCONTEXT_SIZES",
        "TT_METAL_MOCK_CLUSTER_DESC_PATH",  # Mock cluster path for testing
        "TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH",  # FSD path - set from --factory-system-descriptor, not parent env
        # Cluster id is the phase-1 PSD hostname, written into rank-binding env_overrides.
        "TT_METAL_CLUSTER_ID",
        # Should only come from rank binding env_overrides
        "TT_VISIBLE_DEVICES",  # Per-rank device visibility - must be set via rank bindings
    }
)

# Store the original working directory at module load time to preserve it
# across mpirun process launches (critical for SLURM/sbatch environments)
ORIGINAL_CWD = Path.cwd().resolve()

# --- MPI ---------------------------------------------------------------------------------------------------------------
# fixed: ULFM's heartbeat detector under --on-peer-exit notify: a wait on a dead peer fails within about a second.
ULFM_DETECTOR_MCA_ARGS = ("--mca", "mpi_ft_detector", "true", "--mca", "mpi_ft_detector_period", "0.2")
ULFM_DETECTOR_MCA_ARGS += ("--mca", "mpi_ft_detector_timeout", "1")

# --- what tt-run prints and reads ------------------------------------------------------------------------------------
TT_RUN_PREFIX = "[tt-run]"
PRETTY_PRINT_THRESHOLD = 10  # Minimum args to trigger multi-line formatting

# The line a rank's tt-run-rank prints when the rank fails: tt-run names the rank and returns its code. "the job goes on"
# under --on-peer-exit notify.
_STOP_LINE = re.compile(
    r"\[rank (?P<rank>\S+)\] (?P<reason>.*?) \(on (?P<host>\S+), pid (?P<pid>\d+)\); "
    r"(?P<then>stopping the job|the job goes on) \(exit (?P<code>\d+)\)"
)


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
    """What tt-run-rank reports. Mirrors rank_report.hpp."""

    ROCE_NO_RDMA_PORT = 101
    ROCE_NO_UCX = 102
    PROGRAM_FAILED = 501
    PROGRAM_SIGNALED = 502
    RANK_NEVER_CHECKED = 601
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
            return cls(
                code,
                int(d["rank"]),
                str(d["host"]),
                int(d.get("exit_code", 1)),
                int(d.get("signal", 0)),
                str(d.get("detail", "")),
                str(d.get("message", "")),
                CheckpointState(d["checkpoint_state"]) if code // 100 == Category.CHECKPOINT else None,
            )
        except (ValueError, KeyError, TypeError):
            return None

    @classmethod
    def from_stop_line(cls, m: re.Match) -> "RankReport":
        coded = re.match(r"E(\d+) ", m["reason"])
        code = int(coded[1]) if coded else ReportCode.PROGRAM_FAILED
        rank = int(m["rank"]) if m["rank"].isdigit() else -1
        return cls(code, rank, m["host"], int(m["code"]), message=m["reason"])


# prterun's banner after a rank's MPI_Abort; a prterun still up KILL_GRACE_S later is killed (openpmix/prrte#2815).
_MPI_ABORT_BANNER = "MPI_ABORT was invoked"

# prterun's banner when a host's daemon died: prterun still exits 0, so tt-run fails the job itself.
_DAEMON_LOST_BANNER = "PRTE has lost communication with a remote daemon"

# prted's own line when it cannot start on a host (a library or the binary missing there): shown instead of the
# generic daemon-lost text, since no rank ever ran.
# Startup progress from the wrapper, relayed to the guard.
_UP_LINE = re.compile(r"\[rank (\d+)\] up \(on (\S+), pid \d+\)")
_RANK_REPORT_PREFIX = "[tt-run-rank] report "
# tt-run-rank's hard warning when its host's Open MPI differs from the launch host's (TT_RUN_LAUNCH_MPI).
_MPI_MISMATCH = "WARNING: this host runs Open MPI v"
# prterun's banner when a daemon came up but could not run the program there (the checkout, the environment or the
# build is missing on that host).
_EXEC_FAILED = re.compile(
    r"unable to launch the specified application as it (lacked permissions to execute|could not access or execute)"
    r" an executable: Executable: (\S+) Node: (\S+) while attempting to start process rank (\d+)"
)
_DAEMON_START_ERRORS = (
    "error while loading shared libraries",
    "command not found",
    "No such file or directory",
    "Permission denied",
)


def _pidfd_open(pid: int) -> int:
    """os.pidfd_open, or the raw syscall when this Python was built without the wrapper (the kernel has it)."""
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))  # SYS_pidfd_open, x86-64 and aarch64
    if fd < 0:
        errno = ctypes.get_errno()
        raise (ProcessLookupError if errno == 3 else OSError)(errno, os.strerror(errno))
    return fd


def _pidfd_send_signal(pidfd: int, sig: int) -> None:
    """signal.pidfd_send_signal, or the raw syscall when this Python has no wrapper for it."""
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(pidfd, sig)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if (
        libc.syscall(424, ctypes.c_int(pidfd), ctypes.c_int(int(sig)), None, ctypes.c_uint(0)) < 0
    ):  # SYS_pidfd_send_signal
        errno = ctypes.get_errno()
        raise (ProcessLookupError if errno == 3 else OSError)(errno, os.strerror(errno))


_KILLED_OTHERS = (
    "the launcher then killed the other ranks (SIGTERM, then SIGKILL 250 ms later), so devices may be left unhealthy"
)

RANKFILE_LINE_PATTERN = re.compile(r"^\s*rank\s+\d+\s*=\s*([^\s]+)\s+slot\s*=.*$", re.IGNORECASE)
MPI_HOST_FLAGS = ("--host", "-host", "--hostfile", "-hostfile", "--default-hostfile")
# mpirun --version / stderr (OpenMPI 4.x and 5.x)
_OPENMPI_VERSION_RE = re.compile(
    r"(?:Open\s*MPI|OpenMPI)[^\d]*(\d+)\.(\d+)",
    re.IGNORECASE,
)

# Phase 2 troubleshooting (after new_mode_flow → legacy_flow).
PHASE2_TROUBLESHOOTING_HINT_NEW_MODE = (
    "If the run failed or hung during physical discovery, or expected files are missing, your rank bindings "
    "cache may be stale. Retry with --force-rediscovery to regenerate Phase 1 outputs."
)

# Phase 2 troubleshooting when only --rank-binding was used (no mesh-graph-descriptor / Phase 1 cache).
PHASE2_TROUBLESHOOTING_HINT_LEGACY_MODE = (
    "If device/ASIC mapping or discovery failed (e.g. golden file mismatch), verify cluster descriptors and "
    "golden YAML under tests/tt_metal/tt_fabric/golden_mapping_files/ match this system. "
    "If you use tt-run new mode (--mesh-graph-descriptor), retry with --force-rediscovery to refresh rank bindings."
)

# --- files tt-run writes and reads -----------------------------------------------------------------------------------
# Key must match C++ :cpp:expr:`kSubcontextMgdMappingYamlKey` in
# :file:`tools/scaleout/src/generate_rank_bindings_helpers.hpp`
SUBCONTEXT_MGD_MAPPING_YAML_KEY = "subcontext_id_to_mesh_graph_descriptor"

PHASE2_MOCK_MAPPING_FILENAME = "phase2_mock_mapping.yaml"
# Written by ``generate_rank_bindings`` for multi-MGD (matches :func:`parse_rank_bindings_mapping`).
RANK_BINDINGS_MAPPING_FILENAME = "rank_bindings_mapping.yaml"
PHASE1_CACHE_KEY_FILENAME = ".phase1_cache_key"

# Short prefix of SHA-256 for cache directory names (balance: path length vs collision risk for local cache).
PHASE1_CACHE_ID_HEX_LEN = 16


# The tools/scaleout executables tt-run runs, and where a build puts them (an install puts them in its bin, on PATH).
TT_RUN_RANK_EXECUTABLE = "tt-run-rank"
GENERATE_RANK_BINDINGS_EXECUTABLE = "generate_rank_bindings"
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
    """tt-run-rank: the wrapper every rank runs in, the guard and the signal tool; None when there is none."""
    path = find_scaleout_executable(TT_RUN_RANK_EXECUTABLE)
    return str(path) if path else None


ON_PEER_EXIT = "stop"  # tt-run --on-peer-exit, passed to every rank's tt-run-rank


def rank_wrapper_prefix(wrapper: Optional[str]) -> List[str]:
    """``tt-run-rank <options> --`` for a rank's command, or [] without the wrapper. Its stop grace is below tt-run's, so a
    rank that never closes is forced by its wrapper (and named) before tt-run forces the whole job."""
    if wrapper is None:
        return []
    grace = stop_grace_s()
    notify = ["--on-peer-exit", "notify"] if ON_PEER_EXIT == "notify" else []
    return [wrapper, "--stop-grace", f"{max(grace - 2.0, grace / 2):g}", *notify, "--"]


def _hangup_outside_a_job(signum, frame) -> None:
    """SIGHUP while no launcher runs (before Phase 1, between the phases, at the end): the run goes on."""
    os.write(
        2, f"{TT_RUN_PREFIX} SIGHUP received (the terminal closed?): tt-run keeps going (pid {os.getpid()})\n".encode()
    )


def stop_grace_s() -> float:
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


def find_signal_helper() -> Tuple[Optional[str], str]:
    """(tt-run-rank, "") to signal the job with, or (None, why not)."""
    path = find_tt_run_rank_executable()
    return (path, "") if path else (None, f"no {TT_RUN_RANK_EXECUTABLE} in {SCALEOUT_BUILD_DIR} or on PATH")


def mpi_args_timeout(mpi_args: Optional[List[str]]) -> Optional[str]:
    """PRRTE's --timeout value in --mpi-args, or None (a rank program's own --timeout is never read)."""
    args = mpi_args or []
    for i, a in enumerate(args):
        if a == "--timeout" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--timeout="):
            return a.split("=", 1)[1]
    return None


class LaunchedJob:
    """Owns one MPI launcher for the life of a job: starts it in its own session, turns signals at tt-run into a
    graceful stop or passes them on, and on exit ends what the launcher left and sweeps its leftovers."""

    @staticmethod
    def _owned(path: str) -> bool:
        """Whether ``path`` is this user's own entry, not a symlink: the only kind tt-run reads or removes in a shared
        directory (/tmp, /dev/shm)."""
        try:
            st = os.lstat(path)
        except OSError:
            return False
        return st.st_uid == os.getuid() and not stat.S_ISLNK(st.st_mode)

    @staticmethod
    def _host_names() -> List[str]:
        """This host's names as PRRTE writes them in its session directory: without the domain (its default), and full."""
        full = socket.gethostname()
        return sorted({full.split(".")[0], full})

    @staticmethod
    def prterun_tool_uri(prterun_pid: int) -> Optional[str]:
        """prterun's PMIx URI for tools (the first line of its rendezvous file), or None. Only this user's own
        directory and file count, so another user cannot redirect the stop."""
        uid = os.getuid()
        found = []
        for host in LaunchedJob._host_names():  # this host's: TMPDIR may be shared storage
            for t in PRRTE_LAUNCHERS:
                found += glob.glob(f"{tempfile.gettempdir()}/{t}.{host}.{prterun_pid}.{uid}/pmix.*.tool.{prterun_pid}")
        for f in found:
            if not (LaunchedJob._owned(os.path.dirname(f)) and LaunchedJob._owned(f)):
                continue
            try:
                with open(f) as fh:
                    uri = fh.readline().strip()
            except OSError:
                continue
            if uri:
                return uri
        return None

    @staticmethod
    def preset_env(cmd: List[str]) -> Dict[str, str]:
        """MPI_INIT_PRESET_ENV plus the launch host's MPI version (LAUNCH_MPI_VERSION_ENV) when the launcher says it."""
        env = dict(MPI_INIT_PRESET_ENV)
        version = _get_openmpi_version_token(cmd[0])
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
        env = dict(os.environ if base is None else base)
        for key, value in LaunchedJob.preset_env(cmd).items():  # with -x on the line: both are needed (tt-metal #64717)
            env.setdefault(key, value)
        env["LD_LIBRARY_PATH"] = TRANSPORT.library_path(env.get("LD_LIBRARY_PATH", ""))  # --roce-home's, for mpirun
        for key in ("pml", "btl"):  # tt-run's --transport puts them on the line; the environment does not override it
            var = f"OMPI_MCA_{key}"
            if has_mca_param(cmd, key) and var in env:
                logger.warning(
                    f"{TT_RUN_PREFIX} {var}={env[var]} in the environment is ignored: the launch line sets {key} "
                    "(tt-run --transport, or --mpi-args)"
                )
                env.pop(var)
        for on_line, opposite in _TCP_IF_PAIR:
            var = f"OMPI_MCA_{opposite}"
            if has_mca_param(cmd, on_line) and var in env:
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
    def describe_rank_failure(launcher_stderr: str, rc: int) -> Tuple[str, str]:
        """(message, origin) for a job a rank failed, read from prterun's own banner (its line wrapping undone):
        which rank, on which host when prterun says, how it ended, and what happened to the other ranks."""
        t = re.sub(r"\s+", " ", launcher_stderr)
        tail = f"{_KILLED_OTHERS} — run tt-smi -r on every host of the job. tt-run returns {rc}."
        if _DAEMON_LOST_BANNER in t:
            h = re.search(r"Remote daemon: \S+ on node (\S+)", t)
            where = h.group(1) if h else "a remote host"
            start_error = next(
                (
                    line.strip()
                    for line in launcher_stderr.splitlines()
                    if any(e in line for e in _DAEMON_START_ERRORS) and "[tt-run]" not in line
                ),
                None,
            )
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

    @staticmethod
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
                if seg in mapped or not LaunchedJob._owned(seg):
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
        tmp, hosts = tempfile.gettempdir(), LaunchedJob._host_names()
        dirs = [d for t in PRRTE_LAUNCHERS for h in hosts for d in glob.glob(f"{tmp}/{t}.{h}.*.{uid}")]
        for d in dirs:  # this host's only: TMPDIR may be shared storage, where another host's job is alive
            if not LaunchedJob._owned(d) or not os.path.isdir(d):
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
                f"{TT_RUN_PREFIX} removed {removed} stale launcher leftover(s) of this user (shm segments / PRRTE session dirs)"
            )
        return removed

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
    ):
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
        self._guard: Optional[subprocess.Popen] = None  # tt-run-rank --guard: stops the job if tt-run is killed
        self._guard_fd: Optional[int] = None  # the write end of the guard's stdin
        self._guard_lock = threading.Lock()
        self.ended: List[int] = []  # ranks the teardown had to end itself (the launcher should have)
        self._pidfds: Dict[int, int] = {}  # leftovers' pidfds: every wait and signal goes through them (no pid reuse)
        self._unwatchable: set = set()  # leftovers whose pidfd could not be opened: left alone
        self._previous_handlers: dict = {}
        self._teardown = contextlib.ExitStack()
        self._abort_seen = False  # prterun announced a rank's MPI_Abort (the prrte#2815 guard arms on this)
        self._stderr_tail: List[str] = []  # the launcher's last stderr lines: prterun's failure banners
        self._pump: Optional[threading.Thread] = None
        self.grace = stop_grace_s()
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
        self._report_reader: Optional[threading.Thread] = None
        # Why the job is stopping, once it is: "signal" (at tt-run), "rank" (a rank stopped it; its code is the job's)
        # or "timeout" (tt-run's --job-timeout).
        self.stop_reason: Optional[str] = None
        self.job_timeout = job_timeout  # tt-run's --job-timeout: a graceful stop at this many seconds
        if os.path.basename(self.cmd[0]).startswith(("mpirun", "prterun", "mpiexec")):
            self.cmd = self.with_mpi_init_preset_env(self.cmd)

    def __enter__(self) -> "LaunchedJob":
        self.remove_stale_launcher_leftovers()  # before launch: clear a prior killed job's /dev/shm + session-dir leak
        self._helper, self._helper_why = find_signal_helper()
        # A prterun launcher starts with SIGTERM blocked (it keeps it so; its ranks start with it unblocked): a SIGTERM
        # sent to every process at once must not start its kill path. tt-run forces it with SIGINT instead.
        shield = os.path.basename(self.cmd[0]).startswith(("mpirun", "prterun", "mpiexec"))
        if shield and self._helper is None:
            logger.warning(
                f"{TT_RUN_PREFIX} {self._helper_why}: the job runs without it (no rank wrapper, no guard), so a stop is "
                "forced instead of graceful and a dead rank is not named. Build tools/scaleout to get it back."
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
            self._teardown.callback(self._release_guard)  # last: the job is over, whatever the teardown had to do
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
        if self._guard_fd is not None:
            logger.error(
                f"{TT_RUN_PREFIX} tt-run failed ({exc_type.__name__}) with the job still running; its guard stops the "
                f"job: SIGTERM to every rank, then the force after {self.grace:g} s"
            )
            self._close_guard_input()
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
                if _RANK_REPORT_PREFIX in line:
                    frame = line.partition(_RANK_REPORT_PREFIX)[2]
                    if (report := RankReport.from_json(frame)) is not None and report.category == Category.CHECKPOINT:
                        self._write_guard_report(frame)
                        continue
                if _MPI_ABORT_BANNER in line:
                    self._abort_seen = True
                    self._wake()
                if "[rank " in line:
                    m = _STOP_LINE.search(line)
                    if m:
                        self._rank_stopped(m)
                        self._wake()
                    if self.launch_timeout and self.expected_ranks and (up := _UP_LINE.search(line)):
                        self._write_guard_report(
                            json.dumps(
                                {
                                    "version": 1,
                                    "code": ReportCode.PROGRAM_STARTED,
                                    "rank": int(up[1]),
                                    "host": up[2],
                                    "exit_code": 0,
                                    "checkpoint_state": CheckpointState.REACHED,
                                }
                            )
                        )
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
            if RankReport.from_stop_line(m).category is Category.ROCE and isinstance(TRANSPORT, RoceTransport):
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
        """Start tt-run-rank --guard next to a prterun launcher, in its own session: it stops the job if tt-run dies."""
        if not (self.direct or os.path.basename(self.cmd[0]).startswith(("mpirun", "prterun", "mpiexec"))):
            return
        check_startup = bool(self.launch_timeout and self.expected_ranks)
        wrapper = find_tt_run_rank_executable()
        if wrapper is None:
            if check_startup:
                logger.warning(f"{TT_RUN_PREFIX} --launch-timeout requires a built tt-run-rank guard")
            else:
                logger.debug(f"{TT_RUN_PREFIX} no tt-run-rank: the job is not guarded against tt-run being killed")
            return
        args = [wrapper, "--guard", str(self.proc.pid)]
        if self._helper and not self.direct:
            args.append(self._helper)
        args.extend(["--stop-grace", f"{self.grace:g}"])
        if check_startup:
            args.extend(["--launch-timeout", str(self.launch_timeout), "--expected-ranks", str(self.expected_ranks)])
        read_fd, write_fd = os.pipe()
        # The guard also holds the launcher's stderr (its read end), and drains it once tt-run is gone: with no reader
        # left prterun aborts the job on SIGPIPE, which would turn the guard's graceful stop into a SIGKILL of every rank.
        drain = self.proc.stderr.fileno()
        try:
            self._guard = subprocess.Popen(
                args,
                stdin=read_fd,
                stdout=subprocess.PIPE,  # the ranks' reports, one JSON line each (RankReport)
                start_new_session=True,
                pass_fds=(drain,),
                env={**os.environ, "TT_RUN_GUARD_DRAIN_FD": str(drain)},
            )
        except OSError as e:
            os.close(write_fd)
            logger.warning(f"{TT_RUN_PREFIX} could not start the tt-run-rank guard: {e}")
            return
        finally:
            os.close(read_fd)
        self._guard_fd = write_fd
        self._report_reader = threading.Thread(target=self._read_reports, args=(self._guard.stdout,), daemon=True)
        self._report_reader.start()

    def _read_reports(self, stream) -> None:
        for line in stream:
            report = RankReport.from_json(line)
            if report is None:
                continue
            if report.code in (ReportCode.LAUNCH_TIMEOUT, ReportCode.MPI_INIT_TIMEOUT):
                self.launch_report = report
                self._wake()
            elif report.category != Category.CHECKPOINT:
                self._reports.append(report)

    def _write_guard_report(self, line: str) -> None:
        with self._guard_lock:
            if self._guard_fd is not None:
                try:
                    os.write(self._guard_fd, (line.rstrip("\n") + "\n").encode())
                except OSError:
                    pass  # the guard has exited

    @property
    def reports(self) -> List[RankReport]:
        """What the ranks reported: through the guard, else the failed rank's stop line."""
        if self._reports:
            return list(self._reports)
        return [RankReport.from_stop_line(self.rank_stop)] if self.rank_stop is not None else []

    def _close_guard_input(self, *, done: bool = False) -> None:
        with self._guard_lock:
            if self._guard_fd is not None:
                if done:
                    try:
                        os.write(self._guard_fd, b"done\n")
                    except OSError:
                        pass
                os.close(self._guard_fd)
                self._guard_fd = None

    def _release_guard(self) -> None:
        """Teardown step, the last: tell the guard the job is over, so it exits without acting."""
        if self._guard_fd is not None:
            self._close_guard_input(done=True)
            if self._guard is not None:
                try:
                    self._guard.wait(timeout=KILL_GRACE_S)  # it exits as soon as it reads "done"
                except subprocess.TimeoutExpired:
                    self._guard.kill()
                    self._guard.wait()
            if self._report_reader is not None:
                self._report_reader.join(timeout=KILL_GRACE_S)  # every report is in before run_launcher reads them
            if self._guard is not None and self._guard.stdout is not None:
                self._guard.stdout.close()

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
                f"after the launcher returned; waiting up to {settle_s:g} s (TT_RUN_STOP_GRACE_S) for them to exit "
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
) -> int:
    """Run the launcher until the job is gone and return its code: the failing rank's, 128 + a signal at tt-run,
    241 at a timeout, never 0 with a rank left alive. Logs one `job end:` line. prrte_timeout: --mpi-args set PRRTE's
    own --timeout (its 241 is then that timeout, not a rank's code). env: the launcher's environment (default tt-run's
    own). direct: cmd is one process, not an MPI launcher (the offline Phase 1); it is stopped and signalled directly.
    """
    with LaunchedJob(cmd, cwd, job_timeout, env, direct, launch_timeout, expected_ranks) as job:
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
        and isinstance(TRANSPORT, RoceTransport)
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
    elif rc != 0 or _DAEMON_LOST_BANNER in launcher_stderr:  # prterun exits 0 after losing a daemon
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


def github_annotation(level: str, title: str, message: str) -> None:
    """Under GitHub Actions, promote tt-run's verdict to a workflow annotation (`::error` / `::warning`) on stdout, so
    the failing rank, its host and the cause show on the run's summary page without opening the log."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    esc = lambda s: s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    title = esc(title).replace(":", "%3A").replace(",", "%2C")
    print(f"::{level} title={title}::{esc(message)}", flush=True)


# How to extend Phase 2 failure messages (see legacy_flow phase2_failure_hint).
Phase2FailureHint = Optional[Literal["stale_phase1_cache", "legacy"]]


def _phase2_troubleshooting_hint_text(hint: Phase2FailureHint) -> Optional[str]:
    if hint == "stale_phase1_cache":
        return PHASE2_TROUBLESHOOTING_HINT_NEW_MODE
    if hint == "legacy":
        return PHASE2_TROUBLESHOOTING_HINT_LEGACY_MODE
    return None


def _emit_phase2_troubleshooting_hint(hint: Phase2FailureHint) -> None:
    """Log a single Phase 2 failure hint (stale Phase 1 cache vs legacy rank-binding guidance)."""
    text = _phase2_troubleshooting_hint_text(hint)
    if text:
        logger.warning(f"{TT_RUN_PREFIX} {text}")


def log_phase2_exit_reason(
    rc: int, mpi_args: Optional[List[str]], hint: Phase2FailureHint, launcher_reported: bool = False
) -> None:
    """Log one line saying why the job ended, before any generic hint; logs only, returns nothing. The launcher's
    code tells most of it: a rank died by a signal (128 + signal), the wall clock fired (241, already reported by
    run_launcher), or the ranks never started because the TCP interface they were pinned to
    (``--mca btl_tcp_if_include <iface>``, what ``--tcp-interface`` becomes) does not exist on this host (MPI_Init
    fails on every rank, exit 14). Only when none of those apply does the generic cache / descriptor hint make
    sense, so it is logged last and only then. ``launcher_reported``: run_launcher already named the failing rank
    or the stop, so a code above 128 needs no second line here."""
    if rc == PRTE_TIMEOUT_EXIT_CODE:
        return  # run_launcher has already said the job hit its wall clock
    if rc > 128 and launcher_reported:
        return
    if rc > 128:
        signum = rc - 128
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = "unknown signal"
        logger.error(
            f"{TT_RUN_PREFIX} the job ended because a rank died by signal {signum} ({name}); the launcher ended the "
            f"other ranks and tt-run returns {rc}. The rank's own output above says which rank and why."
        )
        return
    # the interface the ranks' TCP transport was pinned to by --mca btl_tcp_if_include <iface>, if any
    iface = None
    args = list(mpi_args or [])
    for i, a in enumerate(args):
        if a in ("--mca", "-mca") and i + 2 < len(args) and args[i + 1] == "btl_tcp_if_include":
            iface = args[i + 2]
            break
    if iface:
        local = get_local_network_interfaces()
        if local and iface not in local:
            logger.error(
                f"{TT_RUN_PREFIX} the ranks could not start: the TCP interface '{iface}' they are pinned to "
                f"(--tcp-interface, or --mca btl_tcp_if_include) does not exist on this host; MPI_Init fails on every "
                f"rank and the launcher returns {rc}. Interfaces on this host: {', '.join(sorted(local))}. Fix the "
                f"interface name, or drop --tcp-interface to let MPI use any interface except docker0 and lo."
            )
            return
    _emit_phase2_troubleshooting_hint(hint)


class RankfileSyntax(Enum):
    """MPI rankfile syntax variants for different mpirun versions."""

    MAP_BY_RANKFILE_FILE = "map_by_rankfile_file"  # --map-by rankfile:file=<path> (OpenMPI 5.x / PRRTE)
    RANKFILE = "rankfile"  # --rankfile <path> (older OpenMPI)
    MCA_RMAPS_RANKFILE_PATH = "mca_rmaps_rankfile_path"  # -mca rmaps_rankfile_path <path> (fallback)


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


def get_mpi_launcher() -> str:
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
    A separate RoCE install (--roce-home) supplies its own ``mpirun``.
    """
    if TRANSPORT.launcher():
        return TRANSPORT.launcher()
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


def rankfile_path_for_mpi_cli(rankfile: Union[str, Path], cwd: Optional[Path] = None) -> str:
    """Path string for Open MPI / PRRTE rankfile options under ``mpirun``'s working directory.

    PRRTE ``--map-by rankfile:file=...`` misparses absolute POSIX paths (extra ``/`` tokens look like
    unsupported qualifiers). Always emit a path relative to ``cwd`` (default: launch directory).
    """
    cwd_resolved = (cwd or ORIGINAL_CWD).resolve()
    rankfile_resolved = Path(rankfile).expanduser().resolve()
    rel = os.path.relpath(str(rankfile_resolved), str(cwd_resolved))
    if rel.startswith(".."):
        logger.warning(
            f"{TT_RUN_PREFIX} Rankfile {rankfile_resolved} is outside mpirun cwd {cwd_resolved}; "
            f"using relative path {rel!r}"
        )
    return rel


def build_rankfile_args(syntax: RankfileSyntax, rankfile: Path, cwd: Optional[Path] = None) -> List[str]:
    """Build MPI command-line arguments for rankfile based on syntax variant.

    Embeds a path **relative to cwd** (default ORIGINAL_CWD), matching :func:`subprocess.run`'s directory
    for tt-run's mpirun invocations.

    Args:
        syntax: The rankfile syntax variant to use
        rankfile: Path to the rankfile
        cwd: Working directory for the MPI command (default: ORIGINAL_CWD).

    Returns:
        List of MPI command-line arguments (e.g., ["--map-by", "rankfile:file=generated/ttrun/rankfile"])
    """
    rankfile_str = rankfile_path_for_mpi_cli(rankfile, cwd)

    if syntax == RankfileSyntax.MAP_BY_RANKFILE_FILE:
        return ["--map-by", f"rankfile:file={rankfile_str}"]
    elif syntax == RankfileSyntax.RANKFILE:
        return ["--rankfile", rankfile_str]
    elif syntax == RankfileSyntax.MCA_RMAPS_RANKFILE_PATH:
        return ["--mca", "rmaps_rankfile_path", rankfile_str]
    else:
        raise ValueError(f"Unknown rankfile syntax: {syntax}")


def _parse_rankfile_syntax_option(value: str) -> Optional[RankfileSyntax]:
    """Convert --rankfile-syntax CLI value to RankfileSyntax enum."""
    if value == "auto":
        return None
    if value == "rankfile":
        return RankfileSyntax.RANKFILE
    if value == "map-by":
        return RankfileSyntax.MAP_BY_RANKFILE_FILE
    if value == "mca":
        return RankfileSyntax.MCA_RMAPS_RANKFILE_PATH
    return None


def _parse_hosts_option(ctx: click.Context, param: click.Parameter, value: Optional[str]) -> Optional[List[str]]:
    """Parse ``--hosts``: comma-separated hostnames, strip whitespace, drop empties, reject duplicates.

    Host tokens must not contain whitespace (use commas between hosts only).
    """
    if not value:
        return None
    parts = [h.strip() for h in value.split(",")]
    hosts = [h for h in parts if h]
    if not hosts:
        raise click.ClickException(
            "No valid hostnames in --hosts after removing empty entries (e.g. avoid ',,,' or whitespace-only). "
            "Example: --hosts node1,node2,node3"
        )
    seen: set[str] = set()
    for h in hosts:
        if h in seen:
            raise click.ClickException(f"Duplicate hostname in --hosts: {h!r}")
        seen.add(h)
        if h.startswith("-"):
            raise click.ClickException(
                f"Invalid hostname in --hosts: {h!r} looks like a CLI flag. "
                "Often caused by an empty shell variable after bare --hosts. "
                "Use a non-empty host list or --hosts=node1,node2."
            )
        if any(c in h for c in "\n\r\t"):
            raise click.ClickException(f"Invalid hostname in --hosts (no newlines/tabs): {h!r}")
        if " " in h:
            raise click.ClickException(
                f"Invalid hostname in --hosts (spaces not allowed inside a host; use commas between hosts): {h!r}"
            )
    return hosts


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


def _get_openmpi_runtime_version(mpi_launcher: str, _subprocess_run=subprocess.run) -> Optional[tuple[int, int]]:
    """Return ``(major, minor)`` from ``mpirun --version``, or ``None`` if unknown."""
    exe = mpi_launcher
    if not os.path.isabs(exe) and os.sep not in exe:
        resolved = shutil.which(exe)
        if resolved:
            exe = resolved
    try:
        proc = _subprocess_run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=MPI_VERSION_PROBE_TIMEOUT_S,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    m = _OPENMPI_VERSION_RE.search(text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def detect_rankfile_syntax(mpi_launcher: str, _subprocess_run=subprocess.run) -> RankfileSyntax:
    """Pick rankfile CLI form based on detected Open MPI version.

    * **Open MPI >= 5.0** — use ``--map-by rankfile:file=PATH`` (matches PRRTE; avoids deprecating
      legacy ``--rankfile`` → auto-rewrite that can clash with ``--bind-to none``).
    * **Open MPI 4.x / unknown** — use ``--rankfile`` (4.x does not accept the ``map-by`` rankfile modifier).

    For nonstandard builds, force with ``--rankfile-syntax map-by``, ``rankfile``, or ``mca``.
    """
    ver = _get_openmpi_runtime_version(mpi_launcher, _subprocess_run)
    if ver is not None and ver >= (5, 0):
        logger.info(
            f"{TT_RUN_PREFIX} Open MPI {ver[0]}.{ver[1]} detected; rankfile placement uses --map-by rankfile:file="
        )
        return RankfileSyntax.MAP_BY_RANKFILE_FILE
    if ver is not None:
        logger.debug(f"{TT_RUN_PREFIX} Open MPI {ver[0]}.{ver[1]} detected; rankfile placement uses --rankfile")
    return RankfileSyntax.RANKFILE


def mpi_args_specify_bind_to(mpi_args: Optional[List[str]]) -> bool:
    """True if ``mpi_args`` already sets a binding policy (``--bind-to`` / ``-bind-to``)."""
    if not mpi_args:
        return False
    for arg in mpi_args:
        if arg in ("--bind-to", "-bind-to"):
            return True
        if arg.startswith("--bind-to=") or arg.startswith("-bind-to="):
            return True
    return False


def mpi_args_contain_rankfile_options(mpi_args: Optional[List[str]]) -> bool:
    """True if ``mpi_args`` already specifies rankfile placement (token-aware, not substring-joined).

    Avoids false positives from unrelated arguments that happen to contain substrings such as
    ``rankfile`` in paths, and avoids treating unrelated ``--map-by`` policies as rankfile placement.
    """
    if not mpi_args:
        return False
    args = list(mpi_args)
    for i, arg in enumerate(args):
        if arg in ("--rankfile", "-rankfile", "-rf"):
            return True
        if arg.startswith("--rankfile=") or arg.startswith("-rankfile="):
            return True
        if arg == "--map-by":
            if i + 1 < len(args) and "rankfile:file=" in args[i + 1]:
                return True
            continue
        if arg.startswith("--map-by=") and "rankfile:file=" in arg:
            return True
        if "rankfile:file=" in arg:
            return True
        if arg == "rmaps_rankfile_path":
            return True
        if i + 2 < len(args) and arg in ("--mca", "-mca") and args[i + 1] == "rmaps_rankfile_path":
            return True
    return False


def inject_rankfile_mpi_args(
    rankfile: Path,
    base_mpi_args: List[str],
    mpi_launcher: str,
    detect_fn=detect_rankfile_syntax,
    add_host_slots: bool = False,
    force_rankfile_syntax: Optional[RankfileSyntax] = None,
    cwd: Optional[Path] = None,
) -> List[str]:
    """Inject rankfile MPI arguments into base MPI args.

    Uses :func:`detect_rankfile_syntax` (default ``--rankfile``) unless ``force_rankfile_syntax``
    or a custom ``detect_fn`` is supplied.

    Args:
        rankfile: Path to the rankfile
        base_mpi_args: Existing MPI arguments to prepend to
        mpi_launcher: MPI launcher executable name/path (passed to ``detect_fn``)
        detect_fn: Returns :class:`RankfileSyntax` (default: :func:`detect_rankfile_syntax`)
        add_host_slots: If True, prepend ``--host host1:N,host2:N`` derived from the
            rankfile (for Phase 2 real cluster). Skip if the user already provided
            ``--host`` in ``base_mpi_args``. Does not add ``-np``; pass that in
            ``base_mpi_args`` when the launcher needs an explicit process count.
        force_rankfile_syntax: If set, use this syntax instead of ``detect_fn``
            (e.g. ``RankfileSyntax.MAP_BY_RANKFILE_FILE``).
        cwd: Working directory for the MPI command (default: ORIGINAL_CWD).
            The rankfile path in the command will be relative to this.

    Returns:
        New list with rankfile args prepended: ``[--host?, rankfile_args..., ...base_mpi_args]``.
    """
    result: List[str] = []

    # Prepend --host slots when requested and user did not already pass host selection in base_mpi_args
    if add_host_slots:
        has_host = has_host_selection_args(list(base_mpi_args or []))
        if not has_host:
            host_str, total_ranks = build_host_slots_from_rankfile(rankfile)
            if host_str and total_ranks > 0:
                result.extend(["--host", host_str])

    syntax = force_rankfile_syntax if force_rankfile_syntax is not None else detect_fn(mpi_launcher)
    rankfile_args = build_rankfile_args(syntax, rankfile, cwd=cwd)
    result.extend(rankfile_args)
    result.extend(base_mpi_args or [])
    return result


def find_generate_rank_bindings_executable() -> Path:
    """generate_rank_bindings (Phase 1), found like tt-run-rank (find_scaleout_executable). Raises FileNotFoundError."""
    path = find_scaleout_executable(GENERATE_RANK_BINDINGS_EXECUTABLE)
    if path is None:
        raise FileNotFoundError(
            f"{GENERATE_RANK_BINDINGS_EXECUTABLE} executable not found. Searched: TT_METAL_HOME/{SCALEOUT_BUILD_DIR}, "
            f"{ORIGINAL_CWD / SCALEOUT_BUILD_DIR}, {SCALEOUT_BUILD_DIR}, PATH"
        )
    return path


def _resolve_mgd_path_for_subcontext_mapping(path_str: str, base_dir: Path, tt_metal_home: Optional[str]) -> Path:
    """Resolve one MGD path the same way as C++ :cpp:func:`load_subcontext_id_to_mesh_graph_descriptor_mapping`."""
    mgd = Path(path_str)
    if mgd.is_absolute():
        if not mgd.is_file():
            raise FileNotFoundError(f"MGD file does not exist: {mgd}")
        return mgd
    from_mapping = (base_dir / mgd).resolve()
    if from_mapping.is_file():
        return from_mapping
    if tt_metal_home:
        from_home = (Path(tt_metal_home) / path_str).resolve()
        if from_home.is_file():
            return from_home
        raise FileNotFoundError(
            f"MGD file does not exist: {from_mapping} (also tried {from_home} via TT_METAL_HOME={tt_metal_home!r})"
        )
    raise FileNotFoundError(
        f"MGD file does not exist: {from_mapping}. "
        f"Set environment variable TT_METAL_HOME to the top of your tt-metal checkout so each mapping "
        f"path (e.g. {path_str!r}) can resolve to $TT_METAL_HOME/{path_str} — the same as "
        f"generate_rank_bindings for repository-relative MGD entries."
    )


def _load_resolved_mgd_paths_from_mapping_yaml(mapping_yaml_path: Path) -> list[tuple[int, Path]]:
    """Parse MGD mapping YAML, validate like C++, return ``(subcontext_id, path)`` sorted by id.

    Raises:
        FileNotFoundError: Mapping file or a referenced MGD is missing.
        ValueError: Invalid structure (missing key, non-dense ids, etc.).
    """
    if not mapping_yaml_path.is_file():
        raise FileNotFoundError(f"MGD mapping file does not exist: {mapping_yaml_path}")
    with open(mapping_yaml_path, "r", encoding="utf-8") as f:
        root = yaml.safe_load(f)
    if not isinstance(root, dict) or SUBCONTEXT_MGD_MAPPING_YAML_KEY not in root:
        raise ValueError(
            f"MGD mapping YAML must contain top-level key '{SUBCONTEXT_MGD_MAPPING_YAML_KEY}': {mapping_yaml_path}"
        )
    map_node = root[SUBCONTEXT_MGD_MAPPING_YAML_KEY]
    if not isinstance(map_node, dict):
        raise ValueError(f"'{SUBCONTEXT_MGD_MAPPING_YAML_KEY}' must be a mapping in {mapping_yaml_path}")
    base_dir = mapping_yaml_path.parent if mapping_yaml_path.parent.parts else Path(".")
    tt_metal_home = os.environ.get("TT_METAL_HOME")
    out: dict[int, Path] = {}
    for k, v in map_node.items():
        try:
            subctx = int(k)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"MGD mapping: subcontext id key must be an integer, got {k!r} in {mapping_yaml_path}"
            ) from e
        if subctx < 0:
            raise ValueError(f"MGD mapping: subcontext id must be non-negative, got {subctx} in {mapping_yaml_path}")
        if subctx in out:
            raise ValueError(f"MGD mapping: duplicate subcontext id: {subctx} in {mapping_yaml_path}")
        if v is None or isinstance(v, (list, dict)):
            raise ValueError(
                f"MGD mapping: path for subcontext {subctx} must be a string scalar, got {v!r} in {mapping_yaml_path}"
            )
        path_str = str(v)
        out[subctx] = _resolve_mgd_path_for_subcontext_mapping(path_str, base_dir, tt_metal_home)
    if not out:
        raise ValueError(f"MGD mapping: must list at least one subcontext_id in {mapping_yaml_path}")
    max_id = max(out.keys())
    for i in range(max_id + 1):
        if i not in out:
            raise ValueError(
                f"MGD mapping: subcontext ids must be dense starting at 0; missing subcontext_id {i} in {mapping_yaml_path}"
            )
    return sorted(out.items(), key=lambda x: x[0])


def mesh_graph_path_is_mgd_mapping_yaml(mgd_path: Path) -> bool:
    """Return True if ``mgd_path`` is a multi-MGD mapping YAML (``subcontext_id_to_mesh_graph_descriptor``).

    ``generate_rank_bindings`` then needs ``--mesh-graph-descriptor-mapping`` (``-M``), not
    ``--mesh-graph-descriptor`` (``-m``). Single MGDs use ``.textproto``; a ``.yaml``/``.yml`` with the
    mapping key is the mapping file from :file:`mgd-rank-binding-plan.md`.
    """
    if mgd_path.suffix.lower() not in (".yaml", ".yml"):
        return False
    try:
        head = mgd_path.read_text(encoding="utf-8", errors="replace")[:32768]
    except OSError:
        return False
    return SUBCONTEXT_MGD_MAPPING_YAML_KEY in head


def get_generate_rank_bindings_output_paths(output_dir: Path) -> tuple[Path, Path]:
    """Get the output paths for generate_rank_bindings.

    This is a pure function that returns the expected output paths.

    Args:
        output_dir: Base output directory (typically generated/ttrun)

    Returns:
        Tuple of (rank_bindings.yaml path, rankfile path)
    """
    rank_bindings_path = output_dir / "rank_bindings.yaml"
    rankfile_path = output_dir / "rankfile"
    return (rank_bindings_path, rankfile_path)


def phase1_rank_bindings_input_path(run_dir: Path, mgd_path_is_mapping_yaml: bool) -> Path:
    """Path tt-run passes to Phase 2: overlay mapping file for multi-MGD, else ``rank_bindings.yaml``."""
    if mgd_path_is_mapping_yaml:
        return run_dir / RANK_BINDINGS_MAPPING_FILENAME
    return run_dir / "rank_bindings.yaml"


def compute_phase1_cache_fingerprint_full(
    mgd_path: Path,
    hosts: Optional[List[str]],
    mock_rank_to_desc: Optional[Dict[int, Path]],
    *,
    mgd_is_mapping_yaml: Optional[bool] = None,
    factory_system_descriptor: Optional[Path] = None,
    offline: bool = False,
) -> str:
    """Full SHA-256 hex (64 chars) of MGD (or MGD mapping + all referenced MGDs) + hosts or mock descriptor contents.

    With ``offline``, the mock descriptors are generated from ``factory_system_descriptor`` after this runs, so the
    FSD stands in for them and neither ``hosts`` nor ``mock_rank_to_desc`` is given.

    If ``mgd_path`` is a multi-MGD mapping YAML (``mgd_is_mapping_yaml`` True, or when omitted, see
    :func:`mesh_graph_path_is_mgd_mapping_yaml`), the fingerprint includes the mapping file bytes
    and each resolved :file:`.textproto` MGD, in subcontext id order, matching
    C++ :cpp:func:`load_subcontext_id_to_mesh_graph_descriptor_mapping`.

    Stored in :data:`PHASE1_CACHE_KEY_FILENAME` to validate cache hits; directory name uses only a prefix.

    Args:
        mgd_is_mapping_yaml: If set, selects mapping vs single-MGD hashing without sniffing ``mgd_path``.
            If ``None``, uses :func:`mesh_graph_path_is_mgd_mapping_yaml` (backward compatible).

    Raises:
        ValueError: Invalid host/mock combination, or invalid mapping YAML.
        FileNotFoundError: Referenced MGD from mapping is missing.
    """
    if offline:
        if hosts is not None or mock_rank_to_desc is not None:
            raise ValueError("offline takes neither hosts nor mock_rank_to_desc")
        if factory_system_descriptor is None:
            raise ValueError("offline requires factory_system_descriptor")
    elif hosts is not None and mock_rank_to_desc is not None:
        raise ValueError("hosts and mock_rank_to_desc are mutually exclusive for cache id")
    elif hosts is None and mock_rank_to_desc is None:
        raise ValueError("Either hosts or mock_rank_to_desc is required")

    use_mapping_yaml = (
        mesh_graph_path_is_mgd_mapping_yaml(mgd_path) if mgd_is_mapping_yaml is None else mgd_is_mapping_yaml
    )

    h = hashlib.sha256()
    if use_mapping_yaml:
        h.update(mgd_path.read_bytes())
        h.update(b"\0")
        for subctx, mgd_file in _load_resolved_mgd_paths_from_mapping_yaml(mgd_path):
            h.update(str(subctx).encode("ascii"))
            h.update(b"\0")
            h.update(mgd_file.read_bytes())
        h.update(b"\0")
    else:
        h.update(mgd_path.read_bytes())
        h.update(b"\0")
    if offline:
        h.update(b"\0offline\0")
    elif hosts is not None:
        h.update(json.dumps(hosts, separators=(",", ":"), ensure_ascii=False).encode())
    else:
        for rank in sorted(mock_rank_to_desc.keys()):
            h.update(str(rank).encode())
            h.update(b"\0")
            desc_path = mock_rank_to_desc[rank]
            h.update(hashlib.sha256(desc_path.read_bytes()).digest())
    # Mix the FSD content into the fingerprint so a different (or newly supplied) FSD invalidates the Phase 1 cache.
    if factory_system_descriptor is not None:
        h.update(b"\0fsd\0")
        h.update(factory_system_descriptor.read_bytes())
    return h.hexdigest()


def compute_phase1_cache_id(
    mgd_path: Path,
    hosts: Optional[List[str]],
    mock_rank_to_desc: Optional[Dict[int, Path]],
    *,
    mgd_is_mapping_yaml: Optional[bool] = None,
) -> str:
    """Short hex id for Phase 1 cache directory (prefix of SHA-256).

    Content-based on MGD bytes, or on MGD mapping YAML plus every resolved MGD for multi-MGD configs;
    host sets are order-invariant (use sorted(hosts) when calling).
    Mock mode fingerprints each mock descriptor file by content, keys in sorted order.

    Args:
        mgd_path: Path to mesh graph descriptor (must exist).
        hosts: Sorted list of hostnames for real cluster, or None if mock mode.
        mock_rank_to_desc: Rank -> mock cluster descriptor path, or None if real cluster.

    Returns:
        First :data:`PHASE1_CACHE_ID_HEX_LEN` hex characters of SHA-256 (filesystem-safe).

    Raises:
        ValueError: Invalid host/mock combination.
    """
    return compute_phase1_cache_fingerprint_full(
        mgd_path, hosts, mock_rank_to_desc, mgd_is_mapping_yaml=mgd_is_mapping_yaml
    )[:PHASE1_CACHE_ID_HEX_LEN]


def read_stored_phase1_cache_key(run_dir: Path) -> Optional[str]:
    """Return stored full fingerprint from run_dir, or None if absent."""
    key_path = run_dir / PHASE1_CACHE_KEY_FILENAME
    if not key_path.is_file():
        return None
    text = key_path.read_text().strip()
    return text if text else None


def phase1_cache_hit_valid(run_dir: Path, fingerprint_full: str, mock_mode: bool) -> bool:
    """True if run_dir holds complete Phase 1 outputs and matching full fingerprint."""
    if not phase1_outputs_ready(run_dir, mock_mode):
        return False
    stored = read_stored_phase1_cache_key(run_dir)
    if stored is None:
        return False
    return stored == fingerprint_full


def write_phase1_cache_key_file(run_dir: Path, fingerprint_full: str) -> None:
    """Atomically write the full fingerprint for cache verification on later runs."""
    key_path = run_dir / PHASE1_CACHE_KEY_FILENAME
    tmp_path = run_dir / f"{PHASE1_CACHE_KEY_FILENAME}.tmp"
    tmp_path.write_text(fingerprint_full + "\n", encoding="utf-8")
    tmp_path.replace(key_path)


def write_phase1_openmpi_hostfile(hostfile_path: Path, hosts_sorted: List[str]) -> None:
    """Write an OpenMPI hostfile (hostname slots=1 per line)."""
    lines = [f"{hostname} slots=1" for hostname in hosts_sorted]
    hostfile_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def phase1_outputs_ready(run_dir: Path, mock_mode: bool) -> bool:
    """True if cached Phase 1 artifacts look complete."""
    rank_bindings_path, rankfile_path = get_generate_rank_bindings_output_paths(run_dir)
    mapping_path = run_dir / RANK_BINDINGS_MAPPING_FILENAME
    rank_bindings_ok = rank_bindings_path.is_file() and rank_bindings_path.stat().st_size > 0
    mapping_ok = mapping_path.is_file() and mapping_path.stat().st_size > 0
    if not (rank_bindings_ok or mapping_ok) or not rankfile_path.is_file():
        return False
    if rankfile_path.stat().st_size == 0:
        return False
    if mock_mode:
        p2 = run_dir / PHASE2_MOCK_MAPPING_FILENAME
        if not p2.is_file() or p2.stat().st_size == 0:
            return False
        try:
            descriptors = load_mock_rank_to_descriptors(p2)
            if not descriptors or any(path.stat().st_size == 0 for path in descriptors.values()):
                return False
        except (OSError, ValueError, yaml.YAMLError):
            return False
    return True


def parse_rankfile(rankfile_path: Path) -> Dict[int, str]:
    """Parse OpenMPI rankfile to extract rank -> hostname mapping.

    Args:
        rankfile_path: Path to rankfile

    Returns:
        Dictionary mapping rank (int) -> hostname (str)
    """
    rank_to_host: Dict[int, str] = {}
    with open(rankfile_path, "r") as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if not line or line.startswith("#"):
                continue
            # Parse format: rank N=hostname slot(s)=X (OpenMPI accepts both slot= and slots=)
            match = re.match(r"rank\s+(\d+)=([^\s]+)\s+slots?=[\d\-]+", line)
            if match:
                rank = int(match.group(1))
                hostname = match.group(2)
                rank_to_host[rank] = hostname
            else:
                logger.debug(f"{TT_RUN_PREFIX} rankfile line skipped (unrecognized format): {line!r}")
    return rank_to_host


def rankfile_needs_oversubscribe(rankfile_path: Path) -> bool:
    """Check if rankfile requires --oversubscribe (multiple ranks per host).

    Args:
        rankfile_path: Path to rankfile

    Returns:
        True if any host has more than one rank assigned (requires oversubscription)
    """
    rank_to_host = parse_rankfile(rankfile_path)
    if not rank_to_host:
        return False

    # Count ranks per host
    host_to_rank_count: Dict[str, int] = {}
    for hostname in rank_to_host.values():
        host_to_rank_count[hostname] = host_to_rank_count.get(hostname, 0) + 1

    # Check if any host has more than one rank
    return any(count > 1 for count in host_to_rank_count.values())


def host_list_needs_oversubscribe(hosts: List[str]) -> bool:
    """True iff the host list names the same hostname more than once (multiple Phase 1 procs on one node)."""
    return len(hosts) > len(set(hosts))


def host_csv_needs_oversubscribe(host_csv: str) -> bool:
    """True iff a comma-separated ``--host`` value lists the same bare hostname more than once.

    Tokens with an explicit slot count (``host:N``) are ignored; OpenMPI treats ``N`` as allocated slots.
    """
    tokens = [t.strip() for t in host_csv.split(",") if t.strip()]
    bare_counts: Dict[str, int] = defaultdict(int)
    for t in tokens:
        if ":" in t:
            continue
        bare_counts[t] += 1
    return any(c > 1 for c in bare_counts.values())


def extract_rankfile_path_from_mpi_args_list(mpi_args: List[str]) -> Optional[Path]:
    """Return a resolved rankfile path from MPI placement options, if present and readable."""
    i = 0
    while i < len(mpi_args):
        arg = mpi_args[i]
        if arg in ("--rankfile", "-rankfile", "-rf"):
            if i + 1 < len(mpi_args):
                p = Path(resolve_rankfile_for_mpi(mpi_args[i + 1]))
                if p.is_file():
                    return p
            i += 1
            continue
        if arg.startswith("--rankfile=") or arg.startswith("-rankfile="):
            p = Path(resolve_rankfile_for_mpi(arg.split("=", 1)[1]))
            if p.is_file():
                return p
            i += 1
            continue
        if arg == "--map-by" and i + 1 < len(mpi_args):
            rp = extract_rankfile_path_from_map_by_policy(mpi_args[i + 1])
            if rp:
                p = Path(resolve_rankfile_for_mpi(rp))
                if p.is_file():
                    return p
            i += 2
            continue
        if arg.startswith("--map-by="):
            rp = extract_rankfile_path_from_map_by_policy(arg.split("=", 1)[1])
            if rp:
                p = Path(resolve_rankfile_for_mpi(rp))
                if p.is_file():
                    return p
            i += 1
            continue
        if arg == "--mca" and i + 2 < len(mpi_args) and mpi_args[i + 1] == "rmaps_rankfile_path":
            p = Path(resolve_rankfile_for_mpi(mpi_args[i + 2]))
            if p.is_file():
                return p
            i += 3
            continue
        i += 1
    return None


def mpi_args_host_csvs_need_oversubscribe(mpi_args: List[str]) -> bool:
    """True if any ``--host`` / ``-host`` / ``--host=`` value implies multiple procs on a node (bare duplicates)."""
    i = 0
    while i < len(mpi_args):
        arg = mpi_args[i]
        if arg in ("--host", "-host") and i + 1 < len(mpi_args):
            if host_csv_needs_oversubscribe(mpi_args[i + 1]):
                return True
            i += 2
            continue
        if arg.startswith("--host=") or arg.startswith("-host="):
            if host_csv_needs_oversubscribe(arg.split("=", 1)[1]):
                return True
        i += 1
    return False


def ensure_oversubscribe_for_multi_proc_per_host(
    mpi_args: List[str],
    rankfile_hint: Optional[Path] = None,
) -> List[str]:
    """Prepend ``--oversubscribe`` when placement implies multiple MPI processes per host with default slot counts.

    Covers: rankfile mapping (from ``rankfile_hint`` or parsed MPI args), and duplicate bare hostnames in ``--host``.
    """
    if "--oversubscribe" in mpi_args:
        return mpi_args

    need = False

    rankfile_paths: List[Path] = []
    if rankfile_hint is not None:
        rankfile_paths.append(rankfile_hint)
    extracted = extract_rankfile_path_from_mpi_args_list(mpi_args)
    if extracted is not None:
        rankfile_paths.append(extracted)

    seen: set[str] = set()
    for p in rankfile_paths:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file() and rankfile_needs_oversubscribe(p):
            need = True
            break

    if not need and mpi_args_host_csvs_need_oversubscribe(mpi_args):
        need = True

    if not need:
        return mpi_args

    return ["--oversubscribe"] + mpi_args


def mpi_args_set_yield_when_idle(mpi_args: Optional[List[str]]) -> bool:
    """True if ``mpi_args`` already sets the ``mpi_yield_when_idle`` MCA param (any value).

    Used so tt-run's oversubscription default does not override an explicit user choice.
    """
    if not mpi_args:
        return False
    args = list(mpi_args)
    for i, arg in enumerate(args):
        if arg in ("--mca", "-mca") and i + 1 < len(args) and args[i + 1] == "mpi_yield_when_idle":
            return True
        if arg.startswith(("--mca=", "-mca=")) and "mpi_yield_when_idle" in arg:
            return True
    return False


def yield_when_idle_mca_args(mpi_args: Optional[List[str]]) -> List[str]:
    """MCA args to make idle MPI ranks yield the CPU (``sched_yield``) instead of busy-polling.

    Returned (``["--mca", "mpi_yield_when_idle", "1"]``) only when placement is oversubscribed
    (more ranks than cores) and the user has not already set the param. This is exactly the case
    where aggressive busy-poll starves co-located ranks and livelocks the control-plane handshake
    on mock / CPU-only multi-host runs. Normally-subscribed runs (one rank per core) get ``[]`` and
    keep the low-latency busy-poll default. Injected *before* the user's ``--mpi-args`` so an
    explicit ``--mca mpi_yield_when_idle 0`` still wins (Open MPI: last value on the line prevails).
    """
    if mpi_args_set_yield_when_idle(mpi_args):
        return []
    return ["--mca", "mpi_yield_when_idle", "1"]


def build_host_slots_from_rankfile(rankfile_path: Path) -> tuple[str, int]:
    """Build --host host1:N,host2:N string and total rank count from rankfile.

    Args:
        rankfile_path: Path to OpenMPI rankfile

    Returns:
        Tuple of (host_slots_str, total_ranks). host_slots_str is in format
        "host1:4,host2:4" for use with mpirun --host. Returns ("", 0) if rankfile
        is empty or unparseable.
    """
    rank_to_host = parse_rankfile(rankfile_path)
    if not rank_to_host:
        return ("", 0)

    # Build host -> count, preserving order of first appearance (by rank order)
    host_to_count: Dict[str, int] = {}
    for rank in sorted(rank_to_host.keys()):
        hostname = rank_to_host[rank]
        host_to_count[hostname] = host_to_count.get(hostname, 0) + 1

    # Format as host1:count1,host2:count2
    host_parts = [f"{host}:{count}" for host, count in host_to_count.items()]
    host_str = ",".join(host_parts)
    total_ranks = len(rank_to_host)
    return (host_str, total_ranks)


def build_phase2_mock_mapping(
    rankfile_path: Path,
    phase1_hosts: Optional[List[str]],
    phase1_mock_rank_to_desc: Optional[Dict[int, Path]],
) -> Optional[Dict[int, Path]]:
    """Build Phase 2 mock cluster descriptor mapping from Phase 1 mapping.

    Maps Phase 2 ranks (from generated rank_bindings.yaml) to Phase 1 mock descriptors
    based on host assignment. If Phase 1 used hosts, Phase 2 ranks on the same host
    get the Phase 1 rank's descriptor for that host. If Phase 1 used mock (all localhost),
    Phase 2 ranks map directly to Phase 1 ranks.

    Args:
        rankfile_path: Path to generated rankfile (maps Phase 2 ranks to hosts)
        phase1_hosts: List of hosts used in Phase 1 (None if mock cluster)
        phase1_mock_rank_to_desc: Phase 1 mock descriptor mapping (rank -> path)

    Returns:
        Dictionary mapping Phase 2 rank -> mock descriptor path, or None if no mock cluster
    """
    if not phase1_mock_rank_to_desc:
        return None

    # Parse rankfile to get Phase 2 rank -> host mapping
    phase2_rank_to_host = parse_rankfile(rankfile_path)

    # Build Phase 2 rank -> Phase 1 rank -> mock descriptor mapping
    phase2_mock_mapping: Dict[int, Path] = {}

    if phase1_hosts:
        # Phase 1 used hosts: map by host (first rank on each host gets that host's Phase 1 rank's descriptor)
        # Build host -> Phase 1 rank mapping (first rank on each host)
        host_to_phase1_rank: Dict[str, int] = {}
        for phase1_rank, host in enumerate(phase1_hosts):
            if host not in host_to_phase1_rank:
                host_to_phase1_rank[host] = phase1_rank

        # Map Phase 2 ranks to Phase 1 ranks by host
        for phase2_rank, hostname in phase2_rank_to_host.items():
            if hostname in host_to_phase1_rank:
                phase1_rank = host_to_phase1_rank[hostname]
                if phase1_rank in phase1_mock_rank_to_desc:
                    phase2_mock_mapping[phase2_rank] = phase1_mock_rank_to_desc[phase1_rank]
            else:
                # Host not in Phase 1 hosts - shouldn't happen, but fallback to rank 0
                logger.warning(
                    f"{TT_RUN_PREFIX} Phase 2 rank {phase2_rank} on host {hostname} "
                    f"not found in Phase 1 hosts. Using Phase 1 rank 0 mock descriptor."
                )
                if 0 in phase1_mock_rank_to_desc:
                    phase2_mock_mapping[phase2_rank] = phase1_mock_rank_to_desc[0]
    else:
        # Phase 1 used mock (all localhost): map Phase 2 ranks directly to Phase 1 ranks
        # This assumes Phase 2 ranks are in the same order as Phase 1 ranks
        for phase2_rank in sorted(phase2_rank_to_host.keys()):
            # Map Phase 2 rank to Phase 1 rank directly (modulo if Phase 2 has more ranks).
            # ``len(phase1_mock_rank_to_desc)`` is the number of entries, not max_rank+1 (sparse keys affect modulo).
            phase1_rank = phase2_rank % len(phase1_mock_rank_to_desc)
            if phase1_rank in phase1_mock_rank_to_desc:
                phase2_mock_mapping[phase2_rank] = phase1_mock_rank_to_desc[phase1_rank]

    return phase2_mock_mapping


def build_generate_rank_bindings_mpi_cmd(
    executable: Path,
    mgd_path: Path,
    hosts: Optional[List[str]],
    output_dir: Path,
    mock_rank_to_desc: Optional[Dict[int, Path]] = None,
    mpi_args: Optional[List[str]] = None,
    *,
    mgd_is_mapping_yaml: Optional[bool] = None,
    factory_system_descriptor: Optional[Path] = None,
) -> List[str]:
    """Build MPI command for running generate_rank_bindings.

    This is a pure function that constructs the MPI command without executing it.

    Args:
        executable: Path to generate_rank_bindings executable
        mgd_path: Path to single MGD ``.textproto`` or multi-MGD mapping YAML
        hosts: List of hostnames (for real cluster) or None (for mock)
        output_dir: Output directory for generated files
        mock_rank_to_desc: Optional dict mapping rank -> mock cluster descriptor path
        mpi_args: Optional list of additional MPI arguments (e.g., ["--allow-run-as-root"])
        factory_system_descriptor: Optional FSD path. When set, generate_rank_bindings receives it via
            the ``TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH`` env var (per-rank ``-x``) and reads it through
            RTOptions. NOTE: the path is only propagated here; it is not yet consumed for mapping — Phase 1
            still performs live PSD discovery.

    Returns:
        List of command-line arguments for mpirun

    Raises:
        ValueError: If neither hosts nor mock_rank_to_desc is provided
    """
    mpi_launcher = get_mpi_launcher()
    cmd = [mpi_launcher]

    # Always enable tagged output for easier debugging (prefixes output with rank info)
    cmd.extend(["--tag-output"])
    # Each rank runs in tt-run-rank, as Phase 2's do: a rank that dies stops the job and is named.
    rank_wrapper = find_tt_run_rank_executable()
    rank_program = rank_wrapper_prefix(rank_wrapper) + [str(executable.resolve())]
    cmd.extend(peer_failure_mca_args(mpi_args, rank_wrapper))

    parent_env_prefix = _parent_env_prefix_from_environ()

    if mock_rank_to_desc:
        ranks = sorted(mock_rank_to_desc.keys())
        phase1_config = TTRunConfig(
            rank_bindings=[RankBinding(rank=r, mesh_id=0) for r in ranks],
            mesh_graph_desc_path=mgd_path,
            mock_cluster_rank_binding=dict(mock_rank_to_desc),
            factory_system_descriptor_path=factory_system_descriptor,
        )
    else:
        phase1_config = TTRunConfig(
            rank_bindings=[RankBinding(rank=0, mesh_id=0)],
            mesh_graph_desc_path=mgd_path,
            factory_system_descriptor_path=factory_system_descriptor,
        )
        cmd.extend(
            build_rank_environment_args(
                phase1_config.rank_bindings[0], phase1_config, parent_env_prefix=parent_env_prefix
            )
        )

    # Add user-provided MPI args (e.g., --allow-run-as-root for Docker containers)
    if mpi_args:
        cmd.extend(mpi_args)

    # Mirror tt-run's default binding policy (see the ``--bind-to none`` block in the main launch path).
    # Without an explicit binding directive, OpenMPI binds each rank to a single core. Phase 1 is
    # compute-heavy: the placement solve runs on one rank while the other ranks busy-spin in MPI waiting
    # for it. With per-core binding those spinning ranks get pinned onto the same cores as the solver rank
    # on core-limited runners (e.g. CI's cpu_medium), serializing them and slowing the solve ~5-6x. This
    # is why the SC36 sweep's Phase-1 producer took ~17 min on CI but tt-run (which already adds
    # --bind-to none) did not. Let the OS load-balance ranks across all cores instead. Skip only when the
    # caller already chose a binding policy.
    if not mpi_args_specify_bind_to(mpi_args):
        cmd.extend(["--bind-to", "none"])

    use_mapping = mesh_graph_path_is_mgd_mapping_yaml(mgd_path) if mgd_is_mapping_yaml is None else mgd_is_mapping_yaml
    mgd_arg = (
        ["--mesh-graph-descriptor-mapping", str(mgd_path.resolve())]
        if use_mapping
        else ["--mesh-graph-descriptor", str(mgd_path.resolve())]
    )

    if mock_rank_to_desc:
        # Mock cluster: all processes on localhost
        # Use per-rank -np 1 segments to set per-rank env vars (similar to legacy_flow)
        # Use --oversubscribe to allow more processes than available slots (needed for mock clusters)
        cmd.extend(["--oversubscribe"])
        # Oversubscribed: yield the CPU on idle MPI spins (see yield_when_idle_mca_args).
        cmd.extend(yield_when_idle_mca_args(mpi_args))
        # Don't specify --host for mock clusters - MPI will default to localhost
        # This avoids "All nodes which are allocated for this job are already filled" errors

        # Build per-rank segments with : separator
        for i, rank in enumerate(sorted(mock_rank_to_desc.keys())):
            if i > 0:
                cmd.append(":")
            binding = phase1_config.rank_bindings[i]
            cmd.extend(["-np", "1"])
            cmd.extend(build_rank_environment_args(binding, phase1_config, parent_env_prefix=parent_env_prefix))
            cmd.extend(rank_program)
            cmd.extend(mgd_arg)
            cmd.extend(["--output-dir", str(output_dir.resolve())])

        # Return early for mock mode (already added executable and args per rank)
        return cmd

    elif hosts:
        # Real cluster: one MPI process per entry in ``hosts`` (duplicate hostnames => multiple procs on one node).
        np = len(hosts)
        hosts_str = ",".join(hosts)
        if host_list_needs_oversubscribe(hosts) and "--oversubscribe" not in (mpi_args or []):
            cmd.extend(["--oversubscribe"])
        cmd.extend(["--host", hosts_str])
        cmd.extend(["-np", str(np)])
        cmd.extend(rank_program)
        cmd.extend(mgd_arg)
        cmd.extend(["--output-dir", str(output_dir.resolve())])
    else:
        raise ValueError("Either hosts or mock_rank_to_desc must be provided")

    return cmd


def run_generate_rank_bindings(
    cmd: List[str],
    cwd: Path,
    subprocess_run=None,
    job_timeout: Optional[float] = None,
    prrte_timeout: bool = False,
    env: Optional[Dict[str, str]] = None,
    direct: bool = False,
    launch_timeout: Optional[float] = None,
    expected_ranks: Optional[int] = None,
) -> int:
    """Run the Phase 1 generate_rank_bindings command.

    Args:
        cmd: Command to run (from build_generate_rank_bindings_mpi_cmd)
        cwd: Working directory for the command
        subprocess_run: A test hook, left None in production. When None, the command runs through run_launcher,
            which owns the job (signals, leftover ranks, shared memory). A test passes its own runner (e.g. a mock)
            to capture the command without launching a real mpirun.
        env: The command's environment (default tt-run's own); a command run without mpirun takes its rank's here.
        direct: The command is one process, not an MPI launcher (the offline Phase 1).

    Returns:
        Exit code from the subprocess
    """
    if subprocess_run is None:
        return run_launcher(
            cmd,
            cwd=cwd,
            job_timeout=job_timeout,
            prrte_timeout=prrte_timeout,
            env=env,
            direct=direct,
            launch_timeout=launch_timeout,
            expected_ranks=expected_ranks,
        )
    result = subprocess_run(cmd, cwd=cwd, env=env)
    return result.returncode if hasattr(result, "returncode") else result


def build_generate_rank_bindings_offline_cmd(
    executable: Path,
    mgd_path: Path,
    fsd_path: Path,
    output_dir: Path,
    *,
    mgd_is_mapping_yaml: Optional[bool] = None,
) -> List[str]:
    """Command for ``generate_rank_bindings --offline``: Phase 1 on the FSD alone, as one process without mpirun, in
    tt-run-rank like any rank (it names the process and stops it the same way).

    It writes one mock cluster descriptor per FSD host into ``output_dir/mock_cluster_desc``, then the usual
    Phase 1 outputs, with ``phase2_mock_mapping.yaml`` pointing at those descriptors.
    """
    use_mapping = mesh_graph_path_is_mgd_mapping_yaml(mgd_path) if mgd_is_mapping_yaml is None else mgd_is_mapping_yaml
    return rank_wrapper_prefix(find_tt_run_rank_executable()) + [
        str(executable.resolve()),
        "--offline",
        "--factory-system-descriptor",
        str(fsd_path.resolve()),
        "--mesh-graph-descriptor-mapping" if use_mapping else "--mesh-graph-descriptor",
        str(mgd_path.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
    ]


class Phase1Failed(RuntimeError):
    """Phase 1 ended non-zero; exit_code is its code (128 + a signal at tt-run, a failing rank's, 241 at a timeout)."""

    def __init__(self, exit_code: int, message: str):
        super().__init__(message)
        self.exit_code = exit_code


def run_phase1_generate_rank_bindings(
    mgd_path: Path,
    hosts: Optional[List[str]],
    output_dir: Path,
    subprocess_run=None,
    mock_rank_to_desc: Optional[Dict[int, Path]] = None,
    mpi_args: Optional[List[str]] = None,
    *,
    mgd_is_mapping_yaml: Optional[bool] = None,
    factory_system_descriptor: Optional[Path] = None,
    offline: bool = False,
    job_timeout: Optional[float] = None,
    launch_timeout: Optional[float] = None,
) -> tuple[Path, Path]:
    """Run Phase 1: generate_rank_bindings for rank_bindings (or overlay mapping), rankfile, and mocks.

    Orchestrates the Phase 1 MPI call and validates outputs.  No sleep is needed:
    generate_rank_bindings calls fsync() on every output file and the output directory
    before its final MPI barrier, so all writes are durable on the server by the time
    the subprocess exits and subprocess.run() returns here.

    Args:
        mgd_path: Path to mesh graph descriptor or to multi-MGD mapping YAML
        hosts: List of hostnames (for real cluster) or None (for mock)
        output_dir: Output directory (typically generated/ttrun)
        subprocess_run: Subprocess run function (injectable for testing)
        mock_rank_to_desc: Optional dict mapping rank -> mock cluster descriptor path
        mpi_args: Optional list of additional MPI arguments (e.g., ["--allow-run-as-root"])
        offline: Run ``generate_rank_bindings --offline`` on ``factory_system_descriptor`` instead of mpirun;
            ``hosts``, ``mock_rank_to_desc`` and ``mpi_args`` are not used.

    Returns:
        Tuple of (
            Phase-2 tt-run input (
                ``rank_bindings.yaml`` path for single-MGD, or ``rank_bindings_mapping.yaml`` for multi-MGD
            ),
            rankfile path,
        )

    Raises:
        FileNotFoundError: If generate_rank_bindings executable not found
        RuntimeError: If Phase 1 fails or outputs are missing
    """
    executable = find_generate_rank_bindings_executable()
    env = None
    if offline:
        if factory_system_descriptor is None:
            raise ValueError("offline requires factory_system_descriptor")
        cmd = build_generate_rank_bindings_offline_cmd(
            executable, mgd_path, factory_system_descriptor, output_dir, mgd_is_mapping_yaml=mgd_is_mapping_yaml
        )
        # One process, no mpirun to carry its environment: the same rank environment mpirun gets with -x.
        config = TTRunConfig(
            rank_bindings=[RankBinding(rank=0, mesh_id=0)],
            mesh_graph_desc_path=mgd_path,
            factory_system_descriptor_path=factory_system_descriptor,
        )
        env = rank_process_env(config.rank_bindings[0], config)
    else:
        cmd = build_generate_rank_bindings_mpi_cmd(
            executable,
            mgd_path,
            hosts,
            output_dir,
            mock_rank_to_desc,
            mpi_args,
            mgd_is_mapping_yaml=mgd_is_mapping_yaml,
            factory_system_descriptor=factory_system_descriptor,
        )

    logger.info(f"{TT_RUN_PREFIX} Phase 1: Running generate_rank_bindings...")
    logger.debug(f"{TT_RUN_PREFIX} Phase 1 command: {' '.join(cmd)}")

    # generate_rank_bindings writes to output_dir (passed via --output-dir)
    exit_code = run_generate_rank_bindings(
        cmd,
        cwd=ORIGINAL_CWD,
        subprocess_run=subprocess_run,
        job_timeout=job_timeout,
        prrte_timeout=mpi_args_timeout(mpi_args) is not None,
        env=env,
        direct=offline,
        launch_timeout=None if offline else launch_timeout,
        expected_ranks=None if offline else len(mock_rank_to_desc or hosts or []),
    )

    if exit_code != 0:
        raise Phase1Failed(
            exit_code, f"generate_rank_bindings failed with exit code {exit_code}. Command: {' '.join(cmd)}"
        )

    # Validate outputs exist (single-MGD: rank_bindings.yaml; multi: rank_bindings_mapping.yaml + per-sub-context YAMLs).
    _, rankfile_path = get_generate_rank_bindings_output_paths(output_dir)
    use_mapping = mesh_graph_path_is_mgd_mapping_yaml(mgd_path) if mgd_is_mapping_yaml is None else mgd_is_mapping_yaml
    phase2_bindings_input = phase1_rank_bindings_input_path(output_dir, use_mapping)

    if not phase2_bindings_input.exists():
        raise RuntimeError(
            f"Phase 1 output not found: {phase2_bindings_input}. " "generate_rank_bindings may have failed silently."
        )

    if not rankfile_path.exists():
        raise RuntimeError(
            f"Phase 1 output not found: {rankfile_path}. " "generate_rank_bindings may have failed silently."
        )

    logger.info(f"{TT_RUN_PREFIX} Phase 1 complete. Generated: {phase2_bindings_input}, {rankfile_path}")

    return (phase2_bindings_input, rankfile_path)


def get_local_network_interfaces() -> List[str]:
    """Get list of network interface names on the local host.

    Returns:
        List of interface names (e.g., ['lo', 'eth0', 'cnx1'])
    """
    try:
        # /sys/class/net contains symlinks to all network interfaces
        net_path = Path("/sys/class/net")
        if net_path.exists():
            return [p.name for p in net_path.iterdir()]
    except (OSError, PermissionError) as exc:
        # Best-effort enumeration: on non-Linux or restricted environments, fall back to empty list
        logger.debug(f"{TT_RUN_PREFIX} Failed to enumerate network interfaces: {exc}")
    return []


def validate_network_interface(interface: str, verbose: bool = False) -> None:
    """Warn if the specified network interface doesn't exist on the local host.

    This is a best-effort check - we can only validate the local host, not remote
    MPI hosts. The warning helps catch typos and misconfiguration early.

    Args:
        interface: Network interface name to validate (e.g., 'eth0', 'cnx1')
        verbose: If True, log additional diagnostic information
    """
    local_interfaces = get_local_network_interfaces()

    if not local_interfaces:
        # Can't determine interfaces (non-Linux or permission issue), skip check
        if verbose:
            logger.debug(f"{TT_RUN_PREFIX} Unable to enumerate network interfaces, skipping validation")
        return

    if interface not in local_interfaces:
        logger.warning(
            f"{TT_RUN_PREFIX} Network interface '{interface}' not found on local host. "
            f"Available interfaces: {', '.join(sorted(local_interfaces))}. "
            f"Every rank on this host will fail MPI_Init on it (the job ends with exit 14, not a hang). "
            f"Note: This check only validates the local host; the interface may exist on remote MPI hosts."
        )
    elif verbose:
        logger.info(f"{TT_RUN_PREFIX} Network interface '{interface}' found on local host")


_LOGGED_ONCE: set = set()


def _log_once(log, message: str) -> None:
    """Log a message once per tt-run run: Phase 1 and Phase 2 make the same choice and would say it twice."""
    if message not in _LOGGED_ONCE:
        _LOGGED_ONCE.add(message)
        log(message)


@dataclass(frozen=True)
class Transport:
    """The MPI transport between the ranks (tt-run --transport), chosen once by main() and made TRANSPORT by run_flow.
    Each kind owns what it needs: the launch line's MCA arguments, each rank's environment, the launcher and its
    libraries, and whether ULFM runs over it. The choice goes on the launch line, where the environment cannot change
    it (launch_env)."""

    pml = ""
    ulfm = True  # --mca mpi_ft_enable 1 runs over it

    def launcher(self) -> Optional[str]:
        """Its own mpirun, or None for the installed one."""
        return None

    def library_path(self, ld_library_path: str) -> str:
        """LD_LIBRARY_PATH for the launcher and every rank."""
        return ld_library_path

    def rank_env(self, ld_library_path: str) -> Dict[str, str]:
        """What every rank needs (get_rank_environment)."""
        return {}

    def cli_args(self) -> List[str]:
        """tt-run's own options that choose this transport again (a printed re-run line)."""
        return []

    def mpi_args(self, tcp_interface: Optional[str], user: List[str]) -> List[str]:
        """The MCA arguments for the launch line, before --mpi-args (user), which wins."""
        return [] if has_mca_param(user, "pml") else ["--mca", "pml", self.pml]

    @staticmethod
    def resolve(choice: str, roce_home: Optional[Path] = None, mpi_args: Optional[List[str]] = None) -> "Transport":
        """--transport auto|roce|tcp: RoCE when it can run, else TCP, never an error. auto checks this host's RDMA port
        and says at INFO when it takes TCP; an explicit roce leaves the hosts to their ranks' checks (run_flow) and
        warns when the job cannot run it (ULFM, notify, no UCX PML)."""
        if choice == "tcp":
            logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (--transport tcp)")
            return TcpTransport()
        if has_mca_param(mpi_args or [], "pml") or has_mca_param(mpi_args or [], "btl"):
            # The job picks its own PML or BTL (--mpi-args wins): tt-run neither switches to RoCE nor reruns it.
            logger.info(
                f"{TT_RUN_PREFIX} MPI transport: as --mpi-args sets it (its pml/btl); --transport {choice} not applied"
            )
            return TcpTransport()
        roce = RoceTransport(roce_home)
        problems = roce.problems(mpi_args, this_host=choice == "auto")
        if problems and choice == "roce":
            RoceTransport.warn_fallback("; ".join(problems))
            return TcpTransport()
        if problems:
            logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (RoCE not available: {'; '.join(problems)})")
            return TcpTransport()
        logger.info(
            f"{TT_RUN_PREFIX} MPI transport: roce (port {roce.detect_nic() or 'checked on each host'}, {roce_home or 'installed Open MPI'})"
        )
        return roce


@dataclass(frozen=True)
class TcpTransport(Transport):
    """Open MPI's ob1 PML over the TCP BTL, with the TCP interface chosen once (see mpi_args)."""

    pml = "ob1"

    def cli_args(self) -> List[str]:
        return ["--transport", "tcp"]

    def mpi_args(self, tcp_interface: Optional[str], user: List[str]) -> List[str]:
        """ob1 over the TCP BTL and its interface, each added only when nothing else already chose it, in this order
        of precedence: --mpi-args, then --tcp-interface, then the environment (a site profile exporting
        OMPI_MCA_btl_tcp_if_include, as the exabox hosts do), then the default: exclude docker0 and lo. Warns when one
        choice replaces another."""
        args = super().mpi_args(tcp_interface, user) + (
            [] if has_mca_param(user, "btl") else ["--mca", "btl", "self,tcp"]
        )
        if not has_mca_param(user, "btl_tcp_eager_limit"):
            args += ["--mca", "btl_tcp_eager_limit", "262144"]  # #67692: the 64 KiB default costs multi-host bandwidth
        user_chose = [k for k in ("btl_tcp_if_include", "btl_tcp_if_exclude") if has_mca_param(user, k)]
        env_chose = {
            k: os.environ[f"OMPI_MCA_{k}"]
            for k in ("btl_tcp_if_include", "btl_tcp_if_exclude")
            if os.environ.get(f"OMPI_MCA_{k}")
        }
        if user_chose and tcp_interface:
            _log_once(
                logger.warning,
                f"{TT_RUN_PREFIX} Ignoring --tcp-interface={tcp_interface} because --mpi-args already "
                "specifies btl_tcp_if_include or btl_tcp_if_exclude.",
            )
        if not user_chose and tcp_interface:
            args += ["--mca", "btl_tcp_if_include", tcp_interface]
        line_sets = user_chose or (["btl_tcp_if_include"] if tcp_interface else [])

        def line_value(k: str) -> Optional[str]:
            if not user_chose:
                return tcp_interface
            for i, a in enumerate(user):
                if a in ("--mca", "-mca") and i + 2 < len(user) and user[i + 1] == k:
                    return user[i + 2]
            return None

        for k in line_sets:  # the same parameter on the line silently wins; the opposite one is dropped by launch_env
            if k in env_chose and line_value(k) != env_chose[k]:  # the same value replaces nothing
                _log_once(
                    logger.warning,
                    f"{TT_RUN_PREFIX} the launch line's {k} replaces the environment's OMPI_MCA_{k}={env_chose[k]}",
                )
        if not line_sets:
            if env_chose:
                env_text = ", ".join(f"OMPI_MCA_{k}" for k in env_chose)
                _log_once(logger.info, f"{TT_RUN_PREFIX} TCP interface selection left to the environment ({env_text})")
            else:
                args += ["--mca", "btl_tcp_if_exclude", "docker0,lo"]
        return args


@dataclass(frozen=True)
class RoceTransport(Transport):
    """The UCX PML over RC verbs, from the installed Open MPI when it was built with UCX
    (dockerfile/scripts/install-openmpi.sh), or from a separate install (home: --roce-home / TT_RUN_ROCE_HOME, holding
    ompi-ucx/ and ucx/). The line carries only the PML: UCX picks its transports from UCX_TLS, set per rank. ULFM
    crashes the UCX PML (a segfault in MPI_Init), so it never gets mpi_ft_enable."""

    home: Optional[Path] = None
    pml = "ucx"
    ulfm = False
    UCX_TLS = "rc,sm,self"  # RC verbs between hosts, shared memory within one

    class Unusable(Exception):
        """A host of the job cannot carry RoCE ("<host>: <why>"): run_launcher raises it from that rank's stop line."""

    @staticmethod
    def warn_fallback(why: str) -> None:
        logger.warning(
            f"{TT_RUN_PREFIX} WARNING: RoCE is not usable for this job, so the WHOLE job runs over TCP instead. {why}. "
            "Fix RDMA/UCX there, or pass --transport tcp to choose TCP explicitly."
        )

    def cli_args(self) -> List[str]:
        return ["--transport", "roce", *(["--roce-home", str(self.home)] if self.home else [])]

    def launcher(self) -> Optional[str]:
        return str(self.home / "ompi-ucx" / "bin" / "mpirun") if self.home else None

    def library_path(self, ld_library_path: str) -> str:
        """A separate install's libraries first: its binaries would otherwise load the host's Open MPI (they use
        RUNPATH, which LD_LIBRARY_PATH overrides)."""
        return f"{self.home}/ucx/lib:{self.home}/ompi-ucx/lib:{ld_library_path}" if self.home else ld_library_path

    def rank_env(self, ld_library_path: str) -> Dict[str, str]:
        env = {"UCX_TLS": self.UCX_TLS}
        if self.home:
            env["LD_LIBRARY_PATH"] = self.library_path(ld_library_path)
        return env

    @staticmethod
    def detect_nic(
        sysfs: Path = Path("/sys/class/infiniband"),
        dev: Path = Path("/dev/infiniband"),
        verbs: Path = Path("/sys/class/infiniband_verbs"),
    ) -> Optional[str]:
        """``"<device>:<port> (<link layer>)"`` for the first ACTIVE RDMA port this host can use, else None. The port's
        own verbs device has to be in /dev/infiniband: a container may expose none of them, or only another NIC's."""
        exposed = set()
        for node in dev.glob("uverbs*"):
            try:
                exposed.add((verbs / node.name / "ibdev").read_text().strip())
            except OSError:
                continue
        try:
            for state in sorted(sysfs.glob("*/ports/*/state")):
                device = state.parent.parent.parent.name
                if device in exposed and "ACTIVE" in state.read_text():
                    layer = state.parent / "link_layer"
                    kind = layer.read_text().strip() if layer.exists() else "?"
                    return f"{device}:{state.parent.name} ({kind})"
        except OSError:
            pass
        return None

    def has_ucx_pml(self, launcher: str) -> bool:
        """Whether this launcher's Open MPI was built with the UCX PML (its ompi_info lists pml/ucx), with the
        libraries the launcher will run with."""
        ompi_info = Path(shutil.which(launcher) or launcher).resolve().parent / "ompi_info"
        env = {**os.environ, "LD_LIBRARY_PATH": self.library_path(os.environ.get("LD_LIBRARY_PATH", ""))}
        try:
            out = subprocess.run([str(ompi_info), "--parsable"], capture_output=True, text=True, timeout=30, env=env)
        except (OSError, subprocess.SubprocessError):
            return False
        return "mca:pml:ucx:" in out.stdout

    @staticmethod
    def ulfm_requested(mpi_args: List[str]) -> bool:
        """Whether the job asks for ULFM: --with-ft, or mpi_ft_enable on the line (which wins), else in the
        environment (OMPI_MCA_mpi_ft_enable). An explicit 0/false/no/off is no request."""
        if any(a == "--with-ft" or a.startswith("--with-ft=") for a in mpi_args):
            return True
        value = os.environ.get("OMPI_MCA_mpi_ft_enable")
        for i, a in enumerate(mpi_args):
            if a in ("--mca", "-mca") and i + 2 < len(mpi_args) and mpi_args[i + 1] == "mpi_ft_enable":
                value = mpi_args[i + 2]
        return value is not None and value.strip().lower() not in ("0", "false", "no", "off")

    def problems(self, mpi_args: Optional[List[str]] = None, this_host: bool = True) -> List[str]:
        """Why the job cannot run it (none when it can). this_host: also this host's RDMA port; an explicit
        --transport roce leaves every host, this one included, to its rank's own check."""
        problems = []
        if this_host and self.detect_nic() is None:
            problems.append("no ACTIVE RDMA port with a verbs device (/dev/infiniband) on this host")
        if self.ulfm_requested(mpi_args or []):
            problems.append("ULFM (--with-ft or mpi_ft_enable) does not run over the UCX PML")
        if ON_PEER_EXIT == "notify":
            problems.append("--on-peer-exit notify needs ULFM's failure detector, which does not run over the UCX PML")
        if not problems:
            launcher = self.launcher() or get_mpi_launcher()
            if not self.has_ucx_pml(launcher):
                problems.append(f"{launcher} has no UCX PML (install-openmpi.sh builds one; or --roce-home)")
        return problems


TRANSPORT: Transport = TcpTransport()


def default_multihost_mpi_args(tcp_interface: Optional[str], mpi_args: Optional[List[str]] = None) -> List[str]:
    """The MCA arguments tt-run adds for the transport (TRANSPORT.mpi_args), for Phase 1 and Phase 2 alike (unless
    --bare); the caller puts them before --mpi-args."""
    return TRANSPORT.mpi_args(tcp_interface, list(mpi_args or []))


class RankBinding(BaseModel):
    """Binding between MPI rank to target MeshId and MeshHostRankId as defined in the mesh graph descriptor."""

    model_config = {"arbitrary_types_allowed": True}

    rank: int = Field(..., ge=0, description="MPI rank (must be >= 0)")
    mesh_id: int = Field(..., ge=0, description="`MeshId` defines the mesh to which the rank belongs")
    mesh_host_rank: Optional[int] = Field(None, ge=0, description="Host rank within the mesh")
    env_overrides: Dict[str, str] = Field(default_factory=dict, description="Environment variable overrides")
    subcontext_id: Optional[int] = Field(
        None,
        ge=0,
        description="Launcher sub-context id when using merged --rank-bindings-mapping (sets TT_RUN_SUBCONTEXT_ID)",
    )
    subcontext_size: Optional[int] = Field(
        None,
        ge=1,
        description="Number of ranks in this sub-context (merged mapping only; folded into TT_RUN_SUBCONTEXT_SIZES)",
    )
    mesh_graph_desc_path: Optional[Path] = Field(
        None,
        description=(
            "When set (e.g. from merged --rank-bindings-mapping), overrides TTRunConfig.mesh_graph_desc_path "
            "for TT_MESH_GRAPH_DESC_PATH for this rank only."
        ),
    )

    @field_validator("mesh_graph_desc_path", mode="before")
    @classmethod
    def validate_optional_per_rank_mesh(cls, v: Union[str, Path, None]) -> Optional[Path]:
        if v is None or v == "":
            return None
        return resolve_path(v, description="Per-rank mesh graph descriptor", must_be_file=True)


class TTRunConfig(BaseModel):
    """Rank binding YAML specification consumed by `tt-run`."""

    rank_bindings: List[RankBinding] = Field(..., min_length=1, description="Rank to fabric bindings")
    global_env: Dict[str, str] = Field(default_factory=dict, description="Global environment variables for all ranks")
    mesh_graph_desc_path: Path = Field(..., description="Path to mesh graph descriptor")
    mock_cluster_rank_binding: Dict[int, Path] = Field(
        default_factory=dict, description="Mock cluster rank binding configuration (rank -> resolved path)"
    )
    factory_system_descriptor_path: Optional[Path] = Field(
        default=None,
        description="Optional Factory System Descriptor (FSD) path, applied to all ranks via "
        "TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH",
    )

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("rank_bindings")
    def validate_ranks(cls, bindings: List[RankBinding]) -> List[RankBinding]:
        """Ensure ranks are unique and contiguous starting from 0"""
        ranks = [b.rank for b in bindings]

        if len(ranks) != len(set(ranks)):
            raise ValueError("Duplicate ranks found in bindings")

        sorted_ranks = sorted(ranks)
        if sorted_ranks != list(range(len(ranks))):
            raise ValueError(f"Ranks must be contiguous from 0. Got: {sorted_ranks}")

        return bindings

    @field_validator("mesh_graph_desc_path", mode="before")
    @classmethod
    def validate_mesh_graph_exists(cls, path: Union[str, Path], info: ValidationInfo) -> Path:
        """Ensure mesh graph descriptor file exists.

        Uses resolve_path() to search multiple locations for relative paths.
        Skips existence check when skip_mgd_check is True in validation context.
        """
        skip_check = info.context and info.context.get("skip_mgd_check", False)
        return resolve_path(
            path,
            description="Mesh graph descriptor",
            must_be_file=True,
            must_exist=not skip_check,
        )


def get_search_paths() -> List[Optional[Path]]:
    """Get the ordered list of paths to search for relative file resolution.

    Search order:
    1. TT_METAL_HOME - If environment variable is set (explicit user configuration)
    2. ORIGINAL_CWD - Launch directory (critical for SLURM/sbatch where mpirun
       may change the working directory on remote nodes)
    3. Current working directory - Fallback for local execution

    Returns:
        List of paths to search, with None entries for unset optional paths.
    """
    return [
        Path(os.environ["TT_METAL_HOME"]).expanduser() if os.environ.get("TT_METAL_HOME") else None,
        ORIGINAL_CWD,
        Path.cwd(),
    ]


def resolve_path(
    path: Union[str, Path],
    description: str = "file",
    must_exist: bool = True,
    must_be_file: bool = False,
) -> Path:
    """Resolve a path by searching multiple locations.

    For absolute paths, validates existence if required and returns as-is.
    For relative paths, searches locations from get_search_paths() in order.

    Args:
        path: The path to resolve (can be relative or absolute)
        description: Human-readable description for error messages
        must_exist: Raise ValueError if path doesn't exist (default: True)
        must_be_file: Require path to be a file, not directory (default: False)

    Returns:
        Resolved absolute path

    Raises:
        ValueError: If must_exist=True and path not found in any search location
    """
    expanded_path = Path(path).expanduser()

    # Absolute paths: validate and return
    if expanded_path.is_absolute():
        resolved = expanded_path.resolve()
        if must_exist:
            if must_be_file and not resolved.is_file():
                raise ValueError(f"{description} not found: {resolved}")
            elif not must_be_file and not resolved.exists():
                raise ValueError(f"{description} not found: {resolved}")
        return resolved

    # Relative paths: search multiple locations
    search_paths = get_search_paths()
    check_fn = Path.is_file if must_be_file else Path.exists

    # Track TT_METAL_HOME for fallback warning
    tt_metal_home = os.environ.get("TT_METAL_HOME")
    tt_metal_home_checked = False

    for base_path in search_paths:
        if base_path is None:
            continue
        candidate = (base_path / expanded_path).resolve()
        if check_fn(candidate):
            # Warn if TT_METAL_HOME was set but we found the file elsewhere (fallback occurred)
            if tt_metal_home and tt_metal_home_checked and str(base_path) != tt_metal_home:
                logger.debug(
                    f"{TT_RUN_PREFIX} {description} not found in TT_METAL_HOME ({tt_metal_home}), "
                    f"using fallback location: {candidate}"
                )
            else:
                logger.debug(f"{TT_RUN_PREFIX} Resolved {description}: {path} -> {candidate}")
            return candidate
        # Track if we checked TT_METAL_HOME
        if tt_metal_home and str(base_path) == str(Path(tt_metal_home).expanduser()):
            tt_metal_home_checked = True

    # Path not found
    if must_exist:
        searched = [str(p) for p in search_paths if p is not None]
        raise ValueError(
            f"{description} not found: {path}\n"
            f"Searched in: {searched}\n"
            f"Tip: Use an absolute path or ensure the file exists relative to the launch directory."
        )

    # Best-effort resolution when existence check is not required
    return (ORIGINAL_CWD / expanded_path).resolve()


def load_mock_rank_to_descriptors(resolved_config_path: Path) -> Dict[int, Path]:
    """Load rank -> mock cluster descriptor paths from a YAML config file.

    If the document contains ``rank_to_cluster_mock_cluster_desc``, resolve each path.
    Otherwise treat ``resolved_config_path`` as a single cluster descriptor for rank 0.
    """
    with open(resolved_config_path, "r") as f:
        mock_data = yaml.safe_load(f)
    resolved_mock_bindings: Dict[int, Path] = {}
    if mock_data and isinstance(mock_data, dict) and "rank_to_cluster_mock_cluster_desc" in mock_data:
        for rank_key, path in mock_data["rank_to_cluster_mock_cluster_desc"].items():
            rank = int(rank_key)
            resolved_path = resolve_path(
                path, description=f"Mock cluster descriptor for rank {rank}", must_be_file=True
            )
            resolved_mock_bindings[rank] = resolved_path
    else:
        resolved_mock_bindings[0] = resolved_config_path
    return resolved_mock_bindings


def parse_binding_config(
    yaml_path: Path,
    mock_cluster_rank_binding: Optional[Path] = None,
    skip_mgd_check: bool = False,
) -> TTRunConfig:
    """Parse YAML configuration file with schema validation.

    Resolves all relative paths in the configuration against the launch directory
    to ensure proper operation in SLURM/sbatch environments.
    """
    # Resolve the yaml_path first
    resolved_yaml_path = resolve_path(yaml_path, description="Configuration file", must_be_file=True)

    logger.debug(f"{TT_RUN_PREFIX} Loading configuration from: {resolved_yaml_path}")
    logger.debug(f"{TT_RUN_PREFIX} Original CWD: {ORIGINAL_CWD}")

    with open(resolved_yaml_path, "r") as f:
        data = yaml.safe_load(f)

    try:
        config = TTRunConfig.model_validate(data, context={"skip_mgd_check": skip_mgd_check})
    except ValidationError as e:
        raise ValueError(f"Invalid configuration: {e}")

    if mock_cluster_rank_binding:
        resolved_mock_path = resolve_path(
            mock_cluster_rank_binding, description="Mock cluster rank binding configuration", must_be_file=True
        )
        config.mock_cluster_rank_binding = load_mock_rank_to_descriptors(resolved_mock_path)

    return config


@dataclass
class TracyConfig:
    output_root: Path
    base_port: int
    passthrough_args: List[str]


def parse_tracy_args(raw: str) -> TracyConfig:
    """Parse a raw tracy argument string, extracting port and output root for per-rank handling.

    Recognises -t/--port and -o/--output-folder from python -m tracy's interface.
    Those two values are consumed (they become per-rank); everything else is
    forwarded verbatim so that new tracy options work without ttrun changes.
    """
    tokens = shlex.split(raw) if raw else []
    base_port = DEFAULT_TRACY_BASE_PORT
    output_root: Optional[Path] = None
    passthrough: List[str] = []

    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Handle --port=8087 / -t=8087 styles
        if token.startswith("--port=") or token.startswith("-t="):
            value = token.split("=", 1)[1]
            if not value:
                raise ValueError("Tracy port option -t/--port requires a value")
            base_port = int(value)
            i += 1
        # Handle --output-folder=/path / -o=/path styles
        elif token.startswith("--output-folder=") or token.startswith("-o="):
            value = token.split("=", 1)[1]
            if not value:
                raise ValueError("Tracy output option -o/--output-folder requires a value")
            output_root = Path(value)
            i += 1
        # Handle space-separated -t 8087 / --port 8087
        elif token in ("-t", "--port"):
            if i + 1 >= len(tokens):
                raise ValueError("Tracy port option -t/--port requires a value")
            base_port = int(tokens[i + 1])
            i += 2
        # Handle space-separated -o /path / --output-folder /path
        elif token in ("-o", "--output-folder"):
            if i + 1 >= len(tokens):
                raise ValueError("Tracy output option -o/--output-folder requires a value")
            output_root = Path(tokens[i + 1])
            i += 2
        else:
            passthrough.append(token)
            i += 1

    if output_root is None:
        # Match tt-run's environment propagation: prefer TT_METAL_HOME, then ORIGINAL_CWD,
        # and finally fall back to the module-level ORIGINAL_CWD captured at import time.
        tt_metal_home = os.environ.get("TT_METAL_HOME")
        if tt_metal_home is None:
            original_cwd_env = os.environ.get("ORIGINAL_CWD")
            base_dir = Path(original_cwd_env) if original_cwd_env is not None else ORIGINAL_CWD
        else:
            base_dir = Path(tt_metal_home)
        output_root = base_dir / "generated/profiler/ttrun"

    output_root = output_root.expanduser().resolve()
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except (OSError, PermissionError) as exc:
        # Surface filesystem issues as user-level configuration errors; the CLI wraps ValueError into ClickException.
        raise ValueError(f"Unable to create tracy output directory '{output_root}': {exc}") from exc

    if base_port <= 0:
        raise ValueError("Tracy base port must be a positive integer")

    return TracyConfig(output_root=output_root, base_port=base_port, passthrough_args=passthrough)


def parse_rank_bindings_mapping(
    mapping_yaml_path: Path,
    mock_cluster_rank_binding: Optional[Path] = None,
    skip_mgd_check: bool = False,
) -> TTRunConfig:
    """Load subcontext_id_to_rank_bindings, merge overlays into one TTRunConfig (global MPI ranks)."""
    resolved_mapping = resolve_path(mapping_yaml_path, description="Rank bindings mapping file", must_be_file=True)
    mapping_dir = resolved_mapping.parent

    with open(resolved_mapping, "r") as f:
        data = yaml.safe_load(f)

    map_key = "subcontext_id_to_rank_bindings"
    if not data or map_key not in data:
        raise ValueError(f"Rank bindings mapping must contain '{map_key}'")

    raw_map = data[map_key]
    if not raw_map:
        raise ValueError(f"'{map_key}' must not be empty")

    raw_keys = list(raw_map.keys())
    try:
        sub_ids = [int(k) for k in raw_keys]
    except (TypeError, ValueError) as e:
        raise ValueError(f"'{map_key}' keys must be integers (got {raw_keys}): {e}")
    expected_ids = list(range(len(sub_ids)))
    if sub_ids != expected_ids:
        raise ValueError(
            f"'{map_key}' keys must be dense and monotonic starting at 0 " f"(expected {expected_ids}, got {sub_ids})"
        )
    merged_rank_bindings: List[RankBinding] = []
    first_mesh: Optional[Path] = None
    merged_global_env: Dict[str, str] = {}
    global_offset = 0

    for sub_id in raw_keys:
        overlay_value = raw_map[sub_id]
        overlay_path = Path(overlay_value)
        if not overlay_path.is_absolute():
            candidate = (mapping_dir / overlay_path).resolve()
            if candidate.is_file():
                sub_config = parse_binding_config(candidate, None, skip_mgd_check=skip_mgd_check)
            else:
                sub_config = parse_binding_config(overlay_path, None, skip_mgd_check=skip_mgd_check)
        else:
            sub_config = parse_binding_config(overlay_path, None, skip_mgd_check=skip_mgd_check)

        if first_mesh is None:
            first_mesh = sub_config.mesh_graph_desc_path
            merged_global_env = dict(sub_config.global_env)
        else:
            for k, v in sub_config.global_env.items():
                if k in merged_global_env and merged_global_env[k] != v:
                    raise ValueError(f"global_env conflict on key {k!r} between sub-contexts")
                merged_global_env[k] = v

        sub_n = len(sub_config.rank_bindings)
        sid_int = int(sub_id)
        for binding in sorted(sub_config.rank_bindings, key=lambda b: b.rank):
            merged_rank_bindings.append(
                binding.model_copy(
                    update={
                        "rank": global_offset + binding.rank,
                        "subcontext_id": sid_int,
                        "subcontext_size": sub_n,
                        "mesh_graph_desc_path": sub_config.mesh_graph_desc_path,
                    }
                )
            )
        global_offset += sub_n

    size_per_sub: Dict[int, int] = {}
    for b in merged_rank_bindings:
        if b.subcontext_id is not None and b.subcontext_size is not None:
            size_per_sub[int(b.subcontext_id)] = int(b.subcontext_size)
    if size_per_sub:
        merged_global_env["TT_RUN_SUBCONTEXT_SIZES"] = ",".join(str(size_per_sub[i]) for i in sorted(size_per_sub))

    merged = TTRunConfig(
        rank_bindings=merged_rank_bindings,
        global_env=merged_global_env,
        mesh_graph_desc_path=first_mesh,  # type: ignore[arg-type]
        mock_cluster_rank_binding={},
    )

    if mock_cluster_rank_binding:
        resolved_mock_path = resolve_path(
            mock_cluster_rank_binding, description="Mock cluster rank binding configuration", must_be_file=True
        )
        resolved_mock_bindings = load_mock_rank_to_descriptors(resolved_mock_path)
        expected_ranks = set(range(global_offset))
        if set(resolved_mock_bindings.keys()) != expected_ranks:
            raise ValueError(
                f"Mock cluster mapping ranks {sorted(resolved_mock_bindings.keys())} "
                f"do not match merged rank bindings {sorted(expected_ranks)}"
            )
        merged.mock_cluster_rank_binding = resolved_mock_bindings

    return merged


def _parent_env_prefix_from_environ() -> Dict[str, str]:
    """Env vars from :data:`os.environ` matching passthrough prefixes, excluding the blocklist.

    Logs debug for propagated and blocked keys (call once per mpirun command build to avoid spam).
    """
    env: Dict[str, str] = {}
    passthrough_vars: List[str] = []
    blocked_vars: List[str] = []
    for key, value in os.environ.items():
        if key.startswith(ENV_PASSTHROUGH_PREFIXES):
            if key in ENV_BLOCKLIST:
                blocked_vars.append(key)
            else:
                env[key] = value
                passthrough_vars.append(key)

    if passthrough_vars:
        logger.debug(
            f"{TT_RUN_PREFIX} Auto-propagating {len(passthrough_vars)} environment variables "
            f"with prefixes {ENV_PASSTHROUGH_PREFIXES}: {', '.join(sorted(passthrough_vars))}"
        )

    if blocked_vars:
        logger.debug(
            f"{TT_RUN_PREFIX} Blocked {len(blocked_vars)} environment variables from pass-through "
            f"(managed by tt-run or rank bindings): {', '.join(sorted(blocked_vars))}"
        )

    return env


def get_rank_environment(
    binding: RankBinding,
    config: TTRunConfig,
    *,
    parent_env_prefix: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Get all environment variables for a specific rank.

    Args:
        binding: Rank binding configuration
        config: Global configuration

    Returns:
        Dictionary of environment variables for this rank
    """
    if parent_env_prefix is not None:
        env = dict(parent_env_prefix)
    else:
        env = dict(_parent_env_prefix_from_environ())

    # Use ORIGINAL_CWD as the default for TT_METAL_HOME when not explicitly set.
    # This assumes the launch directory is on a shared filesystem (NFS) visible to all nodes.
    default_tt_metal_home = os.environ.get("TT_METAL_HOME", str(ORIGINAL_CWD))

    mesh_graph_path = (
        binding.mesh_graph_desc_path if binding.mesh_graph_desc_path is not None else config.mesh_graph_desc_path
    )

    # Set/override core tt-run managed variables
    # Note: Path objects are converted to str here at the env var boundary
    env.update(
        {
            "TT_MESH_ID": str(binding.mesh_id),
            "TT_MESH_GRAPH_DESC_PATH": str(mesh_graph_path),
            "TT_METAL_HOME": default_tt_metal_home,
            "TT_METAL_RUNTIME_ROOT": os.environ.get("TT_METAL_RUNTIME_ROOT", default_tt_metal_home),
            "PYTHONPATH": os.environ.get("PYTHONPATH", str(ORIGINAL_CWD)),
            # 26640: TODO - Investigate why this needs to be set for multi-host CI environments
            "LD_LIBRARY_PATH": os.environ.get(
                "LD_LIBRARY_PATH", DEFAULT_LD_LIBRARY_PATH.format(home=str(ORIGINAL_CWD))
            ),
            # Pass the original CWD to subprocesses so they can resolve relative paths correctly
            "TT_RUN_ORIGINAL_CWD": str(ORIGINAL_CWD),
            # Global MPI world rank; read by tt-triage (tools/triage/utils.py, inspector_data.py)
            "TT_RUN_RANK": str(binding.rank),
        }
    )

    # Pass critical shell/user environment variables.
    # HOME and USER are required by OpenMPI for process management and state files.
    # PATH enables finding executables (e.g., pytest in venv).
    # VIRTUAL_ENV enables venv-aware execution on remote hosts.
    for var in ("HOME", "USER", "PATH", "VIRTUAL_ENV"):
        if os.environ.get(var):
            env[var] = os.environ[var]

    # PYTHONHOME: Only pass through if explicitly set. Do NOT default to ORIGINAL_CWD.
    # Setting PYTHONHOME incorrectly causes Python to look for its standard library
    # in the wrong location, resulting in "ModuleNotFoundError: No module named 'encodings'".
    # When using a virtualenv, PYTHONHOME should not be set - Python determines the
    # correct paths from the executable location.
    if os.environ.get("PYTHONHOME"):
        env["PYTHONHOME"] = os.environ["PYTHONHOME"]

    # Add TT_MESH_HOST_RANK only if mesh_host_rank is set
    if binding.mesh_host_rank is not None:
        env["TT_MESH_HOST_RANK"] = str(binding.mesh_host_rank)

    if binding.subcontext_id is not None:
        env["TT_RUN_SUBCONTEXT_ID"] = str(binding.subcontext_id)

    if config.mock_cluster_rank_binding:
        env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(config.mock_cluster_rank_binding[binding.rank])

    # Factory System Descriptor: applied to all ranks and read via RTOptions in the worker process. NOTE: the
    # path is only propagated for now; it is not yet consumed for mapping (Phase 1 still does live PSD discovery).
    if config.factory_system_descriptor_path is not None:
        env[FACTORY_SYSTEM_DESCRIPTOR_ENV_VAR] = str(config.factory_system_descriptor_path)

    # Apply environment variables with expansion and proper precedence
    # Global environment variables first
    env.update({k: os.path.expandvars(v) for k, v in config.global_env.items()})
    # Rank-specific overrides last (higher precedence). TT_METAL_CLUSTER_ID arrives here from the
    # phase-1 rank binding; a value exported in the parent environment is on ENV_BLOCKLIST.
    env.update({k: os.path.expandvars(v) for k, v in binding.env_overrides.items()})
    # The transport's own settings last: every rank of the job must run the same one (an override of UCX_TLS on one
    # rank would skip its RoCE check while the others wait for it), and --roce-home's libraries stay first.
    env.update(TRANSPORT.rank_env(env.get("LD_LIBRARY_PATH", "")))

    if extra_env:
        env.update(extra_env)

    return env


def rank_process_env(binding: RankBinding, config: TTRunConfig) -> Dict[str, str]:
    """The environment of a rank tt-run starts without mpirun (the offline Phase 1): tt-run's own plus the same rank
    environment mpirun gets with -x (get_rank_environment), so every phase sets its variables one way."""
    return {**os.environ, **get_rank_environment(binding, config)}


def build_rank_environment_args(
    binding: RankBinding,
    config: TTRunConfig,
    *,
    parent_env_prefix: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build environment variable arguments for mpirun.

    Args:
        binding: Rank binding configuration
        config: Global configuration
        parent_env_prefix: If set, reuse this prefix pass-through dict for all ranks (avoids re-scanning
            :data:`os.environ` per rank). When omitted, scans the environment (and logs) on each call.

    Returns:
        List of ["-x", "KEY=value"] arguments for mpirun
    """
    env_args = []
    env = get_rank_environment(binding, config, parent_env_prefix=parent_env_prefix, extra_env=extra_env)

    for key, value in env.items():
        env_args.extend(["-x", f"{key}={value}"])

    return env_args


def resolve_rankfile_for_mpi(rankfile_path: str) -> str:
    """Resolve rankfile path when possible; preserve original on lookup failure."""
    try:
        return str(resolve_path(rankfile_path, description="MPI rankfile", must_be_file=True))
    except ValueError:
        logger.warning(
            f"{TT_RUN_PREFIX} Could not resolve MPI rankfile path '{rankfile_path}'. " "Passing it to mpirun unchanged."
        )
        return rankfile_path


def extract_rankfile_path_from_map_by_policy(policy: str) -> Optional[str]:
    """Extract rankfile path from --map-by policy if using rankfile:file=... syntax."""
    idx = policy.lower().find("rankfile:file=")
    if idx < 0:
        return None
    rest = policy[idx + len("rankfile:file=") :]
    end = len(rest)
    for sep in (",", " "):
        j = rest.find(sep)
        if j >= 0:
            end = min(end, j)
    path = rest[:end].strip()
    if not path:
        logger.warning(f"{TT_RUN_PREFIX} Ignoring empty path in MPI --map-by policy segment {policy!r}")
        return None
    return path


def _replace_rankfile_file_in_map_by_policy(policy: str, new_path: str) -> str:
    """Swap the path in ``rankfile:file=`` inside a ``--map-by`` policy string for ``new_path``."""
    idx = policy.lower().find("rankfile:file=")
    if idx < 0:
        return policy
    start = idx + len("rankfile:file=")
    rest = policy[start:]
    end = len(rest)
    for sep in (",", " "):
        j = rest.find(sep)
        if j >= 0:
            end = min(end, j)
    return policy[:idx] + f"rankfile:file={new_path}" + policy[start + end :]


def extract_rankfile_hosts(rankfile_path: str) -> List[str]:
    """Extract unique hosts from an OpenMPI rankfile, preserving first-seen order."""
    hosts = []
    seen_hosts = set()
    try:
        with open(rankfile_path, "r") as rankfile:
            for raw_line in rankfile:
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue

                match = RANKFILE_LINE_PATTERN.match(line)
                if not match:
                    continue

                host = match.group(1)
                if host not in seen_hosts:
                    seen_hosts.add(host)
                    hosts.append(host)
    except OSError as exc:
        logger.warning(f"{TT_RUN_PREFIX} Failed to read rankfile '{rankfile_path}' for host inference: {exc}")

    return hosts


def has_host_selection_args(mpi_args: List[str]) -> bool:
    """Return True if host selection arguments are already present."""
    for arg in mpi_args:
        for host_flag in MPI_HOST_FLAGS:
            if arg == host_flag or arg.startswith(f"{host_flag}="):
                return True
    return False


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


def normalize_rankfile_mpi_args(
    mpi_args: Optional[List[str]], rankfile_syntax: RankfileSyntax, cwd: Optional[Path] = None
) -> List[str]:
    """Normalize rankfile-related MPI args and infer ``--host`` when a rankfile is present.

    With the default portable form (:attr:`RankfileSyntax.RANKFILE`), ``--rankfile`` is kept
    or produced, and ``--map-by`` … ``rankfile:file=`` is converted to ``--rankfile``.
    For :attr:`RankfileSyntax.MAP_BY_RANKFILE_FILE`, paths inside ``rankfile:file=`` are
    resolved but the map-by form is kept.
    """
    if not mpi_args:
        return []

    cwd_resolved = (cwd if cwd is not None else ORIGINAL_CWD).resolve()
    normalized_args = []
    detected_rankfile_path: Optional[str] = None
    rewrote_rankfile_args = False
    i = 0

    while i < len(mpi_args):
        arg = mpi_args[i]

        if arg in ("--rankfile", "-rankfile", "-rf"):
            if i + 1 >= len(mpi_args):
                logger.warning(f"{TT_RUN_PREFIX} Ignoring malformed rankfile option '{arg}' without a value")
                normalized_args.append(arg)
                i += 1
                continue

            detected_rankfile_path = resolve_rankfile_for_mpi(mpi_args[i + 1])
            normalized_args.extend(build_rankfile_args(rankfile_syntax, Path(detected_rankfile_path), cwd=cwd_resolved))
            rewrote_rankfile_args = True
            i += 2
            continue

        if arg.startswith("--rankfile=") or arg.startswith("-rankfile="):
            rankfile_path = arg.split("=", 1)[1]
            detected_rankfile_path = resolve_rankfile_for_mpi(rankfile_path)
            normalized_args.extend(build_rankfile_args(rankfile_syntax, Path(detected_rankfile_path), cwd=cwd_resolved))
            rewrote_rankfile_args = True
            i += 1
            continue

        if arg == "--map-by":
            if i + 1 >= len(mpi_args):
                normalized_args.append(arg)
                i += 1
                continue

            policy = mpi_args[i + 1]
            rankfile_path = extract_rankfile_path_from_map_by_policy(policy)

            if rankfile_path and rankfile_syntax == RankfileSyntax.MAP_BY_RANKFILE_FILE:
                resolved_abs = Path(resolve_rankfile_for_mpi(rankfile_path)).resolve()
                detected_rankfile_path = str(resolved_abs)
                rel = rankfile_path_for_mpi_cli(resolved_abs, cwd_resolved)
                policy = _replace_rankfile_file_in_map_by_policy(policy, rel)
                normalized_args.extend(["--map-by", policy])
            elif rankfile_path and rankfile_syntax in (
                RankfileSyntax.RANKFILE,
                RankfileSyntax.MCA_RMAPS_RANKFILE_PATH,
            ):
                resolved_rankfile_path = resolve_rankfile_for_mpi(rankfile_path)
                normalized_args.extend(
                    build_rankfile_args(rankfile_syntax, Path(resolved_rankfile_path), cwd=cwd_resolved)
                )
                detected_rankfile_path = resolved_rankfile_path
                rewrote_rankfile_args = True
            else:
                normalized_args.extend(["--map-by", mpi_args[i + 1]])

            i += 2
            continue

        if arg.startswith("--map-by="):
            policy = arg.split("=", 1)[1]
            rankfile_path = extract_rankfile_path_from_map_by_policy(policy)

            if rankfile_path and rankfile_syntax == RankfileSyntax.MAP_BY_RANKFILE_FILE:
                resolved_abs = Path(resolve_rankfile_for_mpi(rankfile_path)).resolve()
                detected_rankfile_path = str(resolved_abs)
                rel = rankfile_path_for_mpi_cli(resolved_abs, cwd_resolved)
                policy = _replace_rankfile_file_in_map_by_policy(policy, rel)
                normalized_args.append(f"--map-by={policy}")
            elif rankfile_path and rankfile_syntax in (
                RankfileSyntax.RANKFILE,
                RankfileSyntax.MCA_RMAPS_RANKFILE_PATH,
            ):
                resolved_rankfile_path = resolve_rankfile_for_mpi(rankfile_path)
                normalized_args.extend(
                    build_rankfile_args(rankfile_syntax, Path(resolved_rankfile_path), cwd=cwd_resolved)
                )
                detected_rankfile_path = resolved_rankfile_path
                rewrote_rankfile_args = True
            else:
                normalized_args.append(arg)

            i += 1
            continue

        normalized_args.append(arg)
        i += 1

    if rewrote_rankfile_args and detected_rankfile_path:
        logger.debug(
            f"{TT_RUN_PREFIX} Normalized MPI rankfile args ({rankfile_syntax.value}) for {detected_rankfile_path}"
        )

    if detected_rankfile_path and not has_host_selection_args(normalized_args):
        rankfile_hosts = extract_rankfile_hosts(detected_rankfile_path)
        if rankfile_hosts:
            host_csv = ",".join(rankfile_hosts)
            normalized_args.extend(["--host", host_csv])
            logger.debug(f"{TT_RUN_PREFIX} Inferred --host {host_csv} from MPI rankfile " f"'{detected_rankfile_path}'")
        else:
            logger.warning(
                f"{TT_RUN_PREFIX} Could not infer hosts from MPI rankfile '{detected_rankfile_path}'. "
                "If mpirun reports host allocation issues, pass --host explicitly."
            )

    return normalized_args


def peer_failure_mca_args(mpi_args: Optional[List[str]], rank_wrapper: Optional[str]) -> List[str]:
    """--mca mpi_ft_enable 1 when ranks run in the wrapper (unless set): a peer's lost socket is then an
    error the survivor sees, not an abort before the stop reaches it."""
    args = mpi_args or []
    if (
        rank_wrapper is None
        or not TRANSPORT.ulfm  # ULFM crashes the UCX PML (a segfault in MPI_Init)
        or any(
            a in ("--mca", "-mca") and i + 2 < len(args) and args[i + 1] == "pml" and args[i + 2] != "ob1"
            for i, a in enumerate(args)
        )
    ):
        if ON_PEER_EXIT == "notify":
            _log_once(
                logger.warning,
                f"{TT_RUN_PREFIX} --on-peer-exit notify needs tt-run-rank and the ob1 pml: without them a failed rank "
                "ends the whole job",
            )
        return []
    out = [] if has_mca_param(args, "mpi_ft_enable") else ["--mca", "mpi_ft_enable", "1"]
    if ON_PEER_EXIT == "notify" and not has_mca_param(args, "mpi_ft_detector"):
        # A failed rank's exit is held by its wrapper, so MPI learns of the death only from ULFM's heartbeat.
        out += [*ULFM_DETECTOR_MCA_ARGS]
    return out


def build_mpi_command(
    config: TTRunConfig,
    program: List[str],
    mpi_args: Optional[List[str]] = None,
    debug_gdbserver: bool = False,
    rankfile_syntax: Optional[RankfileSyntax] = None,
    tracy_config: Optional[TracyConfig] = None,
) -> List[str]:
    """Build OpenMPI command with per-rank environment variables."""
    mpi_launcher = get_mpi_launcher()
    syntax = rankfile_syntax if rankfile_syntax is not None else detect_rankfile_syntax(mpi_launcher)
    effective_mpi_args = normalize_rankfile_mpi_args(mpi_args, syntax)

    cmd = [mpi_launcher]

    bind_to_already_specified = mpi_args_specify_bind_to(effective_mpi_args)
    rankfile_placement = mpi_args_contain_rankfile_options(effective_mpi_args)

    # Open MPI 5 + PRRTE: ``--map-by rankfile:file=...`` (or auto-rewrite from ``--rankfile``) conflicts with
    # ``--bind-to none`` ("PE mapping ... cannot be combined with binding directive other than core/hwt").
    if not bind_to_already_specified and not rankfile_placement:
        cmd.extend(["--bind-to", "none"])
    elif not bind_to_already_specified and rankfile_placement:
        logger.debug(
            f"{TT_RUN_PREFIX} Skipping default --bind-to none because rankfile placement is present in MPI args"
        )

    # Always enable tagged output for easier debugging (prefixes output with rank info)
    cmd.extend(["--tag-output"])

    # When oversubscribed (mock / CPU-only multi-host: more ranks than cores), make idle ranks
    # yield the CPU instead of busy-polling MPI progress, or co-located idle workers starve the
    # rank doing the control-plane solve and the handshake livelocks. Prepended before user args
    # so an explicit --mca mpi_yield_when_idle 0 still overrides.
    if "--oversubscribe" in (effective_mpi_args or []):
        cmd.extend(yield_when_idle_mca_args(effective_mpi_args))

    rank_wrapper = find_tt_run_rank_executable()
    cmd.extend(
        peer_failure_mca_args(effective_mpi_args, None if debug_gdbserver else rank_wrapper)
    )  # wrapped ranks only

    if effective_mpi_args:
        cmd.extend(effective_mpi_args)

    parent_env_prefix = _parent_env_prefix_from_environ()

    # Build per-rank application contexts
    for i, binding in sorted(enumerate(config.rank_bindings), key=lambda x: x[1].rank):
        if i > 0:
            cmd.append(":")

        cmd.extend(["-np", "1"])
        tracy_env: Dict[str, str] = {}
        rank_program = program
        if tracy_config:
            rank_program, tracy_env = wrap_program_with_tracy(program, binding, tracy_config)
        if rank_wrapper and not debug_gdbserver:
            rank_program = rank_wrapper_prefix(rank_wrapper) + list(rank_program)
        cmd.extend(
            build_rank_environment_args(binding, config, parent_env_prefix=parent_env_prefix, extra_env=tracy_env)
        )
        if debug_gdbserver:
            port = 20000 + binding.rank
            echo_part = f'echo "Rank {binding.rank} on $(hostname) listening on :{port}";'
            gdbserver_part = f"exec gdbserver :{port}"
            quoted_program_args = " ".join(shlex.quote(arg) for arg in rank_program)
            cmd_str = f"{echo_part} {gdbserver_part} {quoted_program_args}"
            rank_program = ["bash", "-c", cmd_str]
        cmd.extend(rank_program)

    return cmd


def _is_python_entry_point(path: str) -> bool:
    """Check if an executable is a Python console_scripts entry point by examining its shebang."""
    try:
        with open(path, "r") as f:
            shebang = f.readline(256)
        return shebang.startswith("#!") and "python" in shebang
    except (OSError, UnicodeDecodeError):
        return False


def _normalize_program_for_tracy(program: List[str]) -> List[str]:
    """Normalize a program command for use under ``python -m tracy``.

    Handles three invocation styles:
      1. ``python3 script.py …``  — strip the interpreter (tracy provides its own)
      2. ``python3 -m module …``  — strip the interpreter, keep ``-m module``
      3. ``pytest …`` (bare entry point) — convert to ``-m pytest …``

    Case 3 detects Python console_scripts entry points (installed via pip) by
    resolving the executable on PATH and checking for a Python shebang.  The
    entry point name is assumed to match the importable module name, which holds
    for the vast majority of tools (pytest, coverage, mypy, black, etc.).
    """
    if not program:
        return program

    first = program[0]
    name = Path(first).name

    # Cases 1 & 2: explicit Python interpreter — strip it
    if name in ("python", "python3") or name.startswith("python3."):
        return program[1:]
    if Path(first).resolve() == Path(sys.executable).resolve():
        return program[1:]

    # Case 3: bare command that may be a Python entry point (e.g. pytest)
    if not first.endswith(".py"):
        resolved = shutil.which(first)
        if resolved and _is_python_entry_point(resolved):
            logger.debug(
                f"{TT_RUN_PREFIX} Detected Python entry point '{first}' (shebang), "
                f"converting to '-m {name}' for tracy compatibility"
            )
            return ["-m", name] + program[1:]

        # Fallback: shebang check can fail for binary entry point launchers
        # (e.g. uv-installed tools). Check if the name is importable as a module.
        try:
            if importlib.util.find_spec(name) is not None:
                logger.debug(
                    f"{TT_RUN_PREFIX} Detected importable module '{name}', "
                    f"converting to '-m {name}' for tracy compatibility"
                )
                return ["-m", name] + program[1:]
        except (ModuleNotFoundError, ValueError) as exc:
            # Best-effort detection: failure to probe importability is non-fatal;
            # fall back to leaving the command unchanged.
            logger.debug(
                f"{TT_RUN_PREFIX} Failed to probe importability for module '{name}': {exc}; "
                "leaving program command unchanged"
            )

    return program


def wrap_program_with_tracy(
    program: List[str], binding: RankBinding, tracy_config: TracyConfig
) -> Tuple[List[str], Dict[str, str]]:
    """Return the tracy-wrapped command and any extra env for a rank.

    Only --port and -o are injected per-rank; every other tracy flag comes
    from the user's original --tracy string via passthrough_args.
    """
    rank_output_dir = (tracy_config.output_root / f"rank{binding.rank}").resolve()
    rank_output_dir.mkdir(parents=True, exist_ok=True)
    port = tracy_config.base_port + binding.rank

    tracy_cmd = [
        sys.executable,
        "-m",
        "tracy",
        "--port",
        str(port),
        "-o",
        str(rank_output_dir),
    ]

    if tracy_config.passthrough_args:
        tracy_cmd.extend(tracy_config.passthrough_args)

    tracy_cmd.extend(_normalize_program_for_tracy(program))

    extra_env = {
        "TT_METAL_PROFILER_DIR": str(rank_output_dir),
    }

    return tracy_cmd, extra_env


def print_command(cmd: List[str], prefix: str = TT_RUN_PREFIX) -> None:
    """Pretty print a command for readability."""
    if len(cmd) > PRETTY_PRINT_THRESHOLD:
        parts = []
        current_part = [Path(cmd[0]).name if cmd else "mpirun"]

        for arg in cmd[1:]:
            if arg == ":":
                parts.append(" ".join(current_part))
                current_part = [":"]
            else:
                current_part.append(arg)

        if current_part:
            parts.append(" ".join(current_part))

        logger.info(f"{prefix} Command: " + " ".join(parts))

    else:
        logger.info(f"{prefix} Command: " + " ".join(cmd))


def legacy_flow(
    ctx: click.Context,
    rank_binding: Optional[Path],
    rank_bindings_mapping: Optional[Path],
    dry_run: bool,
    verbose: bool,
    mpi_args: Optional[List[str]],
    debug_gdbserver: bool,
    mock_cluster_rank_binding: Optional[Path],
    skip_executable_check: bool,
    skip_mgd_check: bool,
    bare: bool,
    tcp_interface: Optional[str],
    rankfile: Optional[Path] = None,
    rankfile_syntax: Optional[RankfileSyntax] = None,
    phase2_failure_hint: Phase2FailureHint = "legacy",
    tracy_args: Optional[str] = None,
    factory_system_descriptor: Optional[Path] = None,
    job_timeout: Optional[float] = None,
    launch_timeout: Optional[float] = LAUNCH_TIMEOUT_S,
) -> None:
    """tt-run - MPI process launcher for TT-Metal and TTNN distributed applications

    tt-run is a lightweight wrapper around `mpirun` that simplifies launching
    TT-Metal and TT-NN distributed applications by automatically mapping
    MPI ranks to target MeshId and MeshHostRankId as defined in the mesh graph descriptor.

    \b
    Quick Start:
        # Launch with rank binding configuration
        tt-run --rank-binding rank_binding.yaml ./my_app

        # Launch on multiple hosts with rankfile
        tt-run --rank-binding binding.yaml --mpi-args "--map-by rankfile:file=hosts.txt" ./my_app

    \b
    Rank Binding YAML Example:
        rank_bindings:
          - rank: 0                  # MPI rank
            mesh_id: 0               # Mesh ID
            mesh_host_rank: 0        # Host rank within the mesh
            env_overrides:
              RANK_0_ENV_VAR: "value"
          - rank: 1
            mesh_id: 0
            mesh_host_rank: 1        # Host rank within the mesh
            env_overrides:
              RANK_1_ENV_VAR: "value"
        global_env:                  # Environment variables for all ranks
          TT_LOGGER_LEVEL: Debug
          PYTHONPATH: "${HOME}/my_project:${PYTHONPATH}"  # Supports env var expansion
        mesh_graph_desc_path: "path/to/mesh_graph.yaml"  # Required

    \b
    Understanding --rank-binding vs MPI Host Options:
        tt-run's --rank-binding and MPI's host/rankfile options serve complementary purposes:

        --rank-binding (tt-run):
            Configures TT-Metal mesh topology. Maps MPI ranks to:
            - mesh_id: Which TT-Metal mesh the rank belongs to
            - mesh_host_rank: Position within the mesh
            - env_overrides: Per-rank environment variables (e.g., TT_VISIBLE_DEVICES)
            This is about TT-Metal's logical device organization.

        --mpi-args "--host ..." or "--map-by rankfile:file=...":
            Configures MPI process placement. Tells mpirun:
            - Which physical cluster nodes to spawn processes on
            - How to distribute ranks across those nodes
            This is about physical cluster topology.

        For multi-host setups, you typically need BOTH:
            tt-run --rank-binding mesh_config.yaml \\
                   --mpi-args "--host nodeA,nodeB --map-by rankfile:file=generated/ttrun/rankfile" \\
                   ./my_app

        The rank-binding configures what each MPI rank "sees" in terms of TT-Metal devices,
        while the MPI host options control where those ranks physically execute.

    \b
    Examples:
        # Single host, multiple processes
        tt-run --rank-binding rank_binding.yaml ./my_app

        # Multi-host with rankfile (multihost MPI settings are default)
        tt-run --rank-binding binding.yaml --mpi-args "--map-by rankfile:file=hosts.txt" ./my_app

        # Multi-host with specific network interface (e.g., ConnectX NIC)
        tt-run --rank-binding binding.yaml --tcp-interface cnx1 --mpi-args "--map-by rankfile:file=hosts.txt" ./my_app

        # With additional MPI args
        tt-run --rank-binding binding.yaml --mpi-args "--bind-to core" ./my_app

        # Dry run to see command
        tt-run --rank-binding binding.yaml --dry-run ./my_app

    \b
    Environment Variables:
        The following variables are automatically set for each rank:
        - TT_MESH_ID: Mesh identifier
        - TT_MESH_HOST_RANK: Host rank within the mesh
        - TT_METAL_HOME: TT-Metal installation directory
        - PYTHONPATH: Python module search path
        - LD_LIBRARY_PATH: Library search path
        - TT_MESH_GRAPH_DESC_PATH: Path to mesh graph descriptor
        - TT_RUN_ORIGINAL_CWD: Directory where tt-run was launched (for subprocess path resolution)
        - TT_RUN_RANK: Global MPI world rank (used by tt-triage to identify the rank)
        - HOME: Passed through (required by OpenMPI for process management)
        - USER: Passed through (required by OpenMPI for process identity)
        - PATH: Passed through from caller (enables venv tools like pytest on remote hosts)
        - VIRTUAL_ENV: Passed through from caller (enables venv-aware execution)
        - PYTHONHOME: Passed through only if explicitly set (do not set when using virtualenvs)

        Default values for the following environment variables will be used if not set when calling tt-run:
        - TT_METAL_HOME: Launch directory (where tt-run was invoked)
        - TT_METAL_RUNTIME_ROOT: Same as TT_METAL_HOME
        - PYTHONPATH: Launch directory
        - LD_LIBRARY_PATH: `<LAUNCH_DIR>/build/lib`

        This assumes the launch directory is on a shared filesystem (e.g., NFS) visible to all
        cluster nodes, which is the common setup for SLURM environments.

        Additionally, all environment variables with the following prefixes are automatically
        passed through to MPI processes:
        - TT_*: TT-Metal/TTNN variables
        - ARCH_*: Architecture variables (e.g., ARCH_NAME)
        - WH_*: Wormhole-specific variables (e.g., WH_ARCH_YAML)
        - TTNN_*: TTNN-specific variables (e.g., TTNN_CONFIG_OVERRIDES)

        Exception: The following TT_* variables are BLOCKED from automatic pass-through because
        they are managed by tt-run or should only be set via rank binding env_overrides:
        - TT_VISIBLE_DEVICES: Must be set per-rank via env_overrides in rank bindings to ensure
          correct device visibility. Cluster descriptors and rank bindings configure this per-rank.
        - TT_MESH_ID, TT_MESH_HOST_RANK, TT_MESH_GRAPH_DESC_PATH: Derived from rank bindings/config
        - TT_RUN_ORIGINAL_CWD, TT_RUN_RANK, TT_METAL_MOCK_CLUSTER_DESC_PATH: Set by tt-run internally

        Note: TT_METAL_HOME, TT_METAL_RUNTIME_ROOT, and TT_METAL_CACHE ARE passed through from
        the parent environment to support NFS-based distributed workloads where all MPI ranks
        share the same python_venv from the launch directory.

        You can also specify additional environment variables in the rank binding YAML using
        the `global_env` field (for all ranks) or `env_overrides` field (per-rank).

    \b
    Path Resolution (SLURM/sbatch compatibility):
        Relative paths for --rank-binding, --mock-cluster-rank-binding, and mesh_graph_desc_path
        are resolved by searching multiple locations in order:

        1. TT_METAL_HOME - If the environment variable is set (explicit user configuration).
        2. Launch directory - The directory where tt-run was originally invoked. This is
           captured at module load time and is critical for SLURM/sbatch environments where
           mpirun may change the working directory when spawning processes on remote nodes.
        3. Current working directory - Fallback to the current directory at resolution time.

        The first location where the file is found will be used. If the file is not found
        in any location, an error is raised listing all searched paths.

        This behavior ensures that commands like:
            tt-run --rank-binding tests/config/bindings.yaml ./my_app
        work correctly when launched from a tt-metal directory on an NFS mount, even when
        mpirun spawns processes on remote cluster nodes with different working directories.

        Use --verbose to see path resolution diagnostics.

    \b
    Tagged Output:
        tt-run always enables --tag-output, which prefixes each output line with rank
        information (e.g., [1,0]<stdout>:). This makes it easier to identify which rank
        produced each line of output when debugging distributed applications.

    \b
    Multi-Host MPI Settings (default):
        tt-run applies recommended MPI settings for multi-host clusters by default:

        - --mca btl self,tcp: Use TCP byte transfer layer for inter-node communication
        - --mca btl_tcp_if_exclude docker0,lo: Exclude Docker bridge and loopback interfaces

        If --tcp-interface is specified (e.g., --tcp-interface cnx1), it uses btl_tcp_if_include
        instead to explicitly select the network interface.

        Use --bare to disable these settings (e.g., single-host or special setups).

        These settings help avoid common MPI issues in multi-host environments:
        - Stale process connections from other nodes
        - Network interface selection problems (docker0, lo can't route inter-node traffic)

        Example:
            tt-run --rank-binding config.yaml --mpi-args "--host nodeA,nodeB" ./my_app
            tt-run --tcp-interface cnx1 --rank-binding config.yaml --mpi-args "--map-by rankfile:file=hosts.txt" ./my_app

    \b
    Debugging with --debug-gdbserver:
        This flag launches each MPI rank under gdbserver for remote debugging, ideal for multi-machine setups.
        - Each rank runs 'gdbserver :PORT ./program args' where PORT = 20000 + rank.
        - It prints "Rank X on HOST listening on :PORT" and waits for attachment.
        - Use with --mpi-args for host mapping (e.g., "--host nodeA,nodeB").

        Prerequisites:
        - Build program with -g -O0 for debug symbols.
        - Passwordless SSH between workstation and nodes.
        - gdbserver installed on all nodes.

        Usage:
            tt-run --rank-binding binding.yaml --debug-gdbserver --mpi-args "--host nodeA,nodeB" ./program arg1 arg2

        Attachment Steps:
        1. Note host and port from output (e.g., Rank 0 on nodeA :20000).
        2. Set up SSH tunnels (one per rank):
           ssh -L 20000:localhost:20000 nodeA  # For rank 0
           ssh -L 20001:localhost:20001 nodeB  # For rank 1
        3. Attach locally (one gdb per rank):
           gdb ./program
           (gdb) target remote localhost:20000
           (gdb) break main
           (gdb) continue

        Tips:
        - Conditional breaks: break foo if atoi(getenv("OMPI_COMM_WORLD_RANK")) == 1
        - Non-stop: set non-stop on
        - Ignore signals: handle SIGPIPE nostop noprint pass
        - MPI issues: Add --mca pml ob1 --mca btl tcp,self to --mpi-args
    Mock testing:

    For Control plane internal testing, we can use a mock cluster descriptor to initialize control plane without
    any hardware dependencies. To enable mock cluster, use the --mock-cluster-rank-binding flag to specify the mock cluster descriptor mapping file.
    The mock cluster descriptor mapping file is a YAML file that maps each rank to a mock cluster descriptor file.

    Mock Cluster Rank Binding YAML Example:
        rank_to_cluster_mock_cluster_desc:
          - rank: 0
            filename: "tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc/6u_dual_host_cluster_desc_rank_0.yaml"
          - rank: 1
            filename: "tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc/6u_dual_host_cluster_desc_rank_1.yaml"

    See examples/ttrun/ for example configuration files.

    \b
    Documentation:
        For comprehensive usage guide, design patterns (SPMD Big-Mesh and Multi-Mesh),
        and integration with MGD 2.0, see:
        tech_reports/Programming_Mesh_of_Devices/Programming_Mesh_of_Devices_with_TT-NN.md
        Section 2.4: Distributed Process Launch with tt-run
    """
    program = list(ctx.args)

    if bool(rank_binding) == bool(rank_bindings_mapping):
        raise click.ClickException("Specify exactly one of --rank-binding or --rank-bindings-mapping")

    if verbose:
        logger.info(f"{TT_RUN_PREFIX} Path Resolution Diagnostics:")
        logger.info(f"{TT_RUN_PREFIX}   Original CWD (at launch): {ORIGINAL_CWD}")
        logger.info(f"{TT_RUN_PREFIX}   Current CWD: {Path.cwd()}")
        if rank_bindings_mapping:
            logger.info(f"{TT_RUN_PREFIX}   rank-bindings-mapping input: {rank_bindings_mapping}")
        else:
            logger.info(f"{TT_RUN_PREFIX}   rank-binding input: {rank_binding}")
        logger.info(f"{TT_RUN_PREFIX}   TT_METAL_HOME env: {os.environ.get('TT_METAL_HOME', '<not set>')}")
        logger.info(f"{TT_RUN_PREFIX}   HOME env: {os.environ.get('HOME', '<not set>')}")
        logger.info(f"{TT_RUN_PREFIX}   PYTHONPATH env: {os.environ.get('PYTHONPATH', '<not set>')}")
        logger.info(f"{TT_RUN_PREFIX}   PYTHONHOME env: {os.environ.get('PYTHONHOME', '<not set>')}")
        logger.info(f"{TT_RUN_PREFIX}   LD_LIBRARY_PATH env: {os.environ.get('LD_LIBRARY_PATH', '<not set>')}")
        if os.environ.get("SLURM_JOB_ID"):
            logger.info(f"{TT_RUN_PREFIX}   SLURM_JOB_ID: {os.environ.get('SLURM_JOB_ID')}")
            logger.info(f"{TT_RUN_PREFIX}   SLURM_SUBMIT_DIR: {os.environ.get('SLURM_SUBMIT_DIR', '<not set>')}")

    try:
        if rank_bindings_mapping:
            config = parse_rank_bindings_mapping(rank_bindings_mapping, mock_cluster_rank_binding)
        else:
            config = parse_binding_config(rank_binding, mock_cluster_rank_binding, skip_mgd_check)
        # Apply the FSD path (if any) to all ranks so the workload receives TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH.
        # Resolve against the launch directory here so remote MPI workers get an absolute, valid path (matches how
        # new_mode_flow resolves it). Resolving an already-absolute path (e.g. passed from new_mode_flow) is a no-op.
        if factory_system_descriptor is not None:
            config.factory_system_descriptor_path = resolve_path(
                factory_system_descriptor,
                description="Factory System Descriptor",
                must_be_file=True,
                must_exist=True,
            )
    except (ValueError, ValidationError) as e:
        msg = f"Configuration error: {e}"
        # Stale Phase 1 cache guidance applies after a cache hit when MPI/apps fail — not typical for YAML parse.
        t_legacy = _phase2_troubleshooting_hint_text("legacy")
        if phase2_failure_hint == "legacy" and t_legacy:
            msg += f"\n{TT_RUN_PREFIX} {t_legacy}"
        raise click.ClickException(msg)

    if verbose:
        logger.info(f"{TT_RUN_PREFIX}   Resolved mesh_graph_desc_path: {config.mesh_graph_desc_path}")

    if not program:
        raise click.ClickException("No program specified. Please provide a program to run.")

    # Validate program executable exists
    if not skip_executable_check:
        program_path = Path(program[0])
        if not program_path.exists() and not shutil.which(program[0]):
            raise click.ClickException(f"Program not found: {program[0]}")

    # Apply default multihost MPI args unless --bare
    if tcp_interface and not bare:
        # Validate the interface exists on the local host (best-effort check)
        validate_network_interface(tcp_interface, verbose=verbose)

    effective_mpi_args = list(mpi_args) if mpi_args else []

    mpi_launcher = get_mpi_launcher()
    effective_rankfile_syntax = rankfile_syntax if rankfile_syntax is not None else detect_rankfile_syntax(mpi_launcher)

    if not bare:
        # The same multi-host TCP arguments as Phase 1 (default_multihost_mpi_args).
        multihost_args = default_multihost_mpi_args(tcp_interface, effective_mpi_args)

        # Prepend multihost args so user-provided --mpi-args can override if needed
        effective_mpi_args = multihost_args + effective_mpi_args

        if verbose:
            if multihost_args:
                logger.info(f"{TT_RUN_PREFIX} Using multihost MPI args: {' '.join(multihost_args)}")
            else:
                logger.info(
                    f"{TT_RUN_PREFIX} Skipping default multihost MPI args (user-provided --mpi-args already "
                    "set matching MCA options)."
                )

    # Inject rankfile args if provided (auto-detect MPI syntax)
    # This happens after multihost args so rankfile comes right before user args
    # Check if user already specified rankfile in mpi_args to avoid conflicts
    if rankfile:
        has_existing_rankfile = mpi_args_contain_rankfile_options(mpi_args)

        if has_existing_rankfile:
            logger.warning(
                f"{TT_RUN_PREFIX} Rankfile argument already present in --mpi-args. "
                f"Skipping rankfile injection from parameter. "
                f"To use the rankfile parameter, remove rankfile-related args from --mpi-args."
            )
        else:
            rankfile_args: List[str] = []

            # Add --host host1:N,host2:N for Phase 2 real cluster (skip when mock)
            if not mock_cluster_rank_binding:
                has_host = has_host_selection_args(effective_mpi_args)
                if not has_host:
                    host_str, total_ranks = build_host_slots_from_rankfile(rankfile)
                    if host_str and total_ranks > 0:
                        rankfile_args.extend(["--host", host_str])
                        if verbose:
                            logger.info(f"{TT_RUN_PREFIX} Injected --host {host_str} from rankfile")

            rankfile_args.extend(build_rankfile_args(effective_rankfile_syntax, rankfile, cwd=ORIGINAL_CWD))
            effective_mpi_args = rankfile_args + effective_mpi_args
            if verbose:
                logger.info(f"{TT_RUN_PREFIX} Injected rankfile: {rankfile}")

    rankfile_hint = rankfile.resolve() if rankfile is not None and rankfile.is_file() else None
    had_oversubscribe = "--oversubscribe" in effective_mpi_args
    effective_mpi_args = ensure_oversubscribe_for_multi_proc_per_host(effective_mpi_args, rankfile_hint=rankfile_hint)
    if verbose and not had_oversubscribe and effective_mpi_args and effective_mpi_args[0:1] == ["--oversubscribe"]:
        logger.info(f"{TT_RUN_PREFIX} Added --oversubscribe (multiple processes per host from rankfile or --host)")

    # Build MPI command
    tracy_config = None
    if tracy_args is not None:
        try:
            tracy_config = parse_tracy_args(tracy_args)
        except ValueError as e:
            raise click.ClickException(str(e))

    prrte_timeout = mpi_args_timeout(effective_mpi_args)
    if prrte_timeout is not None:
        logger.warning(
            f"{TT_RUN_PREFIX} --mpi-args sets PRRTE's own --timeout {prrte_timeout}: at that time PRRTE kills every rank "
            "at once (SIGTERM, then SIGKILL 250 ms later) with no graceful stop, and the devices may need tt-smi -r. "
            "tt-run's --job-timeout stops the job gracefully instead."
        )
    mpi_cmd = build_mpi_command(
        config,
        program,
        effective_mpi_args if effective_mpi_args else None,
        debug_gdbserver=debug_gdbserver,
        rankfile_syntax=effective_rankfile_syntax,
        tracy_config=tracy_config,
    )

    if verbose or dry_run:
        print_command(mpi_cmd)

    if dry_run:
        return

    if debug_gdbserver:
        logger.info(f"{TT_RUN_PREFIX} GDBServer mode: Each rank starts gdbserver on port 20000 + rank")
        logger.info(f"{TT_RUN_PREFIX} After ranks print their host and port, set up SSH tunnels:")
        logger.info(f"{TT_RUN_PREFIX} ssh -L <local_port>:localhost:<remote_port> <remote_host>")
        logger.info(f"{TT_RUN_PREFIX} Then locally run: gdb {program[0]}")
        logger.info(f"{TT_RUN_PREFIX} (gdb) target remote localhost:<local_port>")
        logger.info(f"{TT_RUN_PREFIX} (gdb) break main")
        logger.info(f"{TT_RUN_PREFIX} (gdb) continue")

    try:
        rc = run_launcher(  # clears stale /dev/shm first
            mpi_cmd,
            cwd=ORIGINAL_CWD,
            job_timeout=job_timeout,
            prrte_timeout=prrte_timeout is not None,
            launch_timeout=launch_timeout,
            expected_ranks=len(config.rank_bindings),
        )
        if rc != 0:
            log_phase2_exit_reason(rc, effective_mpi_args, phase2_failure_hint, launcher_reported=True)
        sys.exit(rc)
    except OSError as e:
        t = _phase2_troubleshooting_hint_text(phase2_failure_hint)
        raise click.ClickException(f"Error launching mpirun: {e}" + (f"\n{TT_RUN_PREFIX} {t}" if t else ""))


def _log_new_mode_phase2_rerun_command(
    ctx: click.Context,
    rank_bindings_path: Path,
    rankfile_path: Path,
    phase2_mock_binding_path: Optional[Path],
    mpi_args: Optional[List[str]],
    rankfile_syntax: Optional[RankfileSyntax],
    *,
    bindings_input_is_rank_bindings_mapping_yaml: bool = False,
) -> None:
    """Log the Phase-2-equivalent tt-run line (rank binding + rankfile + --mpi-args + program args)."""

    def _path_for_display(p: Path) -> str:
        try:
            return str(p.relative_to(ORIGINAL_CWD))
        except ValueError:
            return str(p)

    if bindings_input_is_rank_bindings_mapping_yaml:
        phase2_parts = ["tt-run", "--rank-bindings-mapping", _path_for_display(rank_bindings_path)]
    else:
        phase2_parts = ["tt-run", "--rank-binding", _path_for_display(rank_bindings_path)]
    if phase2_mock_binding_path:
        phase2_parts.extend(["--mock-cluster-rank-binding", _path_for_display(phase2_mock_binding_path)])
    if rankfile_syntax is not None:
        syntax_name = (
            "rankfile"
            if rankfile_syntax == RankfileSyntax.RANKFILE
            else "map-by"
            if rankfile_syntax == RankfileSyntax.MAP_BY_RANKFILE_FILE
            else "mca"
        )
        phase2_parts.extend(["--rankfile-syntax", syntax_name])
    phase2_parts.extend(TRANSPORT.cli_args())
    mpi_launcher = get_mpi_launcher()
    rankfile_args = inject_rankfile_mpi_args(
        rankfile_path,
        mpi_args or [],
        mpi_launcher,
        add_host_slots=False,
        force_rankfile_syntax=rankfile_syntax,
    )
    resolved_rankfile = rankfile_path.resolve()
    if (
        rankfile_path.exists()
        and rankfile_needs_oversubscribe(resolved_rankfile)
        and "--oversubscribe" not in rankfile_args
    ):
        rankfile_args = ["--oversubscribe"] + rankfile_args
    mpi_args_str = shlex.join(rankfile_args)
    phase2_parts.extend(["--mpi-args", mpi_args_str])
    phase2_parts.extend(["--"] + [str(a) for a in ctx.args])
    logger.info(f"{TT_RUN_PREFIX} To re-run only Phase 2 (skip generate_rank_bindings): {shlex.join(phase2_parts)}")


def new_mode_flow(
    ctx: click.Context,
    mesh_graph_descriptor: Path,
    *,
    mgd_is_mapping_yaml: bool,
    hosts: Optional[List[str]],
    dry_run: bool,
    verbose: bool,
    mpi_args: Optional[List[str]],
    debug_gdbserver: bool,
    mock_cluster_rank_binding: Optional[Path],
    skip_executable_check: bool,
    skip_mgd_check: bool,
    bare: bool,
    tcp_interface: Optional[str],
    rankfile_syntax: Optional[RankfileSyntax] = None,
    force_rediscovery: bool = False,
    tracy_args: Optional[str] = None,
    factory_system_descriptor: Optional[Path] = None,
    offline: bool = False,
    job_timeout: Optional[float] = None,
    launch_timeout: Optional[float] = LAUNCH_TIMEOUT_S,
) -> None:
    """New mode flow for ttrun using mesh graph descriptor(s).

    This function implements the new mode of tt-run via ``--mesh-graph-descriptor`` / ``--mesh-graph-descriptor-mapping``
    instead of ``--rank-binding``. It runs generate_rank_bindings (Phase 1) to produce
    ``rank_bindings.yaml`` (single MGD), or ``rank_bindings_mapping.yaml`` plus per-sub-context
    overlays plus rankfile (multi-MGD mapping), then calls legacy_flow (Phase 2).

    Args:
        ctx: Click context
        mesh_graph_descriptor: Path to ``.textproto`` (single MGD) or mapping YAML when ``mgd_is_mapping_yaml``.
        hosts: List of hostnames (required unless mock_cluster_rank_binding is provided)
        dry_run: If True, print commands without executing. In new mode, skips Phase 1 side effects when the Phase 1
            cache misses (no generate_rank_bindings, no cache writes); use a Phase 1 cache hit to dry-run Phase 2 mpirun.
        verbose: If True, show detailed diagnostics
        mpi_args: Additional MPI arguments
        debug_gdbserver: If True, launch with gdbserver for debugging
        mock_cluster_rank_binding: Optional mock cluster rank binding configuration
        skip_executable_check: If True, skip program executable validation
        bare: If True, disable tt-run defaults
        tcp_interface: Network interface for MPI TCP communication
        force_rediscovery: If True, always run Phase 1 and refresh cache (skip cache hit)
        offline: If True, Phase 1 is ``generate_rank_bindings --offline`` on ``factory_system_descriptor``, one
            process without mpirun. It writes a mock cluster descriptor per FSD host into the Phase 1 run directory,
            and Phase 2 uses them like any mock run.
    """
    program = ctx.args

    if not program:
        raise click.ClickException("No program specified. Please provide a program to run.")

    # Resolve mesh graph path (``.textproto`` or mapping YAML depending on CLI).
    resolved_mgd = resolve_path(
        mesh_graph_descriptor,
        description="Mesh graph descriptor mapping YAML" if mgd_is_mapping_yaml else "Mesh graph descriptor",
        must_be_file=True,
        must_exist=not skip_mgd_check,
    )

    if verbose:
        logger.info(f"{TT_RUN_PREFIX} New mode: Mesh graph input = {resolved_mgd} (mapping YAML={mgd_is_mapping_yaml})")

    # Resolve the optional Factory System Descriptor. When supplied it is propagated to Phase 1
    # (generate_rank_bindings, via TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH) and the Phase 2 workload, and folded into
    # the Phase 1 cache fingerprint. NOTE: it is not yet consumed for mapping — Phase 1 still does live PSD discovery.
    resolved_fsd: Optional[Path] = None
    if factory_system_descriptor is not None:
        resolved_fsd = resolve_path(
            factory_system_descriptor,
            description="Factory System Descriptor",
            must_be_file=True,
            must_exist=True,
        )
        if verbose:
            logger.info(f"{TT_RUN_PREFIX} New mode: Factory System Descriptor = {resolved_fsd}")

    mgd_mapping_yaml = mgd_is_mapping_yaml

    # Parse mock cluster mapping if provided
    mock_rank_to_desc: Optional[Dict[int, Path]] = None
    if mock_cluster_rank_binding:
        resolved_mock_path = resolve_path(
            mock_cluster_rank_binding, description="Mock cluster rank binding configuration", must_be_file=True
        )
        mock_rank_to_desc = load_mock_rank_to_descriptors(resolved_mock_path)
        if verbose:
            logger.info(f"{TT_RUN_PREFIX} Mock cluster: {len(mock_rank_to_desc)} ranks")

    hosts_for_phase1: Optional[List[str]] = sorted(hosts) if hosts else None
    try:
        fingerprint_full = compute_phase1_cache_fingerprint_full(
            resolved_mgd,
            hosts_for_phase1,
            mock_rank_to_desc,
            mgd_is_mapping_yaml=mgd_mapping_yaml,
            factory_system_descriptor=resolved_fsd,
            offline=offline,
        )
    except FileNotFoundError as e:
        raise click.ClickException(
            f"Cannot compute Phase 1 cache fingerprint: {e}. "
            f'"--skip-mgd-check" only skips the initial mesh graph path check; '
            f"the mesh graph descriptor (and mock cluster descriptor files, if used) must still "
            f"exist and be readable on this host for Phase 1 caching."
        ) from e
    short_id = fingerprint_full[:PHASE1_CACHE_ID_HEX_LEN]
    ttrun_base = ORIGINAL_CWD / "generated" / "ttrun"
    short_dir = ttrun_base / short_id
    full_dir = ttrun_base / fingerprint_full
    mock_mode = mock_rank_to_desc is not None or offline

    if verbose and hosts_for_phase1:
        logger.info(f"{TT_RUN_PREFIX} Phase 1 canonical host order (sorted): {','.join(hosts_for_phase1)}")

    flow_t0 = time.monotonic()  # --job-timeout is one budget for Phase 1 and Phase 2 together
    # Apply default multihost MPI args to Phase 1 (same as Phase 2) unless --bare
    phase1_mpi_args: Optional[List[str]] = None
    if tcp_interface and not bare:
        validate_network_interface(tcp_interface, verbose=verbose)
    if not bare:
        multihost_args = default_multihost_mpi_args(tcp_interface, mpi_args)
        phase1_mpi_args = multihost_args + (mpi_args or [])
        if verbose:
            logger.info(f"{TT_RUN_PREFIX} Phase 1 using multihost MPI args: {' '.join(multihost_args)}")
    else:
        phase1_mpi_args = mpi_args

    run_dir: Path
    phase1_used_cache = False
    if not force_rediscovery and phase1_cache_hit_valid(short_dir, fingerprint_full, mock_mode):
        phase1_used_cache = True
        run_dir = short_dir
        logger.info(f"{TT_RUN_PREFIX} Phase 1 cache hit, skipping generate_rank_bindings ({run_dir})")
        rank_bindings_path = phase1_rank_bindings_input_path(run_dir, mgd_mapping_yaml)
        rankfile_path = get_generate_rank_bindings_output_paths(run_dir)[1]
    elif not force_rediscovery and phase1_cache_hit_valid(full_dir, fingerprint_full, mock_mode):
        phase1_used_cache = True
        run_dir = full_dir
        logger.info(f"{TT_RUN_PREFIX} Phase 1 cache hit, skipping generate_rank_bindings ({run_dir})")
        rank_bindings_path = phase1_rank_bindings_input_path(run_dir, mgd_mapping_yaml)
        rankfile_path = get_generate_rank_bindings_output_paths(run_dir)[1]
    else:
        if force_rediscovery:
            logger.info(
                f"{TT_RUN_PREFIX} --force-rediscovery: running Phase 1 (generate_rank_bindings) and refreshing cache"
            )
        stored_short = read_stored_phase1_cache_key(short_dir)
        if (
            short_dir.is_dir()
            and phase1_outputs_ready(short_dir, mock_mode)
            and stored_short is not None
            and stored_short != fingerprint_full
        ):
            logger.warning(
                f"{TT_RUN_PREFIX} Phase 1 cache directory name collision ({short_dir}): "
                f"another configuration shares the short id. Writing to disambiguated path {full_dir}"
            )
            run_dir = full_dir
        else:
            run_dir = short_dir

        if verbose:
            logger.info(f"{TT_RUN_PREFIX} Phase 1 output directory: {run_dir}")

        rank_bindings_path = phase1_rank_bindings_input_path(run_dir, mgd_mapping_yaml)
        rankfile_path = get_generate_rank_bindings_output_paths(run_dir)[1]

        if dry_run:
            logger.info(
                f"{TT_RUN_PREFIX} Dry-run: skipping Phase 1 (no cache writes, generate_rank_bindings not run). "
                f"Predicted output directory: {run_dir}"
            )
            try:
                executable = find_generate_rank_bindings_executable()
                if offline:
                    print_command(
                        build_generate_rank_bindings_offline_cmd(
                            executable, resolved_mgd, resolved_fsd, run_dir, mgd_is_mapping_yaml=mgd_mapping_yaml
                        ),
                        prefix=f"{TT_RUN_PREFIX} Phase 1 (generate_rank_bindings --offline) — dry-run, not executed",
                    )
                else:
                    phase1_cmd = build_generate_rank_bindings_mpi_cmd(
                        executable,
                        resolved_mgd,
                        hosts_for_phase1,
                        run_dir,
                        mock_rank_to_desc,
                        phase1_mpi_args,
                        mgd_is_mapping_yaml=mgd_mapping_yaml,
                        factory_system_descriptor=resolved_fsd,
                    )
                    print_command(
                        phase1_cmd,
                        prefix=f"{TT_RUN_PREFIX} Phase 1 (generate_rank_bindings) — dry-run, not executed",
                    )
            except FileNotFoundError as e:
                logger.warning(f"{TT_RUN_PREFIX} Dry-run: could not locate generate_rank_bindings ({e})")

            _log_new_mode_phase2_rerun_command(
                ctx,
                rank_bindings_path,
                rankfile_path,
                None,
                mpi_args,
                rankfile_syntax,
                bindings_input_is_rank_bindings_mapping_yaml=mgd_mapping_yaml,
            )
            logger.info(
                f"{TT_RUN_PREFIX} Dry-run: Phase 2 mpirun command not printed (requires Phase 1 rank binding "
                "inputs). Run without --dry-run to execute Phase 1, or use --dry-run after a Phase 1 cache hit to "
                "preview mpirun."
            )
            return

        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved_mgd, run_dir / f"mgd{resolved_mgd.suffix}")
        if hosts_for_phase1:
            write_phase1_openmpi_hostfile(run_dir / "hostfile", hosts_for_phase1)
        try:
            rank_bindings_path, rankfile_path = run_phase1_generate_rank_bindings(
                resolved_mgd,
                hosts_for_phase1,
                run_dir,
                mock_rank_to_desc=mock_rank_to_desc,
                mpi_args=phase1_mpi_args,
                mgd_is_mapping_yaml=mgd_mapping_yaml,
                factory_system_descriptor=resolved_fsd,
                offline=offline,
                job_timeout=job_timeout,
                launch_timeout=launch_timeout,
            )
        except Phase1Failed as e:
            # tt-run has said how Phase 1 ended (its job end line); return the same code as Phase 2 would: 128 + a
            # signal at tt-run, the failing rank's code, 241 at the --job-timeout.
            logger.error(f"{TT_RUN_PREFIX} Phase 1 (generate_rank_bindings) failed: {e}")
            sys.exit(e.exit_code)
        except (FileNotFoundError, RuntimeError) as e:
            raise click.ClickException(f"Phase 1 (generate_rank_bindings) failed: {e}")
        write_phase1_cache_key_file(run_dir, fingerprint_full)

    # Phase 2: Use phase2_mock_mapping.yaml from generate_rank_bindings (cluster descriptors used during allocation).
    # The C++ tool writes this file; ttrun only reads it.
    phase2_mock_binding_path: Optional[Path] = None
    if mock_mode:
        generated_phase2_mock_path = run_dir / PHASE2_MOCK_MAPPING_FILENAME
        if generated_phase2_mock_path.exists():
            phase2_mock_binding_path = generated_phase2_mock_path
            if verbose:
                with open(phase2_mock_binding_path, "r") as f:
                    phase2_data = yaml.safe_load(f) or {}
                phase2_mock_mapping = phase2_data.get("rank_to_cluster_mock_cluster_desc", {})
                logger.info(
                    f"{TT_RUN_PREFIX} Phase 2 mock mapping: {len(phase2_mock_mapping)} ranks from "
                    f"generate_rank_bindings"
                )

    # Log Phase 2-only command for re-runs without re-running generate_rank_bindings
    _log_new_mode_phase2_rerun_command(
        ctx,
        rank_bindings_path,
        rankfile_path,
        phase2_mock_binding_path,
        mpi_args,
        rankfile_syntax,
        bindings_input_is_rank_bindings_mapping_yaml=mgd_mapping_yaml,
    )

    # Stale-cache hint only if Phase 1 was skipped via cache; fresh Phase 1 or --force-rediscovery → no hint.
    phase2_failure_hint: Phase2FailureHint = "stale_phase1_cache" if phase1_used_cache else None

    legacy_flow(
        ctx,
        rank_binding=None if mgd_mapping_yaml else rank_bindings_path,
        rank_bindings_mapping=rank_bindings_path if mgd_mapping_yaml else None,
        dry_run=dry_run,
        verbose=verbose,
        mpi_args=mpi_args,
        debug_gdbserver=debug_gdbserver,
        mock_cluster_rank_binding=phase2_mock_binding_path,  # Pass Phase 2 mock mapping
        skip_executable_check=skip_executable_check,
        skip_mgd_check=skip_mgd_check,
        bare=bare,
        tcp_interface=tcp_interface,
        rankfile=rankfile_path,  # Pass generated rankfile
        rankfile_syntax=rankfile_syntax,
        phase2_failure_hint=phase2_failure_hint,
        tracy_args=tracy_args,
        factory_system_descriptor=resolved_fsd,  # Propagate FSD to Phase 2 workload
        # what is left of the --job-timeout after Phase 1 (at least 1 s: Phase 1 stops itself at the budget)
        job_timeout=None if job_timeout is None else max(1.0, job_timeout - (time.monotonic() - flow_t0)),
        launch_timeout=launch_timeout,
    )


def run_flow(flow: Callable[[], None], transport: Transport) -> None:
    """Run a launch flow (Phase 1 and the job) on transport, which becomes TRANSPORT. When a host turns out unable to
    carry RoCE (its rank reports a RoCE code before any program starts: RoceTransport.Unusable), TRANSPORT becomes TCP
    and the whole flow runs again, with a warning; RoCE and TCP ranks cannot share a job."""
    global TRANSPORT
    TRANSPORT = transport
    try:
        flow()
    except RoceTransport.Unusable as unusable:
        RoceTransport.warn_fallback(str(unusable))
        TRANSPORT = TcpTransport()
        flow()


@click.command(
    context_settings=dict(
        ignore_unknown_options=True,
        allow_extra_args=True,
    )
)
@click.option(
    "--rank-binding",
    type=click.Path(path_type=Path),
    required=False,
    help="Rank binding configuration file (YAML). Relative paths are resolved against the launch directory.",
)
@click.option(
    "--rank-bindings-mapping",
    type=click.Path(path_type=Path),
    required=False,
    default=None,
    help=(
        "YAML with subcontext_id_to_rank_bindings: sub-context id -> rank-binding overlay path. "
        "Overlays are merged into global MPI ranks in ascending sub-context id order. "
        "Each overlay may use a different mesh_graph_desc_path; tt-run sets TT_MESH_GRAPH_DESC_PATH per rank."
    ),
)
@click.option(
    "-m",
    "--mesh-graph-descriptor",
    type=click.Path(path_type=Path),
    required=False,
    help="Single mesh graph descriptor (``.textproto``). Enables new mode (mutually exclusive with legacy rank-binding "
    "options). Passed to ``generate_rank_bindings`` as ``-m``. Requires --hosts unless --mock-cluster-rank-binding.",
)
@click.option(
    "-M",
    "--mesh-graph-descriptor-mapping",
    type=click.Path(path_type=Path),
    required=False,
    default=None,
    help="YAML with subcontext_id_to_mesh_graph_descriptor: sub-context id → MGD ``.textproto`` path each. "
    "Enables multi-MGD new mode; mutually exclusive with -m/--mesh-graph-descriptor. "
    "Passed to generate_rank_bindings as ``-M``.",
)
@click.option(
    "--hosts",
    type=str,
    required=False,
    callback=_parse_hosts_option,
    help="Comma-separated hostnames for MPI processes (e.g. node1,node2,node3). Empty segments are ignored; "
    "duplicates, embedded spaces, and control characters are rejected. "
    "Required for new mode (-m / -M) unless --mock-cluster-rank-binding is provided. "
    "Not used in legacy mode (--rank-binding).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print commands without executing. New mode: skips Phase 1 when cache misses (no generate_rank_bindings); "
    "with a Phase 1 cache hit, prints Phase 2 mpirun only.",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Show path resolution diagnostics and tt-run DEBUG logs (launcher process only; worker ranks unchanged)",
)
@click.option(
    "--mpi-args",
    callback=lambda ctx, param, value: shlex.split(value) if value else None,
    help="Additional MPI arguments (quoted)",
)
@click.option("--debug-gdbserver", is_flag=True, help="Launch each process with gdbserver for remote debugging")
@click.option(
    "--mock-cluster-rank-binding",
    required=False,
    type=click.Path(path_type=Path),
    help="Mock cluster rank binding configuration file (YAML). Relative paths are resolved against the launch directory. "
    "When used with new mode (-m / -M), makes --hosts optional.",
)
@click.option(
    "--factory-system-descriptor",
    required=False,
    type=click.Path(path_type=Path),
    help="Path to a Factory System Descriptor (FSD) textproto describing the as-built/expected topology. "
    "The path is exported to every rank via TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH and folded into the Phase 1 "
    "cache fingerprint. Relative paths are resolved against the launch directory. When provided, it also lets "
    "Fabric 2.0 statically reroute traffic around broken links. Falls back to live PSD discovery when omitted. "
    "See https://github.com/tenstorrent/tt-metal/issues/52859 for the design and rollout.",
)
@click.option(
    "--offline",
    is_flag=True,
    help="New mode only: run without a cluster. Phase 1 is generate_rank_bindings --offline, one process without "
    "mpirun, which writes a mock cluster descriptor per --factory-system-descriptor host and maps on the FSD. "
    "Requires --factory-system-descriptor; replaces --hosts and --mock-cluster-rank-binding.",
)
@click.option(
    "--skip-executable-check", is_flag=True, help="Skip the check if program executable exists on the local host"
)
@click.option("--skip-mgd-check", is_flag=True, help="Skip the check if MGD file exists on the local host")
@click.option(
    "--bare",
    is_flag=True,
    help="Disable tt-run defaults (TCP transport, interface exclusions). Use for single-host or special setups.",
)
@click.option(
    "--tcp-interface",
    type=str,
    default=None,
    help="Network interface for MPI TCP communication (e.g., 'eth0', 'cnx1'). Uses btl_tcp_if_include instead of default exclusions.",
)
@click.option(
    "--transport",
    type=click.Choice(["auto", "roce", "tcp"]),
    default="auto",
    help="MPI transport between hosts. 'auto' (default) uses RoCE (Open MPI UCX PML over RC verbs) when the launch "
    "host has an ACTIVE RDMA port and UCX, else TCP; 'roce' leaves every host to its rank's check. A host that cannot "
    "carry RoCE stops the job before any program starts and tt-run runs it again over TCP with a warning naming it; "
    "'tcp' keeps the TCP defaults. Ignored with --bare.",
)
@click.option(
    "--roce-home",
    type=click.Path(path_type=Path, resolve_path=True),  # absolute: ranks may run in another directory
    envvar="TT_RUN_ROCE_HOME",
    help="Directory of a separate RoCE Open MPI install (holds ompi-ucx/ and ucx/). Default: $TT_RUN_ROCE_HOME; "
    "if unset, the installed Open MPI is used when it was built with the UCX PML.",
)
@click.option(
    "--rankfile-syntax",
    type=click.Choice(["auto", "rankfile", "map-by", "mca"]),
    default="auto",
    help="Rankfile MPI syntax. 'auto' (default) uses --rankfile for Open MPI 4.x and unknown, "
    "and --map-by rankfile:file=... for Open MPI 5.x / PRRTE. "
    "Use 'rankfile' to force --rankfile, 'map-by' to force --map-by rankfile:file=..., "
    "or 'mca' for --mca rmaps_rankfile_path.",
)
@click.option(
    "--force-rediscovery",
    is_flag=True,
    help="New mode only: always run Phase 1 (generate_rank_bindings) and overwrite the Phase 1 cache for "
    "this MGD/host fingerprint, even if a cache hit would otherwise skip it (e.g. after a host link failure).",
)
@click.option(
    "--job-timeout",
    "job_timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Stop the job gracefully after this many seconds: SIGTERM to every rank, then TT_RUN_STOP_GRACE_S, then the "
    "force (exit 241). No clock by default. A --timeout in --mpi-args is PRRTE's own and kills every rank at once.",
)
@click.option(
    "--launch-timeout",
    "launch_timeout",
    type=click.FloatRange(min=0),
    default=LAUNCH_TIMEOUT_S,
    show_default=True,
    help="Seconds from launch for all ranks to start their programs and for reported TT-Metal MPI initialization "
    "to finish. On expiry tt-run stops the job and exits 242. 0 disables the startup deadline.",
)
@click.option(
    "--on-peer-exit",
    type=click.Choice(["stop", "notify"]),
    default="stop",
    help="What the other ranks get when a rank fails. stop (default): SIGTERM, the job stops. notify: SIGUSR1 and a "
    "line on TT_RUN_RANK_EVENTS_FD naming the rank; the job goes on (and MPI's heartbeat detector is turned on).",
)
# TODO(https://github.com/tenstorrent/tt-metal/pull/64546): a per-collective timeout in the rank side, so a barrier a
# peer never joins fails on its own instead of hanging until --job-timeout or a person.
@click.option(
    "--tracy",
    "tracy_args",
    type=str,
    default=None,
    help=(
        "Enable Tracy profiling for every rank. "
        "Accepts the full `python -m tracy` argument string (quoted). "
        "--port/-t and -o/--output-folder are automatically made per-rank "
        f"(default base port {DEFAULT_TRACY_BASE_PORT}, output $TT_METAL_HOME/generated/profiler/ttrun). "
        "All other tracy flags are forwarded verbatim. "
        'Examples: --tracy "-r -v --no-device" or --tracy "" for defaults.'
    ),
)
@click.pass_context
def main(
    ctx: click.Context,
    rank_binding: Optional[Path],
    rank_bindings_mapping: Optional[Path],
    mesh_graph_descriptor: Optional[Path],
    mesh_graph_descriptor_mapping: Optional[Path],
    hosts: Optional[List[str]],
    dry_run: bool,
    verbose: bool,
    mpi_args: Optional[List[str]],
    debug_gdbserver: bool,
    mock_cluster_rank_binding: Optional[Path],
    factory_system_descriptor: Optional[Path],
    offline: bool,
    skip_executable_check: bool,
    skip_mgd_check: bool,
    bare: bool,
    tcp_interface: Optional[str],
    transport: str,
    roce_home: Optional[Path],
    rankfile_syntax: str,
    force_rediscovery: bool,
    tracy_args: Optional[str],
    job_timeout: Optional[float],
    launch_timeout: float,
    on_peer_exit: str,
) -> None:
    """tt-run - MPI process launcher for TT-Metal and TTNN distributed applications

    tt-run operates in two modes:
        - Legacy mode: Use --rank-binding (see legacy_flow function for detailed documentation)
        - New mode: Use -m/--mesh-graph-descriptor (single ``.textproto``) or -M/--mesh-graph-descriptor-mapping
          (YAML map of sub-context id → MGD path). Mutually exclusive with legacy rank-binding inputs.

    The two modes are mutually exclusive - you must specify exactly one of the launcher inputs.

    \b
    Quick Start:
        # Legacy mode
        tt-run --rank-binding rank_binding.yaml ./my_app

        # New mode (single MGD)
        tt-run -m mesh_graph.textproto --hosts node1,node2 ./my_app
        # New mode (multiple MGDs)
        tt-run -M mesh_graphs_mapping.yaml --hosts node1,node2 ./my_app
        # Or mock cluster (``--hosts`` optional):
        tt-run -m mesh_graph.textproto --mock-cluster-rank-binding mock.yaml ./my_app
        # Or offline, from a Factory System Descriptor alone:
        tt-run -m mesh_graph.textproto --factory-system-descriptor fsd.textproto --offline ./my_app

    For detailed documentation on legacy mode, see the legacy_flow function docstring.
    """
    if not verbose:
        logger.remove()
        logger.add(sys.stderr, level="INFO")
    # A closed terminal never stops a job: SIGHUP is ignored for tt-run's whole run (a launcher's job logs it), not
    # only while a launcher runs, so a new-mode run is not ended between Phase 1 and Phase 2. A handler, not SIG_IGN,
    # so the processes tt-run starts do not inherit an ignored SIGHUP.
    signal.signal(signal.SIGHUP, _hangup_outside_a_job)
    global ON_PEER_EXIT
    ON_PEER_EXIT = on_peer_exit
    if job_timeout is not None and not math.isfinite(job_timeout):
        raise click.BadParameter("must be a finite number of seconds", param_hint="--job-timeout")

    chosen = TcpTransport() if bare else Transport.resolve(transport, roce_home, mpi_args)

    if rank_binding is not None and rank_bindings_mapping is not None:
        raise click.ClickException("Specify at most one of --rank-binding and --rank-bindings-mapping (not both).")
    if mesh_graph_descriptor is not None and mesh_graph_descriptor_mapping is not None:
        raise click.ClickException(
            "Specify at most one of -m/--mesh-graph-descriptor and -M/--mesh-graph-descriptor-mapping (not both)."
        )

    uses_rank_binding_inputs = rank_binding is not None or rank_bindings_mapping is not None
    uses_mesh_graph_inputs = mesh_graph_descriptor is not None or mesh_graph_descriptor_mapping is not None
    if uses_rank_binding_inputs and uses_mesh_graph_inputs:
        raise click.ClickException(
            "Do not combine mesh graph options (-m / -M) with rank-binding options (--rank-binding / "
            "--rank-bindings-mapping)."
        )

    launcher_count = sum(
        1
        for x in (
            rank_binding,
            rank_bindings_mapping,
            mesh_graph_descriptor,
            mesh_graph_descriptor_mapping,
        )
        if x is not None
    )
    if launcher_count != 1:
        raise click.ClickException(
            "Specify exactly one of --rank-binding, --rank-bindings-mapping, -m/--mesh-graph-descriptor, "
            "or -M/--mesh-graph-descriptor-mapping."
        )

    if offline:
        if not uses_mesh_graph_inputs:
            raise click.ClickException("--offline applies only to new mode (-m / -M).")
        if factory_system_descriptor is None:
            raise click.ClickException("--offline requires --factory-system-descriptor.")
        if hosts is not None or mock_cluster_rank_binding is not None:
            raise click.ClickException(
                "--offline generates the cluster from --factory-system-descriptor; do not combine it with --hosts "
                "or --mock-cluster-rank-binding."
            )

    # Legacy mode: use --rank-binding or --rank-bindings-mapping
    if rank_binding is not None or rank_bindings_mapping is not None:
        if force_rediscovery:
            logger.warning(f"{TT_RUN_PREFIX} --force-rediscovery applies only to new mode (-m / -M); ignoring.")
        # Warn if new mode options are used with legacy mode
        if hosts is not None:
            logger.warning(
                f"{TT_RUN_PREFIX} --hosts is ignored in legacy mode (--rank-binding). " "Use -m/-M to enable new mode."
            )
        run_flow(
            lambda: legacy_flow(
                ctx,
                rank_binding=rank_binding,
                rank_bindings_mapping=rank_bindings_mapping,
                dry_run=dry_run,
                verbose=verbose,
                mpi_args=mpi_args,
                debug_gdbserver=debug_gdbserver,
                mock_cluster_rank_binding=mock_cluster_rank_binding,
                skip_executable_check=skip_executable_check,
                skip_mgd_check=skip_mgd_check,
                bare=bare,
                tcp_interface=tcp_interface,
                rankfile_syntax=_parse_rankfile_syntax_option(rankfile_syntax),
                tracy_args=tracy_args,
                factory_system_descriptor=factory_system_descriptor,
                job_timeout=job_timeout,
                launch_timeout=launch_timeout or None,
            ),
            chosen,
        )
        return

    # New mode: -m or -M provided
    if mesh_graph_descriptor is not None or mesh_graph_descriptor_mapping is not None:
        mesh_input = (
            mesh_graph_descriptor_mapping if mesh_graph_descriptor_mapping is not None else mesh_graph_descriptor
        )
        assert mesh_input is not None
        mg_new_is_mapping = mesh_graph_descriptor_mapping is not None
        # --hosts is required unless --mock-cluster-rank-binding or --offline is provided
        if mock_cluster_rank_binding is None and hosts is None and not offline:
            raise click.ClickException(
                "--hosts is required for new mode (-m / -M) unless --mock-cluster-rank-binding or --offline is "
                "provided."
            )

        run_flow(
            lambda: new_mode_flow(
                ctx,
                mesh_input,
                mgd_is_mapping_yaml=mg_new_is_mapping,
                hosts=hosts,
                dry_run=dry_run,
                verbose=verbose,
                mpi_args=mpi_args,
                debug_gdbserver=debug_gdbserver,
                mock_cluster_rank_binding=mock_cluster_rank_binding,
                skip_executable_check=skip_executable_check,
                skip_mgd_check=skip_mgd_check,
                bare=bare,
                tcp_interface=tcp_interface,
                rankfile_syntax=_parse_rankfile_syntax_option(rankfile_syntax),
                force_rediscovery=force_rediscovery,
                tracy_args=tracy_args,
                factory_system_descriptor=factory_system_descriptor,
                offline=offline,
                job_timeout=job_timeout,
                launch_timeout=launch_timeout or None,
            ),
            chosen,
        )
        return


if __name__ == "__main__":
    main()
