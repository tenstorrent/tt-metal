# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the phases: paths, subprocesses and console output."""
from __future__ import annotations

import fnmatch
import functools
import itertools
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

from .model import IP_ORDER

# tools/scaleout/exabox/health_check_test_suite
SUITE_DIR = Path(__file__).resolve().parents[1]


def default_tt_metal_path() -> Path:
    """Repo root: $TT_METAL_HOME, else four levels up from the suite directory
    (tools/scaleout/exabox/health_check_test_suite -> repo root)."""
    return Path(os.environ.get("TT_METAL_HOME") or SUITE_DIR.parents[3])


# ─────────────────────────────────────────────────────────────────────────────
# Subprocesses
# ─────────────────────────────────────────────────────────────────────────────


def kill_process_group(proc: subprocess.Popen, grace_s: float) -> None:
    """SIGTERM then SIGKILL the child's process group."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            continue


def run_group(
    cmd: list[str],
    env: dict,
    timeout_s: float,
    log_path: Path,
    stop: threading.Event,
    cwd: Path,
    grace_s: float,
    tick: Callable[[], None] = lambda: None,
) -> tuple[str, subprocess.Popen | None]:
    """Run one command in its own process group from cwd to its log, calling tick each second: "ok", "fail",
    "stopped" (its group got SIGTERM, then SIGKILL after grace_s) or "hang" (left running for the caller)."""
    with open(log_path, "w") as f:
        try:
            p = subprocess.Popen(
                cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}, cwd=str(cwd), start_new_session=True
            )
        except OSError as e:  # e.g. the binary is not built
            f.write(f"{e}\n")
            return "fail", None
    deadline = time.monotonic() + timeout_s
    try:
        while p.poll() is None:
            if stop.is_set():
                kill_process_group(p, grace_s)
                return "stopped", p
            if time.monotonic() > deadline:
                return "hang", p
            tick()
            stop.wait(1)
    except BaseException:  # an interrupt or a failing tick: nothing of the command keeps running
        kill_process_group(p, grace_s)
        raise
    return ("ok" if p.returncode == 0 else "fail"), p


def run(cmd: list[str], dry_run: bool = False, **kw) -> subprocess.CompletedProcess:
    """Run a command. In dry_run, print and return a stubbed CompletedProcess."""
    log(f"$ {' '.join(cmd)}")
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(cmd, **kw)


HOOK_TIMEOUT_S = 1800

# Every --hook event, called as SCRIPT <event> <step> <status> <outdir>, and what its exit code means.
HOOK_EVENTS = {
    "stage-start": "before each stage: reset, tests, busbar, end, eth (step: the stage); rc ignored",
    "stage-end": "after each stage (status: its worst check); rc ignored",
    "before": "before each bus-bar step's quiet; rc 1 skips the step",
    "load": "runs a bus-bar step whose load is the hook's (power_virus, hook:<name>; status: seconds; "
    "env: HC_HOOK_LOAD=<name> plus the step's env); rc 0 is a pass",
    "after": "after each bus-bar step (status: pass/fail/skip/stopped) and a reset leaving chips missing; rc ignored",
}

# The run's captures, set by the runner outside a dry run: CAPTURE(event, step, status) at each hook event, --hook or
# not, and before each reset.
CAPTURE: Callable[[str, str, str], None] | None = None


def capture(event: str, step: str, status: str) -> None:
    if CAPTURE:
        CAPTURE(event, step, status)


def _run_hook(
    hook: str | None,
    event: str,
    step: str,
    status: str,
    outdir: Path,
    dry_run: bool,
    cwd: Path | None = None,
    env: dict | None = None,
    extra_s: float = 0,
) -> int:
    """Run --hook as SCRIPT <event> <step> <status> <outdir> from cwd, env added: its rc (0 with no hook or dry).

    The hook gets HOOK_TIMEOUT_S plus extra_s (a load step passes its own length)."""
    if not hook:
        return 0
    if dry_run:
        log(f"[dry-run] {hook} {event} {step} {status} {outdir}")
        return 0
    outdir.mkdir(parents=True, exist_ok=True)
    # Paths are made absolute here, before cwd moves; a bare name is still looked up on PATH.
    cmd = [os.path.abspath(hook) if "/" in hook else hook, event, step, status, str(outdir.absolute())]
    limit = HOOK_TIMEOUT_S + extra_s
    try:  # a site power cycle and boot fit in the bound; a hung hook is rc 124
        return subprocess.run(
            cmd, check=False, timeout=limit, cwd=cwd, env={**os.environ, **env} if env else None
        ).returncode
    except subprocess.TimeoutExpired:
        log(f"hook {hook} {event} {step} timed out after {limit} s")
        return 124
    except OSError as e:
        log(f"hook {hook} did not run: {e}")
        return 127


def call_hook(hook: str | None, event: str, step: str, status: str, *args, **kw) -> int:
    """The event's capture, then _run_hook(hook, event, step, status, ...): its rc. 'stage-end end' runs the hook first, so a
    caller's end fabric open precedes the final HSC read."""
    if event not in HOOK_EVENTS:
        raise ValueError(f"hook event {event!r} is not in HOOK_EVENTS")
    end_stage = (event, step) == ("stage-end", "end")
    if not end_stage:
        capture(event, step, status)
    rc = _run_hook(hook, event, step, status, *args, **kw)
    if end_stage:
        capture(event, step, status)
    return rc


def as_text(v) -> str:
    """TimeoutExpired carries whatever was buffered; normalize bytes-or-str."""
    if v is None:
        return ""
    return v.decode(errors="replace") if isinstance(v, bytes) else str(v)


def run_with_timeout(cmd: list[str], timeout_s: float, **kw) -> tuple[int, str, str, bool]:
    """Run an external tool under a wall-clock bound.

    Returns ``(rc, stdout, stderr, timed_out)``. A timeout is rc 124 with
    whatever the tool had written by then. OSError (the tool could not be
    started) propagates, since each phase reports that case in its own words.
    """
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, **kw)
    except subprocess.TimeoutExpired as e:
        return 124, as_text(e.stdout), as_text(e.stderr), True
    return cp.returncode, cp.stdout or "", cp.stderr or "", False


def start_group(argv: list[str], **kw) -> subprocess.Popen:
    """Start argv in a process group of its own, so stop_group() takes its whole tree. A group of its own is out of
    reach of a signal to this process's group (the whole-run timeout's), so every caller stops it on its way out,
    an exception included; diag_runner turns SIGTERM into one."""
    return subprocess.Popen(argv, start_new_session=True, **kw)


def stop_group(p: subprocess.Popen) -> None:
    """SIGKILL p's process group if p is still running, then reap p."""
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    p.wait()


def write_command_log(path: Path, cmdline: str, rc: int, duration_s: float, stdout: str, stderr: str) -> bool:
    """Write one command's full output to ``path``. False if it could not be
    written: a lost log is reported and costs nothing else."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"$ {cmdline}\nrc={rc}  duration={duration_s:.1f}s\n"
            f"\n--- stdout ---\n{stdout or '(empty)'}"
            f"\n--- stderr ---\n{stderr or '(empty)'}\n"
        )
    except OSError as e:
        log(f"  could not write {path}: {e!r}")
        return False
    return True


@functools.cache
def sudo_rules() -> tuple[tuple[bool, str, tuple[str, ...]], ...]:
    """What ``sudo -n -l`` (no arguments, run once per process) lets this user run as root without a password, as
    (allowed, program, argument patterns) in sudoers order: `ALL` is ("", ()), `!cmd` is not allowed. A failed listing
    or a line this does not read gives no rule, so the command counts as not listed."""
    try:
        out = subprocess.run(["sudo", "-n", "-l"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ()
    rules = []
    # sudo wraps a long rule line at the terminal width: the continuation lines are indented 8, the rules 4.
    for line in out.stdout.replace("\n        ", " ").splitlines() if out.returncode == 0 else []:
        if not (m := re.match(r"\s*\(([^)]*)\)\s*(.*)", line)):
            continue
        if not {u.strip() for u in m[1].split(":")[0].split(",")} & {"ALL", "root"}:
            continue
        nopasswd = False
        for item in re.split(r"(?<!\\),", m[2]):
            while t := re.match(r"\s*([A-Z_]+):\s*", item):
                nopasswd = t[1] == "NOPASSWD" if t[1] in ("NOPASSWD", "PASSWD") else nopasswd
                item = item[t.end() :]
            allowed = not item.strip().startswith("!")
            words = re.sub(r"\\(.)", r"\1", item.strip().lstrip("!")).split()  # sudoers quoting is not the shell's
            if nopasswd and words:
                rules.append((allowed, "" if words[0] == "ALL" else words[0], tuple(words[1:])))
    return tuple(rules)


@functools.cache
def raw_argv(*args: int) -> tuple[str, ...]:
    """The bytes of one ``ipmitool raw`` call as hex words, spelled as ``sudo -n -l`` lists that call: sudo matches
    arguments case-sensitively and the nodes' sudoers mix cases (bus 0x0d with code 0x7C), while ipmitool reads either.
    Lower case for root or a call that no spelling of which is listed."""
    lo = tuple(f"{a:#04x}" for a in args)
    if os.geteuid() == 0:
        return lo
    for words in itertools.product(*(dict.fromkeys((w, w[:2] + w[2:].upper())) for w in lo)):
        if sudo_allows(["ipmitool", "raw", *words]):
            return words
    return lo


def sudo_allows(cmd: list[str]) -> bool:
    """Whether sudo_rules lets *cmd* run as root; the last rule that matches decides, as in sudoers."""
    path, args = shutil.which(cmd[0]) or cmd[0], " ".join(cmd[1:])
    ok = False
    for allowed, prog, pats in sudo_rules():
        if prog in ("", path) or fnmatch.fnmatchcase(path, prog) or os.path.realpath(path) == os.path.realpath(prog):
            if not pats or (pats == ('""',) and not args) or fnmatch.fnmatchcase(args, " ".join(pats)):
                ok = allowed
    return ok


def sudo_allows_ipmi_reset_step() -> bool:
    """Whether a sudo rule lets this user run ``ipmitool raw 0x30 0x8B`` (the step tt-smi's galaxy reset issues), with
    any trailing arguments and in any letter case."""
    return any(
        ok and prog.endswith("ipmitool") and " ".join(args).lower().startswith("raw 0x30 0x8b")
        for ok, prog, args in sudo_rules()
    )


def root_cmd(cmd: list[str]) -> tuple[list[str] | None, str]:
    """*cmd* run as root: as is for root, under sudo -n when the one ``sudo -n -l`` listing allows it; else None and why not."""
    if os.geteuid() == 0:
        return cmd, ""
    return (
        (["sudo", "-n", *cmd], "")
        if sudo_allows(cmd)
        else (None, f"not root, and sudo -n -l does not list {' '.join(cmd)}")
    )


def resolve_optional_tool(override: str | None, binary: str, flag: str, absent: str) -> tuple[str | None, str]:
    """An optional tool's binary, or None plus the reason its phase can't run.

    A reason rather than an exception: the tool is optional, so taking a whole
    diagnostic run down over a package that isn't installed would trade real
    coverage for none. An override that doesn't resolve is reported as its own
    case, since an operator who passed a path meant it and should not have it
    silently ignored.
    """
    if override:
        candidate = Path(override)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate), ""
        return None, f"{flag}={override} is not an executable file"
    found = shutil.which(binary)
    if found:
        return found, ""
    return None, absent


# ─────────────────────────────────────────────────────────────────────────────
# Console output
# ─────────────────────────────────────────────────────────────────────────────


def log(msg: str) -> None:
    print(f"[diag] {msg}", file=sys.stderr, flush=True)


_USE_INPLACE_PROGRESS = sys.stdout.isatty()


def emit_running(name: str) -> None:
    """Print 'running...' line. If stdout is a TTY we'll overwrite it with \\r;
    otherwise just print on its own line so the captured log stays readable."""
    if _USE_INPLACE_PROGRESS:
        sys.stdout.write(f"  {name:30} running...")
    else:
        sys.stdout.write(f"  {name:30} running...\n")
    sys.stdout.flush()


def emit_result(name: str, status: str, suffix: str = "") -> None:
    """Print final result. On TTY, \\r overwrites the running... line."""
    prefix = "\r" if _USE_INPLACE_PROGRESS else ""
    extra = f"  {suffix}" if suffix else ""
    sys.stdout.write(f"{prefix}  {name:30} {status:5}{extra}\n")
    sys.stdout.flush()


def print_phase_summary(phase_name: str, phase_dict: dict) -> None:
    """Print one phase's grouped per-IP summary to stdout (flushed).

    Multi-line check details (containing '\\n') render with continuation lines
    indented under the first detail line — used by bdf_topology to print its
    per-UBB mapping table without breaking the columnar layout.
    """
    lines = [f"  {phase_name:14} {phase_dict['status']:5} ({phase_dict['duration_s']:.1f}s)"]
    visible = [c for c in phase_dict["checks"] if c.get("console_visible", True)]
    by_ip: dict[str, list] = defaultdict(list)
    for c in visible:
        by_ip[c.get("ip", "other")].append(c)
    for ip in IP_ORDER:
        checks = by_ip.get(ip, [])
        if not checks:
            continue
        for i, c in enumerate(checks):
            head = f"{ip}:" if i == 0 else ""
            detail_lines = (c["details"] or "").split("\n")
            lines.append(f"    {head:7} {c['name']:32} {c['status']:5}  {detail_lines[0]}")
            for extra in detail_lines[1:]:
                lines.append(f"      {extra}")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def print_phase_line(phase_dict: dict) -> None:
    """The phase's rollup on one line, for phases that print their own
    per-step lines as they run."""
    print(f"  {phase_dict['name']:14} {phase_dict['status']:5} ({phase_dict['duration_s']:.1f}s)", flush=True)
