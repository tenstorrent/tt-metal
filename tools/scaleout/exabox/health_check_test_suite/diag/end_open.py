# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The end open: after the end reset a fresh mesh open with fabric, one CCL on each axis, DRAM and NOC pattern walls
(diag/fabric_open.py) and the AER window over them. A failed or hung open gets one more tt-smi -glx_reset and recount
so the unit is not left behind in the state that broke it."""
from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from .aer import END_AER, check_aer, read_aer
from .common import SUITE_DIR, kill_process_group, log, run_group, write_command_log
from .eth_status import resolve_triage_python, sysfs_chip_bdfs
from .model import FAIL, PASS, SKIP, WARN, Check, Phase
from .galaxy import format_bdf
from .resets import POST_TEST_RESET_OK, recount_chips, reset_loop
from .snapshot import resolve_tt_smi

END_FABRIC = "end_fabric"
END_RESET = "reset_end"  # the one more reset after a failed open

BUDGET_S = 360  # the open, its CCLs and the close, on top of the walls
DBI_WALL_S = NOC_WALL_S = 10  # the walls' default caps, in s
KILL_GRACE_S = 10
FAIL_LINE = re.compile(r"\b[A-Z][A-Z0-9]* FAIL\b")
WARN_LINE = re.compile(r"\bNUMERIC WARN\b")  # a wall that stopped early: its chips were not all read
CORE_OPEN_TIMEOUT = re.compile(
    r"Timed out while waiting for active ethernet core", re.IGNORECASE
)  # F15's other half: llrt's own text
OPEN_TIMEOUT_CHIP = re.compile(
    r"Device (\d+): Timed out while waiting for active ethernet core"
)  # the device id the message names
MESH_LINE = re.compile(r"^MESH \d+x\d+ .*")
CHIP_RE = re.compile(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7] \(UBB\d+/U\d+\)")


def open_cmd(tt_metal: Path, cfg: dict) -> tuple[list[str], dict, float]:
    """(command, extra env, wall-clock bound in s) of the end open, the walls from the stage config."""
    dbi, noc = cfg.get("end_dbi_wall_s", DBI_WALL_S), cfg.get("end_noc_wall_s", NOC_WALL_S)
    cmd = [
        resolve_triage_python(tt_metal),
        str(SUITE_DIR / "diag" / "fabric_open.py"),
        "--dbi-wall-s",
        str(dbi),
        "--noc-wall-s",
        str(noc),
    ]
    path = os.pathsep.join(filter(None, [str(SUITE_DIR), os.environ.get("PYTHONPATH")]))
    return cmd, {"PYTHONPATH": path}, BUDGET_S + dbi + 2 * noc  # the NOC wall, then the per-core NOC walk


def run_open(cmd: list[str], env: dict, bound_s: float) -> tuple[int, str, bool]:
    """(rc, output, hung): the command in its own process group, which is killed when it has not ended in *bound_s*."""
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "open.log"
        status, p = run_group(cmd, env, bound_s, log_path, threading.Event(), Path.cwd(), KILL_GRACE_S)
        if status == "hang":
            kill_process_group(p, KILL_GRACE_S)
        out = log_path.read_text(errors="replace")
    if status == "hang":
        return 124, out, True
    return (p.returncode if p else 127), out, False


def open_timeout_chips(out: str, sys_root: Path = Path("/sys")) -> list[str]:
    """The chips the open's core timeout names: llrt speaks in device ids ("Device 13: Timed out..."),
    so the id is mapped to its BDF as eth_status does (UMD's chip numbering), then format_bdf names it."""
    bdfs = sysfs_chip_bdfs(sys_root)
    return [format_bdf(bdfs[d]) for d in sorted({int(m) for m in OPEN_TIMEOUT_CHIP.findall(out)}) if d in bdfs]


def judge_open(rc: int, out: str, hung: bool, bound_s: float, sys_root: Path = Path("/sys")) -> Check:
    """END_FABRIC from the open's end: FAIL on a hang, a non-zero exit, or a '<WORD> FAIL' line; WARN on a
    'NUMERIC WARN' line (a wall stopped early, so its chips were not all read); else PASS."""
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    fails = [ln for ln in lines if FAIL_LINE.search(ln)]
    warns = [ln for ln in lines if WARN_LINE.search(ln)]
    parts = sorted({m for ln in fails for m in CHIP_RE.findall(ln)} | set(open_timeout_chips(out, sys_root)))
    # the timed-out chip joins the FAIL-line chips: the open can time out after other chips already failed
    if hung:
        say = f"fabric open hung: no exit in {bound_s:.0f} s, killed"
    elif fails:
        say = f"{len(fails)} chip read(s) wrong: {fails[0]}"
    elif rc:
        say = next((ln for ln in lines if MESH_LINE.match(ln)), lines[-1] if lines else f"exit {rc}, no output")
        say = f"exit {rc}: {say}"
    elif warns:
        say = f"opened with fabric and closed, but a wall stopped early: {warns[0]}"
    else:
        say = "opened with fabric, gathered on both axes, walls clean, closed"
    return Check(
        name=END_FABRIC,
        status=FAIL if hung or fails or rc else WARN if warns else PASS,
        details=say,
        data={
            "rc": rc,
            "hung": hung,
            "fail_lines": fails[:20],
            "warn_lines": warns[:20],
            "core_open_timeout": bool(CORE_OPEN_TIMEOUT.search(out)),
        },
        ip="eth",
        parts=parts,
    )


def end_delay(cfg: dict, dry_run: bool) -> None:
    """The end stage's wait after its tt-smi -glx_reset (--stage-config end_delay_s), before the tray power read."""
    if cfg.get("end_delay_s"):
        log(f"end: waiting {cfg['end_delay_s']} s after the reset (end_delay_s)" + (" (dry)" if dry_run else ""))
        time.sleep(0 if dry_run else cfg["end_delay_s"])


def run_end_open(
    tt_metal: Path,
    cfg: dict,
    phase: Phase,
    tt_smi_path: str | None,
    dry_run: bool,
    logs_dir: Path,
    gate: str | None = None,
    hook: str | None = None,
    sys_root: Path = Path("/sys"),
    opener: Callable[[list[str], dict, float], tuple[int, str, bool]] = run_open,
) -> None:
    """Add END_FABRIC and END_AER to *phase*, the end reset's phase: SKIP when that reset did not pass or chips are
    missing, else the open; a FAIL gets one more glx_reset and recount (END_RESET), only when the end reset ran."""
    reset = next((c for c in phase.checks if c.name == POST_TEST_RESET_OK), None)
    missing = [] if dry_run else recount_chips(sys_root)[1]
    why = "(dry) no device is opened" if dry_run else ""
    why = why or (f"the end reset {reset.status}" if reset and reset.status != PASS else "")
    why = why or (f"chips missing: {', '.join(missing)}" if missing else "")
    if why:
        phase.add(Check(name=END_FABRIC, status=SKIP, details=f"did not run: {why}", ip="eth"))
        return
    before = read_aer(sys_root)
    cmd, env, bound_s = open_cmd(tt_metal, cfg)
    log(f"end: opening the mesh with fabric: {' '.join(cmd)}")
    t0 = time.time()
    rc, out, hung = opener(cmd, env, bound_s)
    dt = time.time() - t0
    write_command_log(logs_dir / f"{END_FABRIC}.log", " ".join(cmd), rc, dt, out, "")
    check = judge_open(rc, out, hung, bound_s, sys_root)
    phase.add(check)
    check_aer(phase, before, read_aer(sys_root), name=END_AER, window="the end open")
    if check.status == FAIL and reset:
        reset_loop(
            resolve_tt_smi(tt_smi_path),
            ("-glx_reset",),
            phase,
            dry_run,
            logs_dir=logs_dir,
            sys_root=sys_root,
            gate=gate,
            hook=hook,
            name=END_RESET,
        )
