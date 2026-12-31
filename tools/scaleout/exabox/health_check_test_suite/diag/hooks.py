# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The stage events: --hook, the caller's script, and the run's captures, both called at each event."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

from .common import log

HOOK_TIMEOUT_S = 1800

# Every --hook event, called as SCRIPT <event> <step> <status> <outdir>, and what its exit code means.
HOOK_EVENTS = {
    "stage-start": "before each stage: reset, tests, didt, busbar, end, eth (step: the stage); rc ignored",
    "stage-end": "after each stage (status: its worst check); rc ignored",
    "before": "before each bus-bar step's quiet; rc 1 skips the step",
    "load": "runs a bus-bar step whose load is the hook's (hook:<name>; status: seconds; "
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
