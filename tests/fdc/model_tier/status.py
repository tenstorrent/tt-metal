# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""status.json of fdc_model_runner: the run's only result. Fork of tests/didt/runner/status.py with a top-level
`load` and a per-step `metrics`; the didt page tools read `tool` and skip this one."""

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from tests.didt.runner.checks import Status

HEADER_KEYS = ("tool", "host", "run", "mode", "commit", "run_dir", "config", "chips", "load", "fabric", "chip_map")


@dataclass
class Attempt:
    status: Status
    reason: str = ""
    details: list[str] = field(default_factory=list)
    devices: list[dict] = field(default_factory=list)
    log: str = ""
    start: float | None = None
    end: float | None = None
    metrics: dict = field(default_factory=dict)


@dataclass
class StepState:
    key: str
    first: Attempt


def _step(s: StepState) -> dict:
    a = s.first
    return {
        "key": s.key,
        "status": Status(a.status).value,
        "reason": a.reason,
        "details": list(a.details),
        "log": a.log,
        "start": a.start,
        "end": a.end,
        "devices": list(a.devices),
        # No fallbacks in this tier; the key stays so a reader of didt-shaped steps needs no special case.
        "fallbacks": [],
        "metrics": dict(a.metrics),
    }


def write(path: Path, header: dict, steps: list[StepState], current: str | None) -> None:
    """Temp file + rename: a runner killed mid-write still leaves the previous, valid status.json."""
    doc = {k: header[k] for k in HEADER_KEYS if k in header} | {"current": current, "steps": [_step(s) for s in steps]}
    path = Path(path)
    # Not mkstemp: its file is owner-only, and status.json is read by others on the shared filesystem.
    tmp = path.parent / f".status.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "x") as f:
            json.dump(doc, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
