# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The result model every phase records into and the JSON report serialises."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

SETUP_ERROR = (
    "setup_error"  # Check.data key: why a stage could not run (a missing part of the install), no hardware finding
)

# Check.ip groups, in the order the console summary prints them.
IP_ORDER = ("board", "pcie", "gddr", "eth", "asic", "fw", "thermal", "other")


@dataclass
class Check:
    name: str
    status: str
    details: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    ip: str = "other"  # pcie / gddr / eth / fw / asic / thermal / other — used for console grouping
    console_visible: bool = True  # False → kept in JSON but hidden from console summary
    parts: list[str] = field(default_factory=list)  # chips at fault, as galaxy.format_bdf names them
    cause: str = ""  # a lost chip's cause class (one of verdict.CAUSES) when a reading shows it, else ""
    repair: str = ""  # an outside tool's own next step; the verdict prints it in place of its row's


def setup_error(name: str, reason: str, ip: str = "other", **data: Any) -> Check:
    """A stage that could not run for want of a tool, a binary or a kernel build: SKIP, no cause and no repair line. The
    verdict names it and is never PASS while one stands (it is not a fault of the unit)."""
    return Check(name=name, status=SKIP, details=f"setup error: {reason}", data={SETUP_ERROR: reason, **data}, ip=ip)


@dataclass
class Phase:
    name: str
    status: str = SKIP
    duration_s: float = 0.0
    checks: list[Check] = field(default_factory=list)
    error: str = ""
    # False → the phase's findings are recorded at their real status but do not
    # reach the run's verdict: not the exit code, not the JIRA gate, not the CSV
    # rollup. For a tool still being validated against the fleet, which has to
    # report honestly without being able to take nodes out of service. The flag
    # travels in the JSON so the consumers downstream apply one decision rather
    # than each keeping its own list of which phases count.
    gates: bool = True

    def add(self, c: Check) -> None:
        self.checks.append(c)

    def rollup(self) -> None:
        if any(c.status == FAIL for c in self.checks):
            self.status = FAIL
        elif any(c.status == WARN or c.data.get(SETUP_ERROR) for c in self.checks):
            # A stage that could not run is never a PASS.
            self.status = WARN
        elif self.checks:
            # A phase whose checks all skipped checked nothing.
            self.status = PASS if any(c.status != SKIP for c in self.checks) else SKIP
