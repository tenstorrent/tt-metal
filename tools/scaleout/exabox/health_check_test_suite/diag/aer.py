# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""PCIe AER counters per chip and root port, before and after the run (sysfs ``aer_dev_*``, no privileges)."""
from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path

from .galaxy import format_bdf, parse_bdf_physical
from .model import FAIL, PASS, SKIP, WARN, Check, Phase
from .resets import chip_root_ports

PCIE_AER_DIFF = "pcie_aer_diff"  # the checks this module emits: the run's window, and the end open's
END_AER = "end_aer"


def _counters(dev: Path) -> dict[str, int]:
    """'<severity> <name>' -> count for one PCIe function, TOTAL_ERR_* included; empty when it has no AER."""
    out = {}
    for sev in ("correctable", "nonfatal", "fatal"):
        try:
            text = (dev / f"aer_dev_{sev}").read_text()
        except OSError:
            continue
        for line in text.splitlines():
            name, _, n = line.rpartition(" ")
            if name and n.isdigit():
                out[f"{sev} {name}"] = int(n)
    return out


def read_aer(sys_root: Path = Path("/sys")) -> dict[str, dict[str, int]]:
    """chip BDF -> its own and its root port's counters, keyed 'chip <sev> <name>' and 'root port <sev> <name>'."""
    devices = sys_root / "bus" / "pci" / "devices"
    return {
        chip: {
            f"{side} {k}": n
            for side, bdf in (("chip", chip), ("root port", port))
            for k, n in _counters(devices / bdf).items()
        }
        for chip, port in chip_root_ports(sys_root).items()
    }


def check_aer(
    phase: Phase,
    before: dict[str, dict[str, int]],
    after: dict[str, dict[str, int]],
    name: str = PCIE_AER_DIFF,
    window: str = "the run",
) -> None:
    """Add check *name* (``pcie_aer_diff``): FAIL if an uncorrectable count rose over *window*, WARN if a correctable
    one did, SKIP with no counters."""
    if not any(before.values()):
        phase.add(Check(name=name, status=SKIP, details="skipped: no AER counters in sysfs", ip="pcie"))
        return
    rose = {
        chip: {
            k: n - before[chip].get(k, 0) for k, n in now.items() if n > before[chip].get(k, 0) and "TOTAL_" not in k
        }
        for chip, now in after.items()
        if chip in before
    }
    rose = {chip: d for chip, d in rose.items() if d}
    uncorrectable = any(k.split()[-2] != "correctable" for d in rose.values() for k in d)  # sysfs names have no spaces
    phase.add(
        Check(
            name=name,
            status=(FAIL if uncorrectable else WARN) if rose else PASS,
            details="; ".join(
                f"{format_bdf(chip)}: " + ", ".join(f"{k} +{n}" for k, n in sorted(d.items()))
                for chip, d in sorted(rose.items())
            )
            or f"{len(before)} chips and their root ports: no AER count rose during {window}",
            data={"rose": rose} if rose else {},
            ip="pcie",
            parts=[format_bdf(chip) for chip in sorted(rose)],
        )
    )


# The captures CLI's view: per-stage lines from read_aer's TOTAL_ERR_* counts, root-port rates and kernel events.
SEVERITY = {"corr": "correctable", "nonfatal": "nonfatal", "fatal": "fatal"}

# Correctable errors are normal background; they WARN only at this many new ones and this many per hour.
CORR_MIN = 2
CORR_PER_HOUR = 6.0
RATE_PER_MIN = 500  # corrected errors a minute on one root port that WARN as a weak link
BDF = re.compile(r"\b([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\b")


def total(counts: dict[str, int], side: str, sev: str) -> int | None:
    """The TOTAL_ERR_* count for *side* ('chip' or 'root port') and *sev* in one read_aer entry."""
    return next((n for k, n in counts.items() if k.startswith(f"{side} {sev} TOTAL_")), None)


def port_corrected(counts: dict[str, dict[str, int]], chips: list[str], port: Path) -> int | None:
    """A root port's corrected errors: the larger of its aer_rootport_total_err_cor and its own and its chips'
    TOTAL_ERR_COR in read_aer *counts* (either can stay put while the other moves)."""
    own = [total(counts.get(c, {}), "chip", "correctable") for c in chips]
    own += [total(counts.get(chips[0], {}), "root port", "correctable")] if chips else []
    vals = [sum(n for n in own if n is not None)] if any(n is not None for n in own) else []
    with suppress(OSError, ValueError, IndexError):
        vals.append(int((port / "aer_rootport_total_err_cor").read_text().split()[0]))
    return max(vals, default=None)


def kernel_events(lines) -> dict[str, list[int]]:
    """``{bdf: [corrected, uncorrected]}`` from kernel log lines: native 'PCIe Bus Error' lines, and firmware-first
    records ('device_id: <bdf>' with the record's 'event severity:'; those hosts leave the sysfs counters at 0)."""
    ev: dict[str, list[int]] = {}
    sev: dict[str, str] = {}
    for ln in lines:
        if "[Hardware Error]" in ln:
            tag = m.group(1) if (m := re.search(r"\{(\d+)\}\[Hardware Error\]", ln)) else ""
            if m := re.search(r"event severity: (\w+)", ln):
                sev[tag] = m.group(1).lower()
            elif m := re.search(r"device_id: " + BDF.pattern, ln):
                ev.setdefault(m.group(1), [0, 0])[sev.get(tag, "corrected") not in ("corrected", "info")] += 1
        elif "PCIe Bus Error" in ln and (m := BDF.search(ln)):
            ev.setdefault(m.group(1), [0, 0])["Uncorrect" in ln] += 1
    return ev


def aer_lines(before: dict, after: dict, hours: float, when: str) -> list[str]:
    """'AER FAIL 81:00.0 (tray 4): nonfatal +1 <when>' per chip between two read_aer reads: FAIL on uncorrectable new
    errors, WARN on correctable ones at CORR_MIN and CORR_PER_HOUR. A count that went down was restarted (the chip
    dropped off and came back): it all counts, and so does every count of a chip that was not in *before*."""
    new = {}
    for bdf, now in after.items():
        delta = {}
        for kind, sev in SEVERITY.items():
            n, was = total(now, "chip", sev), total(before.get(bdf, {}), "chip", sev) or 0
            if n is not None and n != was:
                delta[kind] = n - was if n >= was else n
        if delta:
            new[bdf] = delta
    bad = [b for b, d in new.items() if d.get("nonfatal") or d.get("fatal")]
    noisy = [b for b, d in new.items() if CORR_MIN <= d.get("corr", 0) >= CORR_PER_HOUR * hours and b not in bad]
    return [
        f"AER {'FAIL' if b in bad else 'WARN'} {b.split(':', 1)[-1]} (tray {(parse_bdf_physical(b) or (None,))[0]}): "
        + ", ".join(f"{k} +{n}" for k, n in new[b].items())
        + f" {when}"
        for b in [*bad, *noisy]
    ]
