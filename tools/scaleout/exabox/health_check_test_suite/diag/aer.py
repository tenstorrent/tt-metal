# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""PCIe AER counters per chip and root port, before and after the run (sysfs ``aer_dev_*``, no privileges), and the
judgement of the new errors over a whole run (AerWindow, on the chips' own totals)."""
from __future__ import annotations

import re
import time
from contextlib import suppress
from pathlib import Path

from .galaxy import format_bdf, parse_bdf_physical
from .model import FAIL, PASS, SKIP, WARN, Check, Phase
from .naming import blamed
from .naming import chip as chip_fields
from .resets import chip_root_ports

PCIE_AER_DIFF = "pcie_aer_diff"  # the checks this module emits: the run's window, and the end open's
END_AER = "end_aer"

PCI_DEVICES = Path("/sys/bus/pci/devices")
TENSTORRENT_VENDOR = "0x1e52"
KINDS = {"corr": "aer_dev_correctable", "nonfatal": "aer_dev_nonfatal", "fatal": "aer_dev_fatal"}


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


def read_aer_totals(devices: Path = PCI_DEVICES) -> dict[str, dict[str, int]]:
    """``{bdf: {corr, nonfatal, fatal}}`` totals for every Tenstorrent device, with ``rxerr`` (the receiver errors among
    the correctable ones) where sysfs lists it; a counter that can't be read is left out."""
    out: dict[str, dict[str, int]] = {}
    for dev in sorted(devices.glob("*")):
        try:
            if (dev / "vendor").read_text().strip() != TENSTORRENT_VENDOR:
                continue
        except OSError:
            continue
        counts = out[dev.name] = {}
        for kind, fname in KINDS.items():
            try:
                text = (dev / fname).read_text()
            except OSError:
                continue
            if m := re.search(r"^TOTAL_ERR_\w+\s+(\d+)", text, re.M):
                counts[kind] = int(m.group(1))
            if kind == "corr" and (m := re.search(r"^RxErr\s+(\d+)", text, re.M)):
                counts["rxerr"] = int(m.group(1))
    return out


def aer_new(before: dict, after: dict) -> dict[str, dict[str, int]]:
    """New errors per chip between two reads. A counter that went down was restarted (the chip dropped off and came
    back): it all counts, and so does every counter of a chip that was not in *before*."""
    new = {}
    for bdf, now in after.items():
        was = before.get(bdf, {})
        delta = {k: n - was.get(k, 0) if n >= was.get(k, 0) else n for k, n in now.items() if n != was.get(k, 0)}
        if delta:
            new[bdf] = delta
    return new


# Correctable errors are normal background: over a run (aer_check) they WARN only at this many new ones and per hour.
CORR_MIN = 2
CORR_PER_HOUR = 6.0
REPEAT_MIN = 3  # new correctable errors a window (reset to reset) needs to count toward a repeat


def judge(new: dict, hours: float, corr_min: int = CORR_MIN) -> tuple[dict, dict]:
    """The chips of *new* (aer_new's result) that FAIL (new nonfatal or fatal errors) and those that WARN (correctable
    ones at *corr_min* and CORR_PER_HOUR over *hours*, and not already FAIL)."""
    bad = {b: d for b, d in new.items() if d.get("nonfatal") or d.get("fatal")}
    noisy = {
        b: d
        for b, d in new.items()
        if d.get("corr", 0) >= corr_min and d["corr"] >= CORR_PER_HOUR * hours and b not in bad
    }
    return bad, noisy


def repeated(windows: list[tuple[float, dict]], new: dict) -> dict[str, str]:
    """``{bdf: why}`` for the chips whose correctable errors are no one-off burst. *windows* holds ``(hours, aer_new
    result)`` per window (reset to reset), *new* the run's. A chip repeats when it is over the warn rate (REPEAT_MIN
    and CORR_PER_HOUR) in 2+ windows, or when its run's errors are REPEAT_MIN+ receiver errors only, over
    CORR_PER_HOUR, and at that rate in every window long enough to show REPEAT_MIN of them at its run's rate. Windows
    only split at resets, so a run can be one window: it needs 2 * REPEAT_MIN of them, or a burst would pass for a rate.
    """
    run_hours = sum(h for h, _ in windows)
    out = {}
    for b, tot in new.items():
        corr = tot.get("corr", 0)
        per = [(h, d.get(b, {}).get("corr", 0)) for h, d in windows]
        over = sum(n >= REPEAT_MIN and n >= CORR_PER_HOUR * h for h, n in per)
        steady = all(n >= max(1, CORR_PER_HOUR * h) or h * corr < REPEAT_MIN * run_hours for h, n in per)
        if over >= 2:
            out[b] = f"repeats, not a one-off burst: over {CORR_PER_HOUR:g}/h in {over} of {len(windows)} windows"
        elif windows and tot.get("rxerr") == corr >= 2 * REPEAT_MIN and corr >= CORR_PER_HOUR * run_hours and steady:
            out[b] = f"repeats, not a one-off burst: receiver errors only, over {CORR_PER_HOUR:g}/h throughout"
    return out


def unread(*reads: dict) -> dict[str, list[str]]:
    """The counters of each chip that one of *reads* did not have (a chip missing from a read misses them all)."""
    chips = {b for r in reads for b in r}
    out = {b: [k for k in KINDS if any(k not in r.get(b, {}) for r in reads)] for b in sorted(chips)}
    return {b: ks for b, ks in out.items() if ks}


class AerWindow:
    """The AER errors over a whole run: mark() adds what is new since the last read. A reset can restart a chip's
    counts or keep them, so mark() before each reset and rebase() after it; check() at the end."""

    def __init__(self, read=read_aer_totals):
        self.read, self.new, self.windows = read, {}, []
        self.t0 = self.t = time.time()
        self.first = self.last = read()

    def mark(self) -> None:
        now = self.read()
        new = aer_new(self.last, now)
        for bdf, d in new.items():
            tot = self.new.setdefault(bdf, {})
            for k, n in d.items():
                tot[k] = tot.get(k, 0) + n
        self.windows.append(((time.time() - self.t) / 3600, new))
        self.last = now

    def rebase(self) -> None:
        """Count from the counters as a reset left them."""
        self.last, self.t = self.read(), time.time()

    def check(self) -> Check:
        self.mark()
        if not any(self.first.values()) and not any(self.last.values()):
            return Check(
                name="pcie_aer_delta",
                status=SKIP,
                details="no PCIe AER counter readable on any chip (AER off in the kernel or BIOS, or no chip on PCIe)",
                ip="pcie",
            )
        hours = (time.time() - self.t0) / 3600
        return aer_check(self.new, hours, len(self.last), unread(self.first, self.last), self.windows)


def aer_check(
    new: dict, hours: float, chips: int = 0, missing: dict | None = None, windows: list | None = None
) -> Check:
    """Uncorrectable new errors FAIL, and so do correctable ones that repeat over *windows* (repeated); others at
    CORR_MIN and CORR_PER_HOUR WARN, and so do counters *missing* at the start or the end of the window: errors on
    them were not counted."""
    missing = missing or {}
    bad, noisy = judge(new, hours)
    again = {b: why for b, why in repeated(windows or [], new).items() if b not in bad}
    status = FAIL if bad or again else WARN if noisy or missing else PASS
    named = {b: new[b] for b in [*bad, *again, *noisy]}
    not_read = [f"{b}: {', '.join(ks)} not read" for b, ks in missing.items()]
    return Check(
        name="pcie_aer_delta",
        status=status,
        details=(
            "; ".join([*(f"{b}: {d}" + (f" ({again[b]})" if b in again else "") for b, d in named.items()), *not_read])
            or f"no new AER errors over {chips} chips"
        ),
        data={
            "hours": hours,
            "new": [{**chip_fields(b), **d} for b, d in new.items()],
            "flagged": [{**chip_fields(b), **d} for b, d in named.items()],
            "missing": [{**chip_fields(b), "counters": ks} for b, ks in missing.items()],
            "repeated": again,
            "blamed_chips": blamed(named),
        },
        ip="pcie",
    )


# The captures CLI's view: per-stage lines from read_aer's TOTAL_ERR_* counts, root-port rates and kernel events.
SEVERITY = {"corr": "correctable", "nonfatal": "nonfatal", "fatal": "fatal"}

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
    """``{bdf: [corrected, uncorrected]}`` from kernel log lines: native 'PCIe Bus Error' lines, firmware-first
    records ('device_id: <bdf>' with the record's 'event severity:'; those hosts leave the sysfs counters at 0), and the
    APEI 'AER: aer_status:' lines the kernel re-prints for them. An APEI line is the event of the record before it when
    that record named its bdf (counted once); 'aer_uncor_severity:' makes the bdf's last APEI-only event uncorrected."""
    ev: dict[str, list[int]] = {}
    sev: dict[str, str] = {}
    ghes: dict[str, int] = {}  # device_id lines of the current record, each used up by one APEI line
    apei: set[str] = set()  # bdfs whose newest event came from an APEI line alone
    for ln in lines:
        if "[Hardware Error]" in ln:
            tag = m.group(1) if (m := re.search(r"\{(\d+)\}\[Hardware Error\]", ln)) else ""
            if m := re.search(r"event severity: (\w+)", ln):
                sev[tag] = m.group(1).lower()
                ghes = {}  # a new record: an APEI line after it is not an earlier record's
            elif m := re.search(r"device_id: " + BDF.pattern, ln):
                ev.setdefault(m.group(1), [0, 0])[sev.get(tag, "corrected") not in ("corrected", "info")] += 1
                ghes[m.group(1)] = ghes.get(m.group(1), 0) + 1
        elif "PCIe Bus Error" in ln and (m := BDF.search(ln)):
            ev.setdefault(m.group(1), [0, 0])["Uncorrect" in ln] += 1
        elif ("AER: aer_status:" in ln or "AER: aer_uncor_severity:" in ln) and (m := BDF.search(ln)):
            bdf = m.group(1)
            if "aer_uncor_severity" in ln:
                if bdf in apei and ev[bdf][0]:
                    ev[bdf][0] -= 1
                    ev[bdf][1] += 1
                apei.discard(bdf)
            elif ghes.get(bdf):  # already counted from its GHES record
                ghes[bdf] -= 1
                apei.discard(bdf)
            else:
                ev.setdefault(bdf, [0, 0])[0] += 1
                apei.add(bdf)
    return ev


def aer_lines(before: dict, after: dict, when: str) -> list[str]:
    """'AER FAIL 81:00.0 (tray 4): nonfatal +1 <when>' per chip between two read_aer reads: FAIL on uncorrectable new
    errors, WARN on any correctable one (a chip's own link; root ports are judged by their rate in _aer_rate). A count
    that went down was restarted (the chip dropped off and came back): it all counts, and so does every count of a chip
    that was not in *before*."""

    def totals(read: dict) -> dict[str, dict[str, int]]:
        return {
            b: {k: n for k, sev in SEVERITY.items() if (n := total(counts, "chip", sev)) is not None}
            for b, counts in read.items()
        }

    new = aer_new(totals(before), totals(after))
    bad, noisy = judge(new, 0.0, corr_min=1)
    return [
        f"AER {'FAIL' if b in bad else 'WARN'} {b.split(':', 1)[-1]} (tray {(parse_bdf_physical(b) or (None,))[0]}): "
        + ", ".join(f"{k} +{n}" for k, n in new[b].items())
        + f" {when}"
        for b in [*bad, *noisy]
    ]
