# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Hardware captures: the BMC SEL and the kernel log since the run began, and, run as
``python -m diag.captures EVENT STEP STATUS OUTDIR``, tray power, drops, hangs and PCIe errors around each stage.

``run_event(event, step, status, outdir, args)`` returns an event's FAIL and WARN lines; the rest goes to the log and to
``<outdir>/captures/`` (its state too, so separate runs work as one). Reads only, except CLEAR_FAULTS when
--hsc-clear asks for it. With no root or BMC route a capture says why and degrades. The SEL and kernel captures are evidence rather than findings: their phase never votes."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from contextlib import nullcontext, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from . import aer, sensors
from .common import SUITE_DIR, log, run, run_with_timeout, write_command_log
from .eth_status import read_pcie_functions
from .galaxy import expected_bdf, name_chips, parse_bdf_physical
from .sensors import (
    HSC_ADDRS,
    HSC_BUS,
    INPUT_BITS,
    IOUT_LSB,
    LOCK_WAIT_S,
    POLL_S,
    READ_TIMEOUT_S,
    TRAY_CPLD,
    VIN_LSB,
    WORD_BITS,
    PollStep,
    read_hsc,
)
from .model import PASS, SKIP, WARN, Check, Phase
from .resets import chip_root_ports
from .sudo import raw_argv, root_cmd

# SEL records that bear on a lost chip, tray or host: boot failures (FRB), power, voltage, AC loss, watchdog.
SEL_POWER = "AC lost|Power Supply|Power Unit"
SEL_POWER_RE = re.compile(SEL_POWER, re.IGNORECASE)
SEL_EVENT_RE = re.compile(rf"FRB|{SEL_POWER}|Voltage|Critical|Watchdog", re.IGNORECASE)

PSU_AC_LOST = "psu_ac_lost"
SEL_THERMAL = "sel_thermal_trip"
CAPTURE_FINDING = "stage_captures"  # a stage capture's FAIL or WARN line, as evidence
AC_LOST_RE = re.compile(r"AC lost", re.IGNORECASE)

# A SEL temperature record that went over a limit, and the part its sensor name stands for.
THERMAL_RE = re.compile(r"(Temperature|Thermal).*(going high|trip).*\bAsserted", re.IGNORECASE)
THERMAL_PARTS = {"PWRBRK": "power brick", "PCIe_RT": "PCIe retimer", "PSU": "PSU", "inlet": "inlet air"}

# Kernel lines for a misbehaving PCIe link or driver, and for a machine check.
KERNEL_EVENT_RE = re.compile(
    r"AER|pciehp|Link Down|tenstorrent.*(error|fail|timeout)|mce:|Machine check|Hardware Error", re.IGNORECASE
)

# The board number in a SEL sensor name (UBB0 to UBB3) is the tray, 1 to 4.
SEL_UBB_RE = re.compile(r"UBB([0-3])(?!\d)")  # also in sensor names like Power_UBB1

# `ipmitool sel elist` dates: "   7 | 11/20/2026 | 10:00:01 | ...".
SEL_DATE_RE = re.compile(r"^\s*\w+\s*\|\s*(\d\d/\d\d/\d{4})\s*\|")
SEL_WHEN_RE = re.compile(r"^\s*\w+\s*\|\s*(\d\d/\d\d/\d{4})\s*\|\s*(\d\d:\d\d:\d\d)\s*\|")
BMC_CLOCK_SLACK_S = 120  # SEL stamps vs the measured BMC clock: read skew, not a zone guess


def _read(cmd: list[str], dry_run: bool) -> tuple[str | None, str]:
    """A privileged read's stdout, or None plus one line saying why not."""
    if os.geteuid() != 0:
        # -n: fail at once rather than hang on a password prompt.
        cmd = ["sudo", "-n"] + cmd
    try:
        cp = run(cmd, dry_run=dry_run, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{shlex.join(cmd)}: {e!r}"
    if dry_run:
        return None, f"(dry) {shlex.join(cmd)}"
    if cp.returncode != 0:
        first = ((cp.stderr or cp.stdout or "").strip().splitlines() or ["no output"])[0]
        return None, f"{shlex.join(cmd)} rc={cp.returncode}: {first}"
    if "No journal files" in (cp.stderr or ""):
        return None, f"{shlex.join(cmd)}: no journal on this host"  # journalctl exits 0 here
    return cp.stdout, ""


def _sel_since(line: str, since: datetime) -> bool:
    """False for a SEL record dated before the run (a day's slack: the BMC clock's zone is unknown)."""
    m = SEL_DATE_RE.match(line)
    if not m:
        return True
    try:
        return datetime.strptime(m.group(1), "%m/%d/%Y").date() >= (since - timedelta(days=1)).date()
    except ValueError:
        return True


def _sel_where(line: str) -> str:
    """The tray a SEL record names ('tray 2 (81:00.0-88:00.0)'), else 'host'."""
    m = SEL_UBB_RE.search(line)
    return f"tray {int(m.group(1)) + 1} ({tray_bdfs(int(m.group(1)) + 1)})" if m else "host"


def sel_lines(dry_run: bool) -> list[str] | None:
    """Every SEL record, stripped; None when the read cannot run."""
    out, _ = _read(["ipmitool", "sel", "elist"], dry_run)
    return None if out is None else [ln.strip() for ln in out.splitlines()]


def capture_events(
    phase: Phase, dry_run: bool, logs_dir: Path, since: datetime, sel_before: list[str] | None = None
) -> None:
    """Add ``bmc_sel_events`` and ``kernel_events``: SKIP when the read cannot run, WARN on lines of note, else PASS.
    SEL records are named by tray; those in *sel_before* (the SEL as the run began) are not the run's, and without it the
    record's date decides. Kernel lines name their chips by BDF and tray; a machine check names none, so it reads 'host'.
    """
    reads = (
        ("bmc_sel_events", ["ipmitool", "sel", "elist"], SEL_EVENT_RE, "sel.log"),
        (
            "kernel_events",
            ["journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", f"@{int(since.timestamp())}"],
            KERNEL_EVENT_RE,
            "kernel_events.log",
        ),
    )
    old = set(sel_before or ())
    for name, cmd, pattern, log_name in reads:
        t0 = time.time()
        out, why_not = _read(cmd, dry_run)
        if out is None:
            phase.add(Check(name=name, status=SKIP, details=why_not, ip="other"))
            continue
        log_path = logs_dir / log_name
        if not write_command_log(log_path, shlex.join(cmd), 0, time.time() - t0, out, ""):
            log_path = "(log not written)"
        lines = [
            ln.strip()
            for ln in out.splitlines()
            if pattern.search(ln)
            and (
                name != "bmc_sel_events" or (ln.strip() not in old if sel_before is not None else _sel_since(ln, since))
            )
        ]
        if name == "bmc_sel_events":
            lines = [f"{_sel_where(ln)}: {ln}" for ln in lines]
        details = f"{len(lines)} line(s) of note; full output in {log_path}"
        if lines:
            details = f"{lines[-1][:160]} ({details})"
        phase.add(
            Check(
                name=name,
                status=WARN if lines else PASS,
                details=details,
                data={"lines": lines[-40:], "log": str(log_path)},
                ip="other",
                parts=name_chips(lines),
            )
        )


def check_psu_ac(phase: Phase, before: list[str] | None, after: list[str] | None) -> None:
    """PSU_AC_LOST from the SEL power records read at the run's start and end: WARN on AC-lost records added during the
    run (the feed's fault, not the unit's), PASS on none, SKIP when either read could not run."""
    if before is None or after is None:
        phase.add(Check(name=PSU_AC_LOST, status=SKIP, details="no SEL read", ip="other"))
        return
    lost = [ln for ln in after if AC_LOST_RE.search(ln) and ln not in set(before)]
    details = f"{len(lost)} PSU AC-lost record(s) added to the SEL during the run" + (
        f": {lost[-1][:160]}" if lost else ""
    )
    cause = "POWER" if lost else ""
    phase.add(Check(name=PSU_AC_LOST, status=WARN if lost else PASS, details=details, ip="other", cause=cause))


def _sel_when(line: str) -> datetime | None:
    """The SEL record's own date and time (BMC clock, naive), else None."""
    m = SEL_WHEN_RE.match(line)
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%m/%d/%Y %H:%M:%S")
    except ValueError:
        return None


def bmc_clock_offset(dry_run: bool, now: datetime | None = None) -> float | None:
    """BMC clock minus the host's UTC clock in seconds (`ipmitool sel time get`), None when it cannot be read."""
    out, _ = _read(["ipmitool", "sel", "time", "get"], dry_run)
    when = None if out is None else _sel_when(f"0 | {out.strip().replace(' ', ' | ', 1)} |")
    if when is None:
        return None
    now = now or datetime.now(timezone.utc)
    return (when - now.astimezone(timezone.utc).replace(tzinfo=None)).total_seconds()


def sel_thermal_new(
    lines: list[str], since: datetime, offset: float | None, sel_before: list[str] | None = None
) -> tuple[list[str], str]:
    """Thermal-trip SEL records that are the run's, and a note on how they were dated. A record in *sel_before* (the
    SEL as the run began) is not the run's. A record stamped before the run's start on the BMC's own clock (*offset*:
    BMC minus host UTC, measured) is not either. With the BMC clock unknown, only the start read decides; with neither,
    nothing is counted and the note says so, never a guess from the date."""
    old = {ln.strip() for ln in sel_before or ()}
    hot = [ln.strip() for ln in lines if THERMAL_RE.search(ln) and ln.strip() not in old]
    if offset is None:
        if sel_before is None:
            return [], "BMC clock unknown and no SEL read at the start: SEL temperature records not dated, none counted"
        return hot, "BMC clock unknown: records counted only if not in the SEL at the start"
    start = since.astimezone(timezone.utc).replace(tzinfo=None) + timedelta(seconds=offset - BMC_CLOCK_SLACK_S)
    hot = [ln for ln in hot if (_sel_when(ln) or start) >= start]
    note = ""
    if abs(offset) > 300:
        h, m = divmod(int(abs(offset)) // 60, 60)
        note = f"BMC clock {'ahead of' if offset > 0 else 'behind'} the host by {h}h{m:02d}m: SEL times are the BMC's"
    return hot, note


def check_sel_thermal(phase: Phase, since: datetime, dry_run: bool, sel_before: list[str] | None = None) -> None:
    """SEL_THERMAL: WARN on a temperature record over its limit dated since the run began (the sensor's part named),
    PASS on none, SKIP when the SEL cannot be read. Dating per sel_thermal_new."""
    out, why_not = _read(["ipmitool", "sel", "elist"], dry_run)
    if out is None:
        phase.add(Check(name=SEL_THERMAL, status=SKIP, details=why_not, ip="thermal"))
        return
    hot, note = sel_thermal_new(out.splitlines(), since, bmc_clock_offset(dry_run), sel_before)
    parts = sorted({p for ln in hot for s, p in THERMAL_PARTS.items() if s.lower() in ln.lower()})
    details = f"{len(hot)} SEL temperature trip(s) since the run began" + (
        f" ({', '.join(parts) or 'part not named'}): {hot[-1][:160]}" if hot else ""
    )
    if note:
        details += f" ({note})"
    phase.add(
        Check(
            name=SEL_THERMAL,
            status=WARN if hot else PASS,
            details=details,
            ip="thermal",
        )
    )


# PMBus registers: name -> (code, bytes). The two peaks clear when read.
_R = """STATUS_WORD 79 2 STATUS_VOUT 7A 1 STATUS_IOUT 7B 1 STATUS_INPUT 7C 1 STATUS_TEMPERATURE 7D 1 STATUS_CML 7E 1
STATUS_MFR_SPECIFIC 80 1 READ_VIN 88 2 READ_VOUT 8B 2 READ_IOUT 8C 2 READ_PIN 97 2 FAULT_RECORD FA 2
FAULT_RECORD_LAST FB 2 IOUT_OC_FAULT_LIMIT 46 2 IOUT_OC_WARN_LIMIT 4A 2 VIN_OV_FAULT_LIMIT 55 2 VIN_OV_WARN_LIMIT 57 2
VIN_UV_WARN_LIMIT 58 2 VIN_UV_FAULT_LIMIT 59 2 READ_IOUT_PEAK A6 2 READ_TEMP_PEAK AF 2""".split()
REG = {n: (int(c, 16), int(b)) for n, c, b in zip(_R[::3], _R[1::3], _R[2::3])}
VIN_LIMITS = ("VIN_OV_FAULT_LIMIT", "VIN_OV_WARN_LIMIT", "VIN_UV_WARN_LIMIT", "VIN_UV_FAULT_LIMIT")

CML = 0x02  # STATUS_WORD's communication-fault bit: not power

# BMC sensor number -> scale: Power_UBB0-3 (trays 1-4), an HSC power sensor, Power_PSU0-3 (W); inlet and outlet air (C).
SENSORS = dict(zip((0x35, 0x36, 0x37, 0x38, 0x60), (10, 10, 10, 10, 2)))
SENSORS |= dict(zip((0x31, 0x32, 0x33, 0x34, 0x1E, 0x1F, 0x3E), (20, 20, 20, 20, 1, 1, 1)))


def tray_bdfs(tray: int) -> str:  # '81:00.0-88:00.0': the tray's chips
    return f"{expected_bdf(tray, 1)[5:]}-{expected_bdf(tray, 8)[5:]}"


class Bmc(sensors.Bmc):
    """The in-band BMC route: ipmitool as root, else ``sudo -n ipmitool`` when ``sudo -n -l`` lists the exact read.
    ``why`` says why there is no route (``cmd`` is then empty)."""

    def __init__(self, ipmitool: str | None = None, lock: str | None = None):
        self.lock = lock or os.environ.get("HSC_I2C_LOCK") or f"/tmp/tray-bmc-{os.getuid()}.lock"  # as sensors.Bmc
        self.cmd, self.why = [], ""
        self.failed = ""  # why the last raw call failed: 'ipmitool rc N' (124: it timed out), or the OSError class
        if ipmitool:
            self.cmd = shlex.split(ipmitool)
            self.why = "" if shutil.which(self.cmd[0]) else f"{self.cmd[0]} not found"
        elif not shutil.which("ipmitool"):
            self.why = "ipmitool not found"
        else:
            self.cmd = (root_cmd(["ipmitool", "raw", "0x06", "0x52", "0x11", "0x40", "0x02", "0x79"])[0] or [])[:-7]
            self.why = "" if self.cmd else "no root, and sudo -n -l does not list ipmitool raw 0x06 0x52"
        if self.why:
            self.cmd = []

    def listed(self, *args: str) -> bool:
        """Whether this exact ipmitool command may run: under sudo only when ``sudo -n -l`` lists it."""
        return self.cmd[:1] != ["sudo"] or root_cmd(["ipmitool", *args])[0] is not None

    def locked(self, **kw):
        """sensors.Bmc's I2C lock, but a holder past LOCK_WAIT_S does not end the route: the read goes on unlocked."""
        return super().locked(fatal=False, **kw)

    def raw(self, *args: int, lock: bool = True) -> list[int] | None:
        """One ``ipmitool raw`` call; the bytes it returned, None when it failed or there is no route."""
        self.failed = "no route"
        if not self.cmd:
            return None
        try:
            with self.locked() if lock else nullcontext():
                cp = subprocess.run(
                    [*self.cmd, "raw", *raw_argv(*args)],
                    capture_output=True,
                    text=True,
                    timeout=READ_TIMEOUT_S,
                )
            self.failed = f"ipmitool rc {cp.returncode}"
            if cp.returncode:
                return None
            self.failed = f"not hex: {cp.stdout.strip()[:16]}"
            b = [int(x, 16) for x in cp.stdout.split()]
            self.failed = ""
            return b
        except subprocess.TimeoutExpired:
            self.failed = "ipmitool rc 124"
        except OSError as e:
            self.failed = type(e).__name__
        except ValueError:
            pass
        return None

    def hsc(self, tray: int, addr: int, name: str) -> int | None:
        return self.read(HSC_BUS[tray], addr, REG[name])

    def sensor(self, num: int) -> str:
        """One BMC sensor scaled, 'NA' when the BMC marks it unavailable, 'ERR' when it did not answer."""
        b = self.raw(0x04, 0x2D, num)
        return "ERR" if not b or len(b) < 2 else "NA" if b[1] & 0x20 else str(b[0] * SENSORS[num])

    def cpld(self, tray: int, reg: int) -> int | None:  # 0x19 VR power-good, 0x1E chip alive, 0x2D thermal trip
        return self.read(HSC_BUS[tray], TRAY_CPLD, (reg, 1))


def read_regs(bmc: Bmc, names, trays=HSC_BUS) -> dict[tuple[int, int], dict[str, int | None]]:
    """The named registers of every HSC of *trays*; an HSC that does not answer the first is not read further (each
    miss costs a timeout); STATUS_INPUT, which holds the VIN_UV latches, is asked a second time when it
    fails (not by timeout) after STATUS_WORD answered. Under sudo a VIN limit is read only where its exact command is listed.
    """
    out = {}
    for t in trays:
        for a in HSC_ADDRS:
            r = out[(t, a)] = {}
            for n in names:
                code, nb = REG[n]
                cmd = ("raw", *raw_argv(6, 0x52, HSC_BUS[t], a, nb, code))
                listed = n not in VIN_LIMITS or bmc.listed(*cmd)
                ask = listed and (n == names[0] or r[names[0]] is not None)
                r[n] = bmc.hsc(t, a, n) if ask else None
                if (
                    ask
                    and r[n] is None
                    and n == "STATUS_INPUT"
                    and bmc.failed != "ipmitool rc 124"
                    and bmc.listed(*cmd)
                ):
                    r[n] = bmc.hsc(t, a, n)  # not after a timeout (READ_TIMEOUT_S each) or a read sudo does not list
    return out


def vin_limit(name: str, raw: int | None) -> str:
    """A VIN limit: bits 6:0 x 125 mV; a UV fault limit of 0 turns UV fault reporting off."""
    if raw is None:
        return "not read"
    return (
        "0 V (UV fault reporting disabled)"
        if name == "VIN_UV_FAULT_LIMIT" and raw % 128 == 0
        else f"{(raw % 128) * 0.125:.2f} V"
    )


EVENTS = ("stage-start", "before", "after", "stage-end", "reset", "run")
VIN_MIN_V = 11.0  # a loaded VIN under this: WARN
FEED_VIN_MIN_V = 11.15  # bus-bar stage: VIN floor of the marginal 12 V feed WARN
SAG_MOHM, SAG_INFO_MOHM = 13.0, 11.0  # 12 V sag (idle VIN - VIN) / IOUT: WARN over, said over
SAG_MIN_A, IDLE_MAX_A = 40, 30  # sag samples at or above; idle VIN from samples at or below
FEED_GAP_V = 0.25  # a feed's loaded VIN median this far under the other feeds' median: the weakest feed, WARN
PEAK_PCT = 20  # a feed's peak this far over the median of the others: WARN
OC_LIMIT_A = (50, 1000)  # a plausible IOUT_OC limit; outside: not read
POWER_S = 2  # power poll period
CORE_CHECKS = ("part_l1_read", "part_math_same")  # short checks of every core, no planned load to reach
LOAD_LOW, LOAD_SKIP_S, LOAD_MIN_N = (
    0.80,
    5,
    3,
)  # a tray under this share of its chips' own limits: LOW; ramp seconds left out; samples a chip needs
AER_S = 60  # corrected AER rate poll period
RESET_MASK_S = 40  # VR power-good falls this near a reset are the reset's
COLLAPSE_W, HOLD_W = 50, 600  # one tray at or under COLLAPSE_W while every other holds HOLD_W: its 12 V collapsed
PCI = Path("/sys/bus/pci/devices")
ALL_BDFS = [expected_bdf(t, a) for t in HSC_BUS for a in range(1, 9)]


def add_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("hardware captures")
    g.add_argument(
        "--hsc-clear", action="store_true", help="CLEAR_FAULTS once per HSC per run (none when any reads OFF)"
    )
    g.add_argument(
        "--i2c-lock", help="lock file for in-band BMC I2C (default $HSC_I2C_LOCK, else /tmp/tray-bmc-<uid>.lock)"
    )
    g.add_argument("--ipmitool", help="the ipmitool command as is (default ipmitool, or sudo -n ipmitool)")
    g.add_argument(
        "--hang-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="take a hung chip off PCIe after saving its state (default on; needs root, else a WARN line and the chip stays)",
    )
    g.add_argument(
        "--cpld-dump",
        default=os.environ.get(CPLD_DUMP_ENV, ""),
        help=f"a CPLD dump script to run once per drop event (default ${CPLD_DUMP_ENV}; none: 'not installed', a no-op)",
    )


def _where(k: str) -> str:  # k: "<tray>:<addr>"
    return f"tray {k[0]} ({tray_bdfs(int(k[0]))}) HSC {k[2:]}"


def _hx(x) -> str:
    return "not read" if x is None else f"{x:#04x}"


def _hhmm(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def _regs(bmc: Bmc, names, trays=HSC_BUS) -> dict[str, dict]:
    return {f"{t}:{a:#04x}": v for (t, a), v in read_regs(bmc, names, trays).items()} if bmc.cmd else {}


def _unread(r: dict) -> list[str]:  # the latch registers an HSC did not answer
    return [n for n in ("STATUS_WORD", "STATUS_INPUT") if r.get(n) is None]


def _latch_say(r: dict) -> str:
    u = _unread(r)
    return " ".join(x for x in ("+".join(sorted(_bits(r))), "+".join(u) + " not read" if u else "") if x) or "none"


def _bits(r: dict) -> set[str]:
    return set(sensors.Hsc(r.get("STATUS_WORD") or 0, r.get("STATUS_INPUT") or 0).flags)


def chips() -> list[str]:
    return [f.bdf for f in read_pcie_functions(PCI.parents[2])]


def hung(bdf: str) -> bool:  # config space reads all ones: an MMIO read of the chip would stall the CPU
    try:
        return (PCI / bdf / "config").read_bytes()[:4] == b"\xff" * 4
    except OSError:
        return False


def answers(bdf: str) -> bool:  # on PCIe and config space reads a real value: a chip that was only mid-reset
    try:
        return (PCI / bdf / "config").read_bytes()[:4] != b"\xff" * 4
    except OSError:
        return False


def _tray(bdf: str) -> int | None:
    return (parse_bdf_physical(bdf) or (None,))[0]


def _lines(path) -> list[str]:
    try:
        return Path(path).read_text().splitlines() if path else []
    except OSError:
        return []


def _alive(pid: int, group: bool = False) -> bool:  # a process group: alive also when not ours to signal
    with suppress(ChildProcessError):
        if not group and os.waitpid(pid, os.WNOHANG)[0]:
            return False
    try:
        (os.killpg if group else os.kill)(pid, 0)
    except PermissionError:
        return group
    except OSError:
        return False
    return True


HANG_CONFIRM_S = 5
CPLD_DUMP_MAX = 4
CPLD_DUMP_ENV = "HC_CPLD_DUMP"  # the dump script a caller provides, when --cpld-dump is not given
CPLD_DUMP_ACTIONS = ("DIAG", "PSU")  # the script's read actions; it is given one at a time


def _save_cmd(path: Path, argv: list[str], what: str, timeout_s: float = 60) -> str:
    try:
        rc, out, err, _ = run_with_timeout(argv, timeout_s)
    except OSError as e:
        return f"{what} not saved: {e}"
    path.write_text(out + err)
    return f"{what} saved: {path}" + (f" (rc {rc})" if rc else "")


def _plaus(x) -> float | None:
    return float(x) if x is not None and OC_LIMIT_A[0] <= x <= OC_LIMIT_A[1] else None


def _run_start(bmc: Bmc, st: dict, args) -> list[str]:
    st["run"] = {"t": time.time()}
    names = ("STATUS_WORD", "STATUS_INPUT", "FAULT_RECORD", "FAULT_RECORD_LAST", "STATUS_IOUT", "READ_VOUT")
    if bmc.cmd:
        limits = ("IOUT_OC_FAULT_LIMIT", "IOUT_OC_WARN_LIMIT", *VIN_LIMITS, "READ_IOUT_PEAK")
        regs = st["run"]["regs"] = _regs(bmc, (*names, *limits))
    if not bmc.cmd or all(r["STATUS_WORD"] is None for r in regs.values()):
        why = f"{bmc.why or 'no HSC answered'}; tray 12 V under-voltage latches and min VIN not judged"
        log(f"HSC check not run: {why}")
        st["unread"] = list(st["run"].get("regs", {}))  # said once, for the host: not again per HSC at each stage end
        return [f"HSC INCOMPLETE host: no HSC read: {why}"] if bmc.cmd else []
    pre, inc = [], []
    st["unread"] = []
    for k, r in regs.items():
        sw, si = r["STATUS_WORD"], r["STATUS_INPUT"]
        log(f"HSC run start {_where(k)}: " + ", ".join(f"{n} {_hx(r[n])}" for n in names))
        log(f"HSC VIN limits {_where(k)}: " + ", ".join(f"{n} {vin_limit(n, r[n])}" for n in VIN_LIMITS))
        if b := _bits(r):
            pre.append(f"{_where(k)}: {'+'.join(sorted(b))} (STATUS_WORD {_hx(sw)}, STATUS_INPUT {_hx(si)})")
        if (sw or 0) & CML:
            pre.append(f"{_where(k)}: comm fault (CML), not power")
        if u := _unread(r):
            st["unread"].append(k)
            inc.append(_incomplete(k, u, "at the run start", sw))
        p, w = r["READ_IOUT_PEAK"], _plaus(r["IOUT_OC_WARN_LIMIT"])
        if p is not None and w and p * IOUT_LSB >= w:
            pre.append(f"{_where(k)}: IOUT peak {p * IOUT_LSB:.1f} A at or above its own IOUT_OC_WARN_LIMIT {w:.0f} A")
    out = [f"HSC WARN host: {'; '.join(pre)}; latched before the run: pre-existing, not from this run"] if pre else []
    out += inc
    if not args.hsc_clear:
        return out
    if off := [_where(k) for k, r in regs.items() if (r["STATUS_WORD"] or 0) & 0x40]:
        log(f"HSC latch clear skipped: HSC OFF ({', '.join(off)}); no CLEAR_FAULTS sent to any HSC this run")
        return out
    sent = [k for k, r in regs.items() if r["STATUS_WORD"] is not None and bmc.clear_faults(int(k[0]), int(k[2:], 16))]
    st["run"]["cleared"] = after = _regs(bmc, ("STATUS_WORD", "STATUS_INPUT"))
    left = [f"{k} {'+'.join(sorted(b))}" for k, r in after.items() if (b := _bits(r))]
    left += [f"{k} {'+'.join(u)} not read" for k, r in after.items() if (u := _unread(r))]
    log(f"HSC latch: CLEAR_FAULTS sent once to {len(sent)} HSC(s); after it: {', '.join(left) or 'all clear'}")
    return out


def _incomplete(k: str, unread: list[str], when: str, sw) -> str:
    cml = ", comm fault (CML) set" if (sw or 0) & CML else ""
    return (
        f"HSC INCOMPLETE {_where(k)}: {' and '.join(unread)} not read {when}{cml}; its VIN_UV latch state is unknown, "
        "so this tray's 12 V feed was not judged"
    )


def _vin_rows(d: Path, t0: float) -> dict[str, list[tuple[float, float | None]]]:
    """The poller's samples since t0 per HSC: (VIN V, IOUT A or None), in range only (6-15 V, IOUT up to 250 A)."""
    out: dict[str, list] = {}
    for f in (ln.split("\t") for ln in _lines(d / "vin.tsv")):
        if len(f) != 5 or float(f[0]) < t0 or not f[3].isdigit():
            continue
        v, i = int(f[3]) * VIN_LSB, int(f[4]) * IOUT_LSB if f[4].isdigit() else None
        if 6 <= v <= 15 and (i is None or i <= 250):
            out.setdefault(f"{f[1]}:{f[2]}", []).append((v, i))
    return out


def _peak_lines(step: str, peaks: dict, pk: dict, lims: dict) -> list[str]:
    """The stage's per-feed IOUT peak (A6h) and TEMP peak (AFh) always, and each feed's peak against its warn (4Ah) and trip (46h) limits."""
    if not peaks:  # no stage-start: no stage peak to report
        return []
    tok = lambda k: f"t{k.replace(':', '/')}"  # noqa: E731
    cur = " ".join(f"{tok(k)} {pk[k]:.1f}" if k in pk else f"{tok(k)} not read" for k in peaks)
    tmp = " ".join(
        f"{tok(k)} {r['READ_TEMP_PEAK']}" if r.get("READ_TEMP_PEAK") is not None else f"{tok(k)} not read"
        for k, r in peaks.items()
    )
    out = [f"HSC peak after {step}: IOUT peak A (A6h) {cur}; TEMP peak C (AFh) {tmp}"]
    rows = []
    for k, p in pk.items():
        w, f = (_plaus(lims.get(k, {}).get(n)) for n in ("IOUT_OC_WARN_LIMIT", "IOUT_OC_FAULT_LIMIT"))
        rows.append(
            f"{tok(k)} {p:.1f} of warn {f'{w:.0f}' if w else 'not read'} / trip {f'{f:.1f}' if f else 'not read'}"
            + (f" ({p / f * 100:.0f}% of trip)" if f else "")
        )
    if rows:
        out.append(f"HSC peak vs limits after {step}, A (A6h of 4Ah warn / 46h trip): " + "; ".join(rows))
    return out


def _judge(step: str, before: dict, after: dict, peaks: dict, samples: dict, st: dict, args, pset: dict) -> list[str]:
    out, info, named, sag, fails, loaded, refs = [], [], set(st.setdefault("named", [])), {}, {}, {}, {}
    rec: dict = {"step": step, "trips": {}, "read": [], "unread": {}}  # what the tray_power phase judges from
    feed = step == "busbar"  # the bus-bar stage judges its feeds
    lims = st["run"].get("regs", {})
    for k, a in after.items():
        b = before.get(k) or {}
        sw0, si0, sw1, si1 = b.get("STATUS_WORD"), b.get("STATUS_INPUT"), a["STATUS_WORD"], a["STATUS_INPUT"]
        s = samples.get(k, [])
        if u := _unread(a):
            rec["unread"][k] = " and ".join(u) + (" (comm fault CML set)" if (sw1 or 0) & CML else "")
            if k not in st.setdefault("unread", []):
                st["unread"].append(k)
                out.append(_incomplete(k, u, f"at the end of {step}", sw1))
        else:
            rec["read"].append(k)
        vins = [x * VIN_LSB for x in (b.get("READ_VIN"), a["READ_VIN"]) if x and 6 <= x * VIN_LSB <= 15]
        vins = [v for v, _ in s] + vins
        uv = [n for bit, n in INPUT_BITS.items() if None not in (si0, si1) and si1 & bit and not si0 & bit]
        wd = [n for bit, n in WORD_BITS.items() if None not in (sw0, sw1) and sw1 & bit and not sw0 & bit]
        uv, wd = [n for n in uv if f"{k}:{n}" not in named], [n for n in wd if f"{k}:{n}" not in named]
        if (si0 or 0) & 0x30:
            info.append(
                f"HSC {_where(k)} latched before load: a new dip on this tray cannot be seen until a power cycle clears it"
            )
        regs = ""
        if None not in (sw0, si0, sw1, si1):
            regs = f"STATUS_INPUT {si0:#04x} -> {si1:#04x}, STATUS_WORD {sw0:#06x} -> {sw1:#06x}"
        why = [f"{'+'.join(uv)} latched during {step} (clear before; {regs})"] if uv else []
        if "VIN_UV_WARN" in uv:
            lim = vin_limit("VIN_UV_WARN_LIMIT", lims.get(k, {}).get("VIN_UV_WARN_LIMIT"))
            pmin = f"poll min {min(v for v, _ in s):.2f} V over {len(s)} sample(s)" if s else "no poll sample"
            why.append(f"VIN fell below the UV warn limit {lim} (58h) at least once, depth unknown ({pmin})")
        if wd:
            why.append(f"{'+'.join(wd)} set during {step} ({regs})")
        if uv or wd:
            rec["trips"][k] = {"flags": uv + wd}
        if why:
            parts = "; per-part reads: " + ", then ".join(pset[k]) if pset.get(k) else ""
            out.append(fails.setdefault(k, f"HSC FAIL {_where(k)}: {'; '.join(why)}{parts}"))
            named |= {f"{k}:{n}" for n in uv + wd}
        idle = [v for v, i in s if i is not None and 2 < i <= IDLE_MAX_A]
        ref = None if b.get("READ_VIN") is None else b["READ_VIN"] * VIN_LSB
        ref = refs[k] = statistics.median(idle) if len(idle) >= 3 else ref
        iv = "idle VIN not read" if ref is None else f"idle VIN {ref:.2f} V"
        if not why and vins and min(vins) < (FEED_VIN_MIN_V if feed else VIN_MIN_V):
            what = f"min VIN {min(vins):.2f} V during {step}, below {VIN_MIN_V} V"
            if feed:  # the bus-bar stage's floor is the marginal 12 V feed line
                what = f"marginal 12 V feed: min VIN {min(vins):.2f} V, below {FEED_VIN_MIN_V:.2f} V ({iv}; bus-bar load) during {step}"
            out.append(f"HSC WARN {_where(k)}: {what} ({len(s)} sample(s)); WARN only, not a finding")
        load = [v for v, i in s if i is not None and i >= SAG_MIN_A]
        if load and ref is not None and not ((sw0 or 0) | (sw1 or 0)) & 0x40:  # an HSC that read OFF gives no number
            loaded[k] = statistics.median(load)
        if rs := [((ref - v) / i * 1000, v, i) for v, i in s if ref is not None and i is not None and i >= SAG_MIN_A]:
            r, v, i = max(rs)
            sag[k] = r
            line = f"{_where(k)}: 12 V sag {r:.1f} mOhm during {step} (VIN {v:.2f} V at IOUT {i:.1f} A, idle VIN {ref:.2f} V)"
            if r > SAG_MOHM:
                out.append(f"HSC WARN {line}, over {SAG_MOHM} mOhm; WARN only, not a finding")
            elif r > SAG_INFO_MOHM:
                info.append(f"HSC sag information {line}, over {SAG_INFO_MOHM} mOhm: information only, not a warn")
    pk = {k: r["READ_IOUT_PEAK"] * IOUT_LSB for k, r in peaks.items() if r.get("READ_IOUT_PEAK") is not None}
    st["peak_lines"] = _peak_lines(step, peaks, pk, lims)  # not findings: _stage_end files them in captures/peaks.live
    info += st["peak_lines"]
    for k, p in pk.items():
        w, f = (_plaus(lims.get(k, {}).get(n)) for n in ("IOUT_OC_WARN_LIMIT", "IOUT_OC_FAULT_LIMIT"))
        if w and p >= w:
            trip = f"trip IOUT_OC_FAULT_LIMIT {f:.1f} A (46h), " if f else "IOUT_OC_FAULT_LIMIT (46h) not read"
            if f and p > f:
                trip += f"the peak is {p - f:.1f} A over it"
            elif f and p == f:
                trip += "the peak is at its trip limit"
            elif f:
                trip += f"margin to the trip {f - p:.1f} A"
            head = f"HSC WARN {_where(k)}: IOUT peak {p:.1f} A during {step}, at or above its own IOUT_OC_WARN_LIMIT {w:.0f} A (4Ah)"
            if feed:
                iv = "not read" if refs.get(k) is None else f"{refs[k]:.2f} V"
                out.append(f"{head}, marginal 12 V feed, {trip}, idle VIN {iv}; WARN only, not a finding")
            else:
                out.append(f"{head}, {trip}; WARN only, not a tray verdict")
        others = [x for j, x in pk.items() if j != k]
        if len(others) >= 3 and (m := statistics.median(others)) > 0 and p > m * (1 + PEAK_PCT / 100):
            out.append(
                f"HSC WARN {_where(k)}: IOUT peak {p:.1f} A during {step}, {(p / m - 1) * 100:.0f}% above the median {m:.1f} A of the other {len(others)} feeds; WARN only, not a finding"
            )
    gaps = {
        k: statistics.median([x for j, x in loaded.items() if j != k]) - v for k, v in loaded.items() if len(loaded) > 1
    }
    if gaps and gaps[(k := max(gaps, key=gaps.get))] >= FEED_GAP_V - 1e-9:
        out.append(
            f"HSC WARN {_where(k)}: weakest feed during {step}: VIN median {loaded[k]:.2f} V at IOUT >= {SAG_MIN_A} A, {gaps[k]:.2f} V under {loaded[k] + gaps[k]:.2f} V, the median of the other {len(loaded) - 1} feed(s) (WARN at >= {FEED_GAP_V:.2f} V); WARN only, not a finding"
        )
    if sag:
        info.append(
            f"HSC sag after {step}: R max mOhm at IOUT >= {SAG_MIN_A} A "
            + " ".join(f"t{k.replace(':', '/')} {r:.1f}" for k, r in sag.items())
            + f" (WARN over {SAG_MOHM:.1f}, information over {SAG_INFO_MOHM:.1f})"
        )
    st["named"] = sorted(named)
    st["hsc_now"] = rec
    st["trip_trays"] = sorted({int(k[0]) for k in fails})
    uvl = [k for k, a in after.items() if (a["STATUS_INPUT"] or 0) & 0x30]
    judged = "UV latched: " + (", ".join(uvl) or "none")
    if unr := {k: _unread(a) for k, a in after.items() if _unread(a)}:
        judged += "; not read, UV not judged there: " + ", ".join(f"{k} {'+'.join(u)}" for k, u in unr.items())
    vmin = ", ".join(f"{k} {min(v for v, _ in s):.2f}" for k, s in samples.items() if s)
    sags = ", ".join(f"{k} {r:.1f}" for k, r in sag.items()) or "none"
    info.append(f"HSC after {step}: {judged}; poll min VIN V {vmin or 'none'}; sag R max mOhm {sags}")
    ranked = sorted(sag.values(), reverse=True)
    for t in HSC_BUS:
        per = [[i for _, i in samples.get(f"{t}:{a:#04x}", []) if i is not None] for a in HSC_ADDRS]
        if tot := sorted(sum(x) for x in zip(*per)):  # the tray's HSCs summed per poll round
            info.append(
                f"HSC load tray {t} ({tray_bdfs(t)}) during {step}: IOUT mean {statistics.mean(tot):.1f} A, p90 {tot[int(0.9 * (len(tot) - 1))]:.1f} A ({len(tot)} poll(s))"
            )
    power: dict[str, list[str]] = {}  # the tray power line: a tray whose HSC turned off
    for k, ln in ((k, ln) for k, ln in fails.items() if "OFF" in ln.split(": ", 1)[1]):
        bits = " + ".join(sorted({"OFF", *(n for n in (*INPUT_BITS.values(), "IOUT_OC_FAULT") if n in ln)}))
        n = ranked.index(sag[k]) + 1 if k in sag else 0
        rank = f", sag {sag[k]:.1f} mOhm {'top' if n == 1 else f'rank {n}'} of {len(ranked)}" if n else ""
        power.setdefault(k[0], []).append(f"HSC {k[2:]} {bits}{rank}")
    for t, items in power.items():
        st.setdefault("tray_power", {})[t] = "; ".join(items)
        info.append(f"HSC power tray {t}: {'; '.join(items)}")
    for ln in info:
        log(ln)
    return out


def _dump_tray(bmc: Bmc, d: Path, t: int, what: str) -> str:
    """The tray's HSC and CPLD power state (alive, thermal trip, VR power-good) before a reset clears it, to a file."""
    f = d / f"drop_{time.strftime('%Y%m%dT%H%M%S')}_tray{t}.txt"
    if not bmc.cmd:
        return f"tray {t} ({tray_bdfs(t)}) power state not read: {bmc.why}"
    regs = _regs(bmc, [n for n in REG if "PEAK" not in n and "OC_" not in n and n != "READ_PIN"], trays=(t,))
    cp = {n: bmc.cpld(t, r) for n, r in (("alive", 0x1E), ("therm_trip", 0x2D), ("vr_pg", 0x19))}
    head = f"tray {t} ({tray_bdfs(t)}) power state at {what}"
    lines = [f"{head}, read only", *(f"cpld {n} {_hx(v)}" for n, v in cp.items())]
    lines += [f"hsc {k[2:]} {n} {'not read' if v is None else hex(v)}" for k, r in regs.items() for n, v in r.items()]
    f.write_text("\n".join(lines) + "\n")
    hs = "; ".join(
        f"HSC {k[2:]} not read"
        if r["STATUS_WORD"] is None
        else f"HSC {k[2:]} STATUS_WORD {r['STATUS_WORD']:#06x} VIN {(r['READ_VIN'] or 0) * VIN_LSB:.2f} V IOUT {(r['READ_IOUT'] or 0) * IOUT_LSB:.1f} A"
        for k, r in regs.items()
    )
    cpld = " ".join(f"{n} {'-' if v is None else f'{v:#04x}'}" for n, v in cp.items())
    return f"{head}: CPLD {cpld}; {hs} (dump {f})"


def _cpld_dump(bmc: Bmc, st: dict, d: Path, trays: list[int], args, trip: bool = False) -> str:
    """The --cpld-dump script, once per drop event (at most CPLD_DUMP_MAX a run), under the I2C lock, with a BMC sensor
    snapshot beside it. A drop event is a tray newly missing: one still missing from an earlier stage is not new, one that
    came back and drops again is. A *trip* (new HSC bits) is its own event. The script selects CPLD pages; each tray
    CPLD's page index 0x50 is written back after it. The poller is stopped for the dump, so no read races the script."""
    if not args.cpld_dump:
        return f"CPLD dump: not installed (no --cpld-dump, no ${CPLD_DUMP_ENV})"
    tool = Path(args.cpld_dump)
    if not tool.is_file():
        return f"CPLD dump: not installed ({tool} missing)"
    missing = {_tray(b) for b in ALL_BDFS if b not in set(chips())}
    st["cpld_open"] = open_ = [t for t in st.get("cpld_open", []) if t in missing]  # dumped, and still missing
    if not (new := trays if trip else [t for t in trays if t not in open_]) or st.get("cpld_n", 0) >= CPLD_DUMP_MAX:
        return f"CPLD dump of tray(s) {trays}: not run (same event, or {CPLD_DUMP_MAX} dumps this run)"
    runs = {m: root_cmd(["timeout", "-s", "KILL", "90", "bash", str(tool), m])[0] for m in CPLD_DUMP_ACTIONS}
    if not bmc.cmd:
        return f"CPLD dump not run: {bmc.why}"
    if None in runs.values():
        return f"CPLD dump not run: no root, and sudo -n -l does not list 'timeout -s KILL 90 bash {tool} DIAG|PSU'"
    ts, out = time.strftime("%Y%m%dT%H%M%S"), d / "cpld"
    out.mkdir(exist_ok=True)
    snap = (
        _save_cmd(out / f"{ts}_sensors.txt", [*bmc.cmd, "sensor"], "BMC sensor snapshot")
        if bmc.listed("sensor")
        else "BMC sensor snapshot not saved: no root, and sudo -n -l does not list ipmitool sensor"
    )
    polling = "poll_pid" in st
    _poll_stop(st, d)
    try:
        with bmc.locked() as held:
            if not held:
                return f"CPLD dump not run: the I2C lock {bmc.lock} was not free in {LOCK_WAIT_S} s; {snap}"
            if not trip:
                st["cpld_open"] = sorted({*open_, *new})
            st["cpld_n"] = st.get("cpld_n", 0) + 1
            idx = {t: bmc.read(HSC_BUS[t], TRAY_CPLD, (0x50, 1), lock=False) for t in HSC_BUS}
            text = ""
            for m, argv in runs.items():
                try:
                    text += f"=== {m}\n" + "".join(run_with_timeout(argv, 100, cwd=d)[1:3])
                except Exception as e:  # a script that cannot start must not stop the page index going back
                    text += f"=== {m}\nnot run: {e!r}\n"
            for t, v in idx.items():
                if v is not None:
                    bmc.raw(0x06, 0x52, HSC_BUS[t], TRAY_CPLD, 0x00, 0x50, v, lock=False)
    finally:
        if polling:
            _poll_start(st, d, args, step=st.get("poll_step", ""))
    f = out / f"{ts}_tray{'+'.join(map(str, trays))}.txt"
    f.write_text(
        text
        + "".join(
            f"tray {t} CPLD index 0x50 before: {'not read' if v is None else hex(v)}, written back\n"
            for t, v in idx.items()
        )
    )
    return f"CPLD dump saved: {f}; {snap}"


def _evidence(bmc: Bmc, st: dict, d: Path, what: str, trays: list[int], args) -> None:
    """Before anything resets what it shows: each tray's power dump, the CPLD dump, the SEL and the kernel log."""
    ts = time.strftime("%Y%m%dT%H%M%S")
    lines = [_dump_tray(bmc, d, t, what) for t in trays] + ([_cpld_dump(bmc, st, d, trays, args)] if trays else [])
    if not bmc.cmd:
        lines.append(f"SEL not saved: {bmc.why}")
    elif bmc.listed("sel", "elist"):
        lines.append(_save_cmd(d / f"sel_{ts}.txt", [*bmc.cmd, "sel", "elist"], "SEL"))
    else:
        lines.append("SEL not saved: no root, and sudo -n -l does not list ipmitool sel elist")
    kern = root_cmd(["journalctl", "-k", "-b", "--no-pager"])[0]
    no_kern = "kernel log not saved: no root, and sudo -n -l does not list journalctl -k -b --no-pager"
    lines.append(_save_cmd(d / f"kern_{ts}.txt", kern, "kernel log") if kern else no_kern)
    for ln in lines:
        log(f"{what}: {ln}")


def _trip_dump(bmc: Bmc, st: dict, d: Path, step: str, trays: list[int], args) -> None:
    """The CPLD dump for trays whose HSC tripped (new status bits) during *step*, before anything recovers them."""
    if trays:
        log(
            f"HSC trip during {step}, tray(s) {', '.join(map(str, trays))}: {_cpld_dump(bmc, st, d, trays, args, True)}"
        )


def _removed(d: Path) -> set[str]:  # chips the guard took off PCIe: gone on purpose, not lost
    return set(_lines(d / "removed.txt"))


def _remove(bdf: str, d: Path, args) -> str:
    """Save the hung chip's and its upstream port's config space, then take the chip off PCIe, so nothing reads its BAR:
    an MMIO read of a hung chip stalls the CPU into a machine check. Only with --hang-guard, as root or through sudo -n tee.
    """
    if not args.hang_guard:
        return "not removed (--no-hang-guard)"
    if os.environ.get("HOLD_ACTIVE") == "1":
        return "not removed (hold mode: the chip stays reachable for debugging)"
    cmd, why = root_cmd(["tee", str(PCI / bdf / "remove")])
    if not cmd:
        return f"not removed: needs root ({why})"
    time.sleep(HANG_CONFIRM_S)  # a chip mid-reset reads all ones for a moment: only one that still does is hung
    if not hung(bdf):
        return "not removed: answers again"
    dev = (PCI / bdf).resolve()
    with suppress(OSError), open(
        d / f"hung_{bdf}.txt", "w"
    ) as f:  # the state is best effort; the access stops either way
        for name, p in (("chip", dev), ("upstream port", dev.parent)):
            with suppress(OSError):
                f.write(f"{name} {p.name} config space:\n{(p / 'config').read_bytes()[:256].hex(' ', 4)}\n")
    try:
        if cmd[0] == "sudo":
            rc, _, err, _ = run_with_timeout(cmd, 30, input="1")
            if rc:
                return f"not removed: sudo -n tee: {'timed out' if rc == 124 else err.strip() or f'rc {rc}'}"
        else:
            (PCI / bdf / "remove").write_text("1")
        with open(d / "removed.txt", "a") as f:
            f.write(bdf + "\n")
        return f"state in hung_{bdf}.txt, removed from PCIe"
    except OSError as e:
        return f"not removed: {e}"


def _guard(st: dict, d: Path, step: str, args) -> list[str]:
    """Name the hung chips the poller saw (and took off PCIe, unless --no-hang-guard) and any found now. A chip the poller
    saw mid-reset that answers again is not hung; a chip gone from PCIe (no config space) or one still all ones stays.
    A chip the guard could not take off (no root, or sysfs refused) is a WARN line, once a run, never a FAIL."""
    seen, warn = {}, []
    with suppress(ValueError):
        for ln in _lines(d / "hung.tsv"):
            t, b, *how = ln.split("\t")
            seen.setdefault(b, (float(t), how[0] if how else ""))
    for b in (st.get("stage") or {}).get("chips", []):
        if b not in seen and hung(b):
            seen[b] = (time.time(), _remove(b, d, args))
    for b, (t, how) in seen.items():
        if answers(b):
            continue
        log(
            f"hang guard: {b} (tray {_tray(b)}) config space reads ffffffff, first seen {_hhmm(t)} ({time.time() - t:.0f} s before the end of {step})"
            + (f"; {how}" if how else "")
        )
        if how.startswith("not removed:") and "answers again" not in how and b not in st.setdefault("guard_warned", []):
            st["guard_warned"].append(b)
            warn.append(
                f"WARN hang guard skipped for {b} (tray {_tray(b)}), the chip is hung and stays on PCIe: {how[13:]}"
            )
    return warn


def _drops(bmc: Bmc, st: dict, d: Path, step: str, status: str, args) -> None:
    """Chips gone since the stage started (else of the 32): each tray's evidence once; a bad step's SEL and kernel log."""
    gone = sorted(set(st["stage"]["chips"] if "stage" in st else ALL_BDFS) - set(chips()) - _removed(d))
    trays = sorted({_tray(b) for b in gone} - set(st.get("dropped", [])))
    if trays:
        st["dropped"] = sorted({*st.get("dropped", []), *trays})
        log(
            f"chips lost during {step}: {', '.join(b.split(':', 1)[1] for b in gone)} (tray {', '.join(map(str, trays))})"
        )
    if trays or status.lower() in ("hung", "hang", "fail", "drop", "lost"):
        _evidence(bmc, st, d, f"the end of {step}", trays, args)


def _hwmon(bdf: str) -> tuple[float | None, float | None]:
    out = []
    for f, scale in (("power1_input", 1e-6), ("curr1_input", 1e-3)):
        try:
            out.append(int(next((PCI / bdf / "hwmon").glob(f"hwmon*/{f}")).read_text()) * scale)
        except (OSError, StopIteration, ValueError):
            out.append(None)
    return tuple(out)


def _own_limit(bdf: str) -> float | None:
    """The chip's own power limit in W (hwmon power1_max, read only), None when it cannot be read."""
    with suppress(OSError, StopIteration, ValueError):
        return int(next((PCI / bdf / "hwmon").glob("hwmon*/power1_max")).read_text()) * 1e-6
    return None


class _AerRate:
    """Each root port's corrected AER errors a minute, the larger of sysfs and the kernel log: aer_min.tsv rows."""

    def __init__(self):
        self.ports: dict[str, list[str]] = {}
        for chip, port in sorted(chip_root_ports(PCI.parents[2]).items()):
            self.ports.setdefault(port, []).append(chip)
        self.kern = root_cmd(["dmesg"])[0] or ["dmesg"]
        self.t, self.cor, self.kt = time.time(), self.corrected(), None
        self.kernel()

    def kernel(self) -> dict[str, list[int]]:
        try:
            out = run_with_timeout(self.kern, 20)[1]
        except OSError:
            return {}
        rows = [(float(m.group(1)), m.group(2)) for m in re.finditer(r"^\[\s*(\d+\.\d+)\]\s?(.*)$", out, re.M)]
        new = aer.kernel_events(ln for t, ln in rows if self.kt is not None and t > self.kt)
        self.kt = max([t for t, _ in rows] + ([self.kt] if self.kt is not None else []), default=None)
        return new

    def corrected(self) -> dict[str, int | None]:
        counts = aer.read_aer(PCI.parents[2])
        return {p: aer.port_corrected(counts, cs, PCI / p) for p, cs in self.ports.items()}

    def sample(self, f) -> None:
        now, kern, cor = time.time(), self.kernel(), self.corrected()
        for p, cs in self.ports.items():
            c, was = cor[p], self.cor.get(p)
            k = sum(kern.get(x, [0])[0] for x in (p, *cs))
            rise = max(c - was if None not in (c, was) and c >= was else 0, k)
            per_min = rise * 60 / max(now - self.t, 60)
            f.write(f"{now:.0f}\t{p}\t{','.join(cs)}\t{rise}\t{per_min:.0f}\n")
        self.t, self.cor = now, cor


def _aer_rate(d: Path, t0: float, step: str) -> list[str]:
    """A root port whose corrected AER errors rose over RATE_PER_MIN in any minute of the stage: a weak PCIe link."""
    seen: dict[str, list] = {}
    rows = [r.split("\t") for r in _lines(d / "aer_min.tsv")]
    for ts, port, cs, rise, pm in (r for r in rows if len(r) == 5 and float(r[0]) >= t0):
        s = seen.setdefault(port, [cs, 0, 0, 0, 0])  # chips, minutes, minutes over, peak, sum
        s[1:] = [s[1] + 1, s[2] + (int(pm) > aer.RATE_PER_MIN), max(s[3], int(pm)), s[4] + int(rise)]
    return [
        f"AER WARN weak PCIe link {', '.join(f'{b[5:]} (tray {_tray(b)})' for b in cs.split(','))}: root port {port} "
        f"corrected AER peak {peak}/min (over {aer.RATE_PER_MIN}/min in {over} of {n} min, +{tot} in all) during {step}"
        for port, (cs, n, over, peak, tot) in seen.items()
        if over
    ]


def poll_hsc(bmc: sensors.Bmc, poll: sensors.Poll, stop: threading.Event, period: float = POLL_S) -> None:
    """Every ``period`` s until ``stop``, each HSC's status, VIN and IOUT into ``poll.steps[poll.step]`` (the bus-bar
    judge reads it); a gap over two periods is logged."""
    last, blocker = time.monotonic(), ""
    while not stop.is_set() and not bmc.why:
        rec = poll.steps.setdefault(poll.step, PollStep())
        for key in ((t, a) for t in HSC_BUS for a in HSC_ADDRS):
            with bmc.locked(wait=period, who="health check poll", fatal=False) as held:
                h = read_hsc(bmc, *key, lock=False) if held else None
            if not held:
                blocker = bmc.holder()
            if h is None:
                continue
            now = time.monotonic()
            if now - last > 2 * period:
                why = f"lock held by {blocker}" if blocker else "no other holder seen"
                poll.gaps.append(f"HSC poll gap {now - last:.1f} s in {poll.step} ({why})")
                log(poll.gaps[-1])
            last, blocker = now, ""
            rec.flags.setdefault(key, set()).update(h.flags)
            if h.iout is not None:
                rec.peak_a[key] = max(rec.peak_a.get(key, 0.0), h.iout)
            if h.vin is not None:
                rec.vin_min[key] = min(rec.vin_min.get(key, h.vin), h.vin)
        stop.wait(period)


def poll(d: Path, watch: int, args, step: str) -> None:
    """Until stage-end's stop file, or the caller's process group *watch* is gone: each HSC's VIN (IOUT every other
    sweep) to vin.tsv; every POWER_S the BMC power sensors and each tray's VR power-good byte to power.tsv, each chip's
    power and current to chips.tsv, a newly hung chip to hung.tsv; every AER_S the AER rate to aer_min.tsv."""
    bmc, stop, bdfs, sweep, nxt = Bmc(args.ipmitool, args.i2c_lock), d / "poll.stop", chips(), 0, 0.0
    rate, nxt_aer = _AerRate(), time.time() + AER_S
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a stop past its wait: a clean exit
    files = [open(d / f"{n}.tsv", "a") for n in ("vin", "power", "chips", "hung", "aer_min")]
    fv, fp, fc, fh, fa = files
    while not stop.exists() and _alive(watch, group=True):
        for t, a in ((t, a) for t in (HSC_BUS if bmc.cmd else ()) for a in HSC_ADDRS):
            if stop.exists():  # stage-end waits on us: a sweep (~16 s) outlasts _poll_stop's wait
                break
            v = bmc.hsc(t, a, "READ_VIN")
            i = bmc.hsc(t, a, "READ_IOUT") if v is not None and sweep % 2 == 0 else None
            if v is not None:
                fv.write(f"{time.time():.0f}\t{t}\t{a:#04x}\t{v}\t{'-' if i is None else i}\n")
        sweep += 1
        if stop.exists():
            break
        if time.time() >= nxt:
            nxt = time.time() + POWER_S
            if bmc.cmd:
                pg = ["ERR" if v is None else f"{v:02x}" for v in (bmc.cpld(t, 0x19) for t in HSC_BUS)]
                s = [bmc.sensor(n) for n in SENSORS]
                fp.write(" ".join([f"{time.time():.3f}", *s[:5], *pg, *s[5:]]) + "\n")
            for b in list(bdfs):
                if hung(b) and not (d / "resetting").exists():  # a chip mid-reset reads all ones: not a hang
                    bdfs.remove(b)
                    fh.write(f"{time.time():.0f}\t{b}\t{_remove(b, d, args)}\n")
                elif None not in (w := _hwmon(b)):
                    fc.write(f"{time.time():.0f}\t{b}\t{w[0]:.1f}\t{w[1]:.1f}\n")
            if time.time() >= nxt_aer:
                nxt_aer = time.time() + AER_S
                rate.sample(fa)
            for f in files:
                f.flush()
        time.sleep(0.05)
    rate.sample(fa)  # the stage's last minute
    for f in files:
        f.close()


def _poll_start(st: dict, d: Path, args, mode: str = "poll", step: str = "") -> None:
    (d / f"{mode}.stop").unlink(missing_ok=True)
    argv = [sys.executable, "-m", "diag.captures", mode, str(d), *([step] if mode == "poll" else [])]
    argv += ["--watch-pgid", str(os.getpgrp())]
    argv += [x for k, v in (("--ipmitool", args.ipmitool), ("--i2c-lock", args.i2c_lock)) if v for x in (k, v)]
    argv += ["--no-hang-guard"] * (not args.hang_guard)
    with open(d / f"{mode}.err", "a") as err:
        p = subprocess.Popen(
            argv, cwd=SUITE_DIR, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err
        )
    st[f"{mode}_pid"] = p.pid
    if mode == "poll":
        st["poll_step"] = step


def _poll_stop(st: dict, d: Path, mode: str = "poll") -> None:
    if not (pid := st.pop(f"{mode}_pid", None)):
        return
    (d / f"{mode}.stop").touch()
    for _ in range(150):  # one HSC read at most
        if not _alive(pid):
            return
        time.sleep(0.1)
    with suppress(OSError):
        os.kill(pid, 15)


def _power_rows(d: Path, t0: float, resets) -> list[list[str]]:
    """The power poll's rows since *t0*, away from resets."""
    rows = [r for r in map(str.split, _lines(d / "power.tsv")) if len(r) >= 10 and float(r[0]) >= t0]
    return [r for r in rows if all(abs(float(r[0]) - x) > RESET_MASK_S for x in resets)]


def vr_pg_fell(d: Path, t0: float, rows=None) -> dict[int, tuple[str, str]]:
    """Each tray whose VR power-good byte (its CPLD) read not ff on two polls in a row since *t0*, away from resets:
    the first such poll's (time, byte)."""
    if rows is None:
        resets = []
        with suppress(OSError, ValueError):
            resets = json.loads((d / "state.json").read_text()).get("resets", [])
        rows = _power_rows(d, t0, resets)
    out = {}
    for t in HSC_BUS:
        run = []
        for r in rows:
            v = r[5 + t].lower()
            run = [] if v == "ff" else run + [(r[0], v)] if len(v) == 2 else run
            if len(run) >= 2:
                out[t] = run[0]
                break
    return out


def _power_lines(d: Path, s: dict, step: str, st: dict) -> list[str]:
    """VR power-good falls (vr_pg_fell) and 12 V collapses (one tray at or under COLLAPSE_W while every other holds
    HOLD_W) during the stage, away from resets; each chip's peak power and current.
    """
    out, t0 = [], s["t0"]
    rows = _power_rows(d, t0, st.get("resets", []))
    pg = vr_pg_fell(d, t0, rows)
    for t in HSC_BUS:
        if fell := pg.get(t):
            out.append(
                f"12V FAIL tray {t} ({tray_bdfs(t)}): vr_pg {fell[1]} from {_hhmm(float(fell[0]))} during {step} (not ff on two polls in a row)"
            )
        for ts, p in ((r[0], [int(x) if x.isdigit() else None for x in r[1:5]]) for r in rows):
            if None not in p and p[t - 1] <= COLLAPSE_W and all(x >= HOLD_W for j, x in enumerate(p) if j != t - 1):
                out.append(
                    f"12V FAIL tray {t} ({tray_bdfs(t)}): Power_UBB{t - 1} {p[t - 1]} W at {_hhmm(float(ts))} while every other tray held {HOLD_W} W or more during {step}"
                )
                break
    peak: dict[str, list[float]] = {}
    with suppress(ValueError):
        for ln in _lines(d / "chips.tsv"):
            ts, b, w, a = ln.split("\t")
            if float(ts) >= t0:
                p = peak.setdefault(b, [0.0, 0.0])
                p[0], p[1] = max(p[0], float(w)), max(p[1], float(a))
    if peak:
        f = d / f"chip_peak_{step.replace(' ', '_').replace('/', '_')}.tsv"
        f.write_text("".join(f"{b}\t{_tray(b)}\t{w:.1f}\t{a:.1f}\n" for b, (w, a) in sorted(peak.items())))
        bw, ba = max(peak, key=lambda b: peak[b][0]), max(peak, key=lambda b: peak[b][1])
        log(
            f"peak per chip during {step}: {peak[bw][0]:.1f} W ({bw}, tray {_tray(bw)}), {peak[ba][1]:.1f} A ({ba}, tray {_tray(ba)}); per chip in {f}"
        )
    return out


def load_line(d: Path, t0: float, step: str) -> str:
    """The power poll since *t0* as one 'LOAD <step>: ...' line (also in load.txt): the four trays' sum (Power_UBB0-3)
    mean and peak, each tray's mean, the outlet air's peak and the hottest chip's peak power; "" with no poll row."""
    num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None  # noqa: E731
    rows = [[num(x) for x in r[1:16]] for r in _power_rows(d, t0, []) if len(r) >= 16]
    col = lambda i: [r[i] for r in rows if r[i] is not None]  # noqa: E731
    if not (trays_w := [sum(r[:4]) for r in rows if None not in r[:4]]):
        return ""
    trays = "/".join(f"{statistics.mean(c):.0f}" if (c := col(i)) else "-" for i in range(4))
    air = f"; outlet air peak {max(c):.0f} C" if (c := col(14)) else ""
    peak: dict[str, float] = {}
    with suppress(ValueError):
        for ln in _lines(d / "chips.tsv"):
            ts, b, w = ln.split("\t")[:3]
            if float(ts) >= t0:
                peak[b] = max(peak.get(b, 0.0), float(w))
    top = max(peak, key=peak.get) if peak else None
    chip = f"; peak chip {peak[top]:.0f} W ({top}, tray {_tray(top)})" if top else ""
    line = (
        f"LOAD {step}: tray sum mean {statistics.mean(trays_w) / 1000:.2f} kW, peak {max(trays_w) / 1000:.2f} kW; "
        f"tray 1/2/3/4 mean {trays} W{air}{chip}"
    )
    with open(d / "load.txt", "a") as f:
        f.write(line + "\n")
    return line


def load_low(d: Path, t0: float, step: str) -> list[str]:
    """One 'LOAD LOW WARN' per tray whose chips drew, at the 75th percentile of their own samples since *t0* (the first
    LOAD_SKIP_S s, the ramp, left out), under LOAD_LOW of the sum of their own power limits: the planned load was not
    reached there, so the tray's result is not a clean pass (WARN only). A tray with a chip whose limit or LOAD_MIN_N
    samples are missing is not judged, and the log says so."""
    seen: dict[str, list[float]] = {}
    for ln in _lines(d / "chips.tsv"):
        with suppress(ValueError):
            ts, b, w = ln.split("\t")[:3]
            if float(ts) >= t0 + LOAD_SKIP_S:
                seen.setdefault(b, []).append(float(w))
    out = []
    for t in sorted({_tray(b) for b in seen} - {None}):
        chips = [expected_bdf(t, i) for i in range(1, 9)]
        lims = [_own_limit(b) for b in chips]
        if None in lims or min(len(seen.get(b, ())) for b in chips) < LOAD_MIN_N:
            log(
                f"LOAD LOW not judged, tray {t} ({tray_bdfs(t)}) during {step}: a chip's power limit or samples not read"
            )
            continue
        p75 = sum(sorted(seen[b])[int(0.75 * (len(seen[b]) - 1))] for b in chips)
        if p75 < LOAD_LOW * (lim := sum(lims)):
            out.append(
                f"LOAD LOW WARN tray {t} ({tray_bdfs(t)}): its {len(chips)} chips drew {p75:.0f} W ({p75 / lim:.0%}) of "
                f"their own power limits' sum {lim:.0f} W (75th percentile of the samples) during {step}, under "
                f"{LOAD_LOW:.0%}: the planned load was not reached, so the tray's result is not a clean pass; WARN only"
            )
    return out


# ── events ───────────────────────────────────────────────────────────────────


def _stage_start(bmc: Bmc, st: dict, d: Path, step: str, status: str, args) -> list[str]:
    _poll_stop(st, d)  # a stage whose stage-end never came
    (d / "resetting").unlink(missing_ok=True)  # a reset that raised before its done event
    before = _regs(bmc, ("STATUS_WORD", "STATUS_INPUT", "READ_VIN", "READ_IOUT"))
    _regs(bmc, ("READ_IOUT_PEAK", "READ_TEMP_PEAK"))  # read-clear: the read after the stage is the stage's own peak
    num = lambda x, lsb, unit: "not read" if x is None else f"{x * lsb:.2f} {unit}"  # noqa: E731
    for k, r in before.items():
        log(
            f"HSC idle {_where(k)} before {step}: VIN {num(r['READ_VIN'], VIN_LSB, 'V')}, IOUT {num(r['READ_IOUT'], IOUT_LSB, 'A')}"
        )
    if vin := {k: r["READ_VIN"] * VIN_LSB for k, r in before.items() if r["READ_VIN"] is not None}:
        lo, hi = min(vin, key=vin.get), max(vin, key=vin.get)
        log(
            f"HSC idle box before {step}: VIN median {statistics.median(vin.values()):.3f} V, min {vin[lo]:.3f} V ({lo}), max {vin[hi]:.3f} V ({hi})"
        )
    st["dropped"] = []
    st["stage"] = {"t0": time.time(), "before": before, "last": before, "since": "the stage's before read", "pset": {}}
    st["stage"].update(chips=chips(), aer=aer.read_aer(PCI.parents[2]))
    _poll_start(st, d, args, step=step)
    return []


def _after(bmc: Bmc, st: dict, d: Path, step: str, status: str, args) -> list[str]:
    if (s := st.get("stage")) and bmc.cmd:
        t0 = (s.get("part") or [step, s["t0"]])[1]
        got, set_now, trip = [], [], set()
        for k, r in _regs(bmc, ("STATUS_WORD", "STATUS_INPUT")).items():
            last = s["last"].get(k, {})
            if new := _bits(r) - _bits(last):
                trip.add(int(k[0]))
                got.append(f"{k} {'+'.join(sorted(new))}")
                s["pset"].setdefault(k, []).append(
                    f"{step} ({_hhmm(t0)}-{_hhmm(time.time())}) set {'+'.join(sorted(new))}"
                )
                s.setdefault("pstep", {}).setdefault(k, []).append(step)
            if b := _bits(r):
                set_now.append(f"{k} {'+'.join(sorted(b))}")
            s["last"][k] = {n: r[n] if r[n] is not None else last.get(n) for n in r}
        log(
            f"HSC read after {step} ({_hhmm(t0)}-{_hhmm(time.time())}), no clear: set since {s['since']}: {', '.join(got) or 'none'}; power bits set now: {', '.join(set_now) or 'none'}"
        )
        s["since"] = step
        _trip_dump(bmc, st, d, step, sorted(trip), args)
    if s and (ln := load_line(d, (s.get("part") or [step, s["t0"]])[1], step)):
        log(ln)
    _drops(bmc, st, d, step, status, args)
    out = _guard(st, d, step, args)
    part = (s or {}).get("part")
    judged = part and part[0] == step and status == "pass" and step not in CORE_CHECKS
    return out + (load_low(d, part[1], step) if judged else [])


def _stage_end(bmc: Bmc, st: dict, d: Path, step: str, status: str, args) -> list[str]:
    _poll_stop(st, d)
    s, out = st.pop("stage", None), []
    if bmc.cmd and st["run"].get("regs"):
        peaks = _regs(bmc, ("READ_IOUT_PEAK", "READ_TEMP_PEAK")) if s else {}
        after = _regs(bmc, ("STATUS_WORD", "STATUS_INPUT", "READ_VIN", "READ_IOUT"))
        before = s["before"] if s else st["run"].get("cleared") or st["run"]["regs"]  # no stage-start: the whole run
        out += _judge(step, before, after, peaks, _vin_rows(d, s["t0"]) if s else {}, st, args, s["pset"] if s else {})
        rec = st.pop("hsc_now")
        for k, trip in rec["trips"].items():  # the parts whose reads set the bits, else the stage
            trip["steps"] = (s or {}).get("pstep", {}).get(k) or [step]
        st.setdefault("hsc", []).append(rec)
        _trip_dump(bmc, st, d, step, st.pop("trip_trays", []), args)
        if lines := st.pop("peak_lines", []):  # the peak lines for the caller's run log (info, never a finding)
            with suppress(OSError), (d / "peaks.live").open("a", encoding="utf-8") as f:
                f.writelines(f"stage-end\t{step}\t{ln}\n" for ln in lines)
    if s:
        if ln := load_line(d, s["t0"], step):
            log(ln)
        out += _power_lines(d, s, step, st) + _aer_rate(d, s["t0"], step)
        out += aer.aer_lines(s["aer"], now := aer.read_aer(PCI.parents[2]), f"during {step}")
        st["aer_last"] = now
    return out


def _reset(bmc: Bmc, st: dict, d: Path, step: str, status: str, args) -> list[str]:
    if status == "done":  # the reset and its rescan ended: the hang guard watches again
        (d / "resetting").unlink(missing_ok=True)
        return []
    (d / "resetting").touch()
    st.setdefault("resets", []).append(time.time())
    st["dropped"] = []
    if bmc.cmd:
        r = _regs(bmc, ("STATUS_WORD", "STATUS_INPUT"))
        latched = (f"{k} {_latch_say(v)}" for k, v in r.items())
        log(f"HSC latch before {step}: " + ", ".join(latched))
    have = set(chips()) | _removed(d)
    if trays := sorted({_tray(b) for b in ALL_BDFS if b not in have} - set(st.get("dumped", {}).get(step, []))):
        st.setdefault("dumped", {})[step] = trays
        _evidence(bmc, st, d, f"the {step} reset", trays, args)
    (d / "removed.txt").unlink(missing_ok=True)  # the reset brings them back
    last = st.get("aer_last") or (st.get("stage") or {}).get("aer")
    st["aer_last"] = now = aer.read_aer(PCI.parents[2])
    return aer.aer_lines(last, now, f"before {step}") if last is not None else []


def hsc_record(outdir) -> list[dict]:
    """What the run's stage ends judged of the tray HSCs, one record per stage end: {step, trips: {"<tray>:<addr>":
    {flags, steps}}, read: [keys], unread: {key: why}}. [] when the run kept none."""
    try:
        return json.loads((Path(outdir) / "captures" / "state.json").read_text()).get("hsc", [])
    except (OSError, ValueError):
        return []


def run_event(event: str, step: str, status: str, outdir, args, bmc: Bmc | None = None) -> list[str]:
    """Handle one event (see the module doc); the finding lines. Never raises for a hardware read that fails. *bmc*: the
    run's route, built once (an event other than EVENTS, 'run-start', only writes the run-start record)."""
    d = Path(outdir) / "captures"
    d.mkdir(parents=True, exist_ok=True)
    try:
        st = json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        st = {}
    bmc = bmc or Bmc(args.ipmitool, args.i2c_lock)
    first = "run" not in st
    out = _run_start(bmc, st, args) if first else []
    if event in ("before", "load") and "stage" in st:  # a part's load starts after its quiet: the later event wins
        st["stage"]["part"] = [step, time.time()]
    if fn := dict(zip(EVENTS, (_stage_start, None, _after, _stage_end, _reset))).get(event):
        out += fn(bmc, st, d, step, status, args)
    (d / "state.json").write_text(json.dumps(st))
    return out


def stage_captures(output_dir: Path, cfg: dict, lines: list[str]) -> Callable[[str, str, str], None]:
    """hooks.CAPTURE for a run: run_event per event into <output_dir>/captures, its findings onto lines. One
    route (and one ``sudo -n -l`` answer) serves the run; the event 'run-start' writes the run-start record, with
    CLEAR_FAULTS once per HSC when cfg ``start_clear_faults``. Every event is captured here, once per call_hook. Each
    line also goes to <output_dir>/captures/findings.live as ``event<TAB>step<TAB>line``, when it is found."""
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(
        [
            *(["--i2c-lock", cfg["i2c_lock"]] if cfg.get("i2c_lock") else []),
            *(["--hsc-clear"] if cfg.get("start_clear_faults") else []),
            *(["--ipmitool", cfg["ipmitool"]] if cfg.get("ipmitool") else []),
            *(["--no-hang-guard"] if cfg.get("hang_guard") is False else []),
            *(["--cpld-dump", cfg["cpld_dump"]] if cfg.get("cpld_dump") else []),
        ]
    )
    for stale in ("state.json", "findings.live", "peaks.live"):  # a new run, not the last one's baselines and findings
        (output_dir / "captures" / stale).unlink(missing_ok=True)

    bmc = Bmc(args.ipmitool, args.i2c_lock)

    def capture(event: str, step: str, status: str) -> None:
        if event in (*EVENTS, "load", "run-start"):
            try:
                new = run_event(event, step, status, output_dir, args, bmc)
            except Exception as e:  # a capture never ends the run it watches
                new = [f"capture {event} {step} failed: {e!r}"]
            lines.extend(new)
            live = output_dir / "captures" / "findings.live"  # written as found: a killed run keeps them
            if new:
                with suppress(OSError), live.open("a", encoding="utf-8") as f:
                    f.writelines(f"{event}\t{step}\t{ln}\n" for ln in new)

    return capture


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m diag.captures", description=__doc__.split("\n\n")[0])
    ap.add_argument("event", choices=[*EVENTS, "poll"])
    ap.add_argument("args", nargs="*", help="STEP STATUS OUTDIR for an event; DIR STEP for poll")
    ap.add_argument("--watch-pgid", type=int, default=0, help=argparse.SUPPRESS)
    add_args(ap)
    a = ap.parse_args(argv)
    if a.event == "poll" and len(a.args) == 2:
        poll(Path(a.args[0]), a.watch_pgid, a, a.args[1])
    elif len(a.args) == 3:
        for ln in run_event(a.event, *a.args, a):
            print(ln, flush=True)
    else:
        ap.error("an event takes STEP STATUS OUTDIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
