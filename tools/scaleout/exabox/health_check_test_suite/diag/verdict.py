# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The run's verdict: per fault where, its cause class and repair, then one 'Repair recommendation:' line.
ROWS names each known fault's checks by the emitting modules' constants (tests/test_diag_verdict.py)."""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Collection, NamedTuple

from .aer import END_AER, PCIE_AER_DIFF
from .busbar import (
    BUSBAR_BRICK_VOUT,
    BUSBAR_CHIP_LOST,
    BUSBAR_HANG,
    BUSBAR_HSC_POLL,
    BUSBAR_HSC_TRIP,
    BUSBAR_LINK_FAULT,
    BUSBAR_NUMERIC,
    BUSBAR_PCIE_LINK,
    BUSBAR_QUIET_CLOCK,
    BUSBAR_REBOOT,
    QUIET_MHZ,
    VMIN_RAISED_MV,
)
from .captures import PSU_AC_LOST, SEL_THERMAL
from .device_tests import (
    DIDT_MATMUL_GALAXY,
    ETH_BANDWIDTH,
    ETH_DATA_INTEGRITY,
    GDDR_ACT_ALL,
    GDDR_ACT_C3,
    GDDR_FAST,
    GDDR_FULL,
    NOC_INTEGRITY,
    PCIE_READ,
    PCIE_WRITE,
)
from .end_open import END_FABRIC
from .eth_status import ETH_STATUS
from .eth_summary import _one_line
from .galaxy import format_bdf, name_chips, parse_bdf_physical
from .links import LINKS_PAIR, LINKS_SWEEP
from .model import FAIL, SKIP, WARN
from .resets import POST_RESET_STATE_STABLE, POST_TEST_RESET_OK, RECOUNT, RESET
from .retest import RETEST_RESET_OK
from .sensors import TRAY_POWER, TrayCause
from .snapshot_checks import (
    ASIC_LOCATION_PER_UBB,
    ASIC_THERMAL_PRECHECK,
    DRAM_STATUS,
    GDDR_DBI_FW,
    GDDR_BIST_PER_CHANNEL,
    GDDR_TRAINING_PER_CHANNEL,
    PCIE_ENUM_COUNT,
    PCIE_GEN,
    PCIE_LANE_WIDTH,
)

# Cause classes: one is printed before the repair of every lost chip or tray.
CAUSES = ("POWER", "POWER-DOWNSTREAM", "PCIE/LINK", "CHIP/BOARD", "UNKNOWN")
TRAYS = (1, 2, 3, 4)
CHIPS_PER_TRAY = 8
CAP = 10  # faults printed per tray; the rest are counted in one line
HSC_UNREAD = "did not answer"  # what tray_power writes for an HSC that gave no read (sensors.check_tray_power)


class Row(NamedTuple):
    fault: str  # what the fault is, as people name it
    checks: tuple[str, ...]  # the checks that report it; "x*" is every check named x...
    cause: str  # the cause class printed before the repair ("" for none); a cause the reads set wins
    do: str  # the repair; "that tray" becomes the tray when every chip at fault is on one
    when: Callable[[dict], bool] | None = None  # a row with a test is tried before the rows without
    why: str = ""  # one sentence of what the finding means, printed between the fault and the repair


SHORT_BDF = re.compile(r"(?<![0-9a-f:])([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\b", re.IGNORECASE)  # '84:00.0', no PCI domain


def _chips(check: dict) -> list[str]:
    """The chips at fault: the check's parts, else the chips its details name (a link's two ends included; the link
    stages write a BDF without its domain)."""
    return check.get("parts") or name_chips([SHORT_BDF.sub(r"0000:\1", check.get("details") or "")])


def _chip_name(part: str) -> str:
    """A chip as 'bdf (UBBn/Un)': a part already named is left alone (format_bdf would name it twice)."""
    return part if "(" in part else format_bdf(part)


def _trays(check: dict) -> Counter:
    """tray -> how many of the check's chips are on it."""
    return Counter(pos[0] for pos in map(parse_bdf_physical, _chips(check)) if pos)


def _cause(want: str) -> Callable[[dict], bool]:
    return lambda c: c.get("cause") == want


def _says(words: str) -> Callable[[dict], bool]:
    return lambda c: words in (c.get("details") or "")


def _per_chip(check: dict, key: str) -> list[int]:
    """The per-chip values the check's data holds under key."""
    return list(((check.get("data") or {}).get(key) or {}).values())


def _tests(*names: str) -> tuple[str, ...]:
    """Device test checks, and their retest after the reset (name + RETEST_SUFFIX)."""
    return tuple(n + "*" for n in names)


# Checks that find chips gone from the bus.
LOST = (PCIE_ENUM_COUNT, ASIC_LOCATION_PER_UBB, BUSBAR_CHIP_LOST)
RESET_LOST = (RESET + "*", RECOUNT + "*", POST_TEST_RESET_OK, RETEST_RESET_OK, POST_RESET_STATE_STABLE)
GDDR = _tests(GDDR_ACT_C3, GDDR_ACT_ALL, GDDR_FAST, GDDR_FULL) + (
    GDDR_BIST_PER_CHANNEL,
    GDDR_TRAINING_PER_CHANNEL,
    DRAM_STATUS,
)

_REGLOW = "tt-smi -glx_reset and recount"
_PCIE = "reseat that tray's host PCIe cable; swap it with a neighbour tray's to see if the fault follows"
_BOARD = "re-run; if it repeats on the same chip, replace that tray's board"
_VMIN = f"raise that chip's vdd_min to {VMIN_RAISED_MV} mV and retest"


def _power_fail(c: dict) -> bool:
    return c["status"] == FAIL and c.get("cause") == "POWER"


def _latch_only(c: dict) -> bool:
    """A POWER fault with an under-voltage latch set during the run and no trip (the tray kept its 12 V)."""
    return c["data"].get("trip") is False


ROWS: dict[str, Row] = {
    "F01": Row(
        "tray loses 12 V under load",
        (TRAY_POWER, BUSBAR_HSC_TRIP),
        "POWER",
        "replace that tray's bus bar set, then that tray if it still drops",
        lambda c: _power_fail(c) and not _latch_only(c),
    ),
    "F02": Row(
        "HSC under-voltage latch set during the run",
        (TRAY_POWER,),
        "POWER",
        "watch that tray's 12 V feed; if its under-voltage latch sets again, replace its bus bar set",
        lambda c: _power_fail(c) and _latch_only(c),
    ),
    "F03": Row(
        "power brick output left at 12.00 V",
        (BUSBAR_BRICK_VOUT,),
        "POWER",
        "set every brick's output voltage to 12.24 V or 12.35 V, then re-run",
    ),
    "F04": Row(
        "bad bus bar",
        LOST + RESET_LOST,
        "POWER",
        f"fix that tray's 12 V feed: replace its bus bar set, then {_REGLOW}",
        _cause("POWER"),
    ),
    "F05": Row(
        "tray missing",
        LOST,
        "UNKNOWN",
        f"{_REGLOW}; if still missing, reseat that tray, then replace it",
        lambda c: not c.get("cause") and any(n >= CHIPS_PER_TRAY for n in _trays(c).values()),
    ),
    "F06": Row(
        "chip lost on reset",
        LOST + RESET_LOST,
        "CHIP/BOARD",
        f"{_REGLOW}; if it is lost on reset again, replace that tray's board",
        lambda c: c.get("cause") == "CHIP/BOARD"
        or (_named(RESET_LOST, c["name"]) and c.get("cause") != "POWER-DOWNSTREAM"),
    ),
    "F07": Row(
        "chip drops off PCIe with 12 V good",
        (TRAY_POWER,) + LOST + RESET_LOST,
        "POWER-DOWNSTREAM",
        "that tray's 12 V is good but a VR's power-good is low: replace that tray's board",
        _cause("POWER-DOWNSTREAM"),
    ),
    "F08": Row(
        "chip missing: PCIe link never trains",
        LOST,
        "PCIE/LINK",
        f"{_REGLOW}; if still missing, swap that tray's host PCIe cable with a neighbour tray's",
    ),
    "F09": Row(
        "PCIe correctable errors",
        (PCIE_AER_DIFF, END_AER),
        "PCIE/LINK",
        "reseat that tray's host PCIe cable; swap it with a neighbour tray's: if the errors follow the tray, "
        "replace that tray's board",
    ),
    "F10": Row("PCIe width or speed low", (PCIE_GEN, PCIE_LANE_WIDTH, BUSBAR_PCIE_LINK), "PCIE/LINK", _PCIE),
    "F11": Row(
        "PCIe bandwidth low",
        _tests(PCIE_READ, PCIE_WRITE),
        "PCIE/LINK",
        "check the link width and speed, then swap that tray's host PCIe cable with a neighbour tray's",
    ),
    "F12": Row(
        "in-box Ethernet link hang under load",
        (BUSBAR_LINK_FAULT, LINKS_PAIR, LINKS_SWEEP),
        "",
        "tt-smi -glx_reset and re-run; if the CCLs fail again, check the in-box Ethernet links of the tray that drops",
    ),
    "F13": Row(
        "Ethernet trace ports down",
        (ETH_STATUS + "*",),
        "CHIP/BOARD",
        "a trace port stays inside the tray: replace that tray's board",
        _says("TRACE port"),
    ),
    "F14": Row(
        "inter-host QSFP-DD link down or bad data",
        (ETH_STATUS + "*",),
        "PCIE/LINK",
        "reseat, then replace, the QSFP-DD cable on those ports",
        _says("QSFP-DD"),
    ),
    "F15": Row(
        "Ethernet core open timeout with the QSFP peer down",
        (END_FABRIC,),
        "PCIE/LINK",
        "check the QSFP-DD cable of the peer the open timed out on, then the two end ports",
        lambda c: c["status"] == FAIL and c.get("data", {}).get("core_open_timeout"),
        "the fabric open timed out on an eth core whose QSFP peer link never came up",
    ),
    "F16": Row(
        "fabric set-up hang or whole-box stall",
        (END_FABRIC,),
        "",
        "re-run; if it repeats, see end_fabric.log for the chip or link it names",
        lambda c: c["status"] == FAIL,  # a WARN is a stopped end-open, not a hang
    ),
    "F18": Row(
        "numeric errors with vdd_min already raised",
        (BUSBAR_NUMERIC,),
        "CHIP/BOARD",
        "vdd_min is already raised: replace that tray's board",
        lambda c: min(_per_chip(c, "vdd_min_mv"), default=0) >= VMIN_RAISED_MV,
    ),
    # F19 also covers numeric errors at Vmin (F17): same compare, same vdd_min repair.
    "F19": Row("bf16/bf8 DIDT numeric errors", _tests(DIDT_MATMUL_GALAXY) + (BUSBAR_NUMERIC,), "CHIP/BOARD", _VMIN),
    "F20": Row(
        f"numeric errors above {QUIET_MHZ} MHz",
        (BUSBAR_NUMERIC,),
        "CHIP/BOARD",
        _VMIN,
        lambda c: max(_per_chip(c, "aiclk_mhz"), default=0) > QUIET_MHZ,
    ),
    "F21": Row("GDDR fault", GDDR, "CHIP/BOARD", _BOARD),
    "F22": Row(
        "GDDR DBI errors on old firmware",
        (GDDR_DBI_FW,),
        "",
        "flash firmware 19.17.1 or newer to every chip, then re-run",
    ),
    "F24": Row(
        "chip hangs under load",
        (BUSBAR_HANG,),
        "CHIP/BOARD",
        "tt-smi -glx_reset and re-run; if that chip hangs again, replace that tray's board",
    ),
    "F25": Row(
        "host rebooted under load", (BUSBAR_REBOOT,), "POWER", "check the host's PSUs and power feed against the SEL"
    ),
    "F26": Row(
        "chip clock stays high at idle",
        (BUSBAR_QUIET_CLOCK,),
        "",
        "flash the same firmware bundle to every chip and re-run; if it repeats, replace that tray's board",
    ),
    "F27": Row("overheating", (ASIC_THERMAL_PRECHECK,), "", "check that tray's fans and airflow"),
    "F28": Row(
        "PSU lost AC input",
        (PSU_AC_LOST,),
        "POWER",
        "check the AC feed and cord of the PSU the SEL names, then replace that PSU; re-run",
    ),
    "F29": Row("NOC data errors", _tests(NOC_INTEGRITY), "CHIP/BOARD", _BOARD),
    "F30": Row(
        "Ethernet bandwidth low",
        _tests(ETH_BANDWIDTH),
        "",
        "reseat, then replace, the cable on the slow link; a slow trace port points at that tray's board",
    ),
    "F31": Row(
        "Ethernet data corrupted",
        _tests(ETH_DATA_INTEGRITY),
        "",
        "replace the cable on the corrupting link; corruption on a trace port points at that tray's board",
    ),
    "F32": Row(
        "HSC poll gaps",
        (BUSBAR_HSC_POLL,),
        "",
        "the 12 V feed was not watched for the gaps: re-run; if they repeat, check the BMC's load and its I2C bus",
    ),
    "F33": Row(
        "SEL thermal trip",
        (SEL_THERMAL,),
        "",
        "check the fans and airflow of the part the SEL names (power brick, PCIe retimer, PSU, inlet air)",
    ),
}

# Known fault ids with no row of their own, and why.

# One sentence per row of what the finding means, printed between the fault line and its repair (B5).
# Rows share the sentence by fault family; the wording follows the old report.py rule texts.
_ROW_WHY = {
    "F01": "the tray's 12 V sagged or tripped under load: its bus bar, contacts or hot-swap controller",
    "F02": "the 12 V feed sagged without a trip: marginal power, the stage before a drop",
    "F03": "the bricks were left at the factory setting, so every load rides close to the 12 V undervoltage threshold",
    "F04": "chips went missing while their tray's 12 V was lost: power, not the chips",
    "F05": "a whole tray left the bus and nothing else explains it: reseat and recount first",
    "F06": "the chip answered before the reset and not after: the reset path or the chip itself",
    "F07": "the tray's 12 V was good, so a regulator's power-good dropped: the tray board",
    "F08": "the PCIe link to the host never trained: slot, cable or board, not a load fault",
    "F09": "the link collected correctable errors at a high rate: the PCIe path, not the chip",
    "F10": "the PCIe link negotiated down: cable, slot or retimer",
    "F11": "the PCIe link carries less than it should: wrong width, speed or a noisy path",
    "F12": "an Ethernet link stalled under the load: the link or one of its two end chips",
    "F13": "an on-board trace port is down: inside the tray, no cable to swap",
    "F14": "a faceplate QSFP-DD link is down or corrupt: cable first, then the two end ports",
    "F15": "the fabric open timed out on an eth core whose QSFP peer link never came up",
    "F16": "the fabric would not open after the reset: one chip or link blocking the whole mesh",
    "F18": "numeric errors at a vdd_min already raised: margin no longer explains it",
    "F19": "the chip computed wrong at stock voltage: its margin, not its neighbour's",
    "F20": "numeric errors above the quiet clock: voltage margin, not the clock",
    "F21": "the memory or its training failed on that chip",
    "F22": "old board firmware trips DBI checks the fix in 19.17.1",
    "F24": "a chip stopped answering under load, and only that chip: the chip or its power",
    "F25": "the host itself rebooted under load: its own power, not the devices",
    "F26": "the clock never settled to idle: firmware or a stuck PLL",
    "F27": "the chip was already too hot to load safely",
    "F28": "a PSU lost its AC feed while the run was on",
    "F29": "the NoC route dropped or corrupted data between chips",
    "F30": "an Ethernet link carries far less than its rate",
    "F31": "an Ethernet link delivers corrupted data",
    "F32": "the BMC was too busy to keep the 12 V watched",
    "F33": "a part hit its thermal trip during the run",
}
ROWS = {k: row._replace(why=_ROW_WHY.get(k, "")) for k, row in ROWS.items()}

NOT_DETECTED = {
    "F17": "numeric errors at a marginal Vmin: graded as F19",
    "F23": "GDDR address alias: graded as F21",
}

# A check no row names: what to do by its IP block.
DO_BY_IP = {
    "pcie": _PCIE,
    "eth": "reseat or replace the cable on those ports; a trace port that stays down points at the tray board",
    "gddr": _BOARD,
    "fw": "flash the same firmware bundle to every chip",
    "thermal": "check that tray's fans and airflow",
}
DEFAULT_DO = "see the check's details and its log"


def _named(names: tuple[str, ...], name: str) -> bool:
    return any(name == n or (n.endswith("*") and name.startswith(n[:-1])) for n in names)


def row_of(check: dict) -> tuple[str, Row | None]:
    """(id, row) of the fault a WARN/FAIL check reports, else ("", None); rows with a test go first.
    A test that did not run reports no fault."""
    if check.get("details", "").startswith("not run:"):
        return "", None
    for tested in (True, False):
        for rid, row in ROWS.items():
            if (row.when is not None) == tested and _named(row.checks, check["name"]):
                if row.when is None or row.when(check):
                    return rid, row
    return "", None


def attribute_causes(report: dict, causes: dict[int, TrayCause]) -> None:
    """Give each WARN/FAIL lost-chip check its cause. A tray with a power finding (its tray_power cause, else a failed
    check caused by power, like a bus-bar HSC trip): that cause, its reading first in the details. With every HSC read
    and no finding: a whole tray gone is PCIE/LINK, fewer chips CHIP/BOARD."""
    checks = [c for p in report["phases"].values() for c in p["checks"]]
    power = [c for c in checks if c["name"] == TRAY_POWER]
    read = bool(power) and not any(c["status"] == SKIP or HSC_UNREAD in c["details"] for c in power)
    found = dict(causes)
    for c in checks:
        if c["status"] == FAIL and c.get("cause") == "POWER":
            for t in _trays(c):
                found.setdefault(t, TrayCause("POWER", c["details"], True, {}))
    for c in checks:
        if c["status"] not in (FAIL, WARN) or c.get("cause") or not _named(LOST + RESET_LOST, c["name"]):
            continue
        trays = sorted(set(_trays(c)) & set(found))
        if trays:
            c["cause"] = found[trays[0]].cause
            c["details"] = "; ".join(found[t].why for t in trays) + " — " + c["details"]
        elif read and _trays(c):
            c["cause"] = "PCIE/LINK" if max(_trays(c).values()) >= CHIPS_PER_TRAY else "CHIP/BOARD"


def _repair(check: dict, row: Row | None) -> str:
    """The repair (an external check's own, else its row's), with 'that tray' made the tray when every chip at fault
    is on one."""
    not_run = check.get("details", "").startswith("not run:")
    do = check.get("repair") or (
        row.do if row else DEFAULT_DO if not_run else DO_BY_IP.get(check.get("ip", "other"), DEFAULT_DO)
    )
    trays = _trays(check)
    return do.replace("that tray", f"UBB{next(iter(trays))}") if len(trays) == 1 else do


def _folded(faults: dict, rows: dict) -> dict:
    """Each fault's repair after the folds: a chip loss that the tray's own 12 V fault explains (power-caused, or a
    whole tray) takes that fault's repair; a link fault with no row of its own, or a bandwidth or data fault, that
    shares a chip with a bad QSFP-DD cable (or names none) takes the cable's."""
    dos = {k: _repair(c, rows[k][1]) for k, c in faults.items()}
    feed = {
        t: dos[k]
        for k, c in faults.items()
        if c["status"] == FAIL and _named((TRAY_POWER, BUSBAR_HSC_TRIP), c["name"]) and rows[k][0] != "F02"
        for t in _trays(c)
    }
    cables = [(set(_chips(c)), dos[k]) for k, c in faults.items() if rows[k][0] == "F14"]
    for k, c in faults.items():
        mine = [t for t, n in _trays(c).items() if t in feed and (n >= CHIPS_PER_TRAY or c.get("cause") == "POWER")]
        if mine and _named(LOST + RESET_LOST, c["name"]):
            dos[k] = feed[mine[0]]
        elif c.get("ip") == "eth" and rows[k][0] in ("", "F30", "F31"):
            chips = set(_chips(c))
            dos[k] = next((do for on, do in cables if not chips or chips & on), dos[k])
    return dos


def _tray_lines(faults: list[dict], known: Collection[int], unread: set[int], incomplete: list[str], ran: bool):
    """One line per tray: KNOWN-DROP, FAIL, NOT RUN (no check ran), INCOMPLETE (HSC not read, a phase did not finish)
    or PASS. A tray's WARNs never fail it; an unread HSC or unfinished phase is never a PASS."""
    out = []
    for t in TRAYS:
        mine = [c["status"] for c in faults if t in _trays(c)]
        nf, nw = mine.count(FAIL), mine.count(WARN)
        if t in known:
            s = "KNOWN-DROP (known down, not tested)"
        elif nf:
            s = f"FAIL ({nf} fault(s)" + (f", {nw} warning(s))" if nw else ")")
        elif not ran:
            s = "NOT RUN"
        elif t in unread:
            s = "INCOMPLETE (HSC not read: its 12 V feed was not judged)"
        elif incomplete:
            s = f"INCOMPLETE ({', '.join(incomplete)} did not finish)"
        else:
            s = "PASS" + (f" ({nw} warning(s))" if nw else "")
        out.append(f"Tray {t}: {s}")
    return out


def verdict_lines(report: dict, known_dropped: Collection[int] = ()) -> list[str]:
    """Fault, Cause and Repair lines per WARN/FAIL check of a gating phase (one per check and chips, the stages that
    found it named, at most CAP per tray, FAILs first), the Evidence lines, one line per tray, the final verdict
    (INCOMPLETE when a gating phase errored or an HSC was not read and nothing failed) and the repairs. A fault only
    on a known dropped tray is not reported."""
    faults, stages, times, incomplete, unread, ran = {}, {}, Counter(), [], set(), False
    for name, phase in report["phases"].items():
        if not phase.get("gates", True):
            continue
        error = phase.get("error")
        if error:
            incomplete.append(name)
        for c in phase["checks"]:
            ran |= c["status"] != SKIP
            if c["name"] == TRAY_POWER and (c["status"] == SKIP or HSC_UNREAD in c["details"]):
                unread |= set(_trays(c)) or set(TRAYS)
            if error and c["details"] == error:
                continue  # the crash itself: INCOMPLETE below, not a fault of the unit
            key = (c["name"], c["status"], tuple(c.get("parts") or ()))
            trays = set(_trays(c))
            if c["status"] in (FAIL, WARN) and not (trays and trays <= set(known_dropped)):
                faults.setdefault(key, c)
                times[key] += 1
                if name not in stages.setdefault(key, []):
                    # B6: a bus-bar fault names its step in the stage tag (the check name is busbar_<step>).
                    stages[key].append(f"{name}({c['name'].removeprefix('busbar_')})" if name == "busbar" else name)
    unread -= set(known_dropped)

    rows = {k: row_of(c) for k, c in faults.items()}
    dos = _folded(faults, rows)
    lines, repairs, shown, hidden, by_cause = [], {}, Counter(), Counter(), Counter()
    kept = set()  # the faults that take a cap slot on their tray: FAILs before WARNs
    for key in sorted(faults, key=lambda k: faults[k]["status"] != FAIL):
        tray = min(_trays(faults[key]), default=0)
        if not tray or shown[tray] < CAP:
            kept.add(key)
            shown[tray] += 1
    for i, (key, c) in enumerate(faults.items(), 1):
        rid, row = rows[key]
        cause = c.get("cause") or (row.cause if row else "")
        do = dos[key]
        by_cause[cause] += c["status"] == FAIL
        overheat = c["name"] == SEL_THERMAL and "power brick" in c["details"]
        repairs.setdefault((not overheat, c["status"] != FAIL, do), []).append(i)
        tray = min(_trays(c), default=0)
        if key not in kept:
            hidden[tray] += 1
            continue
        what = f"{rid} {row.fault}: " if row else ""
        lines.append(
            f"Fault {i}: {c['status']} {what}{_one_line(c, 200)} | {'; '.join(map(_chip_name, _chips(c))) or 'host'}"
            f"{f' | dropped {times[key]} times' if times[key] > 1 and _named(LOST + RESET_LOST, c['name']) else ''}"
            f" | stage {', '.join(stages[key])}"
        )
        if cause:
            lines.append(f"  Cause: {cause}")
        if row and row.why:
            lines.append(f"  What: {row.why}")  # B5: what the finding means, in one sentence
        lines.append(f"  Repair: {do}")
    lines += [f"  ... {n} more fault(s) on UBB{t}: all are in the report's checks" for t, n in sorted(hidden.items())]
    # One line per fault family with a fault, in a fixed order (B2). A fault joins the family of its
    # row's cause class; a row with no cause class joins by its checks' IP block (eth, gddr, thermal).
    fam = Counter()
    for k in faults:
        rid, row = rows[k]
        cause = faults[k].get("cause") or (row.cause if row else "")
        fam[cause or faults[k].get("ip", "other")] += 1
    NAME = {"POWER": "power", "POWER-DOWNSTREAM": "power (downstream)", "PCIE/LINK": "PCIe", "CHIP/BOARD": "chip/board",
            "eth": "Ethernet", "gddr": "GDDR", "thermal": "thermal", "pcie": "PCIe", "other": "other"}
    ORDER = ("POWER", "POWER-DOWNSTREAM", "PCIE/LINK", "pcie", "eth", "gddr", "CHIP/BOARD", "thermal", "other")
    lines += [f"Family {NAME.get(k, k)}: {n} fault(s)" for k in ORDER if (n := fam.get(k))]


    captures = report["phases"].get("captures", {}).get("checks", [])
    lines += [f"Evidence: {_one_line(c, 200)}" for c in captures if c["status"] == WARN]
    lines += _tray_lines(list(faults.values()), known_dropped, unread, incomplete, ran)

    n_fail = sum(c["status"] == FAIL for c in faults.values())
    if n_fail:
        by = ", ".join(f"{k} {by_cause[k]}" for k in CAUSES if by_cause[k])
        final = f"FAIL: {n_fail} fault(s)" + (f" ({by})" if by else "")
        final += f", {len(faults) - n_fail} warning(s)" if len(faults) > n_fail else ""
    elif incomplete or unread:
        why = [f"{', '.join(incomplete)} did not finish"] * bool(incomplete) + ["HSC not read"] * bool(unread)
        final = f"INCOMPLETE (not a fault): {', '.join(why)}"
    elif not ran:
        final = "NOT RUN: no check ran"
    elif faults:
        final = f"WARN: {len(faults)} warning(s)"
    else:
        final = "PASS"
    # A brick overheat first, then FAIL repairs; faults with the same repair share one entry.
    todo = [
        f"Fault {', '.join(map(str, ids))}: {do}"
        for (_, _, do), ids in sorted(repairs.items(), key=lambda kv: kv[0][:2])
    ]
    return lines + [f"Final verdict: {final}", f"Repair recommendation: {'; '.join(todo) or 'none'}"]
