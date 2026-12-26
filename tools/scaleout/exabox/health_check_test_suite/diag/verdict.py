# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The run's verdict: per fault where, its cause class and repair, then one 'Repair recommendation:' line.
ROWS names each known fault's checks by the emitting modules' constants (tests/test_diag_verdict.py)."""
from __future__ import annotations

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
    BENCHES,
    DIDT_RUNNERS,
    ETH_BANDWIDTH,
    ETH_DATA_INTEGRITY,
    ETH_LINK_UP,
    GDDR_ACT_ALL,
    GDDR_ACT_C3,
    GDDR_FAST,
    GDDR_FULL,
    NOC_INTEGRITY,
    PCIE_READ,
    PCIE_READ_ALL,
    PCIE_WRITE,
    PCIE_WRITE_ALL,
    PYTESTS,
    SKIPPED_ONLY,
    TESTS,
)
from .end_open import END_FABRIC
from .eth_status import ETH_STATUS
from .eth_summary import _one_line
from .galaxy import format_bdf, name_chips, parse_bdf_physical
from .links import LINKS_PAIR, LINKS_SWEEP
from .model import FAIL, SETUP_ERROR, SKIP, WARN
from .resets import POST_RESET_STATE_STABLE, POST_TEST_RESET_OK, RECOUNT, RESET
from .retest import RETEST_RESET_OK
from .sensors import HSC_UNREAD, TRAY_POWER, TrayCause, tray_parts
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
# The fault families of the summary, in a fixed order.
FAMILY_NAME = {
    "POWER": "power",
    "POWER-DOWNSTREAM": "power (downstream)",
    "PCIE/LINK": "PCIe",
    "CHIP/BOARD": "chip/board",
    "eth": "Ethernet",
    "gddr": "GDDR",
    "numeric": "numeric",
    "thermal": "thermal",
    "other": "other",
}
FAMILY_ORDER = ("POWER", "POWER-DOWNSTREAM", "PCIE/LINK", "eth", "gddr", "CHIP/BOARD", "numeric", "thermal", "other")
NUMERIC_ROWS = ("F18", "F19", "F20")
CAUSES = ("POWER", "POWER-DOWNSTREAM", "PCIE/LINK", "CHIP/BOARD", "UNKNOWN")
TRAYS = (1, 2, 3, 4)
CHIPS_PER_TRAY = 8
CAP = 10  # faults printed per tray; the rest are counted in one line


class Row(NamedTuple):
    fault: str  # what the fault is, as people name it
    checks: tuple[str, ...]  # the checks that report it; "x*" is every check named x...
    cause: str  # the cause class printed before the repair ("" for none); a cause the reads set wins
    do: str  # the repair; "that tray" becomes the tray when every chip at fault is on one
    when: Callable[[dict], bool] | None = None  # a row with a test is tried before the rows without
    why: str = ""  # one sentence of what the finding means, printed between the fault and the repair


def _chips(check: dict) -> list[str]:
    """The chips at fault: the check's parts, else the chips its details name (a link's two ends included; the link
    stages write a BDF without its domain)."""
    return check.get("parts") or name_chips([check.get("details") or ""])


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
_PCIE = (
    "reseat the CC connection to that tray and re-test at Gen5; if the errors stay on that chip, replace the PDB "
    "(it carries the chip's retimer); if they follow the tray, replace that tray's board"
)
_BOARD = "re-run; if it repeats on the same chip, replace that tray's board"
_VMIN = f"raise that chip's vdd_min to {VMIN_RAISED_MV} mV and retest"


def _recovered(c: dict) -> bool:
    """A post-reset check that found a chip unreadable before the reset loop and readable after it."""
    return bool((c.get("data") or {}).get("recovered"))


def _missing_links(c: dict) -> bool:
    """An ETH test that failed its link count: chips came up with fewer links than the run expected."""
    return bool((c.get("data") or {}).get("missing_links"))


def _timed_out(c: dict) -> bool:
    """A device step stopped at its time limit: it hung, so what it reports is a hang, not a data error."""
    return bool((c.get("data") or {}).get("timed_out"))


def _power_fail(c: dict) -> bool:
    return c["status"] == FAIL and c.get("cause") == "POWER"


def _latch_only(c: dict) -> bool:
    """A POWER fault with an under-voltage latch set during the run and no trip (the tray kept its 12 V)."""
    return c["data"].get("trip") is False


ROWS: dict[str, Row] = {
    "F01": Row(
        "tray loses 12 V under load",
        (TRAY_POWER, BUSBAR_HSC_TRIP, BUSBAR_HANG),
        "POWER",
        "replace that tray's bus bar set, then that tray if it still drops",
        lambda c: _power_fail(c) and not _latch_only(c),
        why="the tray's 12 V sagged or tripped under load: its bus bar, contacts or hot-swap controller",
    ),
    "F02": Row(
        "HSC under-voltage latch set during the run",
        (TRAY_POWER,),
        "POWER",
        "watch that tray's 12 V feed; if its under-voltage latch sets again, replace its bus bar set",
        lambda c: _power_fail(c) and _latch_only(c),
        why="the 12 V feed sagged without a trip: marginal power, the stage before a drop",
    ),
    "F03": Row(
        "power brick output left at 12.00 V",
        (BUSBAR_BRICK_VOUT,),
        "POWER",
        "set every brick's output voltage to 12.24 V or 12.35 V, then re-run",
        why="the bricks were left at the factory setting, so every load rides close to the 12 V undervoltage threshold",
    ),
    "F04": Row(
        "bad bus bar",
        LOST + RESET_LOST,
        "POWER",
        f"fix that tray's 12 V feed: replace its bus bar set, then {_REGLOW}",
        _cause("POWER"),
        why="chips went missing while their tray's 12 V was lost: power, not the chips",
    ),
    "F05": Row(
        "tray missing",
        LOST,
        "UNKNOWN",
        f"{_REGLOW}; if still missing, reseat that tray, then replace it",
        lambda c: not c.get("cause") and any(n >= CHIPS_PER_TRAY for n in _trays(c).values()),
        why="a whole tray left the bus and nothing else explains it: reseat and recount first",
    ),
    "F06": Row(
        "chip lost on reset",
        LOST + RESET_LOST,
        "CHIP/BOARD",
        f"{_REGLOW}; if it is lost on reset again, replace that tray's board",
        lambda c: c.get("cause") == "CHIP/BOARD"
        or (_named(RESET_LOST, c["name"]) and c.get("cause") != "POWER-DOWNSTREAM" and not _recovered(c)),
        why="the chip answered before the reset and not after: the reset path or the chip itself",
    ),
    "F07": Row(
        "chip drops off PCIe with 12 V good",
        (TRAY_POWER,) + LOST + RESET_LOST,
        "POWER-DOWNSTREAM",
        "that tray's 12 V is good but a VR's power-good is low: replace that tray's board",
        _cause("POWER-DOWNSTREAM"),
        why="the tray's 12 V was good, so a regulator's power-good dropped: the tray board",
    ),
    "F08": Row(
        "chip missing: PCIe link never trains",
        LOST,
        "PCIE/LINK",
        f"{_REGLOW}; if still missing, {_PCIE}",
        why="the PCIe link to the host never trained: slot, cable or board, not a load fault",
    ),
    "F09": Row(
        "PCIe correctable errors",
        (PCIE_AER_DIFF, END_AER),
        "PCIE/LINK",
        _PCIE,
        why="the link collected correctable errors at a high rate: the PCIe path, not the chip",
    ),
    "F10": Row(
        "PCIe width or speed low",
        (PCIE_GEN, PCIE_LANE_WIDTH, BUSBAR_PCIE_LINK),
        "PCIE/LINK",
        _PCIE,
        why="the PCIe link negotiated down: cable, slot or retimer",
    ),
    "F11": Row(
        "PCIe bandwidth low",
        _tests(PCIE_READ, PCIE_WRITE, PCIE_READ_ALL, PCIE_WRITE_ALL),
        "PCIE/LINK",
        f"check the link width and speed, then {_PCIE}",
        why="the PCIe link carries less than it should: wrong width, speed or a noisy path",
    ),
    "F12": Row(
        "in-box Ethernet link hang under load",
        (BUSBAR_LINK_FAULT, LINKS_PAIR, LINKS_SWEEP),
        "",
        "tt-smi -glx_reset and re-run; if the CCLs fail again, check the in-box Ethernet links of the tray that drops",
        why="an Ethernet link stalled under the load: the link or one of its two end chips",
    ),
    "F13": Row(
        "Ethernet trace ports down",
        (ETH_STATUS + "*",),
        "CHIP/BOARD",
        "a trace port stays inside the tray: replace that tray's board",
        _says("TRACE port"),
        why="an on-board trace port is down: inside the tray, no cable to swap",
    ),
    "F14": Row(
        "inter-host QSFP-DD link down or bad data",
        (ETH_STATUS + "*",),
        "PCIE/LINK",
        "reseat, then replace, the QSFP-DD cable on those ports",
        _says("QSFP-DD"),
        why="a faceplate QSFP-DD link is down or corrupt: cable first, then the two end ports",
    ),
    "F15": Row(
        "Ethernet core open timeout with the QSFP peer down",
        (END_FABRIC,),
        "",
        "check the QSFP-DD cable of the peer the open timed out on, then the two end ports",
        lambda c: c["status"] == FAIL
        and c.get("data", {}).get("core_open_timeout")
        and c["data"].get("qsfp_peer_down"),
        "the open waited on a link whose far end never came up: the cable or the peer's port, not this chip",
    ),
    "F16": Row(
        "fabric set-up hang or whole-box stall",
        (END_FABRIC,),
        "",
        "re-run; if it repeats, see end_fabric.log for the chip or link it names",
        lambda c: c["status"] == FAIL,  # a WARN is a stopped end-open and not a hang
        why="the fabric would not open after the reset: one chip or link blocking the whole mesh",
    ),
    "F18": Row(
        "numeric errors with vdd_min already raised",
        (BUSBAR_NUMERIC,),
        "CHIP/BOARD",
        "vdd_min is already raised: replace that tray's board",
        lambda c: min(_per_chip(c, "vdd_min_mv"), default=0) >= VMIN_RAISED_MV,
        why="numeric errors at a vdd_min already raised: margin no longer explains it",
    ),
    # F19 also covers numeric errors at Vmin (F17): same compare, same vdd_min repair.
    "F19": Row(
        "bf16/bf8 DIDT numeric errors",
        _tests(*DIDT_RUNNERS) + (BUSBAR_NUMERIC,),
        "CHIP/BOARD",
        _VMIN,
        why="the chip computed wrong at stock voltage: its margin, not its neighbour's",
    ),
    "F20": Row(
        f"numeric errors above {QUIET_MHZ} MHz",
        (BUSBAR_NUMERIC,),
        "CHIP/BOARD",
        _VMIN,
        lambda c: max(_per_chip(c, "aiclk_mhz"), default=0) > QUIET_MHZ,
        why="numeric errors above the quiet clock: voltage margin, not the clock",
    ),
    "F21": Row(
        "GDDR fault",
        GDDR,
        "CHIP/BOARD",
        _BOARD,
        why="the memory or its training failed on that chip",
    ),
    "F22": Row(
        "GDDR DBI errors on old firmware",
        (GDDR_DBI_FW,),
        "",
        "flash firmware 19.17.1 or newer to every chip, then re-run",
        why="old board firmware trips the DBI checks; firmware 19.17.1 fixes it",
    ),
    "F24": Row(
        "chip hangs under load",
        (BUSBAR_HANG,),
        "CHIP/BOARD",
        "tt-smi -glx_reset and re-run; if that chip hangs again, replace that tray's board",
        lambda c: bool(c.get("parts")),
        "a chip stopped answering under load while the others kept going: the chip or its power",
    ),
    "F25": Row(
        "host rebooted under load",
        (BUSBAR_REBOOT,),
        "POWER",
        "check the host's PSUs and power feed against the SEL",
        why="the host itself rebooted under load: its own power, not the devices",
    ),
    "F26": Row(
        "chip clock stays high at idle",
        (BUSBAR_QUIET_CLOCK,),
        "",
        "flash the same firmware bundle to every chip and re-run; if it repeats, replace that tray's board",
        why="the clock never settled to idle: firmware or a stuck PLL",
    ),
    "F27": Row(
        "overheating",
        (ASIC_THERMAL_PRECHECK,),
        "",
        "check that tray's fans and airflow",
        why="the chip was already too hot to load safely",
    ),
    "F28": Row(
        "PSU lost AC input",
        (PSU_AC_LOST,),
        "POWER",
        "check the AC feed and cord of the PSU the SEL names, then replace that PSU; re-run",
        why="a PSU lost its AC feed while the run was on",
    ),
    "F29": Row(
        "NOC data errors",
        _tests(NOC_INTEGRITY),
        "CHIP/BOARD",
        _BOARD,
        why="the NoC route dropped or corrupted data between chips",
    ),
    "F30": Row(
        "Ethernet bandwidth low",
        _tests(ETH_BANDWIDTH),
        "",
        "reseat, then replace, the cable on the slow link; a slow trace port points at that tray's board",
        why="an Ethernet link carries far less than its rate",
    ),
    "F31": Row(
        "Ethernet data corrupted",
        _tests(ETH_DATA_INTEGRITY),
        "",
        "replace the cable on the corrupting link; corruption on a trace port points at that tray's board",
        why="an Ethernet link delivers corrupted data",
    ),
    "F32": Row(
        "HSC poll gaps",
        (BUSBAR_HSC_POLL,),
        "",
        "the 12 V feed was not watched for the gaps: re-run; if they repeat, check the BMC's load and its I2C bus",
        why="the BMC was too busy to keep the 12 V watched",
    ),
    "F33": Row(
        "SEL thermal trip",
        (SEL_THERMAL,),
        "",
        "check the fans and airflow of the part the SEL names (power brick, PCIe retimer, PSU, inlet air)",
        why="a part hit its thermal trip during the run",
    ),
    "F34": Row(
        "whole box stalled under load",
        (BUSBAR_HANG,),
        "",
        "re-run the stage and capture the hung state of every chip before any reset; replace nothing on this alone",
        lambda c: not c.get("parts"),
        "every chip stopped together, none first (launch counts moved in lockstep): software or the fabric, not one chip",
    ),
    "F35": Row(
        "chip did not answer before the reset, recovered by it",
        (POST_RESET_STATE_STABLE,),
        "PCIE/LINK",
        f"re-run; if that chip again does not answer before a reset, {_PCIE}",
        _recovered,
        "the chip did not answer at the first snapshot and answered after every glx_reset: not a chip lost on reset",
    ),
    "F36": Row(
        "Ethernet links missing",
        _tests(ETH_LINK_UP, ETH_BANDWIDTH, ETH_DATA_INTEGRITY),
        "",
        "if the eth_links_up snapshot check passed, the missing links are QSFP ports: cable them, or run with "
        "--eth-expected-links 0 on a partly cabled system; else see that check's down ports",
        _missing_links,
        "chips came up with fewer Ethernet links than the run expects, so the test measured no link's bandwidth",
    ),
    "F37": Row(
        "test step hung",
        _tests(*TESTS, *PYTESTS, *BENCHES),
        "",
        "reset the boards (tt-smi -glx_reset) and re-run the step; if it hangs again, capture tt-triage while it "
        "hangs, before any reset",
        _timed_out,
        "the step stopped making progress and was killed at its time limit: a hang, not a data error; the steps "
        "after it ran on boards that may still be wedged",
    ),
}

# Known fault ids with no row of their own, and why.
NOT_DETECTED = {
    "F17": "numeric errors at a marginal Vmin: graded as F19",
    "F23": "GDDR address alias: graded as F21",
}

# A check no row names: what to do by its IP block.
DO_BY_IP = {
    "pcie": _PCIE,
    "eth": (
        "a QSFP port: reseat or replace its cable; a trace or cable cartridge (CC) port still down after a reset: "
        "the tray board or the CC; the same ports on every tray: a setup, firmware or layout cause, not a cable"
    ),
    "gddr": _BOARD,
    "fw": "flash the same firmware bundle to every chip",
    "thermal": "check that tray's fans and airflow",
}
DEFAULT_DO = "see the check's details and its log"


def _named(names: tuple[str, ...], name: str) -> bool:
    return any(name == n or (n.endswith("*") and name.startswith(n[:-1])) for n in names)


def _no_fault(check: dict) -> bool:
    """A check that names no fault of the unit: its test did not run, or failed only because testcases skipped."""
    return check.get("details", "").startswith("not run:") or bool((check.get("data") or {}).get(SKIPPED_ONLY))


def row_of(check: dict) -> tuple[str, Row | None]:
    """(id, row) of the fault a WARN/FAIL check reports, else ("", None); rows with a test go first.
    A test that did not run, or failed only for its skipped testcases, reports no fault."""
    if _no_fault(check):
        return "", None
    for tested in (True, False):
        for rid, row in ROWS.items():
            if (row.when is not None) == tested and _named(row.checks, check["name"]):
                if row.when is None or row.when(check):
                    return rid, row
    return "", None


def attribute_causes(report: dict, causes: dict[int, TrayCause]) -> None:
    """Give each WARN/FAIL lost-chip check its cause. A tray with a power finding (its tray_power cause, else a failed
    check caused by power, like a bus-bar HSC trip): that cause, its reading first in the details. With the tray's HSC
    read and no finding: a whole tray gone is PCIE/LINK, fewer chips CHIP/BOARD. A bus-bar hang in a step where a
    tray's HSC latched a trip or under-voltage is that tray's POWER, the hung chip (if one is named) being on it."""
    checks = [c for p in report["phases"].values() for c in p["checks"]]
    power = [c for c in checks if c["name"] == TRAY_POWER]
    unread = set(TRAYS) if not power else set()  # the trays whose 12 V feed was not judged
    for c in power:
        if c["status"] == SKIP or HSC_UNREAD in c["details"]:
            unread |= set(_trays(c)) or set(TRAYS)
    found = dict(causes)
    for c in checks:
        if c["status"] == FAIL and c.get("cause") == "POWER":
            for t in _trays(c):
                found.setdefault(t, TrayCause("POWER", c["details"], True, {}))
    latched = {  # tray -> the steps its HSC latched in
        t: set(c["data"]["steps"])
        for c in checks
        if _power_fail(c) and (c.get("data") or {}).get("steps")
        for t in _trays(c)
    }
    for c in checks:
        step = (c.get("data") or {}).get("step")
        if c["status"] != FAIL or c.get("cause") or c["name"] != BUSBAR_HANG or not step:
            continue
        if trays := [
            t for t in sorted(latched) if latched[t] & {step, "busbar"} and (not _trays(c) or t in _trays(c))
        ]:  # "busbar": a trip outside any part
            c["cause"] = "POWER"
            c["details"] = "; ".join(found[t].why for t in trays) + " — " + c["details"].replace(" -> CHIP/BOARD", "")
            if not c.get("parts"):  # no chip was named: the tray's chips stopped with its 12 V
                c["parts"] = [b for t in trays for b in tray_parts(t)]
    for c in checks:
        if c["status"] not in (FAIL, WARN) or c.get("cause") or not _named(LOST + RESET_LOST, c["name"]):
            continue
        trays = sorted(set(_trays(c)) & set(found))
        if trays:
            c["cause"] = found[trays[0]].cause
            c["details"] = "; ".join(found[t].why for t in trays) + " — " + c["details"]
        elif _trays(c) and not set(_trays(c)) & unread:
            c["cause"] = "PCIE/LINK" if max(_trays(c).values()) >= CHIPS_PER_TRAY else "CHIP/BOARD"


def _repair(check: dict, row: Row | None) -> str:
    """The repair (an external check's own, else its row's), with 'that tray' made the tray when every chip at fault
    is on one."""
    do = check.get("repair") or (
        row.do if row else DEFAULT_DO if _no_fault(check) else DO_BY_IP.get(check.get("ip", "other"), DEFAULT_DO)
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


def _qsfp_peer_down(report: dict, chips: Collection[str]) -> bool:
    """True when eth_status found a faceplate QSFP-DD link down on one of *chips*, the open's own chips: the open
    waited on a link whose far end never came up. A QSFP-DD link down on another chip is that chip's own fault
    and never turns an open timeout into a cable fault."""
    down = [
        item
        for p in report["phases"].values()
        for c in p["checks"]
        if c["name"] == f"{ETH_STATUS}links_down" and c["status"] in (FAIL, WARN)
        # the per-item texts live in the findings
        for item in [f["text"] for f in (c.get("data") or {}).get("findings", ())]
        if "QSFP-DD port" in item
    ]
    return any(chip in text for text in down for chip in chips)


def _stage_tag(name: str, c: dict) -> str:
    """A bus-bar fault names its step."""
    return f"{name}({c['name'].removeprefix('busbar_')})" if name == "busbar" else name


def verdict_lines(report: dict, known_dropped: Collection[int] = ()) -> list[str]:
    """Fault, Cause and Repair lines per WARN/FAIL check of a gating phase (one per check and chips, the stages that
    found it named, at most CAP per tray, FAILs first), the Evidence lines, one line per tray, the final verdict
    (INCOMPLETE when a gating phase errored or an HSC was not read and nothing failed; PASS when only warnings
    were found) and the repairs. A WARN's advice is a Note: line and never on the repair line, which names FAILs
    only. A fault only on a known dropped tray is not reported."""
    faults, stages, times, incomplete, unread, ran, setup = {}, {}, Counter(), [], set(), False, []
    for name, phase in report["phases"].items():
        if not phase.get("gates", True):
            continue
        error = phase.get("error")
        if error:
            incomplete.append(name)
        for c in phase["checks"]:
            ran |= c["status"] != SKIP
            if reason := (c.get("data") or {}).get(SETUP_ERROR):
                setup.append(f"Setup error: {c['name']}: {reason} (the stage did not run; no fault of the unit)")
            if c["name"] == TRAY_POWER and (c["status"] == SKIP or HSC_UNREAD in c["details"]):
                unread |= set(_trays(c)) or set(TRAYS)
            if error and c["details"] == error:
                continue  # the crash itself: INCOMPLETE below, not a fault of the unit
            if (
                c["name"] == END_FABRIC
                and c["status"] == FAIL
                and (c.get("data") or {}).get("core_open_timeout")
                # F15: the open's core timeout and a QSFP link down on it. FAIL only: core_open_timeout is also
                # set on a WARN (a wall stopped early with the timeout text in its output), which is not a hang.
                and _qsfp_peer_down(report, _chips(c))
            ):
                c = {**c, "data": {**(c.get("data") or {}), "qsfp_peer_down": True}}
            key = (c["name"], c["status"], tuple(c.get("parts") or ()))
            trays = set(_trays(c))
            # A setup error is no fault of the unit, unless the check also FAILed on what did run.
            if (
                c["status"] in (FAIL, WARN)
                and not (reason and c["status"] != FAIL)
                and not (trays and trays <= set(known_dropped))
            ):
                faults.setdefault(key, c)
                times[key] += 1
                if name not in stages.setdefault(key, []):
                    # A bus-bar fault names its step in the stage tag (the check name is busbar_<step>).
                    stages[key].append(_stage_tag(name, c))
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
        if c["status"] == FAIL:  # a WARN's advice is a Note on its fault, never on the repair line
            repairs.setdefault(do, []).append(i)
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
            lines.append(f"  What: {row.why}")  # what the finding means, in one sentence
        lines.append(f"  {'Repair' if c['status'] == FAIL else 'Note'}: {do}")
    lines += [f"  ... {n} more fault(s) on UBB{t}: all are in the report's checks" for t, n in sorted(hidden.items())]
    # One line per fault family with a fault. A fault joins the family of its
    # row's cause class; a row with no cause class joins by its checks' IP block (eth, gddr, thermal).
    fam = Counter()
    for k in faults:
        rid, row = rows[k]
        cause = faults[k].get("cause") or (row.cause if row else "")
        ip = "PCIE/LINK" if faults[k].get("ip") == "pcie" else faults[k].get("ip", "other")
        fam["numeric" if rid in NUMERIC_ROWS else cause or ip] += 1
    lines += [f"Family {FAMILY_NAME.get(k, k)}: {n} fault(s)" for k in FAMILY_ORDER if (n := fam.get(k))]

    captures = report["phases"].get("captures", {}).get("checks", [])
    lines += [f"Evidence: {_one_line(c, 200)}" for c in captures if c["status"] == WARN]
    lines += setup
    lines += _tray_lines(
        list(faults.values()), known_dropped, unread, incomplete + ["a setup-error stage"] * bool(setup), ran
    )

    n_fail = sum(c["status"] == FAIL for c in faults.values())
    if n_fail:
        by = ", ".join(f"{k} {by_cause[k]}" for k in CAUSES if by_cause[k])
        final = f"FAIL: {n_fail} fault(s)" + (f" ({by})" if by else "")
        final += f", {len(faults) - n_fail} warning(s)" if len(faults) > n_fail else ""
    elif incomplete or unread or setup:
        why = [f"{', '.join(incomplete)} did not finish"] * bool(incomplete) + ["HSC not read"] * bool(unread)
        why += [f"{len(setup)} stage(s) could not run (setup error)"] * bool(setup)
        final = f"INCOMPLETE (not a fault): {', '.join(why)}"
    elif not ran:
        final = "NOT RUN: no check ran"
    elif faults:
        final = f"PASS: no fault found during this run ({len(faults)} warning(s) above)"
    else:
        final = "PASS"
    # FAIL repairs only; faults with the same repair share one entry.
    todo = [f"Fault {', '.join(map(str, ids))}: {do}" for do, ids in repairs.items()]
    return lines + [f"Final verdict: {final}", f"Repair recommendation: {'; '.join(todo) or 'none'}"]
