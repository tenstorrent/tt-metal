# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""BH Galaxy 6U topology: BDF <-> physical slot, ETH port wiring, board revisions.

Constants sourced from tt-system-firmware and tt-smi (see comments).
"""
from __future__ import annotations

import re

# BH Galaxy 6U bus-byte high-nibble -> tray number.
# tt-smi/tt_smi/constants.py:BH_UBB_BUS_IDS = {1: 0x00, 2: 0x40, 3: 0xC0, 4: 0x80}
# Note non-monotonic: 0xC -> 3, 0x8 -> 4.
UBB_NIBBLE_TO_TRAY = {0x0: 1, 0x4: 2, 0xC: 3, 0x8: 4}
TRAY_TO_UBB_NIBBLE = {v: k for k, v in UBB_NIBBLE_TO_TRAY.items()}


def expected_bdf(tray: int, asic_loc: int) -> str:
    """Reconstruct the expected PCIe BDF for a given (tray, asic_loc) physical slot."""
    return f"0000:{TRAY_TO_UBB_NIBBLE[tray]:x}{asic_loc:x}:00.0"


# A PCIe BDF in free text, e.g. a check's findings.
BDF_RE = re.compile(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b", re.IGNORECASE)
SHORT_BDF = re.compile(r"(?<![0-9a-f:])([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\b", re.IGNORECASE)  # '84:00.0', no PCI domain


def parse_bdf_physical(bdf: str) -> tuple[int, int] | None:
    """Parse a BDF '0000:XY:00.0' into (tray, asic_loc). None if unparseable."""
    m = re.match(r"^[0-9a-f]+:([0-9a-f])([0-9a-f]):", bdf or "", re.IGNORECASE)
    if not m:
        return None
    tray = UBB_NIBBLE_TO_TRAY.get(int(m.group(1), 16))
    if tray is None:
        return None
    return tray, int(m.group(2), 16)


def format_bdf(bdf: str) -> str:
    """'0000:46:00.0' -> '0000:46:00.0 (UBB2/U6)'. Falls back to raw bdf if unparseable."""
    pos = parse_bdf_physical(bdf)
    if pos is None:
        return bdf
    tray, asic = pos
    return f"{bdf} (UBB{tray}/U{asic})"


EXPECTED_CHIP_COUNT = 32
EXPECTED_BDFS = tuple(expected_bdf(tray, asic) for tray in range(1, 5) for asic in range(1, 9))


def name_chips(texts) -> list[str]:
    """Every Galaxy chip the texts mention, once each, as format_bdf names it, also where a text writes the BDF
    without its domain ('46:00.0'); BDFs that are not a chip (root ports, NICs) are left out."""
    bdfs = (b for t in texts for b in BDF_RE.findall(SHORT_BDF.sub(r"0000:\1", t)))
    return list(dict.fromkeys(format_bdf(b) for b in bdfs if b.lower() in EXPECTED_BDFS))


# Per-ASIC eth port classification on a BH Galaxy UBB.
# Keys are ASIC_LOCATION (1..8 within a UBB). Each value is the port-index
# bitmask for its connection type. Ports are ETH0..ETH11 (bits 0..11).
# Effective per-chip mask = bitmask & ENABLED_ETH (some ports are muxed off
# per chip — the table is the wiring intent, ENABLED_ETH is what FW actually
# brings up). User-confirmed mapping (outlogix / Adam C's org).
ETH_QSFP_BY_ASIC: dict[int, int] = {
    1: 0xC0F,  # ETH0-3, ETH10-11
    2: 0xC03,  # ETH0-1, ETH10-11
    3: 0xC03,  # ETH0-1, ETH10-11
    4: 0xC03,  # ETH0-1, ETH10-11
    5: 0xC0C,  # ETH2-3, ETH10-11
    6: 0xC00,  # ETH10-11
    7: 0xC00,  # ETH10-11
    8: 0xC00,  # ETH10-11
}
ETH_INTERNAL_BY_ASIC: dict[int, int] = {
    1: 0x3F0,  # ETH4-9
    2: 0x3FC,  # ETH2-9
    3: 0x3FC,  # ETH2-9
    4: 0x38C,  # ETH2-3, ETH7-9
    5: 0x073,  # ETH0-1, ETH4-6
    6: 0x07F,  # ETH0-6
    7: 0x07F,  # ETH0-6
    8: 0x00F,  # ETH0-3
}
# ExaMAX (passive + retimer combined — treated as one category per spec).
ETH_EXAMAX_BY_ASIC: dict[int, int] = {
    1: 0x000,
    2: 0x000,
    3: 0x000,
    4: 0x070,  # ETH4-6 (retimer)
    5: 0x380,  # ETH7-9 (passive)
    6: 0x380,  # ETH7-9 (passive)
    7: 0x380,  # ETH7-9 (passive)
    8: 0x3F0,  # ETH4-6 (retimer) + ETH7-9 (passive)
}

# Every ETH port of one BH Galaxy UBB, the same on all four: (port type, port id) ->
# its lanes as (ASIC_LOCATION, eth channel). tt-metal's tools/scaleout/board/board.cpp,
# UBB_BLACKHOLE. The channel is the logical one triage reports (the N of an eth core's
# "(e0,N)"), not an ETH_* index of the tables above. QSFP_DD ports take a cable; the
# board traces and cable cartridges (CC, board.cpp's LINKING_BOARD) are built in, so every Galaxy has those links
# whatever its cabling.
UBB_ETH_PORTS: dict[tuple[str, int], tuple[tuple[int, int], ...]] = {
    ("QSFP_DD", 1): ((5, 2), (5, 3)),
    ("QSFP_DD", 2): ((1, 2), (1, 3)),
    ("QSFP_DD", 3): ((1, 0), (1, 1)),
    ("QSFP_DD", 4): ((2, 0), (2, 1)),
    ("QSFP_DD", 5): ((3, 0), (3, 1)),
    ("QSFP_DD", 6): ((4, 0), (4, 1)),
    ("QSFP_DD", 7): ((1, 8), (2, 8)),
    ("QSFP_DD", 8): ((5, 8), (6, 8)),
    ("QSFP_DD", 9): ((3, 8), (4, 8)),
    ("QSFP_DD", 10): ((7, 8), (8, 8)),
    ("QSFP_DD", 11): ((1, 9), (2, 9)),
    ("QSFP_DD", 12): ((5, 9), (6, 9)),
    ("QSFP_DD", 13): ((3, 9), (4, 9)),
    ("QSFP_DD", 14): ((7, 9), (8, 9)),
    ("LINKING_BOARD_1", 1): ((5, 6), (5, 7)),
    ("LINKING_BOARD_1", 2): ((6, 6), (6, 7)),
    ("LINKING_BOARD_2", 1): ((7, 6), (7, 7)),
    ("LINKING_BOARD_2", 2): ((8, 6), (8, 7)),
    ("LINKING_BOARD_3", 1): ((8, 4), (8, 5)),
    ("LINKING_BOARD_3", 2): ((4, 4), (4, 5)),
    ("TRACE", 1): ((5, 0), (5, 1)),
    ("TRACE", 2): ((1, 6), (1, 7)),
    ("TRACE", 3): ((5, 4), (5, 5)),
    ("TRACE", 4): ((6, 2), (6, 3)),
    ("TRACE", 5): ((1, 4), (1, 5)),
    ("TRACE", 6): ((2, 2), (2, 3)),
    ("TRACE", 7): ((6, 0), (6, 1)),
    ("TRACE", 8): ((2, 6), (2, 7)),
    ("TRACE", 9): ((6, 4), (6, 5)),
    ("TRACE", 10): ((7, 2), (7, 3)),
    ("TRACE", 11): ((2, 4), (2, 5)),
    ("TRACE", 12): ((3, 2), (3, 3)),
    ("TRACE", 13): ((7, 0), (7, 1)),
    ("TRACE", 14): ((3, 6), (3, 7)),
    ("TRACE", 15): ((7, 4), (7, 5)),
    ("TRACE", 16): ((8, 2), (8, 3)),
    ("TRACE", 17): ((3, 4), (3, 5)),
    ("TRACE", 18): ((4, 2), (4, 3)),
    ("TRACE", 19): ((8, 0), (8, 1)),
    ("TRACE", 20): ((4, 6), (4, 7)),
}
UBB_ETH_PORT_OF: dict[tuple[int, int], tuple[str, int]] = {
    lane: port for port, lanes in UBB_ETH_PORTS.items() for lane in lanes
}
QSFP_PORT_IDS: tuple[int, ...] = tuple(sorted(pid for ptype, pid in UBB_ETH_PORTS if ptype == "QSFP_DD"))


def format_port(ptype: str, pid: int) -> str:
    """('QSFP_DD', 5) -> 'QSFP-DD port 5'; ('TRACE', 9) -> 'TRACE port 9'; ('LINKING_BOARD_2', 1) -> 'CC2 port 1'."""
    return f"{'QSFP-DD' if ptype == 'QSFP_DD' else cc_name(ptype)} port {pid}"


def cc_name(ptype: str) -> str:
    """Blackhole calls board.cpp's LINKING_BOARD_<n> connectors cable cartridges: 'CC<n>'."""
    return ptype.replace("LINKING_BOARD_", "CC")


def format_link_end(bdf: str, channel: int) -> str:
    """One end of an ETH link: '0000:46:00.0 (UBB2/U6) ch4, QSFP-DD port 5'.
    The port is left out when the chip's place or the channel's wiring is not known."""
    pos = parse_bdf_physical(bdf)
    port = UBB_ETH_PORT_OF.get((pos[1], channel)) if pos else None
    return f"{format_bdf(bdf)} ch{channel}" + (f", {format_port(*port)}" if port else "")


# BH Galaxy board ID prefixes → hardware revision.
# board_id source: tt-smi -s `device_info[].board_info.board_id` (hex string).
# Spec: BH Galaxy Revisions Comparison Table.
# RevA/B silicon: GDDR runs at 14G, host-PCIe at Gen4.
# RevC silicon:   GDDR runs at 16G, host-PCIe at Gen5.
# Mixing the wrong expected values on the wrong rev is unsafe (RevC commands
# on RevA/B hardware can brick the board), so we gate the rev-dependent checks
# below and FAIL if the rev can't be unambiguously detected.
BOARD_ID_PREFIX_REVAB = "00000471"
BOARD_ID_PREFIX_REVC = "00000473"
# Revision digit 4 (board_id bits [35:32]) of the UBB board id: tools/scaleout/node/node.cpp
# takes any digit >= 3 as BH_GALAXY_REV_C, and a galaxy whose UBB board ids start 0x474
# runs its GDDR at 16G and trains its host links at Gen5, as RevC does, so it gets its own label.
BOARD_ID_PREFIX_UBB_REV4 = "00000474"
BOARD_REV_EXPECTATIONS = {
    "RevA/B": {"gddr_speed": "14G", "pcie_gen": 4, "board_id_prefix": BOARD_ID_PREFIX_REVAB},
    "RevC": {"gddr_speed": "16G", "pcie_gen": 5, "board_id_prefix": BOARD_ID_PREFIX_REVC},
    "UBB-rev4": {"gddr_speed": "16G", "pcie_gen": 5, "board_id_prefix": BOARD_ID_PREFIX_UBB_REV4},
}
# A galaxy may carry boards of several revisions whose expectations are the same (0x473 and 0x474
# trays side by side). Its label joins their table labels in table order.
REV_LABEL_SEP = " + "


def rev_labels(label: str) -> list[str]:
    """The BOARD_REV_EXPECTATIONS keys a board_rev label names (one, or several for a mixed galaxy)."""
    return label.split(REV_LABEL_SEP)


def rev_expectations(label: str) -> dict:
    """The expected values for a board_rev label. A mixed label only exists when its parts agree on all of them."""
    return {k: v for k, v in BOARD_REV_EXPECTATIONS[rev_labels(label)[0]].items() if k != "board_id_prefix"}
