# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The NOC integrity tool's own hang lines (tools/diagnostics/noc_integrity). It runs in slow dispatch, so a wedged NOC
leaves no triage CSV: the tool names the chip itself when its host read of a source times out or fails, then exits."""

import re

from .chips import Chip
from .devices import _BDF, _identity_by_bdf, identity

# "NOC integrity: chip <metal id> (<where>) timed out|failed pass <p> NOC<n> batch <b>[ (<launch>)]: ..." and
# "NOC FAILURE SUMMARY: wedged chips: chip <metal id> (<where>) noc ...". where is
# "UBB<tray> ASIC<n> /dev/tenstorrent/<N> <BDF>", or "pci <N>" when the test could not read the cluster descriptor.
# Mismatch and barrier-failure lines ("NOC mismatch: chip ...", "NOC failure: chip ...") are ND, not a hang.
_HANG = re.compile(
    r"NOC integrity: chip (\d+) \(([^)]*)\) (?:timed out|failed) pass "
    r"|NOC FAILURE SUMMARY: wedged chips: chip (\d+) \(([^)]*)\)"
)


def noc_hang_devices(
    text: str, chips: dict[int, Chip], dev_override: int | None = None
) -> tuple[list[dict], list[str]]:
    """Each chip the NOC integrity test logged as wedged, hung: True, joined to the chip snapshot by the BDF in its
    location when the line has one (as nd_report_devices), else by its metal id. dev_override: the parent's chip id for
    a child process that sees itself as chip 0."""
    devices, warnings = {}, []
    for m in _HANG.finditer(text):
        logged, where = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        dev = int(logged) if dev_override is None else dev_override
        if dev in devices:
            continue
        ident = identity(dev, chips)
        bdf = re.search(_BDF, where)
        if bdf and bdf.group(0) != ident.get("bdf"):
            if "bdf" in ident:
                warnings.append(
                    f"device {dev}: log says bdf {bdf.group(0)}, chip snapshot says {ident['bdf']}; kept the log's"
                )
            ident = _identity_by_bdf(dev, bdf.group(0), chips)
        devices[dev] = {**ident, "hung": True}
    return [devices[d] for d in sorted(devices)], warnings


def noc_hang_reason(devices: list[dict]) -> str:
    return "NOC hang on " + ", ".join(f"chip {d['dev']}" + (f" ({d['bdf']})" if "bdf" in d else "") for d in devices)
