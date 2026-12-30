#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    check_pcie_health

Description:
    PCIe link state and error counters of every device the host reaches over PCIe, one row per device.
    Everything is read from sysfs (/sys/bus/pci/devices/<BDF>) of the host the device is in, through
    tt-exalens' file access, so with --remote-exalens it is the server's sysfs. The chip itself is not
    accessed, so a device that stopped answering earlier in the triage run gets its row too.

    Link Speed and Link Width are what the link trained to; Max Speed and Max Width are what the card
    supports.

    Correctable, Non-fatal and Fatal are the kernel's Advanced Error Reporting (AER) totals for the
    device since the kernel enumerated it: a reboot, or a remove and rescan of the device, starts them
    again. They count errors, not bytes. A non-fatal or fatal error fails the check: a transaction was
    lost or the link went down.

    The Bridge columns give the same totals for the port the device is plugged into, where the kernel
    exposes them. An error on a link is often logged on one side only.

    A device with no PCI address (one reached over Ethernet) has no row. If sysfs does not show the
    device, for example in a container without it, there is no row and the script warns.

Owner:
    onenezicTT
"""

from dataclasses import dataclass

from ttexalens.context import Context
from ttexalens.device import Device
from ttexalens.server import FileAccessApi

from run_checks import run as get_run_checks
from triage import ScriptConfig, log_check_device, log_warning_device, run_script, triage_field

script_config = ScriptConfig(depends=["run_checks"])

PCI_DEVICES = "/sys/bus/pci/devices"
# File of the kernel's AER statistics -> the line that holds its total
AER_FILES = {
    "correctable": ("aer_dev_correctable", "TOTAL_ERR_COR"),
    "nonfatal": ("aer_dev_nonfatal", "TOTAL_ERR_NONFATAL"),
    "fatal": ("aer_dev_fatal", "TOTAL_ERR_FATAL"),
}


@dataclass
class AerCounts:
    total: int | None  # None: the kernel does not expose this file for the device
    detail: str | None  # the kinds of error that are not zero, for example "BadTLP 3, Timeout 1"


@dataclass
class PcieHealthRow:
    pci_bdf: str = triage_field("PCI BDF")
    link_speed: str | None = triage_field("Link Speed")
    max_speed: str | None = triage_field("Max Speed")
    link_width: int | None = triage_field("Link Width")
    max_width: int | None = triage_field("Max Width")
    correctable: int | None = triage_field("Correctable")
    nonfatal: int | None = triage_field("Non-fatal")
    fatal: int | None = triage_field("Fatal")
    bridge: str | None = triage_field("Bridge")
    bridge_correctable: int | None = triage_field("Bridge Correctable")
    bridge_nonfatal: int | None = triage_field("Bridge Non-fatal")
    bridge_fatal: int | None = triage_field("Bridge Fatal")
    correctable_detail: str | None = triage_field("Correctable Detail", verbose=1)
    uncorrected_detail: str | None = triage_field("Uncorrected Detail", verbose=1)


def read_text(file_api: FileAccessApi, path: str) -> str | None:
    """A sysfs file of the host the device is in: this host, or the server's with --remote-exalens."""
    try:
        return file_api.get_file(path).strip()
    except Exception:
        return None


def read_int(file_api: FileAccessApi, path: str) -> int | None:
    text = read_text(file_api, path)
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def read_aer(file_api: FileAccessApi, device_path: str, kind: str) -> AerCounts:
    """One AER statistics file: a line per kind of error, "<name> <count>", and a last line with the total."""
    file_name, total_name = AER_FILES[kind]
    text = read_text(file_api, f"{device_path}/{file_name}")
    if text is None:
        return AerCounts(None, None)
    total = 0
    found_total = False
    kinds = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        if parts[0] == total_name:
            total, found_total = int(parts[1]), True
        elif int(parts[1]):
            kinds.append(f"{parts[0]} {parts[1]}")
    if not found_total:
        total = sum(int(kind.split()[1]) for kind in kinds)
    return AerCounts(total, ", ".join(kinds) or None)


def pci_address(file_api: FileAccessApi, device_path: str) -> str | None:
    """The PCI address in the uevent file of a sysfs directory, or None if it is not a PCI device's."""
    for line in (read_text(file_api, f"{device_path}/uevent") or "").splitlines():
        if line.startswith("PCI_SLOT_NAME="):
            return line.split("=", 1)[1]
    return None


def check_pcie_health(device: Device, pci_bdfs: dict[int, str], file_api: FileAccessApi) -> PcieHealthRow | None:
    bdf = pci_bdfs.get(device.id)
    if not bdf:
        return None
    device_path = f"{PCI_DEVICES}/{bdf}"
    if pci_address(file_api, device_path) is None:
        log_warning_device(device, f"PCI device {bdf} is not visible in {PCI_DEVICES}: its PCIe state cannot be read.")
        return None

    link_speed = read_text(file_api, f"{device_path}/current_link_speed")
    max_speed = read_text(file_api, f"{device_path}/max_link_speed")
    link_width = read_int(file_api, f"{device_path}/current_link_width")
    max_width = read_int(file_api, f"{device_path}/max_link_width")
    correctable = read_aer(file_api, device_path, "correctable")
    nonfatal = read_aer(file_api, device_path, "nonfatal")
    fatal = read_aer(file_api, device_path, "fatal")

    # The port the device is plugged into is the directory above the device's own; the path goes through the
    # device's symlink, so ".." lands there. On a root bus that directory is not a PCI device.
    bridge_path = f"{device_path}/.."
    bridge = pci_address(file_api, bridge_path)
    bridge_correctable = read_aer(file_api, bridge_path, "correctable") if bridge else AerCounts(None, None)
    bridge_nonfatal = read_aer(file_api, bridge_path, "nonfatal") if bridge else AerCounts(None, None)
    bridge_fatal = read_aer(file_api, bridge_path, "fatal") if bridge else AerCounts(None, None)

    uncorrected = (nonfatal.total or 0) + (fatal.total or 0) + (bridge_nonfatal.total or 0) + (bridge_fatal.total or 0)
    uncorrected_detail = "; ".join(
        f"{where} {kind}: {counts.detail}"
        for where, kind, counts in (
            ("device", "non-fatal", nonfatal),
            ("device", "fatal", fatal),
            ("bridge", "non-fatal", bridge_nonfatal),
            ("bridge", "fatal", bridge_fatal),
        )
        if counts.detail
    )
    log_check_device(
        device,
        uncorrected == 0,
        f"PCI device {bdf}: [error]{nonfatal.total or 0}[/] non-fatal and [error]{fatal.total or 0}[/] fatal PCIe errors "
        f"on the device, {bridge_nonfatal.total or 0} and {bridge_fatal.total or 0} on its bridge, since the host "
        f"enumerated them ({uncorrected_detail or 'no detail'}). A transaction was lost or the link went down.",
    )

    return PcieHealthRow(
        pci_bdf=bdf,
        link_speed=link_speed,
        max_speed=max_speed,
        link_width=link_width,
        max_width=max_width,
        correctable=correctable.total,
        nonfatal=nonfatal.total,
        fatal=fatal.total,
        bridge=bridge,
        bridge_correctable=bridge_correctable.total,
        bridge_nonfatal=bridge_nonfatal.total,
        bridge_fatal=bridge_fatal.total,
        correctable_detail=correctable.detail,
        uncorrected_detail=uncorrected_detail or None,
    )


def run(args, context: Context):
    run_checks = get_run_checks(args, context)
    pci_bdfs = context.cluster_descriptor.get_chip_pci_bdfs()
    return run_checks.run_per_device_check(
        lambda device: check_pcie_health(device, pci_bdfs, context.file_api), include_broken_devices=True
    )


if __name__ == "__main__":
    run_script()
