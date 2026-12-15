# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the read-only ethernet counter probes: core listing, register and L1 reads driven by the
tt-llk tables, card busy check. Nothing here writes a device register or L1.
"""

import os
import re
import sys
from pathlib import Path

# probe_common.py is in the parent directory and tt_llk_perf is next to it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import probe_common  # noqa: E402
from tt_llk_perf import headers  # noqa: E402

FAILED_READ = 0xFFFFFFFF
_FIRMWARE_HEADER = (
    Path(__file__).resolve().parents[3]
    / "hw"
    / "inc"
    / "internal"
    / "tt-1xx"
    / "blackhole"
    / "eth_fw_api.h"
)


def _blackhole_pcs_status():
    """Address of the PCS status register as the firmware header defines it; the public ISA does not document it. None
    outside a tt-metal checkout."""
    if not _FIRMWARE_HEADER.is_file():
        return None
    match = re.search(
        r"#define\s+ETH_CORE_A_ETH_CTRL_A_PCS_STATUS_REG_ADDR\s+(0[xX][0-9a-fA-F]+)",
        _FIRMWARE_HEADER.read_text(),
    )
    return int(match.group(1), 0) if match else None


BLACKHOLE_PCS_STATUS = _blackhole_pcs_status()


card_busy = probe_common.card_busy
executable = probe_common.executable
fail = probe_common.fail


def require_idle_cards():
    """Exits when any card has its device node open: exalens and the unit test open every card of the system."""
    nodes = sorted(
        os.path.join("/dev/tenstorrent", n)
        for n in os.listdir("/dev/tenstorrent")
        if n.isdigit()
    )
    busy = [node for node in nodes if card_busy(node)]
    if busy:
        fail(f"open by another process, not running: {', '.join(busy)}")


class Cards:
    """Every ethernet core of every chip exalens sees, read through exalens with its safe mode on. Call
    require_idle_cards() first: exalens opens all cards."""

    def __init__(self):
        from ttexalens.tt_exalens_init import init_ttexalens

        self.context = init_ttexalens(safe_mode=True)
        self.devices = list(self.context.devices.values())

    def arch(self, device):
        if device.is_blackhole():
            return "blackhole"
        if device.is_wormhole():
            return "wormhole"
        fail(f"unsupported architecture of device {device.id}")

    def eth_cores(self, device):
        from ttexalens.coordinate import OnChipCoordinate

        return [
            OnChipCoordinate.create(loc.to_str("noc0"), device, "noc0")
            for loc in device.get_block_locations("eth")
        ]


def link_up(arch, core):
    """Live link state; Blackhole only, from the PCS status register (1 means up). None when the register address is
    not known, which is the case outside a tt-metal checkout."""
    if arch != "blackhole" or BLACKHOLE_PCS_STATUS is None:
        return None
    return core.noc_read32(BLACKHOLE_PCS_STATUS) == 1


def queue_registers(arch):
    """[(name, queue, address)] of every queue register of the tables."""
    layout = headers.eth_layout(arch)
    out = []
    for name, offset in headers.eth_tx_queue_table(arch):
        for q in range(layout.num_txq):
            out.append((name, q, layout.txq_base + q * layout.queue_stride + offset))
    for name, offset in headers.eth_rx_queue_table(arch):
        for q in range(layout.num_rxq):
            out.append((name, q, layout.rxq_base + q * layout.queue_stride + offset))
    return out


def read_u64(core, address, high_first=False):
    first = core.noc_read32(address)
    second = core.noc_read32(address + 4)
    return (first << 32 | second) if high_first else (second << 32 | first)


def snapshot(arch, core):
    """{(name, queue): value} of every queue register and L1 value of one core; queue is -1 for no queue."""
    values = {}
    for name, q, address in queue_registers(arch):
        values[(name, q)] = core.noc_read32(address)
    for entry in headers.eth_l1_table(arch):
        if entry.words == 1:
            values[(entry.name, entry.queue)] = core.noc_read32(entry.address)
        else:
            values[(entry.name, entry.queue)] = read_u64(
                core, entry.address, entry.high_first
            )
    return values
