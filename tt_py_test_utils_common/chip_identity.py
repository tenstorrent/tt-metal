# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Physical identity of each chip: UBB tray, ASIC position, tray serial, PCIe BDF and ASIC ID.

Device ids renumber across boots and link changes, so a log that names only a device id cannot be tied back to a
die. The tray serial and ASIC ID are what syseng needs to pull a part. Everything except the serials comes from the
UMD cluster descriptor; the serials come from the BMC FRU (see bmc_fru.read_fru). Without the FRU, the tray and
system serials are omitted and the rest is logged.
"""

import socket
from pathlib import Path

from loguru import logger

from tt_py_test_utils_common.bmc_fru import fru_by_name, parse_fru_print, read_fru, system_serial, tray_serial

# PCI bus high nibble -> UBB tray slot, as in UMD's ClusterDescriptor::get_tray_id.
UBB_TRAY_BUS_IDS = {"ubb_wormhole": (0xC0, 0x80, 0x00, 0x40), "ubb_blackhole": (0x00, 0x40, 0xC0, 0x80)}
UBB_TRAY_BUS_IDS["ubb_blackhole_cf"] = UBB_TRAY_BUS_IDS["ubb_blackhole"]


def chip_identities(chips, cluster_yaml=None):
    """({device id: identity dict}, host line). cluster_yaml: the UMD cluster descriptor text, read from ttnn when
    None. Never raises; a chip it cannot place maps to {}."""
    import yaml

    host = socket.gethostname()
    try:
        if cluster_yaml is None:
            from tt_py_test_utils_common.metal_env_provider import serialized_cluster_descriptor, shared_provider

            with serialized_cluster_descriptor(shared_provider().active_env) as path:
                cluster_yaml = Path(path).read_text()
        # BaseLoader keeps every value a string; YAML 1.1 would read a BDF like 0000:01:00.0 as a number.
        desc = yaml.load(cluster_yaml, Loader=yaml.BaseLoader)
        if not isinstance(desc, dict):
            raise ValueError("empty cluster descriptor")
        text, source = read_fru()
        frus = fru_by_name(parse_fru_print(text))
        board_type = {}
        for board in desc.get("boards") or []:
            fields = {k: v for entry in board for k, v in entry.items()}
            for c in fields.get("chips") or []:
                board_type[str(c)] = str(fields.get("board_type", "")).lower()
        ids = {}
        for c in chips:
            k = str(c)
            uid = (desc.get("chip_unique_ids") or {}).get(k)
            bus = (desc.get("chip_to_bus_id") or {}).get(k)
            bus = int(bus, 16) if bus is not None else None
            trays = UBB_TRAY_BUS_IDS.get(board_type.get(k), UBB_TRAY_BUS_IDS["ubb_blackhole"])
            ubb = trays.index(bus & 0xF0) + 1 if bus is not None and (bus & 0xF0) in trays else None
            pos = (desc.get("asic_locations") or {}).get(k)
            ids[c] = {
                "ubb": ubb,
                "asic_pos": int(pos) if pos is not None else (bus & 0x0F if bus is not None else None),
                "tray_serial": tray_serial(frus, ubb) if ubb else None,
                "bdf": (desc.get("chip_pci_bdfs") or {}).get(k),
                "asic_id": f"0x{int(uid, 0):016x}" if uid is not None else None,
            }
        host_line = f"{host} system serial {system_serial(frus) or 'unknown'} (FRU from {source})"
    except Exception as e:
        logger.warning(f"ASIC identity unavailable, chips reported by device id only: {type(e).__name__}: {e}")
        return {c: {} for c in chips}, host
    return ids, host_line


def ident_str(ident):
    """One line for logs, e.g. UBB4 ASIC8 tray_serial=T38S7TBA... 0000:c6:00.0 asic_id=0x09d1..."""
    if not ident:
        return "asic unknown"
    parts = [f"UBB{ident['ubb']} ASIC{ident['asic_pos']}" if ident.get("ubb") else None]
    parts += [f"tray_serial={ident['tray_serial']}" if ident.get("tray_serial") else None, ident.get("bdf")]
    parts += [f"asic_id={ident['asic_id']}" if ident.get("asic_id") else None]
    return " ".join(p for p in parts if p) or "asic unknown"


def log_chip_identities(chips):
    """Log one `asic map` line for the host and one per chip; return (identities, host line) for the report."""
    ids, host_line = chip_identities(chips)
    logger.info(f"asic map: host {host_line}")
    for c in chips:
        logger.info(f"asic map: chip {c} = {ident_str(ids.get(c))}")
    return ids, host_line
