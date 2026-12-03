# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Physical identity of each chip: UBB tray, ASIC position, tray serial, PCIe BDF and ASIC ID.

Device ids renumber across boots and link changes, so a log that names only a device id cannot be tied back to a
die. The tray serial and ASIC ID are what syseng needs to pull a part. Everything except the serials comes from the
UMD cluster descriptor; the serials come from the BMC FRU, which needs root (`sudo -n ipmitool fru print`) or a
saved copy named by TT_FRU_FILE. Without either, the tray and system serials are omitted and the rest is logged.
"""

import functools
import os
import socket
import subprocess
from pathlib import Path

from loguru import logger

# PCI bus high nibble -> UBB tray slot, as in UMD's ClusterDescriptor::get_tray_id.
UBB_TRAY_BUS_IDS = {"ubb_wormhole": (0xC0, 0x80, 0x00, 0x40), "ubb_blackhole": (0x00, 0x40, 0xC0, 0x80)}
UBB_TRAY_BUS_IDS["ubb_blackhole_cf"] = UBB_TRAY_BUS_IDS["ubb_blackhole"]


def parse_fru(text):
    """{FRU name: {field: value}} from `ipmitool fru print` output. ipmitool prints an empty field as ---."""
    frus, cur = {}, None
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key, val = key.strip(), val.strip()
        if key == "FRU Device Description":
            cur = frus.setdefault(val.split(" (")[0], {})
        elif cur is not None and val and val != "---":
            cur.setdefault(key, val)
    return frus


@functools.cache
def read_fru(query_bmc=True):
    """(`ipmitool fru print` text, source). Cached: the BMC takes tens of seconds to answer."""
    path = os.environ.get("TT_FRU_FILE")
    if path and os.path.exists(path):
        return Path(path).read_text(), path
    if not query_bmc:
        return "", "none (TT_FRU_FILE not set)"
    cmd = ["ipmitool", "fru", "print"]
    if os.geteuid() != 0:
        # -n: fail at once instead of waiting on a password prompt.
        cmd = ["sudo", "-n"] + cmd
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "", f"none ({type(e).__name__})"
    # ipmitool exits non-zero when any one FRU is unreadable, so judge by the output.
    if "FRU Device Description" in r.stdout:
        return r.stdout, " ".join(cmd)
    return "", f"none ({(r.stderr.strip().splitlines() or ['no output'])[-1]})"


def system_serial(frus):
    """The Galaxy's serial: front-panel FRU on Quanta Galaxies, else the builtin FRU."""
    for name in ("FP_FRU", "Builtin FRU Device"):
        fru = frus.get(name, {})
        serial = fru.get("Product Serial") or fru.get("Chassis Serial")
        if serial:
            return serial
    return None


def chip_identities(chips, cluster_yaml=None, query_bmc=True):
    """({device id: identity dict}, host line). cluster_yaml: the UMD cluster descriptor text, read from ttnn when
    None. query_bmc=False reads the FRU from TT_FRU_FILE only. Never raises; a chip it cannot place maps to {}."""
    import yaml

    host = socket.gethostname()
    try:
        if cluster_yaml is None:
            import ttnn

            cluster_yaml = Path(ttnn.cluster.serialize_cluster_descriptor()).read_text()
        # BaseLoader keeps every value a string; YAML 1.1 would read a BDF like 0000:01:00.0 as a number.
        desc = yaml.load(cluster_yaml, Loader=yaml.BaseLoader)
        if not isinstance(desc, dict):
            raise ValueError("empty cluster descriptor")
        text, source = read_fru(query_bmc)
        frus = parse_fru(text)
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
                # BMC FRU UBB{k}_FRU describes tray UBB{k+1}.
                "tray_serial": frus.get(f"UBB{ubb - 1}_FRU", {}).get("Board Serial") if ubb else None,
                "bdf": (desc.get("chip_pci_bdfs") or {}).get(k),
                "asic_id": f"{int(uid, 0):016X}" if uid is not None else None,
            }
        host_line = f"{host} system serial {system_serial(frus) or 'unknown'} (FRU from {source})"
    except Exception as e:
        logger.warning(f"ASIC identity unavailable, chips reported by device id only: {type(e).__name__}: {e}")
        return {c: {} for c in chips}, host
    return ids, host_line


def ident_str(ident):
    """One line for logs, e.g. UBB4 ASIC8 tray T38S7TBA... 0000:c6:00.0 ASIC ID 09D1..."""
    if not ident:
        return "asic unknown"
    parts = [f"UBB{ident['ubb']} ASIC{ident['asic_pos']}" if ident.get("ubb") else None]
    parts += [f"tray {ident['tray_serial']}" if ident.get("tray_serial") else None, ident.get("bdf")]
    parts += [f"ASIC ID {ident['asic_id']}" if ident.get("asic_id") else None]
    return " ".join(p for p in parts if p) or "asic unknown"


def log_chip_identities(chips):
    """Log one `asic map` line for the host and one per chip; return (identities, host line) for the report."""
    ids, host_line = chip_identities(chips)
    logger.info(f"asic map: host {host_line}")
    for c in chips:
        logger.info(f"asic map: chip {c} = {ident_str(ids.get(c))}")
    return ids, host_line
