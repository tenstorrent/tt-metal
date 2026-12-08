#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Capture a board for the mock: the cluster descriptor plus a snapshot of what a real open learns from the board that
the descriptor does not carry. Runs on the board host, any board (Wormhole or Blackhole, one or many chips), with UMD
topology discovery only: no Metal open, nothing reset or launched. Honours TT_VISIBLE_DEVICES like a run does.

  python3 capture_board_snapshot.py --out <dir> [--name captured]
writes <dir>/<name>.yaml (UMD ClusterDescriptor.serialize_to_file, the file TT_METAL_MOCK_CLUSTER_DESC_PATH points at)
and <dir>/<name>.yaml.snapshot.yaml (read by a mock through tt_metal/llrt/mock_board_snapshot.hpp).

Snapshot keys a mock reads (version 1):
  host.board_name                   DMI motherboard name -> tray ids -> mesh order (physical_system_discovery.cpp)
  cluster.firmware_bundle_version   [major, minor, patch, pre_release] -> Blackhole DRAM programmable cores
  cluster.eth_fw_version            [major, minor, patch] -> Blackhole 2-ERISC mode, PTP trace stamping
  chips.<id>.active_eth_channels    trained channels, also those without a link entry (the YAML keeps only linked ones)
  chips.<id>.mrisc_noc2axi_ports    telemetry tag 72 -> Blackhole DRAM endpoint relocation
Recorded for reference only (runtime-only on a mock today, or no consumer): per-chip firmware versions, AICLK, NOC
translation, unique id, closest MMIO chip, unhealthy devices, health errors, IOMMU and hugepages of the host.
The tool also loads the descriptor it wrote back as a mock would and lists where that differs from the live board.
"""

import argparse
import datetime
import os
import socket
import sys

import yaml

import tt_umd

TAG_MRISC_NOC2AXI_PORT = 72  # not in UMD's TelemetryTag enum; tt_metal/llrt/metal_soc_descriptor.cpp reads it by number


def version_list(v, with_pre_release):
    if v is None:
        return None
    out = [int(v.major), int(v.minor), int(v.patch)]
    if with_pre_release:
        out.append(int(getattr(v, "pre_release", 0)))
    return out


def safe(fn, default=None):
    try:
        return fn()
    except Exception as e:  # a remote chip or an older firmware may not answer every query
        return {"error": str(e)[:200]} if default == "error" else default


def read_file(path):
    try:
        return open(path).read().strip()
    except OSError:
        return None


def host_facts():
    meminfo = {}
    for line in (read_file("/proc/meminfo") or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("HugePages_Total", "HugePages_Free", "Hugepagesize"):
            meminfo[key] = value.strip()
    iommu = os.path.isdir("/sys/class/iommu") and bool(os.listdir("/sys/class/iommu"))
    return {
        "board_name": read_file("/sys/class/dmi/id/board_name"),
        "hostname": socket.gethostname(),
        "iommu_enabled": iommu,
        "hugepages": meminfo,
    }


def chip_facts(desc, chip_id, device):
    facts = {
        "active_eth_channels": sorted(int(c) for c in desc.get_active_eth_channels(chip_id)),
        "unique_id": safe(lambda: int(desc.get_chip_unique_ids()[chip_id])),
        "mmio": bool(desc.is_chip_mmio_capable(chip_id)),
        "closest_mmio_chip": safe(lambda: int(desc.get_closest_mmio_capable_chip(chip_id))),
        "mrisc_noc2axi_ports": None,
    }
    if device is None:
        return facts
    fw = safe(device.get_firmware_info_provider)
    if fw is not None:
        facts["firmware_bundle_version"] = safe(lambda: version_list(fw.get_firmware_version(), True))
        facts["eth_fw_version"] = safe(lambda: version_list(fw.get_eth_fw_version(), False))
        facts["aiclk_mhz"] = safe(lambda: int(fw.get_aiclk()))
    facts["noc_translation_enabled"] = safe(lambda: bool(device.get_noc_translation_enabled()))
    telemetry = safe(device.get_firmware_telemetry_reader)
    if telemetry is not None and safe(lambda: telemetry.is_entry_available(TAG_MRISC_NOC2AXI_PORT), False):
        facts["mrisc_noc2axi_ports"] = safe(lambda: int(telemetry.read_entry(TAG_MRISC_NOC2AXI_PORT)))
    return facts


def cluster_value(chips, key):
    """The cluster-wide value Metal sees: UMD discovery takes it from the first device it checks; the lowest chip id
    with a value is used here, and a disagreement between chips is reported."""
    values = {cid: c.get(key) for cid, c in sorted(chips.items()) if isinstance(c.get(key), list)}
    if not values:
        return None, []
    first = next(iter(values.values()))
    differ = [cid for cid, v in values.items() if v != first]
    return first, differ


def mock_view_gaps(desc_path, live_desc, chips):
    """Load the written descriptor as a mock does and list what it holds differently from the live board."""
    mock = tt_umd.ClusterDescriptor.create_from_yaml_content(open(desc_path).read())
    gaps = []
    for cid in sorted(chips):
        live = set(chips[cid]["active_eth_channels"])
        loaded = set(int(c) for c in mock.get_active_eth_channels(cid))
        if live != loaded:
            gaps.append(f"chip {cid}: active eth channels live {sorted(live)} vs mock-loaded {sorted(loaded)}")
    return gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="captured")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    desc_path = os.path.join(args.out, args.name + ".yaml")

    desc, devices = tt_umd.TopologyDiscovery.discover(tt_umd.TopologyDiscoveryOptions())
    chip_ids = sorted(int(c) for c in desc.get_all_chips())
    if not chip_ids:
        # A host without a board (or with none visible): nothing to capture, and no descriptor a mock could open.
        print("no chips found: nothing captured", file=sys.stderr)
        return 1
    desc.serialize_to_file(desc_path)

    chips = {cid: chip_facts(desc, cid, devices.get(cid)) for cid in chip_ids}
    bundle, bundle_differ = cluster_value(chips, "firmware_bundle_version")
    eth_fw, eth_differ = cluster_value(chips, "eth_fw_version")
    snapshot = {
        "format": "tt-metal-mock-board-snapshot",
        "version": 1,
        "captured": {
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "tool": os.path.abspath(__file__),
            "tt_umd": os.path.dirname(tt_umd.__file__),
            "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
            "descriptor": os.path.basename(desc_path),
        },
        "host": host_facts(),
        "cluster": {
            "arch": str(desc.get_arch(chip_ids[0])) if chip_ids else None,
            "firmware_bundle_version": bundle,
            "eth_fw_version": eth_fw,
            "chips_disagreeing_on_firmware_bundle": bundle_differ,
            "chips_disagreeing_on_eth_fw": eth_differ,
            "unhealthy_devices": safe(lambda: sorted(int(c) for c in desc.get_unhealthy_devices()), []),
            "health_errors": safe(
                lambda: {int(c): [str(e) for e in errs] for c, errs in desc.get_health_errors().items() if errs}, {}
            ),
        },
        "chips": chips,
    }
    gaps = mock_view_gaps(desc_path, desc, chips)
    snapshot["mock_loaded_descriptor_differs"] = gaps

    class NoAliases(yaml.SafeDumper):  # plain values only: the same version list on every chip must not become an alias
        def ignore_aliases(self, data):
            return True

    with open(desc_path + ".snapshot.yaml", "w") as f:
        yaml.dump(snapshot, f, Dumper=NoAliases, sort_keys=False, default_flow_style=None)
    print(
        f"wrote {desc_path} and {desc_path}.snapshot.yaml: {len(chip_ids)} chips, "
        f"board {snapshot['host']['board_name']}, bundle {bundle}, eth fw {eth_fw}; "
        f"mock-loaded descriptor differs in {len(gaps)} places"
    )
    for g in gaps:
        print("  ", g)


if __name__ == "__main__":
    sys.exit(main())
