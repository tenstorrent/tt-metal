# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Capture all local Ethernet channels, including ports facing another host, without opening a Metal mesh."""

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COUNTERS = ("Retrain Count", "CRC Errors", "Uncorr CW", "Corr CW", "TXQ Resends", "RXQ Drops")


def write_json(path, value):
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def run_logged(command, log, timeout=900):
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True, cwd=ROOT)


def link_changes(before, after):
    issues = [] if before and after else ["empty endpoint census"]
    unavailable = []
    deltas = {}
    if before.keys() != after.keys():
        issues.append("endpoint set changed")
    for key in sorted(before.keys() & after.keys()):
        left, right = before[key], after[key]
        if any(r[col] != "Up" for r in (left, right) for col in ("Port Status", "Link", "RX Link Up")):
            issues.append(f"{key}: link not up")
        changes = {}
        for counter in COUNTERS:
            if left[counter] is None or right[counter] is None:
                unavailable.append(f"{key}: {counter}")
                if counter in ("Retrain Count", "CRC Errors", "Uncorr CW"):
                    issues.append(f"{key}: missing {counter}")
                continue
            delta = right[counter] - left[counter]
            if delta:
                changes[counter] = delta
                if counter in ("Retrain Count", "CRC Errors", "Uncorr CW"):
                    issues.append(f"{key}: {counter} delta {delta}")
        if changes:
            deltas[key] = changes
    return {"issues": issues, "deltas": deltas, "unavailable": unavailable}


def lock_owner_records(paths):
    # See UMD RobustMutex::pthread_mutex_wrapper. Use the initialization signature to
    # recognize the layout and leave older or unreadable records unscored.
    trailer = struct.Struct("@Qii")
    owners = {}
    for path in paths:
        try:
            magic, tid, pid = trailer.unpack(path.read_bytes()[-trailer.size :])
        except (OSError, struct.error):
            owners[path.name] = None
            continue
        owners[path.name] = {"pid": pid, "tid": tid} if magic == 0x5454554D444D5458 else None
    return owners


def host_state(nodes):
    if not nodes:
        raise RuntimeError("No local Tenstorrent devices")
    holders = subprocess.run(["fuser", *nodes], capture_output=True, text=True, timeout=15)
    if holders.returncode not in (0, 1) or (holders.returncode == 1 and holders.stderr.strip()):
        raise RuntimeError(f"Could not enumerate device holders: {holders.stderr}")
    tmp = Path(os.getenv("TMPDIR", "/tmp"))
    return {
        "host": socket.gethostname(),
        "time": time.time(),
        "visible_device_holders": sorted(set(holders.stdout.split())),
        "umd_lock_owners": lock_owner_records(sorted(Path("/dev/shm").glob("TT_UMD_LOCK.*"))),
        "shm": sorted(
            p.name
            for p in Path("/dev/shm").iterdir()
            if p.name.startswith(("TT_UMD_LOCK", "tt_device_", "vader", "sm_segment", "open_mpi"))
        ),
        "mpi_session_dirs": sorted(
            str(p) for p in tmp.iterdir() if p.name.startswith(("prte.", "ompi.", "pmix-")) and p.is_dir()
        ),
    }


def main():
    from ttexalens.tt_exalens_init import init_ttexalens

    sys.path.insert(0, str(ROOT / "tools/triage"))
    from check_eth_status import get_eth_core

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    snapshot = host_state(sorted(Path("/dev/tenstorrent").glob("[0-9]*")))
    snapshot["links"] = {}
    context = init_ttexalens()
    cores = []
    for device in context.devices.values():
        for location in device.get_block_locations("eth"):
            core = get_eth_core(location, context)
            if core is None:
                raise RuntimeError(f"Unsupported Ethernet core on chip {device.id}")
            cores.append(core)
    time.sleep(0.1)
    for core in cores:
        loc = core.location
        row = core.get_results()
        snapshot["links"][f"{loc.device.id}/{loc.to_str('logical')}"] = {
            field.metadata["serialized_name"]: getattr(row, field.name) for field in fields(row)
        }
    if not snapshot["links"]:
        raise RuntimeError("No Ethernet channels observed")
    with (args.output_directory / f"{snapshot['host']}.json").open("x") as stream:
        json.dump(snapshot, stream, indent=2)


if __name__ == "__main__":
    main()
