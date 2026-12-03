#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""
Usage:
    dump_relay_l1

Description:
    P1D relay-hang hunting (routed_experts_combine's 1D relay): raw L1 of the combine port cores at the addresses a run's
    'routed_experts_combine RELAYLOG' lines give (DS41_COMBINE_RELAY_LOG=1). TRIAGE_RELAY_SPEC = a JSON file
    [{"dev": id, "x": lx, "y": ly, "addr": byte address, "len": bytes, "tag": "..."}, ...] (logical tensix coordinates);
    TRIAGE_RELAY_OUT = output directory. Writes <tag>_dev<id>_<x>_<y>.bin per entry and relay_l1.txt (one line per
    read: ok / error, bytes). Read-only. Runs only when TRIAGE_RELAY_SPEC is set.

Owner:
    pfab (P1D)
"""

import json
import os

from ttexalens.context import Context
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.tt_exalens_lib import read_from_device
from triage import ScriptConfig, run_script

script_config = ScriptConfig(depends=["run_checks"])


def run(args, context: Context):
    spec_path = os.environ.get("TRIAGE_RELAY_SPEC")
    if not spec_path:
        return
    out_dir = os.environ.get(
        "TRIAGE_RELAY_OUT", os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated/relay_l1")
    )
    os.makedirs(out_dir, exist_ok=True)
    spec = json.load(open(spec_path))
    devs = {int(d.id): d for d in context.devices.values()}
    log = open(os.path.join(out_dir, "relay_l1.txt"), "w")
    for e in spec:
        dev = devs.get(int(e["dev"]))
        name = f"{e.get('tag', 'r')}_dev{e['dev']}_{e['x']}_{e['y']}.bin"
        if dev is None:
            print(f"{name}: no device {e['dev']}", file=log)
            continue
        try:
            c = OnChipCoordinate(int(e["x"]), int(e["y"]), "logical", dev, "tensix")
            b = bytes(read_from_device(c, int(e["addr"]), device_id=dev.id, num_bytes=int(e["len"]), context=context))
        except Exception as ex:  # noqa: BLE001
            print(f"{name}: read failed {ex}", file=log)
            continue
        open(os.path.join(out_dir, name), "wb").write(b)
        print(f"{name}: ok {len(b)} B at 0x{int(e['addr']):x}", file=log)
    log.close()


if __name__ == "__main__":
    run_script()
