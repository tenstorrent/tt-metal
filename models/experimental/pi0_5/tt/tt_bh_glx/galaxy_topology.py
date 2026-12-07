# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resolve which physical BH Galaxy chips form rows 0-1 of the (4,8) mesh.

The 16-chip pipeline opens only those 16 chips as a direct (2,8) mesh via
TT_VISIBLE_DEVICES. Which chips they are is machine-specific (rows 0-1 are
/dev/tenstorrent/{0-7,24-31} on one Galaxy, {0-15} on another), and integer
TT_VISIBLE_DEVICES tokens are read differently by UMD's PCI layer (index into the
BDF-sorted device list) and its cluster descriptor (chip id). So we resolve to PCI
BDF strings, which both layers match exactly.

Discovery opens the full (4,8) mesh once in a clean subprocess, maps the row-major
device ids of rows 0-1 to BDFs, and caches the result keyed by this host's set of
Tenstorrent BDFs. Delete the cache file to force a re-probe.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

_MARKER = "PI05_DECODE16_BDFS="
_SYSFS = "/sys/class/tenstorrent"
CACHE_PATH = Path.home() / ".cache" / "tt-metal" / "pi05" / "decode16_visible_devices.json"


def _bdf(pcie_device_id: int) -> str:
    return os.path.basename(os.path.realpath(f"{_SYSFS}/tenstorrent!{pcie_device_id}/device"))


def _discover_in_this_process():
    import ttnn

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(4, 8))
    try:
        rows_0_1 = list(mesh.get_device_ids())[:16]
        return [_bdf(ttnn.GetPCIeDeviceID(chip)) for chip in rows_0_1]
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def decode16_visible_devices() -> str:
    """Comma-joined BDFs of the 16 chips forming rows 0-1 of this Galaxy's (4,8) mesh."""
    fingerprint = sorted(os.path.basename(os.path.realpath(p)) for p in glob.glob(f"{_SYSFS}/tenstorrent!*/device"))
    try:
        cached = json.loads(CACHE_PATH.read_text())
        if cached["fingerprint"] == fingerprint:
            return ",".join(cached["bdfs"])
    except (OSError, ValueError, KeyError):
        pass

    print("[16-chip] discovering rows 0-1 of the (4,8) Galaxy mesh (one-time, cached)", flush=True)
    env = {k: v for k, v in os.environ.items() if k != "TT_VISIBLE_DEVICES"}
    proc = subprocess.run([sys.executable, "-m", __name__], env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(_MARKER)]
    if not lines:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-20:])
        raise RuntimeError(f"16-chip topology discovery failed (rc={proc.returncode}):\n{tail}")
    bdfs = json.loads(lines[-1][len(_MARKER) :])

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps({"fingerprint": fingerprint, "bdfs": bdfs}, indent=1))
    return ",".join(bdfs)


if __name__ == "__main__":
    print(_MARKER + json.dumps(_discover_in_this_process()), flush=True)
