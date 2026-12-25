# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Phase 1 inputs: the tt-smi snapshot and the BMC FRU inventory.

The checks run over the snapshot are in snapshot_checks.py.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .common import log
from .eth_status import dev_bdfs
from .galaxy import format_bdf
from .model import PASS, SKIP, Check, Phase

# The FRU reader is shared with the device tests, which log the same tray serials. run_diag.sh puts the repo root on
# PYTHONPATH only when PYTHONPATH is unset, and the unit tests load this module by the suite path alone.
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from tt_py_test_utils_common.bmc_fru import parse_fru_print, read_fru  # noqa: E402

# Default provisioned tt-smi path (metal team deploy hosts; absent on debug units).
DEFAULT_TT_SMI_PROVISIONED = "/opt/tt_metal_infra/provisioning/provisioning_repos/tt-smi"


def resolve_tt_smi(override: str | None) -> str:
    """Pick tt-smi binary. Priority: override > provisioned > PATH."""
    if override:
        p = Path(override)
        # Accept either a binary or a repo path containing bin/tt-smi
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        cand = p / "bin" / "tt-smi"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
        raise SystemExit(f"--tt-smi-path={override} not executable / not found")
    prov = Path(DEFAULT_TT_SMI_PROVISIONED) / "bin" / "tt-smi"
    if prov.is_file() and os.access(prov, os.X_OK):
        return str(prov)
    found = shutil.which("tt-smi")
    if not found:
        raise SystemExit("tt-smi not found on PATH; pass --tt-smi-path")
    return found


def detect_tt_smi_version(tt_smi: str) -> tuple[int, ...] | None:
    """Parse `tt-smi -v` -> (major, minor, patch). None if unparseable.

    Both 4.1.2 and 5.1.1 emit a single line with just the version string."""
    try:
        cp = subprocess.run([tt_smi, "-v"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (cp.stdout or cp.stderr).strip().splitlines() if (cp.stdout or cp.stderr) else []
    line = lines[0] if lines else ""
    # Extract first dotted-int sequence in case future tt-smi prefixes with "tt-smi "
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", line)
    if not m:
        return None
    return tuple(int(x) for x in m.groups())


SNAPSHOT_TIMEOUT_S = 120


def take_snapshot(tt_smi: str, out_path: Path, timeout: float = SNAPSHOT_TIMEOUT_S) -> dict:
    """tt-smi -f <out_path>. Always executes — read-only operation.

    A hung chip can stall tt-smi; past ``timeout`` it is a RuntimeError like any
    other failed snapshot. Use --input-snapshot for fully-offline runs."""
    log(f"$ {tt_smi} -f {out_path}")
    try:
        # An argv list, no shell: tt_smi is the executable file resolve_tt_smi() found.
        cp = subprocess.run([tt_smi, "-f", str(out_path)], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"tt-smi -f timed out after {timeout:g} s") from None
    if cp.returncode != 0:
        raise RuntimeError(f"tt-smi -f failed (rc={cp.returncode}): {cp.stderr or cp.stdout}")
    if not out_path.exists():
        raise RuntimeError(f"snapshot file not written: {out_path}")
    with out_path.open() as f:
        return json.load(f)


# tt-umd's error for a chip whose PCIe reads come back all ones; the ID is its device node number.
UNREAD_ID = re.compile(r"Read 0xffffffff over PCIe ID (\d+)")


def unread_chips(error: str, sys_root: Path = Path("/sys")) -> list[str]:
    """The chips a failed snapshot read as all ones, as format_bdf names them (the ID when sysfs does not map it)."""
    nodes = dev_bdfs(sys_root)
    ids = sorted({int(i) for i in UNREAD_ID.findall(error)})
    return [format_bdf(nodes[i]) if i in nodes else f"PCIe ID {i}" for i in ids]


def collect_fru_info(phase: Phase, dry_run: bool) -> str | None:
    """Capture the BMC FRU inventory (`ipmitool fru print`) into the report; return the raw text when captured.

    Store-only forensics — board/product part numbers, serials, and mfg dates
    for correlating failures with specific hardware units. Never degrades the
    run status: PASS when captured, SKIP when ipmitool / sudo / the BMC is
    unavailable (e.g. offline --input-snapshot dev runs). Read with bmc_fru.read_fru,
    so TT_FRU_FILE, when set, stands in for the BMC.
    """
    if dry_run:
        phase.add(Check(name="host_fru_info", status=SKIP, details="(dry) ipmitool fru print", ip="other"))
        return None
    text, source = read_fru()
    devices = parse_fru_print(text)
    if not devices:
        phase.add(Check(name="host_fru_info", status=SKIP, details=f"FRU from {source}", ip="other"))
        return None
    # UBB board serials are the tray serials used for hardware-swap tracking —
    # surface them in the details; full field set is in data.devices.
    ubb_serials = [
        f"{d['description'].split(' ')[0]}={d['Board Serial']}"
        for d in devices
        if d.get("description", "").startswith("UBB") and d.get("Board Serial")
    ]
    detail_tail = "; ".join(ubb_serials)
    if not detail_tail:
        first = devices[0]
        detail_tail = ", ".join(
            f"{k}={first[k]}" for k in ("Product Name", "Product Serial", "Board Serial") if first.get(k)
        )
    phase.add(
        Check(
            name="host_fru_info",
            status=PASS,
            details=f"{len(devices)} FRU device(s) from {source}" + (f"; {detail_tail}" if detail_tail else ""),
            data={"devices": devices},
            ip="other",
        )
    )
    return text
