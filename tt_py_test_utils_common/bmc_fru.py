# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The host's BMC FRU inventory (`ipmitool fru print`): tray and system serials.

Every reader goes through read_fru, so the health check and the tests get the same answer the same way:
1. TT_FRU_FILE, when it names a file: a saved `ipmitool fru print` output. The health check writes one.
2. Otherwise the BMC, asked once per user per boot. The didt runner starts one test per chip at once, so the
   first process queries under a lock and caches the answer in the temp dir; the rest read the cache. The boot id
   is in the cache name because replacing a tray needs a power cycle. A failed query is cached for
   FAILURE_TTL_S only, enough for one burst of tests, so a BMC that was busy is asked again later.
Reading the BMC needs root or passwordless sudo. Without either, sudo -n fails at once and the serials are omitted.

Standard library only: the health check runs under whatever python3 is on PATH.
"""

import fcntl
import functools
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

FRU_FILE_ENV = "TT_FRU_FILE"
BMC_TIMEOUT_S = 90
FAILURE_TTL_S = 600


def parse_fru_print(text):
    """One {field: value} dict per FRU device, its `FRU Device Description` line under "description".

    Splitting on the first colon keeps values that contain colons (mfg date timestamps) intact. Galaxy BMCs print
    an empty field as ---; those are dropped. A repeated key keeps its last value."""
    devices, cur = [], None
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if key == "FRU Device Description":
            cur = {"description": value}
            devices.append(cur)
        elif cur is not None and key and value and value != "---":
            cur[key] = value
    return devices


def fru_by_name(devices):
    """{FRU name: device}; the name drops the " (ID n)" suffix, e.g. UBB0_FRU."""
    return {d["description"].split(" (")[0]: d for d in devices}


def query_bmc():
    """(`ipmitool fru print` text, source), or ("", why) when the BMC cannot be read."""
    cmd = ["ipmitool", "fru", "print"]
    if os.geteuid() != 0:
        # -n: fail at once instead of waiting on a password prompt.
        cmd = ["sudo", "-n"] + cmd
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=BMC_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "", f"none ({type(e).__name__})"
    if parse_fru_print(r.stdout):
        return r.stdout, " ".join(cmd)
    return "", f"none (rc={r.returncode}: {((r.stderr or r.stdout).strip().splitlines() or ['no output'])[-1]})"


def _cache_path():
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None
    return Path(tempfile.gettempdir()) / f"tt_fru_print.{os.geteuid()}.{boot_id}.json"


@functools.cache
def read_fru():
    """(`ipmitool fru print` text, source). The text is "" when no FRU is available; source then says why."""
    path = os.environ.get(FRU_FILE_ENV)
    if path and os.path.isfile(path):
        return Path(path).read_text(), path
    cache = _cache_path()
    if cache is None:
        return query_bmc()
    try:
        with open(cache.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache.exists():
                saved = json.loads(cache.read_text())
                if saved["text"] or time.time() - cache.stat().st_mtime < FAILURE_TTL_S:
                    return saved["text"], f"{saved['source']}, cached in {cache}"
            text, source = query_bmc()
            try:
                tmp = cache.with_suffix(".tmp")
                tmp.write_text(json.dumps({"text": text, "source": source}))
                tmp.replace(cache)
            except OSError:
                pass
            return text, source
    except (OSError, ValueError, KeyError):
        # No lock or an unreadable cache: ask the BMC directly rather than lose the serials.
        return query_bmc()


def system_serial(frus):
    """The Galaxy's serial: front-panel FRU on Quanta Galaxies, else the builtin FRU. frus: fru_by_name output."""
    for name in ("FP_FRU", "Builtin FRU Device"):
        fru = frus.get(name, {})
        serial = fru.get("Product Serial") or fru.get("Chassis Serial")
        if serial:
            return serial
    return None


def tray_serial(frus, ubb):
    """Board serial of tray UBB{ubb} (1-based); the BMC names it UBB{ubb-1}_FRU."""
    return frus.get(f"UBB{ubb - 1}_FRU", {}).get("Board Serial")
