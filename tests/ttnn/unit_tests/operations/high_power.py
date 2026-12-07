# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host TDP check for perf tests, without importing a model package. Source: models/demos/deepseek_v3_d_p/utils/smbus_telemetry.py."""

import json
import os
import subprocess


def get_smbus_telemetry():
    result = subprocess.run(
        ["tt-smi", "-s", "--snapshot_no_tty"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    return None


def get_tdp_limit_max():
    """Max TDP limit (watts) from smbus_telem, or None.

    Read like get_ddr_speed: smbus_telem values are hex strings, with a
    SMBUS_TX_-prefixed fallback key. Returns the decoded integer watts.
    """
    data = get_smbus_telemetry()
    if data and data.get("device_info"):
        smbus_telem = data["device_info"][0].get("smbus_telem", {})
        tdp = smbus_telem.get("TDP_LIMIT_MAX") or smbus_telem.get("SMBUS_TX_TDP_LIMIT_MAX")
        if tdp is not None:
            return tdp if isinstance(tdp, int) else int(str(tdp), 16)
    return None


def is_high_power(min_tdp_watts=130):
    """True iff the host's max TDP limit (smbus_telem TDP_LIMIT_MAX) is >= min_tdp_watts.

    Guards perf-sensitive CI jobs that must run on high-power galaxy hosts. Like is_p150(),
    it reads tt-smi only (no compute-device open / CHIP_IN_USE lock), so it is safe to call
    from a pytest ``skipif`` at collection time. Returns False on any error (tt-smi
    missing/failed/timeout, or field absent) so callers skip rather than error.
    """
    try:
        tdp = get_tdp_limit_max()
    except Exception:
        return False
    return tdp is not None and tdp >= min_tdp_watts


def require_high_power(what, min_tdp_watts=130):
    """Fail, rather than skip, a perf test that landed on a low-power galaxy.

    Perf legs run on the high-power pool (bh_sc1_high_power, exabox.tenstorrent.com/power=14kw) and their
    baselines are 14kw numbers, so a low-power host there is a misrouted runner; skipping would turn the
    job green with nothing measured. PREFILL_PERF_IGNORE_POWER=1 runs anyway, for bring-up only."""
    if os.environ.get("PREFILL_PERF_IGNORE_POWER") == "1" or is_high_power(min_tdp_watts):
        return
    import pytest

    try:
        tdp = get_tdp_limit_max()
    except Exception as e:
        tdp = f"unreadable ({type(e).__name__})"
    pytest.fail(
        f"{what} needs a high-power (>= {min_tdp_watts} W TDP, 14kw) galaxy but TDP_LIMIT_MAX={tdp}: "
        "the runner is misrouted or mislabeled. PREFILL_PERF_IGNORE_POWER=1 runs anyway, for bring-up only."
    )
