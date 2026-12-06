# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.1 (IV.1 fix 3, DS41-527): the host CPU windows vs the host threads' placement, on IV.1's interleaved probe.

tests/perf/test_iv1_interleave.py with IV1_VARIANTS: every round runs each variant once in a seeded random order,
back to back (no sync variant), one model load (the held layers 0-20, DECODER_SKIP=decode, the gate's walls env):
    off      ENGRAM_POOL_AFFINITY=off (the committed path: every unpinned thread on every CPU), HOST_HIDE_THREADS 24
    on       ENGRAM_POOL_AFFINITY=on (tt/host_affinity.py: the engram threads and every other unpinned thread off the
             CPUs of tt-metal's pinned chip workers; the dispatching thread on its own CPU)
    pool     ENGRAM_POOL_AFFINITY=pool (only the engram threads placed)
    t12, t8  ENGRAM_POOL_AFFINITY=off with HOST_HIDE_THREADS 12 / 8
Defaults below (each overridable by its IV1_* variable); analysis: tests/perf/hw1_tables.py <IV1_OUT>.

    BRINGUP_CHUNK=8192 <the walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw1_affinity.py          # (resident submit)
"""

from __future__ import annotations

import os

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import test_iv1_interleave as IV

BATCH_SHARED = True
BATCH_ITEM_VARS = IV.BATCH_ITEM_VARS
BATCH_POS_VARS = IV.BATCH_POS_VARS
BATCH_LAYERS = "executed"

DEFAULTS = {
    "IV1_VARIANTS": (
        "off:ENGRAM_POOL_AFFINITY=off;on:ENGRAM_POOL_AFFINITY=on;pool:ENGRAM_POOL_AFFINITY=pool;"
        "t12:ENGRAM_POOL_AFFINITY=off+HOST_HIDE_THREADS=12;t8:ENGRAM_POOL_AFFINITY=off+HOST_HIDE_THREADS=8"
    ),
    "IV1_POS": "131072",
    "IV1_CASES": "4x2k,8x1k,single",
    "IV1_KINDS": "steady,resumed",
    "IV1_ROUNDS": "21",
    "IV1_SYNC": "",
    "IV1_LEVELS": "chunk,layer",
    "IV1_SEED": "41",
}


@pytest.mark.timeout(6 * 3600)
def test_hw1_affinity(mesh_device, monkeypatch):
    for k, v in DEFAULTS.items():
        if not os.environ.get(k, "").strip() and not (k == "IV1_SYNC" and k in os.environ):
            monkeypatch.setenv(k, v)
    if not os.environ.get("IV1_OUT", "").strip():
        monkeypatch.setenv("IV1_OUT", f"/scratch/{os.environ.get('USER', 'x')}/hw1/hw1.json.gz")
    IV.test_iv1_interleave(mesh_device, monkeypatch)
