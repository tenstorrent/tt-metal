# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SR.2 (fix, OWNER 2026-12-21): forensic measurement of the 4-bit served compressed KV (COMPRESS_KV_SERVED=bfp4_rows)
against the 16-bit one (bf16), INTERLEAVED in one model load.

Both sides' KV caches and states are allocated once, each inside its own switch (the format is read when the cache and
the states are built: runners/kv_contract, compressor.TtServedRows), and stay allocated together; every cell then runs
A B A B ...: SR2_WALLS clean wall rounds (each side: its real previous chunk untimed, then the timed chunk) and SR2_RUNS
real-time profiled rounds. Program-cache misses are refused during the measured rounds (both sides warmed first).

Cells SR2_CELLS ("case|history", comma-separated): case 4x2k / 8x1k = the packed ladder chunk (test_sr1_served_profile's
harness: every segment its own serving slot at history h, the order rotated every run), case single = one request's
8192-token chunk (ChunkDescriptor.single, PACKED=off: the single-request path, single_gather's engine at its cutoff).

Raw data (SR2_DIR, default /scratch/$USER/sr2/<tag>): per profiled run one gzip json: every launched call (section key,
layer, op, a label for the record copy / 16-bit pack / gather engine launch kinds, rows, host ns, device-operation ids)
and every program's real-time record per chip (start, end, ns); summary.json: every wall, device total and program-cache
check. tests/perf/sr2_analyze.py turns the directory into the report's tables (host only).

    BRINGUP_CHUNK=8192 <the gate's packed switches> SR2_POS=131072,1024000 \\
      SR2_CELLS="4x2k|131072,4x2k|1024000,single|131072,single|1024000,8x1k|1024000" \\
      scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sr2_forensic.py
"""

from __future__ import annotations

import importlib

import pytest

BATCH_SHARED = True
BATCH_ITEM_VARS = ("SR2_POS", "SR2_CELLS", "SR2_RUNS", "SR2_WALLS", "SR2_DIR", "SR2_SIDES")
BATCH_POS_VARS = ("SR2_POS",)
BATCH_LAYERS = "executed"


@pytest.mark.timeout(7200)
def test_sr2_forensic(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.perf import sr2_lib

    importlib.reload(sr2_lib).main(mesh_device, monkeypatch)
