# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MK.1 (fix, OWNER 2026-12-21): host and device of packed_glued.GluedCall._compress before (PW.1: the keep's per-chip
part, ttnn.mesh_partition, before the SP gather) and after (MK.1: the padding zeroed after the gather, by the record
move's keep), COMPRESS_KV_SERVED=bfp4_rows on both, INTERLEAVED in one model load (SR.2's harness; body
tests/perf/mk1_lib.py).

    BRINGUP_CHUNK=8192 <the gate's packed switches> MK1_CELLS="4x2k|1024000,8x1k|1024000" \\
      scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_mk1_compress.py
"""

from __future__ import annotations

import importlib

import pytest

BATCH_SHARED = True
BATCH_ITEM_VARS = ("MK1_CELLS", "MK1_RUNS", "MK1_WALLS", "MK1_OUT")
BATCH_POS_VARS = ()
BATCH_LAYERS = "executed"


@pytest.mark.timeout(7200)
def test_mk1_compress(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.perf import mk1_lib

    importlib.reload(mk1_lib).main(mesh_device, monkeypatch)
