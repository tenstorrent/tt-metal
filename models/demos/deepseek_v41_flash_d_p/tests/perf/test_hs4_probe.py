# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.4 probe (OWNER 2026-12-05): HOST_SETUP_CPP off vs on (call-time, both sides in one load) on the held full model
(layers 0-20 under DECODER_SKIP=decode, BRINGUP_CHUNK=8192, the gate's walls env): HS.3's probe
(tests/perf/test_hs3_ids_chain_probe.py) with the switch HOST_SETUP_CPP. Per cell (4x2k / 8x1k / 4x1792s through
prefill_packed, single through prefill_chunk with prev_token_ids; 131072 and 1024000; steady and resumed): every
layer's output bytes off vs on, then HS3_N seeded-random off/on rounds of the sync wall (with device-clock stamps:
layer 0's start and the chunk's end) and the back-to-back wall, program builds after warm-up, and HS3_STRESS
back-to-back chunks on the on side against the off side's digests. Metrics hs4_*; json HS3_OUT (default
/scratch/$USER/hs4/probe.json).

    <the gate's walls env> HS3_N=10 HS3_STRESS=6 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs4_probe.py
"""

from __future__ import annotations

import os

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P

BATCH_SHARED = True
BATCH_ITEM_VARS = P.BATCH_ITEM_VARS
BATCH_LAYERS = "executed"


@pytest.mark.timeout(4 * 3600)
def test_hs4_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    assert settings.get("IDS_READ_ASYNC") == "on", "HOST_SETUP_CPP acts with IDS_READ_ASYNC=on"
    monkeypatch.setattr(P, "KEY", "HOST_SETUP_CPP")
    rec = P.metrics.record
    monkeypatch.setattr(P.metrics, "record", lambda name, v, *a, **k: rec(name.replace("hs3_", "hs4_", 1), v, *a, **k))
    if not os.environ.get("HS3_OUT", "").strip():
        monkeypatch.setenv("HS3_OUT", f"/scratch/{os.environ.get('USER', 'x')}/hs4/probe.json")
    P.test_hs3_ids_chain_probe(mesh_device, monkeypatch)
