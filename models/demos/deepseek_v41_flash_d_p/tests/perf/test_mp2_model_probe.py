# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MP.2 probe (F340, model level): MHC_POST_TAIL v1 (off) vs v2 (on), call-time, both sides in one load, on the held
model the gate units use (layers 0-20 under DECODER_SKIP=decode, BRINGUP_CHUNK=8192 and the gate's walls env; every
executed layer runs both changed mhc_post calls). HS.3's probe (tests/perf/test_hs3_ids_chain_probe.py) with the switch
MHC_POST_TAIL: per cell (4x2k / 8x1k / 4x1792s through prefill_packed, single through prefill_chunk; 131072 and
1024000; steady and resumed) every layer's output bytes v1 vs v2 (must be equal), HS3_N seeded-random rounds of the
sync wall with device-clock stamps (layer 0's start and the chunk's end: the clock-drop-proof device time, DS41-505)
and the back-to-back wall, program builds after warm-up (0) and HS3_STRESS back-to-back v2 chunks against v1's
digests. Metrics mp2_*; json HS3_OUT (default /scratch/$USER/mp2/probe.json).

    <the gate's walls env> HS3_CELLS=4x2k|131072,8x1k|131072 HS3_N=6 HS3_STRESS=2 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_mp2_model_probe.py
"""

from __future__ import annotations

import contextlib
import os

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P

BATCH_SHARED = True
BATCH_ITEM_VARS = P.BATCH_ITEM_VARS
BATCH_LAYERS = "executed"
_VALUE = {"off": "v1", "on": "v2"}


@pytest.mark.timeout(4 * 3600)
def test_mp2_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    monkeypatch.setattr(P, "KEY", "MHC_POST_TAIL")
    sw = P._pc.switch

    @contextlib.contextmanager
    def switch(key, value):
        with sw(key, _VALUE.get(value, value) if key == "MHC_POST_TAIL" else value):
            yield

    monkeypatch.setattr(P._pc, "switch", switch)
    rec = P.metrics.record
    monkeypatch.setattr(P.metrics, "record", lambda name, v, *a, **k: rec(name.replace("hs3_", "mp2_", 1), v, *a, **k))
    if not os.environ.get("HS3_OUT", "").strip():
        monkeypatch.setenv("HS3_OUT", f"/scratch/{os.environ.get('USER', 'x')}/mp2/probe.json")
    P.test_hs3_ids_chain_probe(mesh_device, monkeypatch)
