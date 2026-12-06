# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IQ.1 probe (F340, model level): INDEXER_QCHUNK256 64 (off: the ring indexer score at q chunk 32 / 64 where a chip
holds 256 rows, 88 score cores) vs 128 (on: 110 cores), call-time, both sides in one load, on the held model the gate
units use (layers 0-20 under DECODER_SKIP=decode, BRINGUP_CHUNK=8192 and the gate's walls env; every executed indexer
layer runs the changed score call). HS.3's probe (tests/perf/test_hs3_ids_chain_probe.py) with the switch
INDEXER_QCHUNK256: per cell (4x2k / 8x1k / 4x1792s through prefill_packed, single through prefill_chunk; 131072 and
1024000; steady and resumed) every layer's output bytes off vs on (must be equal), HS3_N seeded-random rounds of the
sync wall with device-clock stamps (the clock-drop-proof device time, DS41-505) and the back-to-back wall, program
builds after warm-up (0) and HS3_STRESS back-to-back on chunks against off's digests. Metrics iq1_*; json HS3_OUT
(default /scratch/$USER/iq1/probe.json).

    <the gate's walls env> HS3_N=10 HS3_STRESS=2 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_iq1_model_probe.py
"""

from __future__ import annotations

import contextlib
import os

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P

BATCH_SHARED = True
BATCH_ITEM_VARS = P.BATCH_ITEM_VARS
BATCH_LAYERS = "executed"
_VALUE = {"off": "64", "on": "128"}


@pytest.mark.timeout(4 * 3600)
def test_iq1_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    # (DS41-523: the probe's first import of these reloads tests/packed/packed_common, which would put its switch back
    # over the patch below: import them first)
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common, test_packed_walls  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter  # noqa: F401

    monkeypatch.setattr(P, "KEY", "INDEXER_QCHUNK256")
    sw = P._pc.switch

    @contextlib.contextmanager
    def switch(key, value):
        with sw(key, _VALUE.get(value, value) if key == "INDEXER_QCHUNK256" else value):
            yield

    monkeypatch.setattr(P._pc, "switch", switch)
    assert P.test_hs3_ids_chain_probe.__globals__["_pc"].switch is switch
    rec = P.metrics.record
    monkeypatch.setattr(P.metrics, "record", lambda name, v, *a, **k: rec(name.replace("hs3_", "iq1_", 1), v, *a, **k))
    if not os.environ.get("HS3_OUT", "").strip():
        monkeypatch.setenv("HS3_OUT", f"/scratch/{os.environ.get('USER', 'x')}/iq1/probe.json")
    P.test_hs3_ids_chain_probe(mesh_device, monkeypatch)
