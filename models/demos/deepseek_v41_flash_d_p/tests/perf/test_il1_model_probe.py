# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.1 probe (F340, model level): INDEXER_QK_LOFI on (the plain indexers' ring score as transposed tiles, the qk
matmul at exact LoFi) vs an off side, call-time, both sides in one load, on the held model the gate units use (layers
0-20 under DECODER_SKIP=decode, BRINGUP_CHUNK=8192 and the gate's walls env; every executed plain indexer layer runs the
changed score call). HS.3's probe (tests/perf/test_hs3_ids_chain_probe.py) with the switch INDEXER_QK_LOFI, the off
side by IL1_OFF:
- lofi  (default): INDEXER_QK_LOFI=off + INDEXER_QK_FIDELITY=lofi, today's committed path (IL.0). Timing: the walls and
  device-clock stamps per cell (HS3_N seeded-random rounds); IL.0's plain LoFi truncates the keys, so its layer bytes
  differ from on by design: the byte / stress mismatches are reported, not asserted (builds after warm-up still are);
- hifi2: INDEXER_QK_LOFI=off + INDEXER_QK_FIDELITY=hifi2, the HiFi2 path: every layer's output bytes must be equal
  (the owner's target, at model level), stress chunks too, 0 builds.
Metrics il1_* (lofi) / il1h_* (hifi2); json HS3_OUT (default /scratch/$USER/il1/model_<off>.json).

    <the gate's walls env> HS3_N=6 HS3_STRESS=2 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_model_probe.py
    <the gate's walls env> IL1_OFF=hifi2 HS3_N=1 HS3_STRESS=2 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_model_probe.py
"""

from __future__ import annotations

import contextlib
import os

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P

BATCH_SHARED = True
BATCH_ITEM_VARS = P.BATCH_ITEM_VARS + ("IL1_OFF",)
BATCH_LAYERS = "executed"


@pytest.mark.timeout(4 * 3600)
def test_il1_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    # (DS41-523: the probe's first import of these reloads tests/packed/packed_common, which would put its switch back
    # over the patch below: import them first)
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common, test_packed_walls  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter  # noqa: F401

    off = os.environ.get("IL1_OFF", "lofi").strip() or "lofi"
    assert off in ("lofi", "hifi2"), off
    monkeypatch.setattr(P, "KEY", "INDEXER_QK_LOFI")
    sw = P._pc.switch

    @contextlib.contextmanager
    def switch(key, value):
        if key != "INDEXER_QK_LOFI":
            with sw(key, value):
                yield
            return
        with sw("INDEXER_QK_FIDELITY", off), sw("INDEXER_QK_LOFI", value):
            yield

    monkeypatch.setattr(P._pc, "switch", switch)
    assert P.test_hs3_ids_chain_probe.__globals__["_pc"].switch is switch
    tag = "il1_" if off == "lofi" else "il1h_"
    rec = P.metrics.record
    monkeypatch.setattr(P.metrics, "record", lambda name, v, *a, **k: rec(name.replace("hs3_", tag, 1), v, *a, **k))
    if not os.environ.get("HS3_OUT", "").strip():
        monkeypatch.setenv("HS3_OUT", f"/scratch/{os.environ.get('USER', 'x')}/il1/model_{off}.json")
    try:
        P.test_hs3_ids_chain_probe(mesh_device, monkeypatch)
    except AssertionError as e:
        # IL.0's LoFi differs from on by design: only its byte / stress comparisons may fail; builds never
        if off == "lofi" and str(e).startswith("HS.3:"):
            print(f"IL1 model probe (off = IL.0 lofi): expected byte difference: {e}", flush=True)
            return
        raise
