# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS.4 (OWNER 2026-12-03): the model-level check of the switches whose paths call the ops DS.4 ported to native C++
(off the shipped settings): ONE chunk [0, chunk) of the golden's ids on a fresh state, every layer, run with the
Python routes of ckv_bfp4 / bfp_round (tests/ds4_python_routes.py, the pre-DS.4 code) put in place of
ttnn.bringup.ds41.ckv_bfp4 / bfp_round, then with the native ops; every layer output, the final hidden state and every
served record hashed (test_cross_branch's entries): ds4_switch_mismatch = entries that differ (== 0).

The model is loaded with the switches in the environment, e.g.
    DS41_CKV_FORMAT=bfp4_rows DS41_WINDOW_KV_FORMAT=bfp8_blocks BRINGUP_CHUNK=5120 PYTHONPATH=$PWD \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_ds4_switch_parity.py
"""

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import begin_chunk, mesh_parametrize, spec

S = spec()
BATCH_SHARED = True


def _one_chunk(model, layers, tokens, chunk: int) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tests import cross_branch_common as X
    from models.demos.deepseek_v41_flash_d_p.tests.test_cross_branch import _served

    entries = {}
    state = model.new_state(chunk)
    ids = tokens[:chunk]
    begin_chunk(model, ids, 0)
    h = model.embed(ids)
    for i in layers:
        h2 = model.layer(i, h, 0, state)
        model.free(h)
        h = h2
        entries[f"layer_L{i:02d}"] = X.sha(model.to_host(h))
    hidden = model.final_norm(h)
    model.free(h)
    model.sync()
    entries["final_hidden"] = X.sha(model.to_host(hidden))
    model.free(hidden)
    for i in layers:
        for name, t in _served(state, i, 0, chunk).items():
            entries[f"L{i:02d}.{name}"] = X.sha(t)
    model.sync()
    return entries


@mesh_parametrize(timeout_s=2400)
def test_ds4_switch_parity(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import ds4_python_routes as py
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    layers = S.layers()
    chunk = int(S.get("target.chunk"))
    tokens = Golden.for_rung(S, "last").tokens()
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    sw = {k: settings.get(k) for k in ("CKV_FORMAT", "WINDOW_KV_FORMAT", "INDEX_K_SOURCE", "POS_DYNAMIC")}
    print(f"DS4_SWITCH settings {sw}", flush=True)
    ns = ttnn.bringup.ds41
    native = (ns.ckv_bfp4, ns.bfp_round)
    calls = {"ckv_bfp4": 0, "bfp_round": 0}

    def count(name, fn):
        def wrapped(*a, **k):
            calls[name] += 1
            return fn(*a, **k)

        return wrapped

    runs = {}
    try:
        ns.ckv_bfp4, ns.bfp_round = count("ckv_bfp4", py.ckv_bfp4_py), count("bfp_round", py.bfp_round_py)
        runs["python"] = _one_chunk(model, layers, tokens, chunk)
        py_calls = dict(calls)
    finally:
        ns.ckv_bfp4, ns.bfp_round = native
    calls.update({"ckv_bfp4": 0, "bfp_round": 0})
    ns.ckv_bfp4, ns.bfp_round = count("ckv_bfp4", native[0]), count("bfp_round", native[1])
    try:
        runs["native"] = _one_chunk(model, layers, tokens, chunk)
    finally:
        ns.ckv_bfp4, ns.bfp_round = native
    a, b = runs["python"], runs["native"]
    bad = sorted(k for k in a if a[k] != b.get(k)) + sorted(set(b) - set(a))
    print(
        f"DS4_SWITCH calls python {py_calls} native {calls}; {len(bad)} of {len(a)} entries differ: {bad[:8]}",
        flush=True,
    )
    metrics.record("ds4_switch_mismatch", len(bad))
    metrics.record("ds4_switch_entries", len(a))
    metrics.record("ds4_switch_ckv_bfp4_calls", calls["ckv_bfp4"])
    metrics.record("ds4_switch_bfp_round_calls", calls["bfp_round"])
    assert not bad, bad[:8]
