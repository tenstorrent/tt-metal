# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PF.3 probe (OWNER 2026-12-03, PK.1 fix 7; not a gate): the single serving entry's ids readback
(tt/runners/adapter.DS41PrefillRuntime._host_ids) under SINGLE_IDS_READBACK=per_row (one blocking to_torch per SP
row) and =once (the rows' reads enqueued back to back, one wait). The held model's serving runtime (no KV cache, no
forward): an engine input per start in PF3_POS (make_chunk_input: server order, PAD tail at PF3_END_FRAC of the
chunk), both sides' ids compared (must be equal), then each side's readback timed PF3_ITERS times, alternating sides.
Prints `[pf3] <side> pos=<p> median_ms=<x>`; records pf3_* metrics.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192
        scripts/run_safe_pytest.sh --run-all --no-precompile
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf3_ids_readback.py"
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as _settings

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("PF3_POS", "PF3_ITERS")
SIDES = ("per_row", "once")


def _side(monkeypatch, side):
    """The call-time switch for the next readback. DS41-314: only this switch in the load's snapshot (never
    settings.refresh() on the held model, which would re-read every switch from this request's environment)."""
    monkeypatch.setenv(_settings.env_name("SINGLE_IDS_READBACK"), side)
    if _settings.snap is not None:
        _settings.snap["SINGLE_IDS_READBACK"] = side


@pytest.mark.timeout(1800)
def test_pf3_ids_readback(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W

    chunk = int(os.environ.get("BRINGUP_CHUNK", "8192"))
    pos = [int(x) for x in os.environ.get("PF3_POS", "51200,1024000").split(",") if x.strip()]
    iters = int(os.environ.get("PF3_ITERS", "30"))
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))  # (the walls' slot capacity, as test_pf2_sdpa_capacity)
    monkeypatch.setitem(S.data["target"], "seq", want)
    runtime, _, _, _ = SP._runtime(mesh_device, layers, chunk, want)
    gen = torch.Generator().manual_seed(3)
    out = {}
    for p in pos:
        n = chunk - 37  # a padded tail, as the engine sends
        ids = torch.randint(0, 120000, (n,), generator=gen).tolist()
        inp = runtime.make_chunk_input(ids, start=p)
        got = {}
        for side in SIDES:
            _side(monkeypatch, side)
            got[side] = runtime._host_ids(inp, p, p + n)
        assert torch.equal(got["per_row"], got["once"]), f"pos {p}: the sides' ids differ"
        assert torch.equal(got["once"][:n], torch.tensor(ids, dtype=torch.int64)), f"pos {p}: ids not the input's"
        ttnn.synchronize_device(mesh_device)
        times = {s: [] for s in SIDES}
        for _ in range(iters):
            for side in SIDES:
                _side(monkeypatch, side)
                t0 = time.perf_counter()
                runtime._host_ids(inp, p, p + n)
                times[side].append((time.perf_counter() - t0) * 1e3)
        for side in SIDES:
            med = statistics.median(times[side])
            out[f"pf3_{side}_ms_p{p}"] = med
            print(f"[pf3] {side} pos={p} median_ms={med:.3f} min_ms={min(times[side]):.3f}")
        ttnn.deallocate(inp)
    monkeypatch.delenv(_settings.env_name("SINGLE_IDS_READBACK"), raising=False)
    if _settings.snap is not None:
        _settings.snap["SINGLE_IDS_READBACK"] = _settings._read("SINGLE_IDS_READBACK")
    for k, v in out.items():
        metrics.record(k, round(v, 4))
