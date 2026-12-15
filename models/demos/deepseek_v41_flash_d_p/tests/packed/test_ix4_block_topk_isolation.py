# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IX.4 (F339, OWNER 2026-12-05): slot isolation of the block path's main-based selection (INDEXER_BLOCK_TOPK chain /
two_level: main's block maxima, #68623 block_max_output, and main's two-level topk_large_indices), on the serving entry.

The fast tier (test_packed_fast_tier.run_tier: the same requests, chunks, bystanders, the alone and packed worlds and
the same == 0 checks) with every eligible indexer call on the block path (indexer.force_block_select(True), as
runtime.compile warms it: the default reaches the block path only at >= 196608 keys, far above these histories) and
INDEXER_BLOCK_TOPK=two_level. The mode is read per call (indexer.block_topk_mode, every caller in tt/indexer.py), but
the batch counts INDEXER_BLOCK_TOPK among the switches its held model was loaded with (hooks.batch_settings; not in
batch_call_settings), so flipping its environment would ask for another model (F269, NeedsFreshProcess): the test
patches block_topk_mode for the tier instead (the held model, its load and the environment unchanged; the load-time
main_maxima setup is the same call at the first block-path call, inside runtime.compile). Its plain indexers' glued
one call then takes TtIndexer.main_maxima (bsel_epilogue's block_max_output, block_topk) and two_level_fits (main's
two-level top-k where the capacity fits its width range, else main's maxima + the chain), the code the default (fbm)
never runs in the other isolation units. The bench (runtime.compile included) is built inside the switches, so both
paths' programs are warmed for this side: 0 programs built after warm-up.

Metrics packed_fast_blocktopk_* (the fast tier's names under this prefix), packed_fast_blocktopk_tier_s.

    BRINGUP_CHUNK=8192 <the gate's packed env> DS41_ENGRAM_TABLE=resident scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/packed/test_ix4_block_topk_isolation.py
"""

from __future__ import annotations

import importlib
import sys
import time

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_fast_tier as _ft


def _fresh(mod):
    """The helper module as this file sees it now (FIX.46: the resident runner keeps helper modules of an earlier
    request)."""
    if sys.modules.get(mod.__name__) is mod:
        return importlib.reload(mod)
    return importlib.import_module(mod.__name__)


_ft = _fresh(_ft)

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True  # (the gate's accuracy load, as the fast tier)
ISOLATION_TEST = True  # F339: slot isolation; the gate checks these tests reach the task's changed model code
BATCH_MAX_SEQ = 147456
assert BATCH_MAX_SEQ == _ft.BATCH_MAX_SEQ, (BATCH_MAX_SEQ, _ft.BATCH_MAX_SEQ)
MODE = "two_level"


@mesh_parametrize(timeout_s=1800)
def test_ix4_block_topk_isolation(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt import indexer as IX
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    t0 = time.time()
    assert MODE in settings.table["INDEXER_BLOCK_TOPK"].choices, MODE
    monkeypatch.setattr(IX, "block_topk_mode", lambda: MODE)
    with IX.force_block_select(True):
        v, paths, hide, fallback, bench, _ = _ft.run_tier(
            mesh_device,
            "packed_fast_blocktopk",
            _ft.REQS,
            _ft.CHUNKS,
            _ft.BYSTANDERS,
            _ft.MAX_SEQ,
            slots=_ft.CANARY + 1 + len(_ft.REQS),
        )
    monkeypatch.undo()
    metrics.record("packed_fast_blocktopk_tier_s", round(time.time() - t0, 1))
    assert v.out_mm == 0 and v.served_mm == 0 and v.ack_mm == 0 and v.bystander_mm == 0, "slot isolation broken"
    assert v.out_diff == 0, v.out_diff
    assert fallback == 0, f"{fallback} packed chunks did not run the one call"
    assert paths.one_ring, "no indexer layer took the one ring call"
    assert bench.builds == 0, f"{bench.builds} programs built after runtime.compile"
