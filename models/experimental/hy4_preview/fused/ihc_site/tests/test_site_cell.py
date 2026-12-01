# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode iHC site pair on ONE chip in the layer program's two forms (tests/test_split.py's ``Half``: site A with
its data fetched, then site B resident; "plain" = unsplit, "split" = IhcSite.split), 16 cores: everything the pair
leaves (x handed to the sender's staging, the streams, pre / post, the RMS state, the status words) against a SAVED
run in every bit, and the time of the pair as a trace.

    test_site_cell   one device session; for each form of HY4_SITE_CELL_FORMS (plain, split):
        1. the pair once, eager: the state against the saved run (``<HY4_SITE_CELL_GOLDEN>/site_cell_<form>_n<N>.pt``,
           N = the pairs run so far on the form's streams; written only with HY4_SITE_CELL_SAVE=1);
        2. the pair captured as one trace (HY4_SITE_CELL_REPLAYS > 0 only): HY4_SITE_CELL_SAMPLES samples of
           HY4_SITE_CELL_REPLAYS replays behind one wait each: us a replay; then the state again against the saved
           run of that many pairs (every pair post-mixes the streams once more: the count is part of the name).

Lines start with HY4_SITE_CELL; the last ones are, per sample, ``HY4_SITE_CELL sample us=<sum over the forms>`` and
once ``HY4_SITE_CELL pair us=<the median sample>``. On the mock the programs are compiled and placed; nothing runs.
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.ihc_site.op import SiteRef, _run
from models.experimental.hy4_preview.fused.ihc_site.tests.test_ihc_site import MOCK, TRACE_REGION_BYTES, _inputs
from models.experimental.hy4_preview.fused.ihc_site.tests.test_split import Half, _weights
from models.experimental.hy4_preview.reference.ihc import IHCConfig

pytestmark = pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES})
FORMS = [v for v in os.environ.get("HY4_SITE_CELL_FORMS", "plain,split").split(",") if v]
REPLAYS = int(os.environ.get("HY4_SITE_CELL_REPLAYS", "100"))
SAMPLES = int(os.environ.get("HY4_SITE_CELL_SAMPLES", "9"))
GOLDEN = os.environ.get("HY4_SITE_CELL_GOLDEN", "")
SAVE = os.environ.get("HY4_SITE_CELL_SAVE", "0") == "1"
K, T = 16, 8
TENSORS = ("x", "streams", "pre", "post", "stat")


def _bits(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype in (torch.float32, torch.int32, torch.uint32):
        return t.view(torch.int32)
    if t.dtype == torch.float64:
        return t.view(torch.int64)
    return t


def against_saved(label, name, state):
    """True when everything the pair left is the saved run's in every bit (or was saved now)."""
    assert GOLDEN, "HY4_SITE_CELL_GOLDEN is not set"
    assert (state["status"], state["gather"]) == (0, 0), f"{label}: status {state['status']:#x} gather {state['gather']:#x}"
    got = {k: state[k].detach().clone() for k in TENSORS}
    path = os.path.join(GOLDEN, f"{name}.pt")
    if not os.path.exists(path):
        assert SAVE, f"{path}: no saved run (HY4_SITE_CELL_SAVE=1 writes one)"
        os.makedirs(GOLDEN, exist_ok=True)
        torch.save(got, path)
        logger.info(f"HY4_SITE_CELL {label}: the state saved to {path}")
        return True
    ref = torch.load(path)
    counts = {}
    for k in TENSORS:
        assert ref[k].dtype == got[k].dtype and ref[k].shape == got[k].shape, (k, ref[k].dtype, got[k].dtype)
        counts[k] = int((_bits(ref[k]) != _bits(got[k])).sum())
    finite = all(bool(torch.isfinite(got[k].float()).all()) for k in TENSORS)
    logger.info(
        f"HY4_SITE_CELL {label}: values that differ in a bit from the saved run's: "
        + ", ".join(f"{k} {counts[k]} of {got[k].numel()}" for k in TENSORS)
        + ("" if finite else " (NOT ALL FINITE)")
    )
    return not any(counts.values())


def test_site_cell(device):
    cfg = IHCConfig()
    weights, gammas = _weights("random", cfg)
    x, f = _inputs(cfg, T, seed=0)
    f = (f * 1e-3).to(torch.bfloat16).float()  # small, so the replayed post-mixes keep the streams finite
    ok, per_form = True, []
    for name in FORMS:
        split = name == "split"
        h = Half(device, cfg, K, split, x, gammas, weights)
        d_f = h.site.rows_to_device(f, ttnn.bfloat16)
        _run(*h.site.program(h.d_x, params=SiteRef(h.table, 1), y=h.d_y, norm_out=h.norm))

        def pair():
            h.run(0, d_f)
            h.run(1, d_f, resident=True)

        pair()
        if MOCK:
            logger.info(f"HY4_SITE_CELL {name}: the pair compiled and placed on the mock")
            continue
        ttnn.synchronize_device(device)
        pairs = 1
        ok = against_saved(f"{name}, {pairs} pair", f"site_cell_{name}_n{pairs}", h.state(T, split=split)) and ok
        if not REPLAYS:
            continue
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        try:
            try:
                pair()
            finally:
                ttnn.end_trace_capture(device, tid, cq_id=0)
        except BaseException:
            ttnn.release_trace(device, tid)
            raise
        pairs += 1
        try:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
            pairs += 1
            times = []
            for _ in range(SAMPLES):
                t0 = time.perf_counter()
                for _ in range(REPLAYS):
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(device)
                times.append(1e6 * (time.perf_counter() - t0) / REPLAYS)
                pairs += REPLAYS
        finally:
            ttnn.release_trace(device, tid)
        ok = against_saved(f"{name}, {pairs} pairs", f"site_cell_{name}_n{pairs}", h.state(T, split=split)) and ok
        logger.info(
            f"HY4_SITE_CELL {name}: the pair A (fetched), B (resident) as a trace, us a replay ({SAMPLES} samples of "
            f"{REPLAYS} replays): min {min(times):.2f}, median {statistics.median(times):.2f}, max {max(times):.2f}"
        )
        per_form.append(times)
    if MOCK:
        return
    assert ok, "the site pair's state is not the saved run's in every bit"
    if not REPLAYS:
        return
    sums = [sum(sample) for sample in zip(*per_form)]
    for value in sums:
        logger.info(f"HY4_SITE_CELL sample us={value:.3f}")
    logger.info(
        f"HY4_SITE_CELL forms {FORMS}: " + ", ".join(f"{statistics.median(t):.2f}" for t in per_form) + " us a replay"
    )
    logger.info(f"HY4_SITE_CELL pair us={statistics.median(sums):.3f}")
