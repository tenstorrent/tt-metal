# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The four chip-local programs of a fused iHC site (``tt/hy4/ihc_fused.py``: the coefficient program, ``broadcast``,
``mix``, ``post``) on ONE chip as ONE trace a row count: the time of a replay, and the values of the replays against
the op chains' in every bit.

    test_ihc_site_cell   one device session; for each row count of HY4_PF_CELL_ROWS (a chip's rows of a 1,024-row and
                         of a 4,096-row pass: 128, 512):
                           1. the op chains on the host-written inputs, eager: the reference values;
                           2. the four programs captured as one trace, HY4_PF_CELL_SAMPLES samples of
                              HY4_PF_CELL_REPLAYS replays behind one wait each: us a replay;
                           3. the outputs of the last replay against the reference, bit for bit;
                           4. OTHER inputs written by the host into the same device tensors, the chains again, ONE more
                              replay, its outputs against the new reference bit for bit (a replay computes from what
                              is in DRAM now, whatever ran before);
                           5. each program as a trace of its own (HY4_PF_CELL_PART_SAMPLES samples; for the record).
                         The inputs, the references and the comparison are those of ``test_hy4_ihc_fused.py``.

Lines start with HY4_PF_CELL; the last ones are, per sample, ``HY4_PF_CELL sample us=<sum over the row counts>`` and
once ``HY4_PF_CELL site us=<the median sample>``. On the mock the chains and the programs are compiled and placed;
nothing runs, nothing is compared, no time is printed.
"""

from __future__ import annotations

import importlib.util
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.hy4 import ihc_fused

_spec = importlib.util.spec_from_file_location(
    "hy4_ihc_fused_programs", Path(__file__).with_name("test_hy4_ihc_fused.py")
)
cells = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cells)

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
ROWS = [int(v) for v in os.environ.get("HY4_PF_CELL_ROWS", "128,512").split(",") if v]
REPLAYS = int(os.environ.get("HY4_PF_CELL_REPLAYS", "100"))
SAMPLES = int(os.environ.get("HY4_PF_CELL_SAMPLES", "9"))
PART_SAMPLES = int(os.environ.get("HY4_PF_CELL_PART_SAMPLES", "3"))
N, C, TP = cells.N, cells.C, cells.TP
NAMES = ("coefficients (fp32)", "broadcast (fp32)", "mix (bf16)", "post (fp32)")


def _host_set(rows, seed):
    hx, hg, hh = cells.host_inputs(rows, 1, seed=seed)
    return hx, hg, hh, cells.host_gathered(rows, 1, seed=7 * seed + 1)


def _free(outs):
    for t in outs:
        ttnn.deallocate(t)


def _capture(device, fn):
    """``fn`` captured as a trace: (trace id, the capture's output tensors)."""
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            outs = fn()
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, tid)
        raise
    return tid, outs


def _samples(device, tid, samples, replays):
    """us a replay, ``samples`` times: ``replays`` replays back to back behind one wait."""
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    ttnn.synchronize_device(device)
    out = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        out.append(1e6 * (time.perf_counter() - t0) / replays)
    return out


def _one_size(device, rows):
    """(us a replay of the site's four programs per sample, every comparison equal)."""
    label = f"[1 chip, {rows} rows, {N} streams of {C}]"
    hx, hg, hh, hgat = _host_set(rows, seed=rows + 1)
    x = cells.upload(hx, device, ttnn.float32, False)
    g = cells.upload(hg, device, ttnn.float32, False)
    h = cells.upload(hh, device, ttnn.bfloat16, False)
    gathered = cells.upload(hgat, device, ttnn.float32, False)
    wrap = cells.fake_wrap(device, 1, seed=rows)
    consts = ihc_fused._consts(wrap, N * C)

    def chains():
        return (
            cells.chain_coef(wrap, gathered, N * C),
            cells.chain_broadcast(g),
            cells.chain_mix(x, g),
            cells.chain_post(x, h, g),
        )

    def site():
        coef = ihc_fused.coefficient_program(gathered, consts, N, TP)
        spread = ihc_fused.broadcast(g)
        return coef, spread, ihc_fused.mix(x, spread, N), ihc_fused.post(x, h, spread, N)

    if MOCK:
        _free(chains())
        _free(site())
        logger.info(f"HY4_PF_CELL {label}: the chains and the four programs compiled and placed on the mock")
        return [], True

    def reference():
        outs = chains()
        ttnn.synchronize_device(device)
        host = [cells.download(t, device, False) for t in outs]
        _free(outs)
        return host

    def equal(tag, want, outs):
        ok = True
        for name, w, t in zip(NAMES, want, outs):
            same, line = cells.compare(name, w, cells.download(t, device, False))
            ok = ok and same
            logger.info(f"HY4_PF_CELL {label} {tag}: {line}")
        return ok

    want = reference()
    warm = site()
    ttnn.synchronize_device(device)
    ok = equal("eager", want, warm)
    _free(warm)

    tid, outs = _capture(device, site)
    try:
        times = _samples(device, tid, SAMPLES, REPLAYS)
        ok = equal(f"replay {SAMPLES * REPLAYS + 1} of the trace", want, outs) and ok
        # other values in the same device tensors: a replay must give THEIR results
        hx2, hg2, hh2, hgat2 = _host_set(rows, seed=3 * rows + 11)
        for host, dev, dtype in (
            (hx2, x, ttnn.float32),
            (hg2, g, ttnn.float32),
            (hh2, h, ttnn.bfloat16),
            (hgat2, gathered, ttnn.float32),
        ):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(host[0:1], dtype=dtype, layout=ttnn.TILE_LAYOUT), dev)
        want2 = reference()
        assert any(not torch.equal(a, b) for a, b in zip(want, want2)), "the second input set changes nothing"
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        ok = equal("one replay on other inputs", want2, outs) and ok
    finally:
        ttnn.release_trace(device, tid)
        _free(outs)
    logger.info(
        f"HY4_PF_CELL {label} the four programs as ONE trace, us a replay ({SAMPLES} samples of {REPLAYS} replays): "
        f"min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
    )

    if PART_SAMPLES > 0:
        spread = ihc_fused.broadcast(g)
        parts = (
            (NAMES[0], lambda: (ihc_fused.coefficient_program(gathered, consts, N, TP),)),
            (NAMES[1], lambda: (ihc_fused.broadcast(g),)),
            (NAMES[2], lambda: (ihc_fused.mix(x, spread, N),)),
            (NAMES[3], lambda: (ihc_fused.post(x, h, spread, N),)),
        )
        for name, fn in parts:
            ptid, pouts = _capture(device, fn)
            try:
                pt = _samples(device, ptid, PART_SAMPLES, REPLAYS)
            finally:
                ttnn.release_trace(device, ptid)
                _free(pouts)
            logger.info(f"HY4_PF_CELL {label} {name} alone as a trace: {min(pt):.1f} us a replay (min of {len(pt)})")
        ttnn.deallocate(spread)
    for t in (x, g, h, gathered):
        ttnn.deallocate(t)
    return times, ok


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 << 20}], indirect=True)
def test_ihc_site_cell(device):
    per_size, ok = [], True
    for rows in ROWS:
        times, same = _one_size(device, rows)
        per_size.append(times)
        ok = ok and same
    if MOCK:
        return
    assert ok, "a program's values are not the op chain's in every bit"
    sums = [sum(sample) for sample in zip(*per_size)]
    for value in sums:
        logger.info(f"HY4_PF_CELL sample us={value:.2f}")
    logger.info(
        f"HY4_PF_CELL rows {ROWS}: " + ", ".join(f"{statistics.median(t):.1f}" for t in per_size) + " us a replay"
    )
    logger.info(f"HY4_PF_CELL site us={statistics.median(sums):.2f}")
