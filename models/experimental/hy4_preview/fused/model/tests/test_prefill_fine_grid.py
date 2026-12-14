# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PrefillDecodeModel(prefill_grid=): prefill passes that start off the 4,096-token stripe period (on the 32-row
tile grid the stack's writer takes), against the same prompts brought in by passes on the period.

    HY4_MOCK=1 pytest <this file>
    HY4_TEST_TIMEOUT=2400 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

Env: as test_prefill_decode_model.py, and HY4_PDM_GRID (32; 512, the SP slab, is the grid that is equal in every bit).

What runs (the pattern of test_prefill_decode_model.py steps 3 and 4):
  1. a 9,000-token prompt on rows 0 and 1 by passes on the period ([0, 4096) [4096, 8192) [8192, 9000)): the two
     reference rows (their logits say how far two rows of the same prompt are apart);
     the same prompt on row 2 by passes off the period: [0, 1600) [1600, 3200) [3200, 7296) [7296, 9000) (a short
     pass, a short pass that starts inside a 128-token block's chunk, a full pass that crosses a period, a tail);
     one step of the three rows: the first token of each and the logits of row 2 against row 0's
  2. STEPS further steps of the three rows, each fed its own token: the tokens of row 2 against row 0's
  3. a second turn that keeps 6,000 tokens: on row 2 the passes restart at 6000 // grid * grid (5,984 with a grid of
     32: ONE pass of 2,806 tokens), on row 0 at 4,096 (two passes: 4,694 tokens), fresh on row 3 (three passes): one
     step of the three rows, first tokens and logits against the fresh row
  4. the pass times: full passes, the short passes, the second turn's one pass against its two
Before step 1's decode pass the stack's cache rows of row 2 are read back and compared with row 0's, layer by layer
(lines HY4_FG .. ROWS): which rows differ, by how much, in which pass and where in the 512-token slab.
Lines start with HY4_FG.
"""

import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests import test_prefill_decode as PD
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MAX_SEQ = int(os.environ.get("HY4_PDM_MAX_SEQ", "16384"))
LAYOUT = os.environ.get("HY4_PD_PREFILL", "tp32")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
GRID = int(os.environ.get("HY4_PDM_GRID", "32"))
STEPS = int(os.environ.get("HY4_FG_STEPS", "6"))

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def passes(model, row, ids, bounds, keep=0):
    """The prompt's positions [keep, len) on ``row`` by the passes ``bounds`` ([(start, end)]; the first starts at
    ``keep``), then the rewind by one. Returns the seconds of each pass (the restore included)."""
    assert bounds[0][0] == keep and bounds[-1][1] == len(ids), (bounds, keep, len(ids))
    model.reset_row(row, keep=keep)
    times = []
    for start, end in bounds:
        t0 = time.perf_counter()
        model.prefill(row, ids, start, end)
        times.append(time.perf_counter() - t0)
    model.reset_row(row, keep=len(ids) - 1)
    return times


def on_period(start, n, chunk=pb.CHUNK):
    return [(s, min(s + chunk, n)) for s in range(start, n, chunk)]


def step(model, feed):
    """One pass: {row: (token, position)}. Returns ({row: next token}, logits [8, vocab] or None on the mock)."""
    tokens = [feed[r][0] if r in feed else None for r in range(ROWS)]
    positions = [feed[r][1] if r in feed else 0 for r in range(ROWS)]
    got = model.step(tokens, positions)
    return {r: int(got[r]) for r in feed}, (None if is_mock() else model.read_logits().clone())


def against(logits, row, ref):
    """Row ``row``'s logits against row ``ref``'s: (equal in every bit, largest difference, pcc)."""
    a, b = logits[row].float(), logits[ref].float()
    return bool(torch.equal(logits[row], logits[ref])), float((a - b).abs().max()), float(pcc(b, a))


def rows_report(model, ref, row, n, starts):
    """The stack's cache rows of positions [0, n - 32) of user ``row`` against user ``ref``'s (the same prompt, other
    passes), read back through the host: per layer the positions whose latent row differs (count, the largest
    difference, where they lie: the first ones, by the pass they were written in, by their place in a 512-token SP
    slab) and the same for the index keys of a full-indexer layer. Layer 0's rows depend on the token alone."""
    host = model.bridge.read_host()
    n = n // 32 * 32 - 32  # (whole tiles below the last one: the tail tile holds padding rows of the last pass)
    bounds = list(starts) + [n]
    out = []
    for layer in range(model.layers):
        for kind, get in (("latent", host.latent), ("index key", host.index_key if host.is_full(layer) else None)):
            if get is None:
                continue
            a, b = get(ref, layer, n), get(row, layer, n)
            d = (a - b).abs().amax(dim=-1)
            bad = torch.nonzero(d > 0).flatten()
            if bad.numel() == 0:
                out.append(f"layer {layer} {kind}: all {n} rows equal in every value")
                continue
            by_pass = [int(((bad >= lo) & (bad < hi)).sum()) for lo, hi in zip(bounds, bounds[1:])]
            slab = torch.bincount((bad % 512) // 32, minlength=16).tolist()
            rel = float((d[bad] / a[bad].abs().amax(dim=-1).clamp_min(1e-9)).max())
            out.append(
                f"layer {layer} {kind}: {bad.numel()} of {n} rows differ (largest difference {float(d.max()):.4g}, "
                f"relative to the row's largest value {rel:.3g}; row pcc min {float(pb.row_pcc(a[bad], b[bad]).min()):.6f}); "
                f"first {bad[:8].tolist()}, last {bad[-4:].tolist()}; by pass {dict(zip(bounds, by_pass))}; by tile of the "
                f"512-token slab {slab}"
            )
    return out


@galaxy
@pytest.mark.timeout(0)
def test_prefill_fine_grid(mesh_device):
    mesh, n = mesh_device, TD.LAYERS
    short, long = TD.golden_of(31), TD.golden_of(3000)
    label = (
        f"prefill grid {GRID} [{n} layers, prefill layout {LAYOUT}, experts {TD.SPLIT}, {MAX_SEQ} positions a row"
        + (f", layers {SHARED} on one copy of the experts]" if SHARED else "]")
    )
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    PD.MAX_SEQ = MAX_SEQ  # (mock_stores reads it)
    model = PrefillDecodeModel(
        mesh,
        layers=n,
        max_positions=MAX_SEQ,
        keep_logits=True,
        prefill_layout=LAYOUT,
        mlp_split=TD.SPLIT,
        stores=PD.mock_stores(mesh, n) if is_mock() else None,
        shared_layers=() if is_mock() else SHARED,
        prefill_grid=GRID,
    )
    assert model.prefill_grid == GRID and model.prefill_chunk == pb.CHUNK
    try:
        ids_s = [int(t) for t in short["input_ids"]][: short["meta"]["prompt_len"]]
        ids_l = [int(t) for t in long["input_ids"]][: long["meta"]["prompt_len"]]
        first = (ids_l * 3)[:9000]
        N = len(first)
        t = {}
        # 1. the references on the period, and row 2 off it
        t["9000 on the period (row 0)"] = passes(model, 0, first, on_period(0, N))
        t["9000 on the period (row 1)"] = passes(model, 1, first, on_period(0, N))
        g = lambda v: v // GRID * GRID  # (the starts on the grid under test: 1,600 / 3,200 / 7,296 with a grid of 32)
        off = [(0, g(1600)), (g(1600), g(3200)), (g(3200), g(3200) + 4096), (g(3200) + 4096, N)]
        assert all(s % GRID == 0 and 0 < e - s <= pb.CHUNK for s, e in off), (off, GRID)
        t["9000 off the period (row 2)"] = passes(model, 2, first, off)
        if not is_mock():  # (before any step: the rows the passes left, row 2's against row 0's, layer by layer)
            for line in rows_report(model, 0, 2, N, [s for s, _ in off]):
                logger.info(f"HY4_FG {label} ROWS {line}")
        feed = {r: (first[-1], N - 1) for r in (0, 1, 2)}
        tok1, logits = step(model, feed)
        ref1 = None if logits is None else against(logits, 1, 0)
        got1 = None if logits is None else against(logits, 2, 0)
        # 2. further steps, each row on its own tokens
        seq = {r: [tok1[r]] for r in (0, 1, 2)}
        for j in range(STEPS):
            got, _ = step(model, {r: (seq[r][-1], N + j) for r in (0, 1, 2)})
            for r in (0, 1, 2):
                seq[r].append(got[r])
        # 3. the second turn
        second = first[:6000] + (ids_s * 90)[:2790]
        M = len(second)
        keep = 6000 // GRID * GRID
        t[f"turn 2 from {keep} (row 2)"] = passes(model, 2, second, on_period(keep, M), keep=keep)
        t["turn 2 from 4096 (row 0)"] = passes(model, 0, second, on_period(4096, M), keep=4096)
        t["turn 2 fresh (row 3)"] = passes(model, 3, second, on_period(0, M))
        tok2, logits = step(model, {r: (second[-1], M - 1) for r in (0, 2, 3)})
        ref2 = None if logits is None else against(logits, 0, 3)
        got2 = None if logits is None else against(logits, 2, 3)
        status = {} if is_mock() else model.status()
        logger.info(
            f"HY4_FG {label} PROMPT of {N}: first tokens rows 0 / 1 (on the period) / 2 (passes {off}): {tok1}; logits of row 1 "
            f"against row 0 (equal in every bit, largest difference, pcc) {ref1}, of row 2 against row 0 {got1}; the next "
            f"{STEPS} tokens: row 0 {seq[0]}, row 1 {seq[1]}, row 2 {seq[2]}"
        )
        logger.info(
            f"HY4_FG {label} SECOND TURN of {M} (6,000 kept): first tokens row 0 (from 4,096) / row 2 (from {keep}) / row 3 "
            f"(fresh): {tok2}; logits of row 0 against row 3 {ref2}, of row 2 against row 3 {got2}; status {status or 'at rest'}"
        )
        logger.info(
            f"HY4_FG {label} passes, ms each with the restore: "
            f"{ {k: [round(1e3 * v, 1) for v in ts] for k, ts in t.items()} }; {model.passes} passes, the stack's part "
            f"{1e3 * model.prefill_s / max(model.passes, 1):.1f} ms a pass, the restore {1e3 * model.restore_s / max(model.passes, 1):.2f} ms"
        )
        if is_mock():
            return
        assert not status, status
        assert tok1[0] == tok1[1] == tok1[2], f"the same prompt on and off the period gave {tok1}"
        assert tok2[0] == tok2[2] == tok2[3], f"the second turn from 4,096, from {keep} and fresh gave {tok2}"
        assert got1[2] > 0.999 and got2[2] > 0.999, (got1, got2)
    finally:
        model.close()
