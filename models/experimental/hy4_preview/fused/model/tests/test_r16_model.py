# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DecodeModel(rows=16): a decode pass of 16 token rows as a model (program.py Stack(rows16=True) with set_indexer:
the 16-row full-indexer layers; decode_model.py).

    HY4_MOCK=1 HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 pytest <this file> -k mock
    HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 HY4_R16_OUT=<file> pytest <this file> -x -k rows          (the 16-row model)
    HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 HY4_R16_OUT=<file> HY4_R16_ROWS=8 pytest <this file> -x -k rows   (the 8-row one)

test_mock    every program of a 16-row pass built and compiled on the mock mesh; the L1 by program.
test_rows    16 conversations (HY4_R16_ROWS=8: the first or, HY4_R16_HALF=1, the second 8 of them on the 8-row
             model), each a text of its own fed token by token from position 0 for HY4_R16_STEPS passes; per pass and
             row the greedy id and the logits are kept in HY4_R16_OUT. A file of another run named by HY4_R16_REF is
             compared row by row (the same conversation, the same pass): ids equal, the logits' pcc and, where an id
             differs, the reference's own top-1 margin. HY4_R16_LIVE: a comma list of passes' live-row counts to time
             the last pass's trace with (default: all rows).
Lines start with HY4_R16."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

N_ROWS = int(os.environ.get("HY4_R16_ROWS", "16"))
HALF = int(os.environ.get("HY4_R16_HALF", "0"))  # the 8-row model: conversations 8 HALF .. 8 HALF + 7
STEPS = int(os.environ.get("HY4_R16_STEPS", "24"))
TABLES = os.environ.get("HY4_R16_TABLES", "0") == "1"
OUT = os.environ.get("HY4_R16_OUT")
REF = [v for v in os.environ.get("HY4_R16_REF", "").split(",") if v]
STRIDE = 37  # conversation c is the golden text from token 37 c on


def texts():
    """16 texts: the 3000-token golden's ids from 16 different offsets."""
    ids = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    assert len(ids) >= 15 * STRIDE + STEPS + 1
    return [ids[STRIDE * c :] for c in range(2 * ROWS)]


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


@pytest.mark.timeout(0)
def test_mock():
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    model = DM.DecodeModel.open(
        layers=TD.LAYERS, rows=16, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, tables=TABLES
    )
    try:
        st, mesh = model.st, model.mesh
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        tensors, core = view.total_bytes_allocated_per_bank, view.total_bytes_per_bank
        logger.info(
            f"HY4_R16 mock [{TD.LAYERS} layers, 16 rows, tables {TABLES}]: built; L1 tensors {tensors} of {core} B a "
            f"core ({core - tensors} for a program's own buffers); arena {st.arena_bytes} B; full layers {model.full}"
        )
        model.step([0] * 16, [0] * 16)
        model.step([0] * 16, [1] * 16)
        names = [name for name, _, _ in model.programs]
        logger.info(f"HY4_R16 mock: a 16-row pass of {TD.LAYERS} layers: IN | {len(names)} programs | HEAD compiled: {names}")
        # the largest program-buffer set of each kind of program, on the root, a head and another chip
        from models.experimental.hy4_preview.fused.collective import collective as cl
        from models.experimental.hy4_preview.fused.model.tests.test_rows16 import cb_sets

        coords = [(0, 0), (1, 0), (0, 1)]
        new = lambda: ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        rows = {}
        kinds = {}
        for state in st.layers:
            kinds.setdefault((state.full, state.mlp16 is None), state)
        for (full, dense), state in kinds.items():
            a = st._set16_of(state)
            st._use16(state)
            tag = f"{'full' if full else 'shared'}{' dense' if dense else ''} layer {state.key}"
            rows[f"P1 {tag}"] = cb_sets(lambda c: a._p1_chip(c, True)[0], coords)
            rows[f"P2 {tag}"] = cb_sets(lambda c: a._p2_chip(c, "all")[0], coords)
            if state.mlp16 is not None:
                rows[f"MLP {tag}"] = cb_sets(lambda c: state.mlp16._chip_program(c, True)[0], coords)
            else:
                rows[f"MLP (site 1) {tag}"] = cb_sets(lambda c: state.mlp._chip_program(c, True)[0], coords)
                rows[f"MLP (site 2) {tag}"] = cb_sets(lambda c: state.dense2._chip_program(c, True)[0], coords)
            a._programs = {}
            if full:
                slots = [u * st.full_layers + state.rank for u in range(st.scan.total)]
                rows["scan (a block)"] = cb_sets(
                    lambda c: st.scan.append_to(new(), c, slots=slots, rank=state.rank, block=1), coords
                )

                def merge_chip(c):
                    desc, hub = new(), st.merge
                    frag = cl.Fragment(mesh, c, desc, hub.sender_core, [hub.hub_core], hub.wait_limit, timing=hub.timing)
                    hub.append_to(desc, frag, c, user_base=ROWS, cuts=st.cut.cuts_of[1])
                    frag.finish()
                    return desc

                rows["merge (a block)"] = cb_sets(merge_chip, coords)
        for name, by_chip in rows.items():
            worst = max(by_chip.values())
            logger.info(
                f"HY4_R16 mock L1 {name}: largest program-buffer set (root, head, other) {[by_chip[c] for c in coords]}; "
                f"with the tensors {worst[0] + tensors} of {core} B ({core - worst[0] - tensors} free)"
            )
        logger.info(f"HY4_R16 mock: host-write registry: {len(st.hw.entries) if hasattr(st.hw, 'entries') else 'n/a'}")
    finally:
        model.close()


@pytest.mark.timeout(0)
def test_rows():
    if is_mock():
        pytest.skip("needs the board")
    assert OUT, "HY4_R16_OUT=<file>: where this run's ids and logits go"
    rows = N_ROWS
    convs = list(range(2 * ROWS)) if rows == 2 * ROWS else list(range(ROWS * HALF, ROWS * HALF + ROWS))
    text = texts()
    label = f"rows [{TD.LAYERS} layers, experts {TD.SPLIT}, {rows} rows, conversations {convs[0]}..{convs[-1]}, {STEPS} passes]"
    model = DM.DecodeModel.open(
        layers=TD.LAYERS,
        max_positions=16_384,
        check_every=0,
        mlp_split=TD.SPLIT,
        keep_logits=True,
        tables=TABLES,
        **({"rows": rows} if rows != ROWS else {}),
    )
    try:
        mesh = model.mesh
        ids, logits, ms = [], [], []
        t0 = time.perf_counter()
        for s in range(STEPS):
            t1 = time.perf_counter()
            out, lg = model.step([text[c][s] for c in convs], [s] * rows, want_logits=True)
            ms.append(1e3 * (time.perf_counter() - t1))
            ids.append([int(v) for v in out])
            logits.append(lg.float().clone())
            if s < 3 or s == STEPS - 1:
                status = model.status()
                logger.info(f"HY4_R16 {label}: pass {s}: ids {out}; {ms[-1]:.1f} ms on the host; status {status or 'at rest'}")
                assert not status, status
        logger.info(f"HY4_R16 {label}: {STEPS} passes in {time.perf_counter() - t0:.1f} s")
        result = {
            "convs": convs,
            "ids": torch.tensor(ids),
            "logits": torch.stack(logits),
            "layers": TD.LAYERS,
            "rows": rows,
        }
        torch.save(result, OUT)
        logger.info(f"HY4_R16 {label}: ids and logits of {STEPS} passes saved to {OUT}")
        # the pass's trace alone: all rows, then fewer live rows (the last rows idle)
        if model.trace_id is not None:
            lives = [int(v) for v in os.environ.get("HY4_R16_LIVE", str(rows)).split(",") if v]
            tokens = [text[c][STEPS] for c in convs]
            for live in lives:
                model._inputs([tokens[r] if r < live else None for r in range(rows)], [STEPS] * rows)
                rounds = []
                for _ in range(3):
                    ttnn.synchronize_device(mesh)
                    t1 = time.perf_counter()
                    for _ in range(20):
                        ttnn.execute_trace(mesh, model._trace_id, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    rounds.append(1e3 * (time.perf_counter() - t1) / 20)
                status = model.status()
                logger.info(
                    f"HY4_R16 {label}: the pass's trace alone with {live} of {rows} rows live: "
                    f"{' / '.join(f'{v:.3f}' for v in rounds)} ms (20 replays a round); status {status or 'at rest'}"
                )
                assert not status, status
        compare(result, label)
    finally:
        model.close()


def compare(mine, label):
    """This run's rows against the same conversations of the runs named by HY4_R16_REF."""
    for path in REF:
        if not os.path.exists(path):
            logger.info(f"HY4_R16 {label}: no reference file {path}")
            continue
        ref = torch.load(path)
        common = [c for c in mine["convs"] if c in ref["convs"]]
        steps = min(mine["ids"].shape[0], ref["ids"].shape[0])
        same = total = 0
        low, lows, flips = 1.0, [], []
        for c in common:
            a, b = mine["convs"].index(c), ref["convs"].index(c)
            worst = 1.0
            for s in range(steps):
                total += 1
                la, lb = mine["logits"][s, a], ref["logits"][s, b]
                worst = min(worst, pcc(la, lb))
                if int(mine["ids"][s, a]) == int(ref["ids"][s, b]):
                    same += 1
                else:
                    top = torch.topk(lb, 2).values
                    flips.append((c, s, int(mine["ids"][s, a]), int(ref["ids"][s, b]), round(float(top[0] - top[1]), 3)))
            lows.append(round(worst, 6))
            low = min(low, worst)
        logger.info(
            f"HY4_R16 {label}: against {os.path.basename(path)} ({ref['rows']} rows a pass), conversations "
            f"{common[0]}..{common[-1]}, {steps} passes: ids equal {same} of {total}; logits pcc min {low:.6f} "
            f"(per conversation {lows}); differing ids (conversation, pass, mine, reference, the reference's top-1 "
            f"margin): {flips[:12]}{' ...' if len(flips) > 12 else ''}"
        )
