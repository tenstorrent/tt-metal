# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The kernel config ring and the SERVING pass (mock only): the decode pass of a model with drafts launches more
programs than the plain step (the block input's, the MTP layer's three, the draft head, twice more for the draft
steps), so more binaries compete for the ring. fused/model/tests/test_launch_ring.py's replay of the host's trace
layout on the programs of that pass: built here at HY4_DM_LAYERS with the mesh opened as the engine opens it
(program.worker_l1_size: every program of the pass must fit the shorter worker L1), every launch of one pass
collected with its sizes, a 78-layer pass assembled from the layers' kinds, the launches recorded with a stall
counted for several ring lengths.

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 [HY4_RING_EXTRA=16384] pytest <this file>

Lines start with HY4_SRING."""

import os
import random
import time

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import DEFAULT_RING, RING_EXTRA, ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests import test_launch_ring as LR

EXTRA = int(os.environ.get("HY4_RING_EXTRA", RING_EXTRA))
STEPS = int(os.environ.get("HY4_SRING_STEPS", "2"))


@pytest.mark.timeout(0)
def test_serving_ring(monkeypatch):
    assert is_mock(), "mock only: HY4_MOCK=1"
    from models.experimental.hy4_preview.fused.mtp import block_input as BI
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import MTP_TABLE_DIR

    LR.ring_extra(monkeypatch, EXTRA)
    cache = LR.Cache()
    seen = []  # (identity, non-binary bytes, binary bytes) a launch, in the pass's order
    real = ttnn.experimental.prepare_generic_op
    on = {"v": False}

    def wrapped(io, desc):
        t0 = time.time_ns() - 2_000_000
        out = real(io, desc)
        if not on["v"]:
            return out
        rows, cols = tuple(model.mesh.shape)
        kernels = []
        for coord in [(r, c) for r in range(rows) for c in range(cols)]:
            mc = ttnn.MeshCoordinate(*coord)
            try:
                kernels += list(desc[ttnn.MeshCoordinateRange(mc, mc)].kernels)
            except Exception:
                continue
        cache.attribute(kernels, t0)
        (total, parts, *_), _ = LR.program_entry(desc, (rows, cols), cache)
        ident = hash(frozenset(cache.signature(k) for k in kernels))  # (the same binaries: the same kernel builds)
        seen.append((ident, parts["rta"] + parts["sems"] + parts["cbs"], parts["text"]))
        return out

    model = DM.DecodeModel.open(
        layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, mtp=True, tables=True
    )
    try:
        parts = BI.Parts()
        model.set_draft_input(
            BI.DeviceBlockInput(model, parts, BI.token_table(parts, None, MTP_TABLE_DIR)), steps=STEPS
        )
        monkeypatch.setattr(ttnn.experimental, "prepare_generic_op", wrapped)
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        l1 = (view.total_bytes_per_bank, view.total_bytes_allocated_per_bank)
        on["v"] = True
        model._inputs([1] * ROWS, [0] * ROWS)
        model._launch()
        on["v"] = False
        names = [name for name, _, _ in model.programs]
        ins = 2 if getattr(model.ein, "sharded", False) else 1
        full78 = [n for n in range(78) if DM.PP.is_full(n)]
    finally:
        model.close()
    label = f"serving ring [{TD.LAYERS} layers + the MTP layer, the fill and {STEPS} draft steps, experts {TD.SPLIT}]"
    head_at = ins + len(names)
    front, layers, tail = seen[:ins], seen[ins:head_at], seen[head_at:]
    assert len(tail) >= 1 + 4, (len(seen), ins, len(names))
    by_layer = {}
    for name, entry in zip(names, layers):
        by_layer.setdefault(int(name.split("[")[1][:-1]), []).append(entry)
    shared6 = next(n for n in range(1, TD.LAYERS) if not DM.PP.is_full(n))
    full6 = next(n for n in range(1, TD.LAYERS) if DM.PP.is_full(n))
    long = list(front)
    for n in range(78):
        long += by_layer[0 if n == 0 else (full6 if n in full78 else shared6)]
    long += tail
    plain = long[: len(long) - len(tail) + 1]  # (the plain step: up to and with HEAD)
    distinct = {}
    for ident, _, binary in seen:
        distinct[ident] = binary
    logger.info(
        f"HY4_SRING {label}: the mesh opened with the ring {DEFAULT_RING + EXTRA} B ({EXTRA} B more than the default): a "
        f"core's allocatable L1 {l1[0]} B, tensors {l1[1]} B; every program of the pass was prepared (its buffers fit "
        f"behind the tensors); {len(seen)} launches a pass at this depth ({len(tail) - 1} behind HEAD: the draft tail), "
        f"{len(distinct)} programs with binaries of {sum(distinct.values())} B together (the tail's own: "
        f"{sorted(b for i, b in distinct.items() if i in {t[0] for t in tail[1:]} and i not in {s[0] for s in seen[:head_at + 1]})})"
    )
    for ring in sorted(
        {DEFAULT_RING + EXTRA, DEFAULT_RING} | {DEFAULT_RING + k * 8192 for k in (1, 2, 3, 4, 6, 8, 12, 16)}
    ):
        out = {}
        for what, launches in (("the serving pass", long), ("the plain step", plain)):
            got = LR.trace_stalls(launches, ring)
            direct = [i for i, g in enumerate(got) if g[0] == 1]
            rng = random.Random(1)
            draws = []
            for _ in range(40):  # (the sizes are upper bounds and the layout is not monotonic in them)
                # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
                # bearer:disable python_lang_weak_random
                shrink = {ident: 16 * rng.randrange(0, 65) for ident, _, _ in launches}
                jit = [(ident, nb, max(16, b - shrink[ident])) for ident, nb, b in launches]
                draws.append(sum(1 for g in LR.trace_stalls(jit, ring) if g[0] == 1))
            out[what] = (
                f"{len(launches)} launches, a stall on the program directly before at {len(direct)} "
                f"({sum(1 for i in direct if i >= len(launches) - len(tail) + 1) if what == 'the serving pass' else 0} in the "
                f"tail); binaries 0 to 1,024 B smaller, 40 draws: min {min(draws)} median {sorted(draws)[20]} max {max(draws)}"
            )
        logger.info(f"HY4_SRING {label} 78 LAYERS RING {ring} B: " + "; ".join(f"{k}: {v}" for k, v in out.items()))
