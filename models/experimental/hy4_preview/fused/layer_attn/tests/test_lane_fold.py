# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The folded lane sum (AttnLayer(lane_fold=True), kernels/attn_lane_sum.cpp HY4A_LANE_FOLD) in a CHAIN of programs on
ONE chip: P1 | scan | cut | P2 | P1 | ... The query hub core, where the folded kernel runs in P1, is an attention core
of sparse_mla in P2; the fold passed 1,100 traced runs of P1 alone, and the first P1 + P2 trace with it on 32 chips
left a chip stalled (log g50a_fold_a). This is the rung that run should have had first: one chip, nothing else new in
the job, a 15 s operation timeout.

    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k chain

The step is tests/test_full.py's one-chip full-layer step (its checks: the selection, P2's partials, ctx, post, F),
first program by program, then back to back, then as a trace of HY4_FOLD_CALLS steps (default 8) replayed
HY4_FOLD_REPEATS times (default 60) in each of 3 rounds. Log lines start with HY4_G50A."""

import os

import pytest
from loguru import logger

from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_full import FullCase, FullQueryCase, run_and_check
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import galaxy

CALLS = int(os.environ.get("HY4_FOLD_CALLS", "8"))
REPEATS = int(os.environ.get("HY4_FOLD_REPEATS", "60"))


# the rungs of the chain: one chip (the default, as the first job ran it), then meshes with the merge between scan and
# cut (P1 | scan | merge | cut | P2): select with -k "rung and <name> and fold"
RUNGS = {
    "pair": [(0, 0), (0, 1)],
    "pair_col": [(0, 0), (1, 0)],
    "col8": [(r, 0) for r in range(8)],
    "galaxy": None,
}


def chain(mesh_device, fold, chips, where):
    # HY4_CHAIN_CASE=query: the full layer's own P1 (latent append, key append, index query: FullQueryCase), e.g. for
    # the stacked append (HY4_ATTN_APPEND_STACK=1) in a chain
    cls = FullQueryCase if os.environ.get("HY4_CHAIN_CASE") == "query" else FullCase
    case = cls(mesh_device, chips=chips, lane_fold=fold)
    assert case.a.lane_fold == fold
    if A.is_mock():
        case.compile()
        return
    run_and_check(case, f"lane fold={fold} {where}", guarded=True)
    run_and_check(case, f"lane fold={fold} {where} step 2")
    r = tracing.traced_ms(mesh_device, case.step, repeats=REPEATS, rounds=3, calls=CALLS)
    steps = CALLS * (2 + 3 * REPEATS)
    status = case.a.status()
    logger.info(
        f"HY4_G50A lane fold={fold}, {where}, P1 | scan |{'' if len(case.scan_coords) == 1 else ' merge |'} cut | P2 "
        f"chained: {steps} traced steps, {r['replay_ms'] * 1e3:.1f} us a step; words after them: {status or 'at rest'}"
    )
    run_and_check(case, f"lane fold={fold} {where} after {steps} chained steps", step=False)
    assert not status, status


@galaxy
@pytest.mark.parametrize("fold", [False, True], ids=["plain", "fold"])
def test_chain(mesh_device, fold):
    chain(mesh_device, fold, [(0, 0)], "one chip")


@galaxy
@pytest.mark.parametrize("fold", [False, True], ids=["plain", "fold"])
@pytest.mark.parametrize("rung", list(RUNGS))
def test_rung(mesh_device, rung, fold):
    chain(mesh_device, fold, RUNGS[rung], rung)
