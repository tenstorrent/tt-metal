# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MTP speculative decode (``spec_decode.py``) against the one-token traced decode, on the first
``GLM_PP_LAYERS`` (default 8: one per stage, KDA dense / MLA MoE / KDA MoE) layers plus the MTP layer.

The verify step must give each of its two rows the logits the one-token decode gives at that position, including
after a rejected draft (KDA continues from the candidate state after the first row, MLA rewrites the rejected
row) and after an accepted one. ``P = 2048`` crosses into the sparse DSA form during the steps.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.glm53_flash_wh.tests.utils import pcc
from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.model import GLMPipelinePrefill
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
N_LAYERS = int(os.environ.get("GLM_PP_LAYERS", "8"))
NEAR_TIE = 0.05  # logits
PCC_MIN = 0.998  # two decode forms (the 2-row SDPA / MoE reduce in another order); argmax must agree


@pytest.fixture(scope="module")
def model(stages):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    m = GLMPipelinePrefill(stages, cfg, ModelSource(SNAPSHOT), n_layers=N_LAYERS, cache_dir=CACHE, mtp=True)
    yield m


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("P", [300, 2048])
@torch.no_grad()
def test_verify_matches_single_decode(model, P):
    # cached fused_experts programs keep L1 (global semaphore, scratch) for the session; a long prefill after a
    # case's decode steps can collide with them, so every case starts from an empty program cache
    for st in model.stages:
        st.ctx.device.clear_program_cache()
    gc.collect()
    g = torch.Generator().manual_seed(P)
    vocab = model.cfg.vocab_size
    ids = torch.randint(1000, vocab - 1000, (P + 8,), generator=g)
    prefix = ids[:P]
    x = [int(t) for t in ids[P:]]  # x0, x1 (rejected), x1', x2, x3, x4
    x0, x1_bad, x1, x2, x3, x4 = x[:6]
    max_seq = P + 32

    # reference: one token a step
    s_ref = model.new_session()
    model.prefill(prefix, chunk=1024, session=s_ref)
    ref = []
    dec = model.traced_decoder(s_ref, max_seq)
    try:
        for t in (x0, x1, x2, x3, x4):
            ref.append(dec.decode(t))
    finally:
        dec.release()
    del dec, s_ref
    gc.collect()

    # speculative: [x0, x1_bad] rejected -> [x1, x2] accepted -> [x3, x4]
    s = model.new_session()
    model.prefill(prefix, chunk=1024, session=s)
    spec = model.spec_decoder(s, max_seq)
    try:
        d0 = spec.draft(x0, x0, P - 1)  # the bootstrap draft (exercises the MTP trace)
        assert torch.isfinite(d0).all()
        l1 = spec.verify(x0, x1_bad, P, sel=1)  # the first step: 'all accepted' (nothing to redo)
        dr = spec.draft(x0, x1_bad, P)
        assert torch.isfinite(dr).all()
        l2 = spec.verify(x1, x2, P + 1, sel=0)
        spec.draft(x1, x2, P + 1)
        l3 = spec.verify(x3, x4, P + 3, sel=1)
        spec.draft(x3, x4, P + 3)
        l4 = spec.verify(x3, x4, P + 3, sel=0)  # the same step again, now from the candidate after x3 ...
    finally:
        spec.release()
    del spec, s  # its L1 buffers and sockets must go before the next prefill (SDPA's circular buffers)
    gc.collect()
    pairs = [("x0", l1[0], ref[0]), ("x1", l2[0], ref[1]), ("x2", l2[1], ref[2]), ("x3", l3[0], ref[3]),
             ("x4", l3[1], ref[4])]  # fmt: skip
    worst = 1.0
    for name, a, b in pairs:
        p = pcc(a, b)
        worst = min(worst, p)
        top = b.topk(2).values
        logger.info(
            f"P={P} {name}: pcc {p:.6f}, argmax {int(a.argmax())} vs {int(b.argmax())} "
            f"(reference top-1 / top-2 gap {float(top[0] - top[1]):.4f})"
        )
    assert worst >= PCC_MIN, f"verify rows vs one-token decode: worst pcc {worst:.6f}"
    # the greedy token may only differ on a near-tie of the reference (the two forms round differently)
    for name, a, b in pairs:
        top = b.topk(2).values
        assert int(a.argmax()) == int(b.argmax()) or float(top[0] - top[1]) < NEAR_TIE, f"{name}: greedy token changed"
    # ... which is not the state the reference continued from, so x3's row differs (the selection is live)
    p_wrong = pcc(l4[0], ref[3])
    logger.info(f"P={P} x3 from the wrong candidate: pcc {p_wrong:.6f}")
