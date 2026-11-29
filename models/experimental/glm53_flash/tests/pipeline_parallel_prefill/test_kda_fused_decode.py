# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused KDA decode ops (``KDAPrefill.decode_step_fused``: decode_prepare -> recurrent_decode_step ->
decode_finish, ported from the Blackhole branch) against the composite one-token step (``decode_step``), one KDA
layer on one 1 x 4 stage, from a prefilled state, for several steps."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53_flash.tests.test_kda_block import pcc
from models.experimental.glm53_flash.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.common import TPContext, WeightLoader, to_tile
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.kda import KDAPrefill
from models.experimental.glm53_flash.tt.pipeline_parallel_prefill.weights import LayerSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
STEPS = 8


@torch.no_grad()
def test_kda_fused_decode_matches_composite(stage):
    snap = default_snapshot_dir()
    cfg = Glm5NextTextConfig.from_json(str(snap))
    ctx = TPContext(stage)
    layer = 0
    kda = KDAPrefill(ctx, cfg, LayerSource(layer, snap), WeightLoader(ctx, CACHE, f"L{layer}"))
    g = torch.Generator().manual_seed(0)
    D = cfg.hidden_size

    def normed(rows):
        x = torch.randn(rows, D, generator=g)
        return x / x.pow(2).mean(-1, keepdim=True).sqrt()

    # a prefilled state: 128 tokens through the chunked path
    x0 = ctx.upload(normed(128).reshape(1, 1, 128, D), ttnn.bfloat16)
    valid = ctx.upload(torch.ones(1, 1, 128, 1), ttnn.float32)
    _, st = kda.forward(x0, kda.new_state(), 128, valid)
    ref_cache = kda.decode_cache(st)
    fused_cache = kda.decode_cache_fused(st)
    worst = 1.0
    for i in range(STEPS):
        x = torch.zeros(32, D)
        x[0] = normed(1)[0]
        xt = ctx.upload(x.reshape(1, 1, 32, D), ttnn.bfloat16)
        y_ref = ctx.download(kda.decode_step(xt, ref_cache))[0, 0, 0].float()
        y_fus = ctx.download(kda.decode_step_fused(xt, fused_cache))[0, 0, 0].float()
        p = pcc(y_fus, y_ref)
        worst = min(worst, p)
        logger.info(f"step {i}: output pcc {p:.6f}")
    s_ref = ctx.download(ref_cache.state).float()
    s_fus = ctx.download(fused_cache.state).float()
    h_ref = ctx.download(to_tile(ref_cache.conv, ttnn.float32)).float()[0, 0, : kda.K - 1]
    h_fus = torch.cat([ctx.download(h).float()[0, 0, :1] for h in fused_cache.hist])
    logger.info(f"state pcc {pcc(s_fus, s_ref):.6f}, conv history max diff {(h_fus - h_ref).abs().max():.3e}")
    assert worst > 0.999, f"fused vs composite decode: worst output pcc {worst:.6f}"
    assert pcc(s_fus, s_ref) > 0.9999
