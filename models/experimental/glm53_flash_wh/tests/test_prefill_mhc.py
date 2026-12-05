# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Token-packed prefill mHC (``prefill_mhc.py``) against the composite ``HyperConnection`` on layer 0's weights."""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53_flash_wh.tests.utils import pcc
from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.hyperconnection import HyperConnection
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.common import RM, TPContext, to_rm, to_tile
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.prefill_mhc import (
    PackedHyperConnection,
    fn_packed,
    pack_streams,
    unpack_streams,
)
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import LayerSource

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
from checkpoint import default_snapshot_dir  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

pytestmark = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3-Flash checkpoint not available")


@pytest.mark.parametrize("T", [128, 2048])
@torch.no_grad()
def test_packed_mhc_matches_composite(stage, T):
    cfg = Glm5NextTextConfig.from_json(str(SNAPSHOT))
    ctx = TPContext(stage)
    src = LayerSource(4, SNAPSHOT)
    n, D = cfg.hc_mult, cfg.hidden_size
    fn = src["hc_attn_fn"]
    hcon = HyperConnection(
        ctx.device,
        ctx.upload(fn.t().float(), ttnn.bfloat16),
        src["hc_attn_base"].float(),
        src["hc_attn_scale"].float(),
        hc_mult=n,
        hidden_size=D,
        sinkhorn_iters=cfg.hc_sinkhorn_iters,
        hc_eps=cfg.hc_eps,
        norm_eps=cfg.rms_norm_eps,
    )
    phc = PackedHyperConnection(ctx, hcon, ctx.upload(fn_packed(fn, n, D), ttnn.bfloat16), n, D)

    g = torch.Generator().manual_seed(T)
    # streams with a per-stream scale spread (as after a few layers) and a per-token one
    xs = torch.randn(T, n, D, generator=g) * torch.tensor([0.5, 1.0, 2.0, 4.0])[None, :, None]
    xs = (xs * torch.rand(T, 1, 1, generator=g).add(0.2)).to(torch.bfloat16).reshape(T, n * D)
    y = (torch.randn(T, D, generator=g) * 0.7).to(torch.bfloat16)
    x_rm = ctx.upload(xs.reshape(1, 1, T, n * D), ttnn.bfloat16, RM)
    y_dev = ctx.upload(y.reshape(1, 1, T, D), ttnn.bfloat16)

    # reference: the composite path as DecoderLayer._sublayer runs it
    x = to_tile(x_rm, ttnn.float32)
    h_ref, post_ref, comb_ref = hcon.pre(x)
    out_ref = ctx.download(to_rm(hcon.post(y_dev, x, post_ref, comb_ref), ttnn.bfloat16)).float()
    h_ref = ctx.download(ttnn.typecast(h_ref, ttnn.bfloat16)).float()

    xp = pack_streams(ctx, x_rm, n)
    h, post, comb = phc.pre(xp)
    out = ctx.download(unpack_streams(ctx, phc.post(y_dev, xp, post, comb), n)).float()
    h = ctx.download(h).float()
    post_ref, comb_ref = ctx.download(post_ref).float(), ctx.download(comb_ref).float()
    post, comb = ctx.download(post).float(), ctx.download(comb).float()

    for name, a, b in [("post", post, post_ref), ("comb", comb, comb_ref), ("h", h, h_ref), ("out", out, out_ref)]:
        a, b = a.reshape(b.shape), b
        err = (a - b).abs().max().item()
        rel = ((a - b).norm() / b.norm()).item()
        logger.info(f"T={T} {name}: pcc {pcc(a, b):.7f}, max abs {err:.3e}, rel {rel:.3e}")
        assert pcc(a, b) > 0.99995, name
    # the round trip itself is exact
    back = ctx.download(unpack_streams(ctx, xp, n)).float()
    assert torch.equal(back.reshape(T, n * D), xs.float())
