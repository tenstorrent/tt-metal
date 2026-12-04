# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced decode time of one GLM-5.3 attention sublayer at TP4 (1 x 4 row) and TP8 (8 x 1 column), as the decode
layer runs it: the normed residual row (RM, DRAM) in, ``forward(reduce=False)``, then the
``width_sharded_all_reduce`` back to a residual row. A ``full`` layer (2, own indexer) and a ``shared`` layer (3) at
position ``POS`` (sparse: the indexer scores ``POS + 1`` cached keys and attention reads ``index_topk`` rows).

    GLM_ATTN_POS=4095 pytest models/experimental/glm53/tests/decode/test_attention_perf.py -s
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, fill_random_caches
from models.experimental.glm53.tt.common import RM, TPContext, WeightLoader, row_all_reduce
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep, GLM53MLADecode

pytestmark = CHECKPOINT_SKIP

FULL_LAYER, SHARED_LAYER = 2, 3
MAX_SEQ = int(os.environ.get("GLM_ATTN_MAX_SEQ", 8192))
POS = int(os.environ.get("GLM_ATTN_POS", 4095))


def test_attention_decode_perf(tp_stage) -> None:
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    src = {layer: LayerSource(layer, SNAPSHOT, headers) for layer in (FULL_LAYER, SHARED_LAYER)}
    full = GLM53MLADecode(ctx, cfg, src[FULL_LAYER], WeightLoader(ctx, PP_CACHE, f"L{FULL_LAYER}"), max_seq=MAX_SEQ)
    shared = GLM53MLADecode(
        ctx,
        cfg,
        src[SHARED_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{SHARED_LAYER}"),
        max_seq=MAX_SEQ,
        indexer_source=full,
    )
    for layer in (full, shared):  # a spread-out selection, as real activations give (GLM_ATTN_ZERO_CACHE=1: zeros)
        if os.environ.get("GLM_ATTN_ZERO_CACHE", "0") != "1":
            fill_random_caches(layer, ctx)
    step = DecodeStep.make(ctx, cfg, POS)
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(1, 1, 1, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=RM,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,  # the input norm writes the normed row to DRAM
        mesh_mapper=ctx.replicate(),
    )

    # each layer's input as the decoder layer's input norm writes it: TILE in the split qkv matmul's activation spec
    # (attention.input_mem), else the ROW_MAJOR row in DRAM
    def layer_input(layer):
        mem = layer.input_mem()
        if mem is None:
            return x
        return ttnn.to_memory_config(ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), mem)

    xf, xs = layer_input(full), layer_input(shared)
    t = {}
    t["full attn"] = traced_us(ctx.device, lambda: full.forward(xf, step, reduce=False))
    t["shared attn"] = traced_us(ctx.device, lambda: shared.forward(xs, step, reduce=False))
    partial = full.forward(xf, step, reduce=False)
    t["all-reduce"] = traced_us(ctx.device, lambda: row_all_reduce(ctx, partial))
    t["full + all-reduce"] = traced_us(ctx.device, lambda: row_all_reduce(ctx, full.forward(xf, step, reduce=False)))
    t["shared + all-reduce"] = traced_us(
        ctx.device, lambda: row_all_reduce(ctx, shared.forward(xs, step, reduce=False))
    )
    logger.info(
        f"TP{ctx.tp} ({tuple(tp_stage.shape)}) pos {POS}: " + ", ".join(f"{k} {v:.1f} us" for k, v in t.items())
    )
