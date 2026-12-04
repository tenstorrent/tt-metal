# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused indexer's in-op fabric gather (``mla.qkv_decode`` with ``idx_q_replica``): one decode step of a ``full``
GLM-5.3 attention layer leaves every chip's indexer query heads in every core's query replica, bit for bit the replica
the separate all_gather + all_gather_for_matmul path builds, and attention's output is unchanged.

    pytest models/experimental/glm53/tests/decode/test_indexer_gather.py
"""

from __future__ import annotations

import torch
from loguru import logger

import ttnn
import models.experimental.glm53.tt.decode.attention as attention
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep, GLM53MLADecode

pytestmark = CHECKPOINT_SKIP

FULL_LAYER, MAX_SEQ, POS = 2, 4096, 2500


def _per_chip(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def test_indexer_gather_matches_all_gather(tp_stage, monkeypatch) -> None:
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    src = LayerSource(FULL_LAYER, SNAPSHOT, shard_headers(SNAPSHOT))
    full = GLM53MLADecode(ctx, cfg, src, WeightLoader(ctx, PP_CACHE, f"L{FULL_LAYER}"), max_seq=MAX_SEQ)
    assert full.own_indexer and full.q_tiled and full.idx_q_split, "the stage must take the fused qkv_decode indexer"
    step = DecodeStep.make(ctx, cfg, POS)
    torch.manual_seed(0)
    x = torch.zeros(1, 1, 32, cfg.hidden_size)
    x[0, 0, 0] = torch.randn(cfg.hidden_size)

    got = {}
    for gather in (False, True):
        monkeypatch.setattr(attention, "IDX_GATHER", gather)
        mem = full.input_mem()
        xin = ctx.upload(x)
        if mem is not None:
            xin = ttnn.to_memory_config(xin, mem)
        out = full.forward(xin, step, reduce=False)
        s = full.idx_state
        got[gather] = (_per_chip(s.q_replica), _per_chip(s.w_replica), _per_chip(out))

    (q_ref, w_ref, o_ref), (q, w, o) = got[False], got[True]
    n_chips = len(q)
    for c in range(n_chips):
        q_c = q[c].reshape(q[c].shape[0], -1)
        assert torch.equal(q_c, q_c[0].expand_as(q_c)), f"chip {c}: the cores' query replicas differ"
        assert torch.equal(q[c], q_ref[c]), (
            f"chip {c}: gathered query differs from the all_gather path "
            f"(max abs diff {(q[c] - q_ref[c]).abs().max().item():.3e})"
        )
        assert torch.equal(w[c], w_ref[c]), f"chip {c}: head weights differ"
        assert torch.equal(o[c], o_ref[c]), f"chip {c}: attention output differs"
    assert q[0].abs().sum() > 0, "the replica is empty"
    logger.info(f"TP{ctx.tp}: {n_chips} chips, every core's indexer query replica matches the all_gather path exactly")


def test_qkv_inop_matches_split_matmul(tp_stage) -> None:
    """qkv_decode computing this chip's projection columns itself and gathering only the projection row over the
    fabric (``qkv_a_split``) against the split matmul + all_gather ops: same attention output, indexer replica and kv
    cache row (the projections round alike, so to within bf16 accumulation order)."""
    from models.common.utility_functions import comp_pcc
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    src = LayerSource(FULL_LAYER, SNAPSHOT, shard_headers(SNAPSHOT))
    full = GLM53MLADecode(ctx, cfg, src, WeightLoader(ctx, PP_CACHE, f"L{FULL_LAYER}"), max_seq=MAX_SEQ)
    assert full.qkv_inop, "the layer must take the in-op projection (GLM_QKV_INOP)"
    step = DecodeStep.make(ctx, cfg, POS)
    torch.manual_seed(0)
    x = torch.zeros(1, 1, 32, cfg.hidden_size)
    x[0, 0, 0] = torch.randn(cfg.hidden_size)

    got = {}
    for inop in (False, True):
        full.qkv_inop = inop
        mem = full.input_mem()
        if mem is None:
            xin = ctx.upload(x[:, :, :1], layout=ttnn.ROW_MAJOR_LAYOUT)
        else:
            xin = ttnn.to_memory_config(ctx.upload(x), mem)
        out = full.forward(xin, step, reduce=False)
        s = full.idx_state
        kv_row = [t[0, 0, POS] for t in _per_chip(full.kv_cache)]
        got[inop] = (_per_chip(out), _per_chip(s.q_replica), kv_row)

    for name, ref, new in zip(("attention output", "indexer query replica", "kv cache row"), got[False], got[True]):
        for c, (r, n) in enumerate(zip(ref, new)):
            passing, msg = comp_pcc(r.flatten(), n.flatten(), pcc=0.999)
            logger.info(f"TP{ctx.tp} chip {c} {name}: pcc {msg}, equal {torch.equal(r, n)}")
            assert passing, f"chip {c}: {name} differs from the split-matmul path: {msg}"
