# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A decoder layer whose MoE runs on the persistent TP16 server, against HF: the real layers 2 (dense) and 3 (MoE), real
weights and a real prompt's residual streams (``test_decoder_layer.host_streams``), one step of T tokens -- the plain
decode step (T = 1) or the block verify step (T = 4, 8) -- with every row graded. ``stage`` runs the same step with the
MoE in the stage, for comparison.

    pytest -s models/experimental/glm53/tests/decode/test_served_moe_layer.py
"""

from __future__ import annotations

import pytest
from loguru import logger

import ttnn
from models.experimental.glm53.tests.decode.test_decoder_layer import (
    DENSE_LAYER,
    MAX_SEQ,
    MOE_LAYER,
    _norm_rows,
    host_streams,  # noqa: F401 (fixture)
)
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, fill_attention_caches, pcc
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader, row_mem, verify_mem
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode import persistent_moe as pm
from models.experimental.glm53.tt.decode.attention import DecodeStep, VerifyStep
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer, flush

pytestmark = CHECKPOINT_SKIP

STEPS_TOKENS = 8  # the prompt's last tokens, decoded on the device: 8 / T steps


@pytest.mark.parametrize("T", [1, 4, 8])
@pytest.mark.parametrize("where", ["stage", "server"])
def test_served_moe_layer_matches_hf(galaxy, column_stages, host_streams, where, T) -> None:  # noqa: F811
    hs = host_streams
    cfg = Glm53Config.from_json(SNAPSHOT)
    t, inputs, outputs, src, d = hs["t"], hs["inputs"], hs["outputs"], hs["src"], cfg.hidden_size
    first = t - STEPS_TOKENS
    service = None
    if where == "server":
        moe_mesh = galaxy.create_submesh(ttnn.MeshShape(*pm.COLS_MOE_SHAPE), ttnn.MeshCoordinate(*pm.COLS_MOE_OFFSET))
        service = pm.MoEService(moe_mesh, [column_stages[c] for c in pm.COLS_REQUESTER_COLUMNS], [MOE_LAYER], rows=T)
    ctx = TPContext(column_stages[pm.COLS_REQUESTER_COLUMNS[0]])
    verify = T if T > 1 else False

    def build(layer, **kw):
        loader = WeightLoader(ctx, PP_CACHE, f"L{layer}")
        return GLM53DecoderLayer(ctx, cfg, layer, src[layer], loader, max_seq=MAX_SEQ, verify=verify, **kw)

    dense = build(DENSE_LAYER)
    moe = build(MOE_LAYER, indexer_source=dense, moe_service=service)
    devs = {DENSE_LAYER: dense, MOE_LAYER: moe}
    for layer, dev in devs.items():
        a = _norm_rows(inputs[layer], src[layer]["input_layernorm.weight"].float(), cfg.rms_norm_eps)
        fill_attention_caches(dev.attn, ctx, cfg, src[layer], a, first)

    rows = {layer: [] for layer in devs}
    try:
        if service is not None:
            service.launch(cfg, lambda i: src[i], PP_CACHE)
        for p in range(first, t, T):
            step = VerifyStep.make(ctx, cfg, p, T) if verify else DecodeStep.make(ctx, cfg, p)
            for layer, dev in devs.items():
                x = ttnn.from_torch(
                    inputs[layer][p : p + T].reshape(1, 1, T, d),
                    dtype=ttnn.bfloat16,
                    layout=TL if verify else ttnn.ROW_MAJOR_LAYOUT,
                    tile=ttnn.Tile([T, 32]) if verify else None,
                    device=ctx.device,
                    memory_config=verify_mem(ctx, d, T) if verify else row_mem(ctx, d),
                    mesh_mapper=ctx.replicate(),
                )
                x, pending = (dev.forward_verify if verify else dev.forward_row)(x, None, step)
                flush(x, pending, dev.input_norm, cfg.rms_norm_eps)
                y = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float().reshape(T, d)
                for r in range(T):
                    q, x_q = p + r, inputs[layer][p + r]
                    ref = hs["impl"][q] if layer == MOE_LAYER else outputs[layer][q]
                    row = {
                        "delta": pcc(y[r] - x_q, outputs[layer][q] - x_q),
                        "delta_impl": pcc(y[r] - x_q, ref - x_q),
                        "norm_ratio": ((y[r] - x_q).norm() / (ref - x_q).norm()).item(),
                    }
                    rows[layer].append(row)
                    logger.info(
                        f"{where} T={T} pos {q} (row {r}) layer {layer}: "
                        + ", ".join(f"{k} {v:.5f}" for k, v in row.items())
                    )
    finally:
        if service is not None:
            service.stop()
    for layer, got in rows.items():
        for key in ("delta", "delta_impl"):
            assert min(r[key] for r in got) > 0.99, (layer, key, got)
        # The attention shrinks the update by 1-3% (test_decoder_layer), and the server's comes out ~1% under the
        # stage's: measured 0.9495 .. 0.974 on the MoE layer (stage 0.958 .. 0.978).
        assert all(0.94 < r["norm_ratio"] < 1.03 for r in got), (layer, got)
