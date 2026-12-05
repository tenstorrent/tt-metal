# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's decode MoE (``tt/decode/moe.py``: router, the token's 8 routed experts through ``fused_experts``, the
shared expert, one all-reduce) on a TP4 (1 x 4 row) or TP8 (8 x 1 column) stage, against HF ``GlmMoeDsaMoE`` with the
real checkpoint weights of layer 3.

Every routed expert is sliced over the stage's chips along its intermediate (2048 / tp columns per chip: 512 at TP4,
256 at TP8). The reference rounds the routed experts to the bfloat4_b values the device holds, so it grades the device
code, not the 4-bit storage. Inputs are rows of post-attention-norm scale (random directions times the layer's
``post_attention_layernorm`` weight); each row is one decode step.

The timing case traces one step as the decoder layer runs it: ``decode_partial`` on the normed TILE row, then the
width-sharded all-reduce back to a residual row.
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, pcc
from models.experimental.glm53.tt.common import TPContext, WeightLoader, row_all_reduce
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.moe import GLM53MoE

pytestmark = CHECKPOINT_SKIP

MOE_LAYER = 3
STEPS = 4


def _bf4(t: torch.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()


def _hf_moe(src, round_shared: bool = False):
    """HF ``GlmMoeDsaMoE`` (fp32) with the layer's weights, the routed experts rounded to bfloat4_b in the device's
    [E, D, 2I] / [E, I, D] layouts; ``round_shared``: the shared expert too (the fused_experts copy: [D, I] gate / up,
    [I, D] down)."""
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaMoE

    cfg_hf = GlmMoeDsaConfig.from_pretrained(str(SNAPSHOT))
    hf = GlmMoeDsaMoE(cfg_hf).float().eval()
    state = {n: src[f"mlp.{n}"].float() for n in hf.state_dict() if not n.startswith("experts.")}
    ex = src.experts()
    state["experts.gate_up_proj"] = torch.stack([_bf4(w) for w in ex["gate_up"]]).transpose(1, 2)
    state["experts.down_proj"] = torch.stack([_bf4(w) for w in ex["down"]]).transpose(1, 2)
    if round_shared:
        for n in ("gate_proj", "up_proj", "down_proj"):
            w = state[f"shared_experts.{n}.weight"]  # [out, in]
            state[f"shared_experts.{n}.weight"] = _bf4(w.t()).t()  # rounded along the device's last dim
    hf.load_state_dict(state)
    return hf


def _build(tp_stage):
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    assert cfg.mlp_layer_types[MOE_LAYER] == "sparse"
    src = LayerSource(MOE_LAYER, SNAPSHOT, headers=shard_headers(SNAPSHOT))
    moe = GLM53MoE(ctx, cfg, src, WeightLoader(ctx, PP_CACHE, f"L{MOE_LAYER}"))
    return ctx, cfg, src, moe


def _row(ctx, v: torch.Tensor) -> ttnn.Tensor:
    x = torch.zeros(1, 1, 32, v.shape[-1])
    x[0, 0, 0] = v
    return ctx.upload(x)


def _rm_row(ctx, v: torch.Tensor) -> ttnn.Tensor:
    return ctx.upload(v.reshape(1, 1, 1, -1), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)


def _step(ctx, moe, v: torch.Tensor) -> ttnn.Tensor:
    """One decode MoE step on row v, all-reduced: the single op on a ROW_MAJOR row, else decode_forward."""
    if moe.single_op:
        return row_all_reduce(ctx, moe.decode_row(_rm_row(ctx, v)))
    return moe.decode_forward(_row(ctx, v), None)


def test_moe_decode_matches_hf(tp_stage) -> None:
    ctx, cfg, src, moe = _build(tp_stage)
    torch.manual_seed(0)
    gamma = src["post_attention_layernorm.weight"].float()
    xs = (torch.randn(STEPS, cfg.hidden_size) * gamma).to(torch.bfloat16).float()
    fused_shared = moe.fused is not None and moe.fused.shared_gate_up is not None
    with torch.no_grad():
        want = _hf_moe(src, round_shared=fused_shared)(xs[None])[0]  # what the device holds
        exact_shared = _hf_moe(src)(xs[None])[0] if fused_shared else want  # bf8-era reference, for the log
    order = list(range(STEPS))[::-1] if os.environ.get("GLM_MOE_TEST_REVERSE") else range(STEPS)
    for i in order:
        y = _step(ctx, moe, xs[i])
        got = ctx.download(y).float().reshape(-1, cfg.hidden_size)[0]
        p = pcc(got, want[i])
        ratio = (got.norm() / want[i].norm()).item()
        logger.info(
            f"TP{ctx.tp} step {i} (fused shared {fused_shared}): pcc {p:.6f}, |out| / |HF| {ratio:.4f}; vs the "
            f"unrounded shared expert pcc {pcc(got, exact_shared[i]):.6f}"
        )
        assert p > 0.999, f"step {i}: pcc {p:.6f}"
        assert 0.98 < ratio < 1.02, f"step {i}: norm ratio {ratio:.4f}"


def test_moe_decode_time(tp_stage) -> None:
    ctx, cfg, src, moe = _build(tp_stage)
    torch.manual_seed(0)
    v = torch.randn(cfg.hidden_size) * src["post_attention_layernorm.weight"].float()
    if moe.single_op:
        x = _rm_row(ctx, v)
        run = lambda: moe.decode_row(x)
    else:
        x = _row(ctx, v)
        run = lambda: moe.decode_partial(x)
    partial = run()
    t = {
        "moe": traced_us(ctx.device, run),
        "all-reduce": traced_us(ctx.device, lambda: row_all_reduce(ctx, partial)),
        "moe + all-reduce": traced_us(ctx.device, lambda: row_all_reduce(ctx, run())),
    }
    logger.info(
        f"TP{ctx.tp} ({tuple(tp_stage.shape)}) MoE decode: " + ", ".join(f"{k} {v:.1f} us" for k, v in t.items())
    )
