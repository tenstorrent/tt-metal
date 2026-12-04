# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared test helpers (the GLM-5.3-Flash tests import these from ``test_kda_block``, which has no place here)."""

from __future__ import annotations

import torch


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


# ---- the MoE layer the fused-experts tests (tests/prefill, tests/decode) build on one TP stage ----
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from models.experimental.glm53.reference.checkpoint import default_snapshot_dir, shard_headers  # noqa: E402

try:
    SNAPSHOT = default_snapshot_dir()
except FileNotFoundError:
    SNAPSHOT = None

CHECKPOINT_SKIP = pytest.mark.skipif(SNAPSHOT is None, reason="GLM-5.3 checkpoint not available")
MOE_LAYER = int(os.environ.get("GLM_FE_LAYER", 3))
PP_CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_pp"))


def build_moe_layer(stage, moe_cls):
    """(ctx, cfg, moe, moe.fused) for MoE layer ``GLM_FE_LAYER`` (default 3) of the checkpoint on ``stage`` (1 x 4),
    built as ``moe_cls`` (``GLM53MoE`` or ``GLM53PrefillMoE``), weights cached under ``GLM_PP_CACHE``."""
    from models.experimental.glm53.tt.common import TPContext, WeightLoader
    from models.experimental.glm53.tt.config import Glm53Config
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    src = LayerSource(MOE_LAYER, SNAPSHOT, shard_headers(SNAPSHOT))
    t0 = time.perf_counter()
    moe = moe_cls(ctx, cfg, src, WeightLoader(ctx, PP_CACHE, f"L{MOE_LAYER}"))
    print(
        f"MoE layer {MOE_LAYER} built in {time.perf_counter() - t0:.1f} s as {moe_cls.__name__} (fused layout included)"
    )
    assert moe.fused is not None and moe.gate_up is not None
    return ctx, cfg, moe, moe.fused


# ---- decode attention: the caches of tokens 0 .. t - 1, in GLM53MLADecode's conventions ----
def rope_in_place(x, ang):
    """Interleaved RoPE with each pair rotated in place (``ang`` holds each angle on both of its pair)."""
    import torch

    rot = torch.empty_like(x)
    rot[..., 0::2] = -x[..., 1::2]
    rot[..., 1::2] = x[..., 0::2]
    return x * ang.cos() + rot * ang.sin()


def fill_attention_caches(module, ctx, cfg, src, a, t: int):
    """Writes the latent rows (and, for a layer with its own indexer, the index keys) of tokens 0 .. t - 1 into
    ``module`` (a ``GLM53MLADecode``) from ``a``, the attention input rows (after ``input_layernorm``), on the host:
    ``[rms(c) * kv_gamma | rope(k_rope)]`` and ``rope(LayerNorm(a @ wk))``, as the device writes them."""
    import torch

    import ttnn
    from models.experimental.glm53.tt.common import RM
    from models.experimental.glm53.tt.decode.attention import KV_BLOCK, rope_angles

    w = lambda n: src[f"self_attn.{n}"].float()
    kvl, rope = cfg.kv_lora_rank, cfg.qk_rope_head_dim
    ang = torch.stack([rope_angles(cfg, p) for p in range(t)])  # [t, rope]
    kv_a = a[:t] @ w("kv_a_proj_with_mqa.weight").t()
    c, kr = kv_a[:, :kvl], kv_a[:, kvl:]
    latent = c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * w("kv_a_layernorm.weight")
    rows = torch.zeros(1, 1, module.max_seq, kvl + rope)
    rows[0, 0, :t] = torch.cat([latent, rope_in_place(kr, ang)], -1)
    module.kv_cache = ctx.upload(rows, ttnn.bfloat16, RM)
    module.kv_pool = ttnn.reshape(module.kv_cache, (module.max_seq // KV_BLOCK, 1, KV_BLOCK, kvl + rope))
    if module.own_indexer:
        k = torch.nn.functional.layer_norm(
            a[:t] @ w("indexer.wk.weight").t(),
            (cfg.index_head_dim,),
            w("indexer.k_norm.weight"),
            w("indexer.k_norm.bias"),
            1e-6,
        )
        k = torch.cat([rope_in_place(k[:, :rope], ang), k[:, rope:]], -1)
        keys = torch.zeros(module.max_seq, cfg.index_head_dim)
        keys[:t] = k
        module.idx_state.key_cache = ctx.upload(
            keys.reshape(module.max_seq // KV_BLOCK, 1, KV_BLOCK, cfg.index_head_dim)
        )


def fill_random_caches(module, ctx, seed: int = 0):
    """Random latent rows (and index keys, for a layer with its own indexer) in every cache slot of ``module`` (a
    ``GLM53MLADecode``): timing runs then select a spread-out top-k, as real activations do, instead of the first k
    keys an all-zero key cache ties on (which piles the whole row gather onto the first cores)."""
    import torch

    import ttnn
    from models.experimental.glm53.tt.common import RM
    from models.experimental.glm53.tt.decode.attention import KV_BLOCK

    g = torch.Generator().manual_seed(seed)
    width = module.kv_cache.shape[-1]
    module.kv_cache = ctx.upload(torch.randn(1, 1, module.max_seq, width, generator=g), ttnn.bfloat16, RM)
    module.kv_pool = ttnn.reshape(module.kv_cache, (module.max_seq // KV_BLOCK, 1, KV_BLOCK, width))
    if module.own_indexer:
        s = module.idx_state
        s.key_cache = ctx.upload(torch.randn(*s.key_cache.shape, generator=g))
