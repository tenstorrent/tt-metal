# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 decoder-*layer* (block) CPU reference.

GLM has no standalone HF reference model wired; the DSA family
validates by *composing* the CPU references it already owns. This module assembles one full decoder
layer exactly as ``TtPrefillBlock.forward`` does:

    attn_norm_out = rms_norm(x, attn_norm_weight)
    mla_out       = SparseMLAReference(config, mla_weights).forward(attn_norm_out)   # DSA MLA (indexer)
    x             = x + mla_out
    ffn_norm_out  = rms_norm(x, ffn_norm_weight)
    ffn_out       = dense_ffn(ffn_norm_out)  OR  moe_reference(ffn_norm_out)
    out           = x + ffn_out

The DSA-MLA half reuses ``reference.cpu_deepseek_v32.SparseMLAReference`` (variant-parametrized, GLM
interleaved indexer) — the same truth that validates GLM sparse MLA at the op level; the FFN half is
plain torch (dense) or a caller-supplied MoE callable. Nothing here re-implements DSA math.
"""

import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.moe import glm_moe_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Use FP32 accumulation for low-precision inputs and preserve FP64 for CPU goldens."""
    xf = x if x.dtype == torch.float64 else x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * weight.to(xf.dtype)).to(x.dtype)


def dense_ffn(x: torch.Tensor, gate_proj: torch.Tensor, up_proj: torch.Tensor, down_proj: torch.Tensor) -> torch.Tensor:
    """GLM dense FFN: down( silu(x @ gate^T) * (x @ up^T) ). Projection weights are [out, in]."""
    xf = x if x.dtype == torch.float64 else x.float()
    h = torch.nn.functional.silu(xf @ gate_proj.to(xf.dtype).t()) * (xf @ up_proj.to(xf.dtype).t())
    return (h @ down_proj.to(xf.dtype).t()).to(x.dtype)


def glm_decoder_layer_reference(
    config,
    mla_weights,
    attn_norm_weight: torch.Tensor,
    ffn_norm_weight: torch.Tensor,
    hidden_states: torch.Tensor,
    seq_len: int,
    *,
    ffn_weights: dict | None = None,
    moe_weights: dict | None = None,
    indexer_topk: torch.Tensor | None = None,
    return_indexer_topk: bool = False,
    mla_ref=None,
    actual_start: int = 0,
    actual_end: int | None = None,
):
    """One GLM decoder layer on CPU (DSA-MLA + norm/residual + FFN), matching TtPrefillBlock.forward.

    Args:
        config: GLM HF-attribute config (glm_5_3_hf_config()); ``config.max_seq_len`` should be set.
        mla_weights: canonical MLA+indexer weights (cpu_deepseek_v32 ``Weights``), also fed to ttMLA.
        attn_norm_weight / ffn_norm_weight: the two RMSNorm gains [hidden].
        hidden_states: block input [1, seq, hidden] (pre-attn-norm).
        seq_len: sequence length (sizes the sparse-MLA KVPE buffer).
        ffn_weights: dense-layer FFN weights {"gate_proj","up_proj","down_proj"}, OR
        moe_weights: MoE-layer weights {"gate_weights","routed_expert_weights","shared_expert_weights"}.
            Exactly one must be given. The MoE uses GLM's own routing config (GLM53Config: 256 routed
            experts, single-group top-k n_group=topk_group=1, top-8, route_scale=2.5) — not DeepSeek's.
        indexer_topk: attend through another layer's top-k instead of this layer's, the CPU dual of
            ttMLA's ``indexer_indices``. Needed by GLM-5.3's shared and MTP-iteration index reuse.
        return_indexer_topk: also return this layer's top-k [1, seq, index_topk], for a caller
            running a stack that has to feed the sharing layers behind it.
        mla_ref: a caller-owned ``SparseMLAReference`` to attend through instead of a fresh one.
            Required for chunked prefill -- the caches and the fill watermark live on the instance.
        actual_start / actual_end: this call's cache write window. The defaults reproduce a
            single-shot pass exactly, so existing callers are unaffected.

    Returns:
        (output [1, seq, hidden], kvpe_cache) in the device layout; with ``return_indexer_topk``
        a third element, the layer's top-k indices.
    """
    if (ffn_weights is None) == (moe_weights is None):
        raise ValueError("provide exactly one of ffn_weights (dense) or moe_weights (MoE)")

    x = hidden_states
    attn_norm_out = rms_norm(x, attn_norm_weight, config.rms_norm_eps)

    ref = SparseMLAReference(config, mla_weights, seq_len=seq_len) if mla_ref is None else mla_ref
    mla_out = ref.forward(attn_norm_out, actual_start=actual_start, actual_end=actual_end, indexer_topk=indexer_topk)
    x = x + mla_out

    out = glm_ffn_half_reference(config, x, ffn_norm_weight, ffn_weights=ffn_weights, moe_weights=moe_weights)

    if return_indexer_topk:
        return out, ref.kvpe_cache, ref.indexer_topk
    return out, ref.kvpe_cache


def glm_ffn_half_reference(
    config,
    x: torch.Tensor,
    ffn_norm_weight: torch.Tensor,
    *,
    ffn_weights: dict | None = None,
    moe_weights: dict | None = None,
) -> torch.Tensor:
    """The FFN half of a GLM decoder layer: x + FFN(rms_norm(x)), dense or MoE (exactly one weight set)."""
    if (ffn_weights is None) == (moe_weights is None):
        raise ValueError("provide exactly one of ffn_weights (dense) or moe_weights (MoE)")
    ffn_norm_out = rms_norm(x, ffn_norm_weight, config.rms_norm_eps)
    if ffn_weights is not None:
        ffn_out = dense_ffn(ffn_norm_out, ffn_weights["gate_proj"], ffn_weights["up_proj"], ffn_weights["down_proj"])
    else:
        ffn_out = glm_moe_reference(
            ffn_norm_out,
            gate_weights=moe_weights["gate_weights"],
            routed_expert_weights=moe_weights["routed_expert_weights"],
            shared_expert_weights=moe_weights["shared_expert_weights"],
            emb_dim=config.hidden_size,
            num_experts_per_tok=GLM53Config.NUM_EXPERTS_PER_TOKEN,
            n_group=GLM53Config.NUM_EXPERT_GROUPS,
            topk_group=GLM53Config.NUM_LIMITED_GROUPS,
            routed_scaling_factor=GLM53Config.ROUTE_SCALE,
        )
    return x + ffn_out
