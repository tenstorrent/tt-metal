# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 REFERENCE SEAM: the only module tests take goldens from.

Today every function wraps the vendored torch-from-config reference (reference/m4ref, the synthetic contract shared
with decode). When the official CPU reference lands, this is the file that changes: re-point `reference()` (and the
helpers below) at it, keep the signatures. No test builds a golden inline or imports reference/m4ref for goldens.

Conventions (unchanged on release day; the device layouts are the P/D byte contract):
  * activations [T, hidden] bf16; logical channel order (rope split-half, KV row = [rope64 | V192]);
  * device order conversion is done by the tests with tt/weights.py's latent_perm / index_perm;
  * every function takes the `weights` object from reference/weights_source.py (synthetic or real).
"""

from __future__ import annotations

import torch

from models.demos.minimax_m4.reference.m4ref import M4Config, M4Reference
from models.demos.minimax_m4.reference.m4ref.model import (
    LayerOut,
    device_order,
    e4m3_truncate,
    gemma_norm,
    rms,
    rope_cos_sin,
    rope_split_half,
    rotary_permutation,
    yarn_inv_freq,
)

# RELEASE-DAY: change to the official reference's name/version; tests log it so every result names its golden.
REFERENCE_NAME = "m4ref (torch-from-config, shared synthetic contract)"

__all__ = [
    "REFERENCE_NAME",
    "LayerOut",
    "M4Config",
    "load_config",
    "reference",
    "layer",
    "forward_layers",
    "teacher_forced_layer",
    "layer_rne_latent",
    "index_keys",
    "index_queries",
    "block_scores",
    "select_blocks",
    "attention",
    "ffn",
    "ffn_branch",
    "embed",
    "logits",
    "stepwise_indexer",
    "decode_attention_row",
    "gemma_norm",
    "rms",
    "rope_cos_sin",
    "rope_split_half",
    "yarn_inv_freq",
    "e4m3_truncate",
    "rotary_permutation",
    "device_order",
    "pcc",
]


def load_config(path=None, **overrides) -> M4Config:
    """The model config (in-tree configs/MiniMax-M4/config.json unless M4_CONFIG / path says otherwise)."""
    return M4Config.load(path, **overrides) if path is not None else M4Config.load(**overrides)


def reference(cfg: M4Config, weights) -> M4Reference:
    """The reference model object. RELEASE-DAY: construct the official reference here."""
    return M4Reference(cfg, weights)


@torch.no_grad()
def layer(cfg, weights, layer_idx: int, x: torch.Tensor, lookahead: torch.Tensor | None = None) -> LayerOut:
    """One decoder layer over the whole sequence (indexer keys, block ids, KV rows, pre-FFN, output, router)."""
    return reference(cfg, weights).layer(layer_idx, x, lookahead)


@torch.no_grad()
def forward_layers(cfg, weights, x: torch.Tensor, layers: range, lookahead: dict | None = None):
    """Consecutive layers (the pure reference stack). Returns (final hidden, {layer: LayerOut})."""
    return reference(cfg, weights).forward_layers(x, layers, lookahead)


def teacher_forced_layer(cfg, weights, layer_idx: int, device_input: torch.Tensor, device_lookahead=None) -> LayerOut:
    """Layer `layer_idx` run on the DEVICE's own input (and lookahead pre-FFN): isolates one layer's error."""
    return layer(cfg, weights, layer_idx, device_input, device_lookahead)


@torch.no_grad()
def layer_rne_latent(cfg, weights, layer_idx: int, x: torch.Tensor, lookahead=None) -> LayerOut | None:
    """Diagnostic only: the layer with the latent cast round-to-nearest (as the device does) instead of the
    reference's truncation, to attribute attention-branch error to E4M3 rounding. RELEASE-DAY: return None if the
    official reference has no such switch (the test then skips the diagnostic)."""
    import models.demos.minimax_m4.reference.m4ref.model as mm

    trunc = mm.e4m3_truncate
    mm.e4m3_truncate = lambda t: t.to(torch.float8_e4m3fn).float()  # noqa: E731
    try:
        return layer(cfg, weights, layer_idx, x, lookahead)
    finally:
        mm.e4m3_truncate = trunc


def index_keys(cfg, weights, layer_idx: int, x: torch.Tensor):
    """(pooled keys [T//4, idx_dim] bf16, pending raw keys [T%4, idx_dim], pool logits)."""
    return reference(cfg, weights).index_keys(layer_idx, x)


def index_queries(cfg, weights, layer_idx: int, src: torch.Tensor) -> torch.Tensor:
    return reference(cfg, weights).index_queries(layer_idx, src)


def block_scores(cfg, q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """[T, nblocks] fp32 block scores (signed max over heads and the block's pooled keys); not causal-masked."""
    return M4Reference(cfg, None).block_scores(q, keys)


def select_blocks(cfg, scores: torch.Tensor) -> torch.Tensor:
    """[T, topk_blocks] block ids (ranked history, then forced [0, cur]), -1 padded."""
    return M4Reference(cfg, None).select_blocks(scores)


def attention(cfg, weights, layer_idx: int, x: torch.Tensor, block_ids: torch.Tensor):
    """(pre-FFN residual [T, H] bf16, E4M3-truncated KV rows [T, 256]) for given block ids."""
    return reference(cfg, weights).attention(layer_idx, x, block_ids)


def ffn(cfg, weights, layer_idx: int, h: torch.Tensor):
    """(h + FFN(h) [T, H] bf16, router ids or None, router weights or None). Pass quantized-expert weights from
    weights_source.load_weights(..., expert_quant=...) for the equal-weights (kernel) gate."""
    return reference(cfg, weights).ffn(layer_idx, h)


@torch.no_grad()
def ffn_branch(cfg, weights, layer_idx: int, h: torch.Tensor):
    """The FFN branch alone: (FFN(h) float32 without the residual add or bf16 rounding, router ids or None).
    The module-level gates (MoE / dense FFN tests) compare against this."""
    ref = reference(cfg, weights)
    n = rms(h, cfg.eps) * weights.ffn_gamma(layer_idx)
    if not cfg.is_moe(layer_idx):
        return ref._swiglu(n, *weights.ffn_expert(layer_idx, "")), None
    router, bias = weights.router(layer_idx)
    probs = torch.sigmoid(n @ router.float())
    ids = (probs + bias.float()).topk(cfg.topk_experts, dim=-1).indices
    picked = probs.gather(1, ids)
    wts = cfg.routed_scale * picked / picked.sum(-1, keepdim=True)
    out = ref._swiglu(n, *weights.ffn_expert(layer_idx, "shared_"))
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        out[rows] += ref._swiglu(n[rows], *weights.ffn_expert(layer_idx, "routed_", e)) * wts[rows, slot][:, None]
    return out, ids


def embed(cfg, weights, tokens: torch.Tensor) -> torch.Tensor:
    return reference(cfg, weights).embed(tokens)


def logits(cfg, weights, x: torch.Tensor) -> torch.Tensor:
    return reference(cfg, weights).logits(x)


def stepwise_indexer(cfg, weights, layer_idx: int, x: torch.Tensor, src: torch.Tensor):
    """Token-by-token replay of decode's indexer (keys, pending, ids per token): the prefill->decode identity."""
    from models.demos.minimax_m4.reference.m4ref import selfcheck

    return selfcheck.stepwise_indexer(reference(cfg, weights), layer_idx, x, src)


def decode_attention_row(cfg, weights, layer_idx: int, x: torch.Tensor, p: int, ids, kv_rows: torch.Tensor):
    """Decode-style attention for one position p over selected blocks `ids` (decode's host math)."""
    from models.demos.minimax_m4.reference.m4ref import selfcheck

    return selfcheck.decode_attention_row(reference(cfg, weights), layer_idx, x, p, ids, kv_rows)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return torch.corrcoef(torch.stack((a, b)))[0, 1].item()
