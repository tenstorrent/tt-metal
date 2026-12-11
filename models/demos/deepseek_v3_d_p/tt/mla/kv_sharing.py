# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""KV sharing: layers that attend to another layer's latent KV (Mistral Large 4's ``kv_source_layers``).

A config with ``kv_source_layers`` (one entry per layer) names, for each layer, the layer whose KV it attends to: its
own index when it computes and caches its KV, another (earlier) layer's when it reuses that layer's. Such a consumer
has no KV branch of its own (no ``kv_a_proj_with_mqa`` / ``kv_a_layernorm``).

Prefill keeps one cache slot per layer, consumers included (the decode KV table has a row per layer). Per chunk, the
source layer packs its chunk's KV rows in the cache's storage format into a *KV record* and writes its own slot from
it; every consumer writes the same record into its own slot and attends over that slot. The record passes from layer to
layer within one stage only: no stage cut may separate a source from its consumers (the adapter's binding keeps
them on one stage).

These helpers are pure functions of the config and a stage's layer range, shared by the model and the adapter's bind
checks.
"""

from __future__ import annotations

from typing import Optional


def kv_source(config, layer_idx: int) -> int:
    """The layer whose KV layer ``layer_idx`` attends to: itself unless the config's ``kv_source_layers`` says
    otherwise."""
    sources = getattr(config, "kv_source_layers", None)
    return layer_idx if sources is None else sources[layer_idx]


def owns_kv(config, layer_idx: int) -> bool:
    """False for a layer that attends to another layer's KV: it computes no KV and has no KV branch weights."""
    return kv_source(config, layer_idx) == layer_idx


def kv_shared_source(config) -> Optional[int]:
    """The layer other layers attend to (the model has one), which packs and hands on a KV record per chunk; None when
    no layer shares its KV."""
    sources = getattr(config, "kv_source_layers", None) or ()
    return min((s for layer, s in enumerate(sources) if s != layer), default=None)
