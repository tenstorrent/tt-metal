# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""KV sharing: layers that attend to another layer's latent KV (Mistral Large 4's ``kv_source_layers``).

A config with ``kv_source_layers`` (one entry per layer) names, for each layer, the layer whose KV it attends to: its
own index when it computes and caches its KV, another (earlier) layer's when it reuses that layer's. Such a consumer
has no KV branch of its own (no ``kv_a_proj_with_mqa`` / ``kv_a_layernorm``).

Prefill keeps one cache slot per layer, consumers included (the decode KV table has a row per layer). Per chunk, the
source layer packs its chunk's KV rows in the cache's storage format into a *KV record* and writes its own slot from
it; every consumer writes the same record into its own slot and attends over that slot. The record passes from layer to
layer within one stage only. The ML4 adapter fixes the cut at layer 35. TtPrefillTransformer checks that each
local consumer has its source on this stage and runs one chunk per forward. ttMLA.check_supported restricts
the source and consumers to sparse direct Q, whose cache writes preserve the borrowed record.

Keep this schedule independent of the device and CPU implementations. Both use it to decide who owns KV, and
validation reads a consumer's golden from its source because the trace records only owners.
"""

from __future__ import annotations


def _sources(config) -> list[int] | None:
    """Adapter constants expose a class method, HF configs carry the resulting list."""
    sources = getattr(config, "kv_source_layers", None)
    return sources() if callable(sources) else sources


def kv_source(config, layer_idx: int) -> int:
    """The layer whose KV layer ``layer_idx`` attends to: itself unless the config's ``kv_source_layers`` says
    otherwise."""
    sources = _sources(config)
    return layer_idx if sources is None else sources[layer_idx]


def owns_kv(config, layer_idx: int) -> bool:
    """False for a layer that attends to another layer's KV: it computes no KV and has no KV branch weights."""
    return kv_source(config, layer_idx) == layer_idx


def kv_shared_source(config) -> int | None:
    """The layer other layers attend to (the model has one), which packs and hands on a KV record per chunk; None when
    no layer shares its KV."""
    sources = _sources(config)
    if sources is None:
        return None
    num_layers = getattr(config, "num_hidden_layers", len(sources))
    if len(sources) != num_layers:
        raise ValueError(f"kv_source_layers requires one entry per layer, got {len(sources)} for {num_layers} layers")

    # The stack carries a single live record. Every consumer must name its original producer.
    shared = None
    for layer, source in enumerate(sources):
        if type(source) is not int or not 0 <= source <= layer:
            raise ValueError(f"kv_source_layers[{layer}] must name itself or an earlier layer, got {source!r}")
        if source != layer:
            if shared is not None and source != shared:
                raise ValueError(f"KV sharing supports one source layer, got {shared} and {source}")
            shared = source
    return shared
