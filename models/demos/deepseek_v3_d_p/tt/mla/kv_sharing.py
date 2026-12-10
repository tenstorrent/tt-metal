# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""KV sharing: layers that attend to another layer's latent KV (Mistral Large 4's ``kv_source_layers``).

A config with ``kv_source_layers`` (one entry per layer) names, for each layer, the layer whose KV it attends to: its
own index when it computes and caches its KV, another (earlier) layer's when it reuses that layer's. Such a consumer
has no KV branch of its own (no ``kv_a_proj_with_mqa`` / ``kv_a_layernorm``).

Prefill keeps one cache slot per layer, consumers included (the decode KV table has a row per layer). Per chunk, the
source layer writes its own slot and packs the same chunk's KV rows, in the cache's storage format, into a *KV record*;
every consumer writes that record into its own slot and attends over that slot. A cache with an export copy
(``MlaKvCache.export``) gets export rows from KV owners only; the migration table publishes a consumer's at its
source's. A consumer on a later pipeline
stage than its source receives the record across each stage boundary in between, after the activation, as the top-k
indices travel (``kv_record_crosses``).

These helpers are pure functions of the config and a stage's layer range, shared by the model, its runtime, the runner
wiring and the adapter's bind checks, so they cannot disagree on which stage sends or receives the record.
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


def check_kv_schedule(config) -> None:
    """Refuse a ``kv_source_layers`` schedule prefill cannot run: one source layer (the model tracks one live record,
    and a stage boundary carries one), every consumer reads an earlier layer (the record exists only once its source
    has run on the chunk), that layer computes its own KV (records are not relayed twice), and both store the same
    record (both NoPE or both RoPE: a NoPE layer's record has zero rope columns, a RoPE layer's rotated ones; the
    record width is the model's, the same on every layer)."""
    sources = getattr(config, "kv_source_layers", None)
    if sources is None:
        return
    num_layers = config.num_hidden_layers
    if len(sources) != num_layers:
        raise ValueError(f"KV sharing: kv_source_layers has {len(sources)} entries for {num_layers} layers")
    uses_rope = getattr(config, "no_rope_layers", None)
    kind = lambda layer: "RoPE" if uses_rope[layer] else "NoPE"  # noqa: E731
    for layer, source in enumerate(sources):
        if source == layer:
            continue
        if not 0 <= source < layer:
            raise ValueError(f"KV sharing: layer {layer} attends to layer {source}'s KV, which is not an earlier layer")
        if sources[source] != source:
            raise ValueError(
                f"KV sharing: layer {layer} attends to layer {source}'s KV, but layer {source} owns none "
                f"(it attends to layer {sources[source]}'s)"
            )
        if uses_rope is not None and uses_rope[layer] != uses_rope[source]:
            raise ValueError(
                f"KV sharing: layer {layer} ({kind(layer)}) attends to layer {source}'s ({kind(source)}) KV; "
                "their records differ in the rope columns"
            )
    record_sources = sorted({s for layer, s in enumerate(sources) if s != layer})
    if len(record_sources) > 1:
        raise ValueError(f"KV sharing: layers {record_sources} are each attended to; prefill relays one KV source")


def kv_shared_source(config) -> Optional[int]:
    """The layer other layers attend to (one: check_kv_schedule), which packs and hands on a KV record per chunk; None
    when no layer shares its KV."""
    sources = getattr(config, "kv_source_layers", None) or ()
    return min((s for layer, s in enumerate(sources) if s != layer), default=None)


def kv_record_crosses(config, boundary: int) -> bool:
    """Whether the KV record crosses the cut just before layer ``boundary`` (between layers ``boundary - 1`` and
    ``boundary``): a source below the cut has a consumer at or above it. A stage starting at ``first`` takes the record
    exactly when it crosses ``first``, and a stage ending before ``end`` hands it on exactly when it crosses ``end``;
    never at the model's ends (0, or the layer count), as no layer lies on both sides there."""
    sources = getattr(config, "kv_source_layers", None) or ()
    return any(s < boundary <= layer for layer, s in enumerate(sources) if s != layer)
