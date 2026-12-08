# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""KV sharing: layers that attend to another layer's latent KV (Mistral Large 4's ``kv_source_layers``).

A config with ``kv_source_layers`` (one entry per layer) names, for each layer, the layer whose KV it attends to: its
own index when it computes and caches its KV, another (earlier) layer's when it reuses that layer's. Such a consumer
has no KV branch of its own (no ``kv_a_proj_with_mqa`` / ``kv_a_layernorm``).

Prefill keeps one cache slot per layer, consumers included (the decode KV table has a row per layer). Per chunk, the
source layer packs its chunk's KV rows in the cache's storage format into a *KV record* and writes its own slot from
it; every consumer writes the same record into its own slot and attends over that slot. A consumer on a later pipeline
stage than its source receives the record across each stage boundary in between, after the activation, as the top-k
indices travel (``boundary_kv_source``).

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


def kv_record_sources(config) -> frozenset:
    """The layers at least one other layer attends to: each packs and hands on a KV record per chunk."""
    sources = getattr(config, "kv_source_layers", None)
    if sources is None:
        return frozenset()
    return frozenset(s for layer, s in enumerate(sources) if s != layer)


def boundary_kv_source(config, boundary: int) -> Optional[int]:
    """The source layer whose KV record crosses the cut just before layer ``boundary`` (between layers
    ``boundary - 1`` and ``boundary``): a source below the cut with a consumer at or above it. None when no record
    crosses there.

    A stage boundary carries at most one record (one tail segment); a config with two sources live across one cut
    is refused here, so a split that needs two records fails at bind instead of attending to the wrong KV."""
    sources = getattr(config, "kv_source_layers", None)
    if sources is None:
        return None
    crossing = sorted({s for layer, s in enumerate(sources) if s != layer and s < boundary <= layer})
    if len(crossing) > 1:
        raise ValueError(
            f"KV sharing: the cut before layer {boundary} would carry the KV records of layers {crossing}; a stage "
            "boundary carries at most one"
        )
    return crossing[0] if crossing else None


def receives_kv_record(config, first_layer_idx: int) -> bool:
    """Whether a stage starting at ``first_layer_idx`` takes a KV record from the stage before it: a layer of it, or of
    a later stage, attends to a source on an earlier stage. A stage with no consumer of its own still takes the record
    to pass it on."""
    return first_layer_idx > 0 and boundary_kv_source(config, first_layer_idx) is not None


def forwards_kv_record(config, first_layer_idx: int, num_layers: int) -> bool:
    """Whether a stage over layers ``[first_layer_idx, first_layer_idx + num_layers)`` hands a KV record to the stage
    after it: a later layer attends to a source at or below this stage's last layer. False on the model's last stage
    (no layer follows it)."""
    end = first_layer_idx + num_layers
    num_model_layers = len(getattr(config, "kv_source_layers", None) or ())
    return end < num_model_layers and boundary_kv_source(config, end) is not None
