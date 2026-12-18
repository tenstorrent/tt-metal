# SPDX-License-Identifier: Apache-2.0
"""Ordered GDP W1 layout and useful weight counts for the serving worker."""

from ..reference.value_columns import reduced_columns

MODE = 5658840892669947
MIXED_LAYERS = 31


def columns(rows=0, *, prefill_256=False, short_projection=False):
    # Decode and the optional T256 trace always use 32 readers.
    # The tuned T128 and all larger buckets use 38 readers.
    wide = rows > (256 if prefill_256 else 128) or (short_projection and 0 < rows <= 128)
    return MIXED_LAYERS * reduced_columns(True, shadow_panel_width=wide)


def configure(gdp, prefill):
    if gdp.head_waves or prefill.later_gdp_mode not in (None, MODE):
        raise ValueError("--shadow-v requires the ordered GDP mode on every GDP layer")
    prefill.gdp_mode = MODE
    gdp.bfp8_from = 1
    gdp.protect_v = gdp.shadow_v = gdp.pace_output = True


def overlap(gdp, wide, attention):
    if not (gdp.protect_v and gdp.pace_output and gdp.shadow_v):
        raise ValueError("Overlapped decode requires the ordered protected projection")
    # These residual programs only bind the one-row decoder.
    wide.retain_mode, wide.moe_retain_mode = 6, 5
    gdp.near_values = True
    gdp.value_depth = 10
    gdp.pair_decode = True
    attention.overlap_bins = True


def verify(model, prefill):
    if prefill.gdp_mode != MODE or prefill.later_gdp_mode not in (None, MODE):
        raise ValueError("--shadow-v requires ordered GDP mode 5658840892669947")
    count = 0
    for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True)):
        if kind != "M":
            continue
        mixed = i >= 1
        if (layer.bfp8, layer.protect_v, layer.shadow_v, len(layer.projection_weights)) != (
            mixed,
            mixed,
            mixed,
            3 if mixed else 1,
        ):
            raise ValueError(f"Incorrect GDP weight layout at layer {i}")
        count += mixed
    if count != MIXED_LAYERS or model.pattern[0] != "M":
        raise ValueError("Expected one BF16 GDP layer followed by 31 mixed GDP layers")
