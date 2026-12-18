# SPDX-License-Identifier: Apache-2.0
"""Ordered GDP W1 layout and useful weight counts for the serving worker."""

from ..reference.value_columns import reduced_columns

MODE = 5658840892669947
MIXED_LAYERS = 31
# Ranked by squared relative post-attention residual error on the fixed
# 4096-row FP32 layer trace, see reference/mixer_sensitivity.py.
RANKED = (
    34,
    32,
    36,
    66,
    29,
    43,
    63,
    45,
    68,
    54,
    27,
    41,
    25,
    61,
    70,
    52,
    23,
    56,
    59,
    50,
    38,
    18,
    20,
    47,
    16,
    14,
    11,
    7,
    9,
    4,
    2,
)


def retained(protection):
    return frozenset(RANKED[: {None: 0, "": 0, "half": 5, "wide": 12, "full": MIXED_LAYERS}[protection]])


def columns(rows=0, *, prefill_256=False, short_projection=False, protection=None):
    # Decode and the optional T256 trace always use 32 readers.
    # The tuned T128 and all larger buckets use 38 readers.
    wide = rows > (256 if prefill_256 else 128) or (short_projection and 0 < rows <= 128)
    return (MIXED_LAYERS - len(retained(protection))) * reduced_columns(True, shadow_panel_width=wide)


def configure(gdp, prefill, protection=None):
    if gdp.head_waves or prefill.later_gdp_mode not in (None, MODE):
        raise ValueError("--shadow-v requires the ordered GDP mode on every GDP layer")
    prefill.gdp_mode = MODE
    gdp.bfp8_from = 1
    gdp.retain = retained(protection)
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


def verify(model, prefill, protection=None):
    if prefill.gdp_mode != MODE or prefill.later_gdp_mode not in (None, MODE):
        raise ValueError("--shadow-v requires ordered GDP mode 5658840892669947")
    count = 0
    keep = retained(protection)
    for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True)):
        if kind != "M":
            continue
        mixed = i >= 1 and i not in keep
        if (layer.bfp8, layer.protect_v, layer.shadow_v, len(layer.projection_weights)) != (
            mixed,
            mixed,
            mixed,
            3 if mixed else 1,
        ):
            raise ValueError(f"Incorrect GDP weight layout at layer {i}")
        count += mixed
    if count != MIXED_LAYERS - len(keep) or model.pattern[0] != "M" or model.pattern.count("M") != MIXED_LAYERS + 1:
        raise ValueError(f"Expected BF16 GDP layer 0 and extra protected layers {sorted(keep)}")
