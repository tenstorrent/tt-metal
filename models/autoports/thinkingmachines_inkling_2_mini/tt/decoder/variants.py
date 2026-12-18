# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Explicitly selectable diagnostic builds for full and isolated decoder probes."""

VARIANTS = (
    "INK_LOW_REL",
    "INK_WIDE_SFEXP",
    "INK_DUAL_COEFF",
    "INK_CTRL_SFPU",
    "INK_DENSE_PAGES",
    "INK_HEAD_WORKERS",
    "INK_HEAD_SHORT",
    "INK_NEW_PARTIAL",
    "INK_EARLY_PAD",
    "INK_RNE_PACK",
    "INK_WIDE_PARALLEL",
    "INK_WIDE_OVERLAP",
    "INK_STRIPE",
    "INK_TILED_PAIR",
    "INK_CORRECT_CTRL",
    "INK_LOW_QKV",
    "INKLING_LOW_WO",
    "INK_TP_CONV",
    "INK_FAST_RELEASE",
    "INK_PULL_STRIPES",
    "INK_FACECAST",
    "INK_LOCAL_SYNC",
    "INK_MULTICAST",
    "INK_DIRECT",
    "INKLING_FIXED_SPLITS",
    "INKLING_FAST_DECODE",
    "INKLING_POLY_EXP",
    "INKLING_TEAM_REDUCE",
    "INKLING_PIPELINED_QK",
    "INKLING_DUAL_KV",
    "INK_MOE_DUAL",
    "INK_MOE_SITU",
    "INK_MOE_SINGLE",
    "INK_MOE_PUSH",
    "INK_MOE_SIX",
    "INK_MOE_SPLIT",
    "INK_MOE_EARLY",
    "INK_MOE_TRIM",
    "INK_STRIPE_VECTOR",
    "INK_STRIPE_REUSE",
    "INK_KEEP_STRIPES",
    "INK_SHARED_COEFF",
    "INKLING_PROLOGUE_GROUPS",
    "INKLING_LOW_GATE",
    "INKLING_FP16_KV",
    "INK_PRECISE_HISTORY",
    "INK_STRIPE_RATIONAL",
    "INK_RESIDENT",
    "INK_MOE_OUTER",
    "INK_MOE_LOW_X",
    "INK_MOE_LOW_A",
)


def schedule(variant, rows):
    """Row-dependent transfers and reductions leave the arithmetic unchanged."""
    skip = set()
    if rows != 1:
        skip.update(
            ("INK_PULL_STRIPES", "INK_FAST_RELEASE", "INK_MOE_SINGLE", "INK_MOE_PUSH", "INK_MOE_SIX", "INK_MOE_SPLIT")
        )
    if rows < 4:
        skip.update(("INK_STRIPE_REUSE", "INK_SHARED_COEFF", "INK_KEEP_STRIPES"))
        if "INK_CORRECT_CTRL" not in variant:
            skip.add("INK_TILED_PAIR")
    return tuple(k for k in variant if k not in skip)
