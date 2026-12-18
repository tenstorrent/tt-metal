# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Explicitly selectable diagnostic builds for full and isolated decoder probes."""

VARIANTS = (
    "INK_STRIPE",
    "INK_TILED_PAIR",
    "INK_LOW_QKV",
    "INKLING_LOW_WO",
    "INK_TP_CONV",
    "INK_FAST_RELEASE",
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
    "INK_MOE_EARLY",
    "INK_MOE_TRIM",
    "INK_STRIPE_VECTOR",
    "INK_STRIPE_REUSE",
    "INKLING_PROLOGUE_GROUPS",
    "INKLING_LOW_GATE",
    "INK_STRIPE_RATIONAL",
    "INK_RESIDENT",
    "INK_MOE_OUTER",
    "INK_MOE_LOW_X",
    "INK_MOE_LOW_A",
)
