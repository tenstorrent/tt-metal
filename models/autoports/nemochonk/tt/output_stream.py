# SPDX-License-Identifier: Apache-2.0
"""BFP8 vocabulary reader. Plans are (K tiles, ring slots, outstanding reads in windows)."""

STREAMS = {
    "control": (32, 4, 2),
    "short": (24, 6, 2),
    "short3": (24, 6, 3),
    "narrow": (32, 4, 1),
    "deep": (32, 6, 2),
    "deep3": (32, 6, 3),
    "deep4": (32, 8, 4),
    "wide": (48, 4, 2),
    "wide3": (48, 6, 3),
    "column": (96, 4, 2),
}


def weight_plan(name, rows, bfp8):
    if not bfp8:
        return STREAMS["control"]
    if name == "split":
        name = "short" if rows == 1 else "narrow"
    return STREAMS[name]
