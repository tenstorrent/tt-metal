# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Declared registry of the C++ op ttnn.moreh_dot.

The op's own TT_FATAL checks stay the runtime gate; this file states what they
admit and what passes against the reference. verify_supported checks the two
agree.

Not declared: ROW_MAJOR input (the op does not check layout; it hangs the
device) and rank 2 (admitted by the op's check, then the program factory
raises RuntimeError on the missing dims, which the golden suite expects).
"""

import ttnn

TILE = 32


def _alignment(inputs, axes):
    return "tile_aligned" if inputs[0][-1] % TILE == 0 else "w_non_aligned"


def _rank(inputs, axes):
    return len(inputs[0])


INPUT_TAGGERS = {
    "alignment": _alignment,
    "rank": _rank,
}

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "output_dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned", "w_non_aligned"],
    "rank": [4],
}

EXCLUSIONS = []
