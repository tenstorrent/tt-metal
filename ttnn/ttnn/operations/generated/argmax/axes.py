# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of an argmax call that are derived from its input's shape.

`validate()` computes each of them and checks it against the op's SUPPORTED set, like the properties read
directly from the tensor and the arguments (dtype, layout, placement, dim, keepdim).
"""


def tag_alignment(inputs, axes):
    """tile_aligned: both H (-2) and W (-1) divisible by 32.
    w_non_aligned: W not divisible by 32.
    h_non_aligned: W aligned, H not aligned."""
    shape = inputs[0]
    if shape[-1] % 32 != 0:
        return "w_non_aligned"
    if shape[-2] % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return int(len(inputs[0]))


AXES = {"alignment": tag_alignment, "rank": tag_rank}
