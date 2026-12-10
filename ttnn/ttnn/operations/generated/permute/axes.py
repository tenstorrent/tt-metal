# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The functions that classify a permute call: what `dims` does to the last two dimensions, the input's
alignment to tiles, and its rank.

Each takes the call as `(shape, dims)`, the tensor's shape and the permutation, where `dims` is already known
to be a permutation of the tensor's dimensions (negative entries allowed), and the tensor's properties `axes`."""


def _order(inputs):
    """The permutation of an entry (shape, dims) with negative entries counted
    from the last dimension: a list of indices in [0, rank)."""
    rank = len(inputs[0])
    return [d + rank if d < 0 else d for d in inputs[1]]


def tag_permutation(inputs, axes):
    """What the permutation does to the last two dimensions, H and W.

    leading:  H and W stay where they are. Only dimensions before them move, or
              none does (the identity). Whole H x W planes move.
    last_two: H and W are swapped and every other dimension stays.
    general:  anything else: a dimension moves into or out of the last two, or
              H and W are swapped while leading dimensions move too."""
    order = _order(inputs)
    rank = len(order)
    if order[-2:] == list(range(rank))[-2:]:
        return "leading"
    if order == list(range(rank - 2)) + [rank - 1, rank - 2]:
        return "last_two"
    return "general"


def tag_alignment(inputs, axes):
    """The input's alignment. tile_aligned: both H (-2) and W (-1) divisible by 32.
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


AXES = {"permutation": tag_permutation, "alignment": tag_alignment, "rank": tag_rank}
