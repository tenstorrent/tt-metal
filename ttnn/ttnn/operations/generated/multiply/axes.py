# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a multiply call that are derived from its shapes and from its object arguments.

`validate()` computes each of them and checks it against the op's SUPPORTED set, like the properties read
directly from the tensors (dtype, layout, placement).
"""

import ttnn

# Two arguments are objects, read as words:
#
#   memory_config=None (or left out)                        memory_argument   None
#   memory_config=<the first operand's own memory config>   memory_argument   "input"
#   input_tensor_a_activations=None, or an empty list        a_activation      None
#   input_tensor_a_activations=[ttnn.UnaryOpType.SILU]       a_activation      "silu"
#
# Anything else reads as "other", a value the op does not support: it is refused by name.


def canonical_memory(value, arguments):
    if value is None:
        return None
    return "input" if value == arguments["input_tensor_a"].memory_config() else "other"


def canonical_activation(value, arguments):
    if not value:
        return None
    return "silu" if list(value) == [ttnn.UnaryOpType.SILU] else "other"


# The properties derived from the shapes. `inputs` is (shape of a, shape of b).


def tag_alignment(inputs, axes):
    """The alignment of operand a. tile_aligned: both H (-2) and W (-1) divisible by 32.
    w_non_aligned: W not divisible by 32.
    h_non_aligned: W aligned, H not aligned."""
    shape = inputs[0]
    if shape[-1] % 32 != 0:
        return "w_non_aligned"
    if shape[-2] % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    """The rank of the call: the higher of the two operands' ranks (a number operand has none). The first
    operand's alone would let a second operand of an unsupported rank through the check."""
    other = inputs[1] if len(inputs) > 1 else ()
    return max(int(len(inputs[0])), int(len(other)) if isinstance(other, (tuple, list)) else 0)


def tag_broadcast(inputs, axes):
    """How the two shapes differ, the shorter one padded with leading 1s.

    none: nowhere. first_operand: a has size 1 in some dimension where b has
    not, so a is expanded (whatever else differs). Otherwise only b is expanded:
    over_w in the last dimension and not the second-to-last, over_h in the
    second-to-last and not the last, over_hw in both, over_leading only in
    dimensions before those two."""
    a, b = tuple(inputs[0]), tuple(inputs[1])
    n = max(len(a), len(b))
    a, b = (1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b
    if a == b:
        return "none"
    if any(x == 1 and y != 1 for x, y in zip(a, b)):
        return "first_operand"
    w = a[-1] != b[-1]
    h = n >= 2 and a[-2] != b[-2]
    if h and w:
        return "over_hw"
    return "over_w" if w else "over_h" if h else "over_leading"


AXES = {"alignment": tag_alignment, "rank": tag_rank, "broadcast": tag_broadcast}
