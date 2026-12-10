# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a scaled_dot_product_attention call that are derived from its shapes.

`validate()` computes each of them and checks it against the op's SUPPORTED set, like the properties read
directly from the tensors and the arguments (dtype, layout, placement, is_causal, fp32_dest_acc_en).

`inputs` is (shape of q, shape of k, shape of v, scale): q is [B, Hq, S, D], k and v are [B, Hkv, S, D].
"""


def tag_alignment(inputs, axes):
    """S (the tokens) and D (the head dimension) of the queries.
    tile_aligned: both divisible by 32.
    w_non_aligned: D not divisible by 32.
    h_non_aligned: D divisible by 32, S not: the last tile of tokens is partial,
    in the queries (rows of the output) and in the keys and values (the terms of
    the softmax and of the second product)."""
    shape = inputs[0]
    if shape[-1] % 32 != 0:
        return "w_non_aligned"
    if shape[-2] % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_kv_heads_mode(inputs, axes):
    """How the key/value heads serve the query heads. equal: Hq = Hkv, one each.
    grouped: Hq > Hkv, Hq // Hkv consecutive query heads on one key/value head."""
    return "equal" if inputs[0][1] == inputs[1][1] else "grouped"


def tag_batch(inputs, axes):
    """single: one sequence (B = 1). batched: several."""
    return "single" if inputs[0][0] == 1 else "batched"


AXES = {"alignment": tag_alignment, "kv_heads_mode": tag_kv_heads_mode, "batch": tag_batch}
