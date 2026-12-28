# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The integer distribution the device draw samples from, written out in exact Python integers.

The draw is not a softmax. ``blocks_one.cpp`` turns each logit into a truncated fixed-point weight, so the
distribution it samples, and the one its reported log probability describes, is

    Q(t) = W(t) / sum(W)

over integer weights W. ``Q`` is therefore the behaviour distribution a rollout's log probabilities are the
scores of, and the denominator of the trainer's importance ratio. It differs from the ideal softmax by the
truncation this module reproduces exactly: a token of integer weight ``w`` carries a relative mass error below
``1/w``, so a tail token can be a few parts in ten thousand off, and a token more than 32 binary orders below
its block's peak is truncated to zero mass and cannot be drawn at all.

This module is the specification the kernels implement, not a copy of their loops: it scans a flat cumulative
distribution where ``blocks_one.cpp`` scans faces and then tokens, which selects the same token.
``PolicyHead.__call__(check=True)`` compares a device draw against it, and ``test_oracle.py`` exercises it on
the host with no device.
"""

import math

import numpy as np

from .tables import FRACTION

BLOCK = 256  # tokens summarised by one block
SHARD_BLOCKS = 251  # blocks of the 64256 vocabulary columns one chip holds
COIN_ROWS = 4  # block coins per row, one per 128 blocks of the pair of chips
BIAS = 512  # the table's exponent bias
ALIGN = 15  # fractional bits the finish kernel aligns block masses with
LN2 = math.log(2.0)


def codes(bits, table):
    """The table word ``blocks_one.cpp`` reads for every logit, as it reads it."""
    bits = np.asarray(bits, np.uint32)
    flat = np.asarray(table, np.uint32).reshape(-1)
    magnitude = bits & 0x7FFF
    index = magnitude.astype(np.int64) - 0x3000
    inside = (index >= 0) & (index < 0x1800)
    read = flat[np.where(inside, (bits >> 15).astype(np.int64) * 0x1800 + index, 0)]
    # Below the table a logit's weight is 1; above it the kernel reads zero and refuses the row.
    return np.where(inside, read, np.where(magnitude < 0x3000, BIAS << FRACTION, 0)).astype(np.uint32)


def weights(code):
    """Each block's peak exponent and its 256 integer weights, aligned to that peak and truncated."""
    code = code.reshape(-1, BLOCK)
    exponent = (code >> FRACTION).astype(np.int64)
    peak = exponent.max(axis=1)
    shift = peak[:, None] - exponent
    mantissa = ((code.astype(np.uint64) << np.uint64(9)) & np.uint64(0xFFFFFFFF)) | np.uint64(0x80000000)
    w = mantissa >> np.minimum(shift, 63).astype(np.uint64)
    return peak, np.where(shift >= 32, np.uint64(0), w)


def candidate(w, coin):
    """The token one block offers: a draw from its weights with a 32-bit coin, and the weight drawn."""
    total = int(w.sum(dtype=np.uint64))
    target = (total * int(coin)) >> 32
    index = int(np.searchsorted(np.cumsum(w, dtype=np.uint64), np.uint64(target), side="right"))
    return index, int(w[index]), total


def log2_q26(x):
    """``sample_finish.hpp``: the base-two logarithm of a 64-bit integer, truncated to 26 fractional bits."""
    integer = 63
    while not x >> 63:
        x <<= 1
        integer -= 1
    mantissa = x >> 32
    fraction = 0
    for _ in range(26):
        square = mantissa * mantissa
        bit = square >> 63
        fraction = (fraction << 1) | bit
        mantissa = square >> (31 + bit)
    return (integer << 26) + fraction


def threshold(total, uniform):
    """``sample_finish.hpp``: the high word of a 64 by 64 product, which is the coin's share of *total*.

    It drops the low bits of one partial product, so it is ``floor(total * uniform / 2**64)`` but for a
    boundary the exact division would round the other way. The device draws with this, so the oracle does.
    """
    a, b = total >> 32, total & 0xFFFFFFFF
    c, d = uniform >> 32, uniform & 0xFFFFFFFF
    mid = a * d + ((b * d) >> 32)
    return a * c + (mid >> 32) + ((b * c + (mid & 0xFFFFFFFF)) >> 32)


def aligned_mass(total, exponent, peak):
    """``sample_finish.hpp``: a block's mass on the common exponent, with 15 bits to align in."""
    shift = peak - exponent
    return 0 if shift >= 55 else (total << ALIGN) >> shift


def block_coin(block, coins):
    """The coin ``blocks_one.cpp`` draws a global block's candidate with: one of four per chip, per row."""
    shard, local = divmod(block, SHARD_BLOCKS)
    return int(coins[shard][(shard * SHARD_BLOCKS + local) // 128])


class Draw:
    """What the device should have drawn for one row, and the two log probabilities to judge it by."""

    def __init__(self, token, nll_q22, exact_nll, mass, blocks):
        self.token = token
        self.nll_q22 = nll_q22  # the fixed-point score the finish kernel reports
        self.exact_nll = exact_nll  # -ln Q(token), in float64
        self.mass = mass  # the drawn token's integer weight: its truncation bounds the error against softmax
        self.blocks = blocks  # (total, peak exponent, candidate, candidate weight) per block

    @property
    def nll(self):
        return self.nll_q22 / (1 << FRACTION)

    @property
    def softmax_tolerance(self):
        """How far -ln Q may sit from the ideal log softmax: the weight's truncation, plus the table's."""
        return 1.0 / self.mass + 2.0**-20


def draw(bits, table, coins, uniform):
    """Draw one row exactly as the device does, from its logit bits and the three coins the kernels read.

    *bits* are the ``VOCAB`` bfloat16 logit patterns of the row, *coins* the four block coins of each of the
    two chips, and *uniform* the 64-bit word the finish kernel picks a block with. Returns a ``Draw``, or
    ``None`` where the kernels refuse the row because a logit left the table's exponent range.
    """
    code = codes(bits, table)
    if not code.all():
        return None
    peaks, w = weights(code)
    summaries = []
    for i, exponent in enumerate(peaks.tolist()):
        index, mass, total = candidate(w[i], block_coin(i, coins))
        summaries.append((total, exponent, index, mass))
    peak = max(exponent for _, exponent, _, _ in summaries)
    masses = [aligned_mass(total, exponent, peak) for total, exponent, _, _ in summaries]
    total = sum(masses)
    if not total:
        return None
    target = threshold(total, int(uniform))
    for i, mass in enumerate(masses):
        if target < mass:
            _, exponent, index, selected = summaries[i]
            shift = peak - exponent - ALIGN
            bits_q26 = log2_q26(total) - log2_q26(selected) + shift * (1 << 26)
            nll = 0 if bits_q26 <= 0 else (bits_q26 * 93032640 + (1 << 30)) >> 31
            exact = (math.log2(total) - math.log2(selected) + shift) * LN2
            return Draw(i * BLOCK + index, nll, max(exact, 0.0), selected, summaries)
        target -= mass
    return None
