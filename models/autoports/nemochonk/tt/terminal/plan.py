# SPDX-License-Identifier: Apache-2.0
"""Output matrix partition across the independent streamers of one QB2 DRAM bank."""

from typing import NamedTuple

PRECISIONS = ("bf16", "mixed", "bfp8")


class Stripe(NamedTuple):
    start: int
    columns: int
    bfp8: bool


def plan(precision, readers):
    """Cover 8,192 tokens per bank in contiguous groups of 32 output columns."""
    if readers not in (1, 2, 4, 8) or precision not in PRECISIONS:
        raise ValueError("Expected a supported output precision and 1, 2, 4 or 8 readers")
    if precision == "mixed":
        if readers != 4:
            raise ValueError("Mixed output precision requires four readers per bank")
        # Keep the four streams close in bytes (40*2048 vs 72*1088). This
        # includes the special tokens in the BF16 stream of rank 0 bank 0.
        return (Stripe(0, 40, False), *(Stripe(40 + 72 * i, 72, True) for i in range(3)))
    cols = 256 // readers
    return tuple(Stripe(r * cols, cols, precision == "bfp8") for r in range(readers))


def floor_us(stripes):
    """8 banks, 96 K tiles per output tile, 512 GB/s per chip."""
    return 8 * 96 * sum(s.columns * (1088 if s.bfp8 else 2048) for s in stripes) / 512_000
