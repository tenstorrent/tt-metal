# SPDX-License-Identifier: Apache-2.0
"""B16 protected GDP projection trials. Depth counts tagged BFP8_B slots."""

from typing import NamedTuple

from ...reference.value_columns import VALUE_SLOTS


class Projection(NamedTuple):
    depth: int
    placement: str = "default"
    unpack: bool = False
    tall: bool = False
    ring: bool = False


TRIALS = {
    "control": None,
    **{f"depth{n}": Projection(n) for n in (8, 10, 12)},
    "near": Projection(6, "near"),
    "row": Projection(6, "row"),
    **{f"row{n}": Projection(n, "row") for n in (8, 10, 12)},
    "row12_ring": Projection(12, "row", ring=True),
    "row12_tall": Projection(12, "row", tall=True),
    "row12_tall_ring": Projection(12, "row", tall=True, ring=True),
    "stripe": Projection(6, unpack=True),
    "depth10_stripe": Projection(10, unpack=True),
    **{f"row{n}_stripe": Projection(n, "row", True) for n in (8, 10, 12)},
}


def near_values(assignments):
    """Place BF16 first on each bank, keeping physical VCs and logical peer order."""
    result = [None] * 32
    for core, bank, physical, vc in assignments:
        high = VALUE_SLOTS[bank]
        slot = high if physical == 0 else physical - int(physical <= high)
        index = 4 * bank + slot
        assert result[index] is None
        result[index] = (core, bank, slot, vc)
    # Paired W1 transfers use slot XOR distance, and collector 2*h owns
    # the first W2 tile of head h. Both peer tables need logical indexing.
    assert all(result)
    return result
