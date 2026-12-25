# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Views and goldens shared by the tests that drive sources/quasar/sfpu_welfords_two_pass_quasar_test.cpp."""

import torch
from helpers.golden_generators import TILE_DIM


def tile_view(block, tile):
    """Columns of `tile` in a row-major [32, 32 * tiles] block."""
    return block[:, tile * TILE_DIM : (tile + 1) * TILE_DIM]


def row_slot(tile, stat, row=0):
    """(golden, device) of tile row `row` = stat with the next three rows zero.

    The finalisers transpose one statistics vector into a single tile row and leave the three
    rows that complete its row quad untouched, which for a zeroed output tile means zero.
    """
    golden = torch.zeros(4, TILE_DIM, dtype=torch.float64)
    golden[0] = stat
    return golden.flatten(), tile[row : row + 4].flatten()
