# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the Quasar MAX/MIN reduce fold model (_quasar_reduce_extremum).

Each expectation is derived by hand from the fold order in calculate_reduce, not from the model, so
a change to the model's order fails here. The stimuli put a NaN where it swallows a larger value,
which a NaN-skipping golden (torch.nanmax-like) or an IEEE golden (NaN propagates) answers
differently. With a uniform fill those goldens agree with the fold, so a fill-only stimulus could
not tell them apart.
"""

import math

import pytest
import torch
from helpers.golden_generators import UnarySFPUGolden

TILE = 32
NAN = float("nan")

fold_model = UnarySFPUGolden._quasar_reduce_extremum


def _ones(rows=TILE, cols=TILE):
    return torch.ones(rows, cols, dtype=torch.float32)


def test_column_nan_drops_the_values_folded_into_it():
    # Row 4 is row group 1 and row 8 is row group 2, both LREG row 0, so the half tile folds
    # row 0 . (row 4 . (row 8 . row 12)). The 100 reaches the NaN as SRC and is dropped, and the
    # NaN is then dropped by row 0. Max is 1.0, where a NaN-skipping max would give 100.
    x = _ones()
    x[4, 0] = NAN
    x[8, 0] = 100.0
    assert fold_model(x, 0, True)[0].item() == 1.0
    # The other columns are untouched.
    assert torch.equal(fold_model(x, 0, True)[1:], torch.ones(TILE - 1))


def test_row_nan_drops_the_values_folded_into_it():
    # Lane 1 folds (c2 . c3) . (c18 . c19). The NaN at c2 is DST, so it drops the 100 at c18. The
    # NaN lane is then dropped by the rotations, which only ever bring it in as SRC to lane 0.
    x = _ones()
    x[0, 2] = NAN
    x[0, 18] = 100.0
    assert fold_model(x, 1, True)[0].item() == 1.0


def test_row_nan_as_first_lane_operand_is_dropped():
    # The NaN at c5 is SRC of c4 . c5, so it is dropped at once and the 2.0 at c9 survives.
    x = _ones()
    x[0, 5] = NAN
    x[0, 9] = 2.0
    assert fold_model(x, 1, True)[0].item() == 2.0


def test_column_nan_subtree_loses_the_maximum():
    # The nan_subtree specials class: NaN at row 5 and 2.0 at row 9, both LREG row 1, groups 1
    # and 2. The 2.0 folds into the NaN and is lost, so Max is 1.0.
    x = _ones()
    x[5, 0] = NAN
    x[9, 0] = 2.0
    assert fold_model(x, 0, True)[0].item() == 1.0


@pytest.mark.parametrize("dim", [0, 1])
def test_nan_shadows_the_maximum(dim):
    # The ZeBu-measured case [1, 1, NaN, 2]: Max is 1.0 for both column and row.
    x = _ones()
    for i, value in enumerate([1.0, 1.0, NAN, 2.0]):
        x[(i, 0) if dim == 0 else (0, i)] = value
    assert fold_model(x, dim, True)[0].item() == 1.0


def test_row_accumulator_keeps_the_first_tile():
    # Tiles fold left to right into an accumulator seeded from the first tile. A NaN in tile 0's
    # lane 0 is DST for tile 1, so it survives; the same NaN in tile 1 is SRC and is dropped.
    x = _ones(TILE, 2 * TILE)
    x[0, 0] = NAN
    x[0, TILE] = 100.0
    assert math.isnan(fold_model(x, 1, True)[0].item())

    x = _ones(TILE, 2 * TILE)
    x[0, 0] = 100.0
    x[0, TILE] = NAN
    assert fold_model(x, 1, True)[0].item() == 100.0


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("want_max", [True, False])
def test_nan_at_position_zero_is_returned(dim, want_max):
    # Position 0 is the first DST operand of every fold it takes part in.
    x = _ones()
    x[0, 0] = NAN
    assert math.isnan(fold_model(x, dim, want_max)[0].item())


@pytest.mark.parametrize("shape", [(TILE, TILE), (TILE, 3 * TILE)])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("want_max", [True, False])
def test_finite_input_matches_torch(shape, dim, want_max):
    # Every shape has 32 rows, which the column model folds as one tile; the wide one gives the
    # row model three tiles to accumulate.
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=generator)
    reference = (
        torch.max(x, dim=dim).values if want_max else torch.min(x, dim=dim).values
    )
    assert torch.equal(fold_model(x, dim, want_max), reference)
