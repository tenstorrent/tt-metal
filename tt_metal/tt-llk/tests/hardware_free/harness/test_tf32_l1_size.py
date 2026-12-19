# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tf32 sits in L1 in a 32-bit container ({sign, 8b exp, 10b mantissa, 13 zero bits}) on
Wormhole, Blackhole and Quasar, so every size the harness derives from the format is that of
Float32. The three readers below must agree on every architecture."""

from fractions import Fraction

from helpers.format_config import DataFormat
from helpers.llk_params import format_tile_sizes
from helpers.tile_constants import MAX_TILE_ELEMENTS, calculate_tile_size_bytes


def test_tf32_datum_is_four_bytes():
    assert DataFormat.Tf32.size == Fraction(4)
    assert DataFormat.Tf32.size == DataFormat.Float32.size


def test_tf32_tile_size_matches_float32():
    expected = DataFormat.Float32.num_bytes_per_tile(MAX_TILE_ELEMENTS)
    assert expected == 4096
    assert DataFormat.Tf32.num_bytes_per_tile(MAX_TILE_ELEMENTS) == expected
    assert format_tile_sizes[DataFormat.Tf32] == expected


def test_tf32_tile_size_readers_agree_for_every_tile_shape():
    for rows, cols in ((32, 32), (16, 32), (1, 32), (8, 16)):
        elements = rows * cols
        assert (
            calculate_tile_size_bytes(DataFormat.Tf32, (rows, cols), format_tile_sizes)
            == 4 * elements
        )
