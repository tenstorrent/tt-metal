# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import DestAccumulation, DestSync
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, IN_TILE_DIMS, generate_input_dim
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import result_tensor

pytestmark = skip_for_quasar

SHARDS = 2
TILES_PER_SHARD = 2


@pytest.mark.parametrize("valid_rows", [TILE_DIM, 17])
def test_sfpu_welfords_two_pass(valid_rows):
    """Fold two blocks per shard, then merge the compact states in a shared anchor frame."""
    fmt = DataFormat.Float32
    input_tiles = SHARDS * TILES_PER_SHARD
    rows_per_shard = TILES_PER_SHARD * TILE_DIM
    rows = torch.arange(input_tiles * TILE_DIM, dtype=torch.float32)[:, None]
    cols = torch.arange(TILE_DIM, dtype=torch.float32)
    # Vary the block means by column. All offsets and M2 values are exactly representable.
    x = 2.0**20 + (rows % TILE_DIM + (rows // TILE_DIM) * (cols + 1)) / 8

    # For two constant shards, delta^2 = 2^-128 flushes on SFPU, but the
    # weighted M2 correction is normal (2^-123 for full tiles).
    x[:rows_per_shard, 0] = 0
    x[rows_per_shard:, 0] = 2.0**-64

    # Row 17 starts a new face and a new four-row SFPU block.
    valid = rows[:, 0] % TILE_DIM < valid_rows
    x[~valid] = torch.nan
    shifted = x[valid].double() - x[0].double()
    mean = shifted.mean(dim=0)
    m2 = (shifted - mean).square().sum(dim=0)
    expected = torch.stack((mean, m2))
    result_tiles = expected.shape[0]

    dims = list(x.shape)
    configuration = TestConfig(
        "sources/sfpu_welfords_two_pass_test.cpp",
        InputOutputFormat(fmt, fmt),
        templates=[
            generate_input_dim(
                dims, [TILE_DIM, TILE_DIM], block_rt_dim=TILES_PER_SHARD
            ),
            IN_TILE_DIMS(in0_r_dim=valid_rows),
            DEST_SYNC(DestSync.Full),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            tilize_block(x.flatten(), dims, fmt).flatten(),
            fmt,
            torch.zeros(TILE_DIM * TILE_DIM),
            fmt,
            fmt,
            tile_count_A=input_tiles,
            tile_count_B=1,
            tile_count_res=result_tiles,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=True,
        compile_time_formats=True,
    )

    raw = result_tensor(configuration.run().result, fmt)
    out = untilize_block(raw, fmt, [result_tiles * TILE_DIM, TILE_DIM]).reshape(
        result_tiles, TILE_DIM, TILE_DIM
    )
    torch.testing.assert_close(out[:, 0].double(), expected, rtol=0, atol=0)
