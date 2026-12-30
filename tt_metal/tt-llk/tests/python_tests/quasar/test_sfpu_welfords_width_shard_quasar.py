# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Width-shard two-pass statistics: per-shard folds, compact states and the merge.

One core here stands for every core of a width-sharded reduction: each shard anchors on the same
input row and leaves a mean offset and an M2 in one Dest tile, which the merge reads in that shared
anchor frame. Shards also run uneven, a tile shorter or with a partly filled last tile, so the merge
has to weigh unequal populations.
"""

from dataclasses import dataclass

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuModel,
    SfpuSpec,
    TwoPassMode,
    WelfordsTwoPass,
    get_golden,
)
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import DestAccumulation, DestSync, UnpackerEngine
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig, skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TWO_PASS_STATS,
    UNPACKER_ENGINE_SEL,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import result_tensor
from helpers.welfords_two_pass import tile_view

# Float32 Dest in SyncFull holds eight 32x32 tiles.
DEST_TILES = 8
FORMAT = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)


@dataclass(frozen=True)
class Scenario:
    # Tiles each shard folds, in Dest order. A sharded width is rarely a whole number of tiles per core.
    shard_tiles: tuple
    # The mean/M2 pair, which is also the per-pass fold scratch, then one state tile per shard.
    final_dst: int
    state_dst: int
    # Valid rows in the final tile of the last shard.
    tail_rows: int = TILE_DIM
    # Exact only when every merge reciprocal 1 / (rows merged so far) is a power of two.
    rtol: float = 0.0

    @property
    def shards(self):
        return len(self.shard_tiles)

    def tiles_in(self, shard):
        return self.shard_tiles[shard]

    def first_tile_of(self, shard):
        return sum(self.shard_tiles[:shard])

    def rows_in(self, shard):
        full = self.tiles_in(shard) * TILE_DIM
        last = shard + 1 == self.shards
        return full - (TILE_DIM - self.tail_rows) if last else full

    def shard_of(self, tile):
        for shard in range(self.shards):
            if tile < self.first_tile_of(shard) + self.tiles_in(shard):
                return shard
        raise AssertionError("tile belongs to no shard")

    @property
    def input_tiles(self):
        return sum(self.shard_tiles)

    def validate(self):
        assert self.shards >= 2, "the merge needs at least two shard states"
        assert all(tiles >= 1 for tiles in self.shard_tiles), "every shard needs a tile"
        assert 0 < self.tail_rows <= TILE_DIM, "the tail tile holds 1 to 32 rows"
        assert (
            self.input_tiles <= self.final_dst
        ), "the inputs must end below the mean/M2 pair"
        assert (
            self.final_dst + 2 <= self.state_dst
        ), "the mean/M2 pair must end below the shard states"
        assert (
            self.state_dst + self.shards <= DEST_TILES
        ), "the shard states must fit in Dest"


SCENARIOS = {
    # Blackhole's shape: two shards of two tiles, so each pass folds two blocks.
    "2x2_exact": Scenario(shard_tiles=(2, 2), final_dst=4, state_dst=6),
    # Three shards run the merge loop twice; one tile per shard folds a single block per pass.
    # 1 / 96 is not an exact float, so this case is checked relatively.
    "3x1_merge_loop": Scenario(
        shard_tiles=(1, 1, 1), final_dst=3, state_dst=5, rtol=1e-6
    ),
    # Pass two stops mid-tile on a shard that still folds two blocks. Populations 64 and 52.
    "2x2_tail_rows": Scenario(
        shard_tiles=(2, 2), final_dst=4, state_dst=6, tail_rows=20, rtol=1e-6
    ),
    # Uneven by a whole tile and by part of one at once. Populations 32 and 52.
    "uneven_tiles_and_tail": Scenario(
        shard_tiles=(1, 2), final_dst=3, state_dst=5, tail_rows=20, rtol=1e-6
    ),
    # A short tail through the merge loop: populations 32, 32 and 16.
    "3x1_tail_merge_loop": Scenario(
        shard_tiles=(1, 1, 1), final_dst=3, state_dst=5, tail_rows=16, rtol=1e-6
    ),
    # Three blocks in one shard are the only way to reach the middle of a fold, where the block is
    # neither the first (so it reads the running total) nor the last (so it writes it back).
    # Four input tiles is all the two state tiles and the mean/M2 pair leave, hence the lopsided split.
    "1_and_3_middle_fold": Scenario(
        shard_tiles=(1, 3), final_dst=4, state_dst=6, rtol=1e-6
    ),
}


def make_stimuli(scenario):
    """Row-major [32, 32 * DEST_TILES]; tile t is columns [32t, 32t + 32)."""
    rows = torch.arange(TILE_DIM, dtype=torch.float32)[:, None]
    columns = torch.arange(TILE_DIM, dtype=torch.float32)
    tiles = []
    for tile in range(DEST_TILES):
        if tile >= scenario.input_tiles:
            tiles.append(torch.zeros(TILE_DIM, TILE_DIM))
            continue
        # Offsets of k/8 around 2^20, where the ulp is exactly 1/8, so the goldens are exact.
        block = 2.0**20 + (rows % 4 + tile * (columns + 1)) / 8
        # Column 0 sits 2^-64 apart between shards, so the merge's squared delta is subnormal.
        # Only weighting that delta before squaring it keeps the correction a normal float.
        block[:, 0] = scenario.shard_of(tile) * 2.0**-64
        tiles.append(block)
    return torch.cat(tiles, dim=1)


def width_shard_golden(scenario, src_A, dims):
    """The packed result as the heavyweight golden models the kernel, untilized to `dims`."""
    op = WelfordsTwoPass(
        mode=TwoPassMode.WIDTH_SHARD,
        shard_tiles=scenario.shard_tiles,
        last_tile_rows=range(scenario.tail_rows),
        final_dst=scenario.final_dst,
        state_dst=scenario.state_dst,
    )
    golden = get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR).run(
        src_A,
        FORMAT.input_format,
        FORMAT.output_format,
        dest_acc=True,
        dest_format=FORMAT.input_format,
        sfpu_model=SfpuModel.Simplified,
    )
    return untilize_block(golden, FORMAT.output_format, dims).to(torch.float64)


def row_slot(golden_tile, tile):
    """(golden, device) of tile rows 0 to 3: a statistic, then three zero rows."""
    return golden_tile[:4].flatten(), tile[:4].flatten()


@pytest.mark.quasar
@pytest.mark.parametrize("scenario_name", SCENARIOS)
def test_sfpu_welfords_width_shard_quasar(scenario_name):
    skip_if_direct_golden_unsupported("the heavyweight two-pass Welford golden")
    scenario = SCENARIOS[scenario_name]
    scenario.validate()
    dims = [TILE_DIM, DEST_TILES * TILE_DIM]

    block = make_stimuli(scenario)
    src_A = tilize_block(
        block.flatten(), dims, stimuli_format=FORMAT.input_format
    ).flatten()

    configuration = TestConfig(
        "sources/quasar/sfpu_welfords_two_pass_quasar_test.cpp",
        FORMAT,
        templates=[
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(DestSync.Full),
            TWO_PASS_STATS(
                two_pass_mode=3,
                two_pass_dual=True,
                two_pass_shard_tiles=scenario.shard_tiles,
                two_pass_partial_last_tile=scenario.tail_rows < TILE_DIM,
                two_pass_start_row=0,
                two_pass_num_rows=scenario.tail_rows,
                two_pass_final_dst=scenario.final_dst,
                two_pass_state_dst=scenario.state_dst,
            ),
        ],
        runtimes=[
            TILE_COUNT(DEST_TILES),
            NUM_FACES(4),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            FORMAT.input_format,
            torch.zeros_like(src_A),
            FORMAT.input_format,
            FORMAT.output_format,
            tile_count_A=DEST_TILES,
            tile_count_B=DEST_TILES,
            tile_count_res=DEST_TILES,
            num_faces=4,
        ),
        unpack_to_dest=True,
        dest_acc=DestAccumulation.Yes,
    )

    res = untilize_block(
        result_tensor(configuration.run().result, FORMAT.output_format),
        FORMAT.output_format,
        dims,
    ).to(torch.float64)

    golden = width_shard_golden(scenario, src_A, dims)
    checks = [
        (name, *row_slot(tile_view(golden, tile), tile_view(res, tile)))
        for name, tile in (("mean", scenario.final_dst), ("m2", scenario.final_dst + 1))
    ]

    failed = []
    for name, golden, device in checks:
        try:
            torch.testing.assert_close(device, golden, rtol=scenario.rtol, atol=0.0)
        except AssertionError as error:
            failed.append(f"{name}: {error}")
    assert not failed, f"width shard {scenario_name}:\n" + "\n".join(failed)
