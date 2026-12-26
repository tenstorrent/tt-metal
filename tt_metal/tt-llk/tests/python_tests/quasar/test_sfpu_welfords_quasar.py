# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
import torch
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuModel,
    SfpuSpec,
    Welfords,
    WelfordsLayout,
    WelfordsSlot,
    get_golden,
)
from helpers.golden_generators import FACE_DIM, TILE_DIM
from helpers.llk_params import (
    UnpackerEngine,
    format_dict,
)
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig, skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    WELFORDS,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

WELFORDS_FORMATS = [
    InputOutputFormat(fmt, fmt) for fmt in (DataFormat.Float16_b, DataFormat.Float32)
]

# Two output steps of relative slack. The near-zero floor is that slack times the smallest
# statistic a check compares (see floor_atol), so no variance here falls under it.
WELFORDS_RTOL = {
    DataFormat.Float16_b: 2.0**-6,
    DataFormat.Float16: 2.0**-9,
    DataFormat.Float32: 1e-4,
}

# After the row-quad transpose, state lane (r, c) tracks tile column QUAD_COLUMN[r](c).
GROUP_UNITS = 4
LANE_COLUMNS = 8
QUAD_COLUMN = (
    lambda c: 2 * c,
    lambda c: 2 * c + 1,
    lambda c: FACE_DIM + 2 * c,
    lambda c: FACE_DIM + 1 + 2 * c,
)


@dataclass(frozen=True)
class Scenario:
    tile_count: int
    use_lut: bool = True
    partial_last_tile: bool = False
    start_row: int = 0
    num_rows: int = TILE_DIM
    face_layout: bool = False
    final_grouped: bool = False
    final_group_id: int = 0
    final_dst: int = 0
    save_restore: bool = False
    state_grouped: bool = False
    state_group_id: int = 0
    state_dst: int = 0
    save_after_tiles: int = 0
    # Tiles per Dest section (0 = one section); several sections make the state cross handoffs.
    tiles_per_block: int = 0

    @property
    def block(self):
        return self.tiles_per_block or self.tile_count

    def validate(self):
        assert self.tile_count % self.block == 0, "tile_count must be whole blocks"
        assert self.final_dst + 1 < self.block, "finalize tiles must fit in one block"
        assert (
            self.start_row + self.num_rows <= TILE_DIM
        ), "partial row window [start_row, start_row + num_rows) must fit in one tile"
        if self.save_restore:
            assert (
                0 < self.save_after_tiles < self.tile_count
            ), "save point must fall strictly inside the tile stream"
            # The save lands in the current block, so both state tiles must already be consumed.
            assert (
                self.state_dst + 1 < self.save_after_tiles % self.block
            ), "both saved-state tiles must already be folded in the current Dest block"

    def final_tile(self):
        """Result tile holding the finalize mean (the variance is the next one)."""
        return self.tile_count - self.block + self.final_dst

    def state_tile(self):
        """Result tile holding the saved mean (M2 is the next one)."""
        return (self.save_after_tiles // self.block) * self.block + self.state_dst


SCENARIOS = {
    "row_2tiles_nolut": Scenario(tile_count=2, use_lut=False),
    "row_4tiles_lut": Scenario(tile_count=4),
    "partial_s5_n17_lut": Scenario(
        tile_count=2, partial_last_tile=True, start_row=5, num_rows=17
    ),
    "partial_s0_n9_nolut": Scenario(
        tile_count=2, use_lut=False, partial_last_tile=True, start_row=0, num_rows=9
    ),
    "partial_s18_n11_lut": Scenario(
        tile_count=2, partial_last_tile=True, start_row=18, num_rows=11
    ),
    "face_2tiles_lut": Scenario(tile_count=2, face_layout=True),
    "roundtrip_ungrouped_face": Scenario(
        tile_count=4,
        face_layout=True,
        final_dst=2,
        save_restore=True,
        save_after_tiles=2,
    ),
    "roundtrip_g1_face_g3": Scenario(
        tile_count=4,
        face_layout=True,
        final_grouped=True,
        final_group_id=3,
        final_dst=2,
        save_restore=True,
        state_grouped=True,
        state_group_id=1,
        save_after_tiles=2,
    ),
    "roundtrip_g5_row_partial_nolut": Scenario(
        tile_count=4,
        use_lut=False,
        partial_last_tile=True,
        start_row=3,
        num_rows=26,
        final_dst=2,
        save_restore=True,
        state_grouped=True,
        state_group_id=5,
        save_after_tiles=2,
    ),
    # 3x a 32-bit half-sync section.
    "blocked_3x4_row_nolut": Scenario(tile_count=12, use_lut=False, tiles_per_block=4),
    # Save/restore mid-stream at a non-zero state_dst, with a 384-entry LUT.
    "blocked_3x4_dst1_g2_face_g3_partial_lut": Scenario(
        tile_count=12,
        tiles_per_block=4,
        partial_last_tile=True,
        start_row=7,
        num_rows=20,
        face_layout=True,
        final_grouped=True,
        final_group_id=3,
        final_dst=2,
        save_restore=True,
        state_grouped=True,
        state_group_id=2,
        state_dst=1,
        save_after_tiles=7,
    ),
}


def make_stimuli(tile_count, torch_format):
    """Row-major [32, 32 * tile_count]; per-column offset and spread expose lane or row mix-ups."""
    torch.manual_seed(0)
    column = torch.arange(TILE_DIM, dtype=torch.float32)
    offset = (column - 15.5) * 0.25
    spread = 0.5 + column / TILE_DIM
    noise = torch.empty(TILE_DIM, tile_count * TILE_DIM).uniform_(-1.0, 1.0)
    block = offset.repeat(tile_count) + spread.repeat(tile_count) * noise
    return block.to(torch_format)


def tile_view(block, tile):
    return block[:, tile * TILE_DIM : (tile + 1) * TILE_DIM]


def face_slot_positions(group_id):
    """(tile_row, tile_col, stat_column) for every lane a Face-layout store writes."""
    positions = []
    for r in range(GROUP_UNITS):
        unit = GROUP_UNITS * group_id + r
        face, face_row = divmod(unit, FACE_DIM)
        tile_row = (face // 2) * FACE_DIM + face_row
        for c in range(LANE_COLUMNS):
            tile_col = (face % 2) * FACE_DIM + 2 * c
            positions.append((tile_row, tile_col, QUAD_COLUMN[r](c)))
    return positions


def face_slot(golden_tile, tile, group_id):
    """(golden, device) lanes of a Face-layout slot."""
    positions = face_slot_positions(group_id)
    device = torch.stack([tile[r, c] for r, c, _ in positions])
    golden = torch.stack([golden_tile[r, c] for r, c, _ in positions])
    return golden, device


def floor_atol(golden, rtol):
    """Near-zero floor: rtol times the smallest non-zero statistic in the check."""
    magnitude = golden.abs()
    magnitude = magnitude[magnitude > 0]
    return rtol * magnitude.min().item() if magnitude.numel() else 0.0


def row_slot(golden_tile, tile):
    """(golden, device) of a Row-layout slot: tile rows 0-3, the statistic in row 0."""
    return golden_tile[:4].flatten(), tile[:4].flatten()


def welfords_golden(scenario, src_A, formats, dims):
    """The packed result as the heavyweight golden models the kernel, untilized to `dims`.
    Dest holds the input format, the one width unpack-to-dest allows. The recurrence runs row
    by row, so the Simplified model, which agrees with Granular bit for bit, saves most of the
    golden's time."""
    end_row = scenario.start_row + scenario.num_rows
    op = Welfords(
        tiles_per_block=scenario.tiles_per_block,
        last_tile_rows=(
            range(scenario.start_row, end_row)
            if scenario.partial_last_tile
            else range(TILE_DIM)
        ),
        layout=WelfordsLayout.FACE if scenario.face_layout else WelfordsLayout.ROW,
        final=WelfordsSlot(
            scenario.final_dst,
            scenario.final_group_id if scenario.final_grouped else 0,
        ),
        save_after_tiles=(scenario.save_after_tiles if scenario.save_restore else None),
        state=WelfordsSlot(
            scenario.state_dst,
            scenario.state_group_id if scenario.state_grouped else 0,
        ),
    )
    golden = get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR).run(
        src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=formats.input_format.is_32_bit(),
        dest_format=formats.input_format,
        sfpu_model=SfpuModel.Simplified,
    )
    return untilize_block(golden, formats.output_format, dims).to(torch.float64)


@pytest.mark.quasar
@pytest.mark.parametrize("formats", WELFORDS_FORMATS, ids=lambda f: f.input_format.name)
@pytest.mark.parametrize("scenario_name", list(SCENARIOS))
def test_sfpu_welfords_quasar(formats, scenario_name):
    """Welford running per-column mean / population variance over a stream of Dest tiles."""
    scenario = SCENARIOS[scenario_name]
    scenario.validate()
    dest_acc = dest_acc_for(formats.input_format)
    torch_format = format_dict[formats.input_format]
    tile_count = scenario.tile_count
    dims = [TILE_DIM, tile_count * TILE_DIM]

    block = make_stimuli(tile_count, torch_format)

    src_A = tilize_block(
        block.flatten(), dims, stimuli_format=formats.input_format
    ).flatten()
    src_B = torch.zeros_like(src_A)

    reciprocal_size = tile_count * TILE_DIM if scenario.use_lut else 0
    configuration = TestConfig(
        "sources/quasar/sfpu_welfords_quasar_test.cpp",
        formats,
        templates=[
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(),
            WELFORDS(
                reciprocal_size=reciprocal_size,
                partial_last_tile=scenario.partial_last_tile,
                welfords_start_row=scenario.start_row,
                welfords_num_rows=scenario.num_rows,
                face_layout=scenario.face_layout,
                final_grouped=scenario.final_grouped,
                final_group_id=scenario.final_group_id,
                final_dst=scenario.final_dst,
                save_restore=scenario.save_restore,
                state_grouped=scenario.state_grouped,
                state_group_id=scenario.state_group_id,
                state_dst=scenario.state_dst,
                save_after_tiles=scenario.save_after_tiles,
                tiles_per_block=scenario.tiles_per_block,
            ),
        ],
        runtimes=[
            TILE_COUNT(tile_count),
            NUM_FACES(4),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count,
            tile_count_res=tile_count,
            num_faces=4,
        ),
        unpack_to_dest=True,
        dest_acc=dest_acc,
    )

    skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    res_from_L1 = configuration.run().result
    res = untilize_block(
        result_tensor(res_from_L1, formats.output_format),
        formats.output_format,
        dims,
    ).to(torch.float64)

    golden = welfords_golden(scenario, src_A, formats, dims)

    checks = []
    final = scenario.final_tile()

    def golden_tile(tile):
        return tile_view(golden, tile)

    final_mean_tile = tile_view(res, scenario.final_tile())
    final_var_tile = tile_view(res, scenario.final_tile() + 1)
    if scenario.face_layout:
        group = scenario.final_group_id if scenario.final_grouped else 0
        checks.append(("mean", *face_slot(golden_tile(final), final_mean_tile, group)))
        checks.append(
            ("var", *face_slot(golden_tile(final + 1), final_var_tile, group))
        )
    else:
        checks.append(("mean", *row_slot(golden_tile(final), final_mean_tile)))
        checks.append(("var", *row_slot(golden_tile(final + 1), final_var_tile)))

    if scenario.save_restore:
        group = scenario.state_group_id if scenario.state_grouped else 0
        saved_mean_tile = tile_view(res, scenario.state_tile())
        saved_m2_tile = tile_view(res, scenario.state_tile() + 1)
        state = scenario.state_tile()
        checks.append(
            ("saved_mean", *face_slot(golden_tile(state), saved_mean_tile, group))
        )
        checks.append(
            ("saved_m2", *face_slot(golden_tile(state + 1), saved_m2_tile, group))
        )

    rtol = WELFORDS_RTOL[formats.output_format]
    failed = []
    for name, golden_lanes, device_lanes in checks:
        atol = floor_atol(golden_lanes, rtol)
        if not passed_test(
            golden_lanes.to(torch.float32),
            device_lanes.to(torch.float32),
            DataFormat.Float32,
            custom_atol=atol,
            custom_rtol=rtol,
        ):
            failed.append(name)
    assert not failed, f"Welford {scenario_name}: {failed} mismatch against golden"
