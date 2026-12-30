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
    TwoPassFinalize,
    TwoPassMode,
    WelfordsTwoPass,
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
    TWO_PASS_STATS,
    UNPACKER_ENGINE_SEL,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor
from helpers.welfords_two_pass import tile_view

FORMATS = [
    InputOutputFormat(fmt, fmt) for fmt in (DataFormat.Float16_b, DataFormat.Float32)
]

# Two output steps of relative slack. The near-zero floor is that slack times the smallest
# statistic a check compares (see floor_atol), so no variance here falls under it.
RTOL = {
    DataFormat.Float16_b: 2.0**-6,
    DataFormat.Float16: 2.0**-9,
    DataFormat.Float32: 1e-4,
}
# Large-mean data: a purely relative check that only the anchored (shifted) sums pass.
LARGE_MEAN_RTOL = 2e-4

STREAM, COMBINE, SWITCH = 0, 1, 2
ROW, RAW, SPLIT, COMBINED, ROW_VAR_ONLY = 0, 1, 2, 3, 4

# A raw group slot is four Dest rows of eight lanes each.
GROUP_UNITS = 4
LANE_COLUMNS = 8


@dataclass(frozen=True)
class Scenario:
    tile_count: int
    mode: int = STREAM
    dual: bool = True
    finalize: int = ROW
    retain_anchor: bool = False
    average_variance: bool = True
    group_a: int = 0
    group_b: int = 0
    final_dst: int = 0
    state_dst: int = 0
    # STREAM: tiles per Dest section (0 = one section); COMBINE/SWITCH: tiles per statistics block.
    tiles_per_block: int = 0
    block_tiles: int = 1
    partial_last_tile: bool = False
    start_row: int = 0
    num_rows: int = TILE_DIM
    # Columns near 1000 with a spread of 0.005-0.015, so an unshifted sum loses the variance.
    large_mean: bool = False

    @property
    def block(self):
        if self.mode == STREAM:
            return self.tiles_per_block or self.tile_count
        return self.tile_count

    def validate(self):
        assert (
            self.tile_count % self.block == 0
        ), "tile_count must be whole Dest sections"
        footprint = 3 if self.finalize == COMBINED else 2
        assert (
            self.final_dst + footprint <= self.block
        ), "finaliser tiles must fit in one Dest section"
        assert (
            self.start_row + self.num_rows <= TILE_DIM
        ), "partial row window [start_row, start_row + num_rows) must fit in one tile"
        if self.retain_anchor:
            assert self.dual, "anchor retention needs the dual accumulator"
        if self.mode != STREAM:
            assert (
                self.tile_count % self.block_tiles == 0
            ), "tile_count must be whole blocks"
            # The state tiles are written after block 0 is done with them.
            assert self.state_dst + 1 < self.block_tiles or self.mode == COMBINE
        if self.mode == SWITCH:
            assert not self.dual, "group switching is single-accumulator only"
            assert self.tile_count == 2 * self.block_tiles

    def final_tile(self):
        """Result tile of the finaliser's first output."""
        return self.tile_count - self.block + self.final_dst


SCENARIOS = {
    "stream_row_single_2t": Scenario(tile_count=2, dual=False),
    # Three Dest sections per pass, so the state crosses two section handoffs in each pass.
    "stream_row_dual_3x4_partial": Scenario(
        tile_count=12,
        tiles_per_block=4,
        partial_last_tile=True,
        start_row=7,
        num_rows=20,
    ),
    # Float32 only: the anchor keeps the variance to ~6e-5 relative here, against ~3e-2 without it.
    "stream_row_dual_large_mean_3x4_partial": Scenario(
        tile_count=12,
        tiles_per_block=4,
        partial_last_tile=True,
        start_row=7,
        num_rows=20,
        large_mean=True,
    ),
    "stream_row_single_large_mean_2t": Scenario(
        tile_count=2, dual=False, large_mean=True
    ),
    "stream_var_only_dual_2t": Scenario(tile_count=2, finalize=ROW_VAR_ONLY),
    "stream_raw_g5_dual_2x2_partial": Scenario(
        tile_count=4,
        tiles_per_block=2,
        finalize=RAW,
        group_a=5,
        partial_last_tile=True,
        start_row=0,
        num_rows=9,
    ),
    "stream_raw_g3_single_2t": Scenario(
        tile_count=2, dual=False, finalize=RAW, group_a=3
    ),
    "stream_split_anchor_roundtrip_2x2": Scenario(
        tile_count=4, tiles_per_block=2, finalize=SPLIT, retain_anchor=True
    ),
    "stream_combined_avg_g2_dual_3t": Scenario(
        tile_count=3, finalize=COMBINED, group_a=2
    ),
    "stream_combined_sum_g7_single_partial_4t": Scenario(
        tile_count=4,
        dual=False,
        finalize=COMBINED,
        average_variance=False,
        group_a=7,
        final_dst=1,
        partial_last_tile=True,
        start_row=3,
        num_rows=26,
    ),
    "combine_2x2_dual": Scenario(
        tile_count=4, mode=COMBINE, block_tiles=2, final_dst=2
    ),
    "combine_2x2_single_partial": Scenario(
        tile_count=4,
        mode=COMBINE,
        dual=False,
        block_tiles=2,
        final_dst=2,
        partial_last_tile=True,
        start_row=5,
        num_rows=17,
    ),
    "switch_groups_1_6_single": Scenario(
        tile_count=4, mode=SWITCH, dual=False, block_tiles=2, group_a=1, group_b=6
    ),
}


def make_stimuli(tile_count, torch_format, large_mean=False):
    """Row-major [32, 32 * tile_count]; per-column offset and spread expose lane or row mix-ups."""
    torch.manual_seed(0)
    column = torch.arange(TILE_DIM, dtype=torch.float32)
    offset = (column - 15.5) * 0.25
    spread = 0.5 + column / TILE_DIM
    if large_mean:
        offset = offset + 1000.0
        spread = 0.005 + 0.01 * column / (TILE_DIM - 1)
    noise = torch.empty(TILE_DIM, tile_count * TILE_DIM).uniform_(-1.0, 1.0)
    block = offset.repeat(tile_count) + spread.repeat(tile_count) * noise
    return block.to(torch_format)


def selected_rows(block, scenario, tiles):
    """The rows of `tiles` the kernel folds, in order, as float64."""
    rows = []
    for t in tiles:
        view = tile_view(block, t).to(torch.float64)
        if scenario.partial_last_tile and t == scenario.tile_count - 1:
            view = view[scenario.start_row : scenario.start_row + scenario.num_rows]
        rows.append(view)
    return torch.cat(rows)


def two_pass_golden(scenario, src_A, formats, dims):
    """The packed result as the heavyweight golden models the kernel, untilized to `dims`.
    Dest holds the input format, the one width unpack-to-dest allows."""
    op = WelfordsTwoPass(
        mode=TwoPassMode(scenario.mode),
        finalize=TwoPassFinalize(scenario.finalize),
        tiles_per_block=scenario.tiles_per_block,
        stats_block_tiles=scenario.block_tiles,
        last_tile_rows=(
            range(scenario.start_row, scenario.start_row + scenario.num_rows)
            if scenario.partial_last_tile
            else range(TILE_DIM)
        ),
        final_dst=scenario.final_dst,
        state_dst=scenario.state_dst,
        group_a=scenario.group_a,
        group_b=scenario.group_b,
        average_variance=scenario.average_variance,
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


def slot_positions(group_id, rows=range(GROUP_UNITS), parities=(0,)):
    """(tile_row, tile_col) of the lanes of a raw group slot."""
    positions = []
    for r in rows:
        unit = GROUP_UNITS * group_id + r
        face, face_row = divmod(unit, FACE_DIM)
        tile_row = (face // 2) * FACE_DIM + face_row
        for c in range(LANE_COLUMNS):
            for parity in parities:
                positions.append((tile_row, (face % 2) * FACE_DIM + 2 * c + parity))
    return positions


def lanes(golden_tile, tile, positions):
    """(golden, device) at `positions`."""
    return (
        torch.stack([golden_tile[r, c] for r, c in positions]),
        torch.stack([tile[r, c] for r, c in positions]),
    )


def raw_slot(golden_tile, tile, group_id):
    """(golden, device) lanes of a per-column statistic in a raw group slot."""
    return lanes(golden_tile, tile, slot_positions(group_id))


def scalar_slot(golden_tile, tile, group_id, rows):
    """(golden, device) lanes of a broadcast scalar in a raw group slot, both column parities."""
    return lanes(
        golden_tile, tile, slot_positions(group_id, rows=rows, parities=(0, 1))
    )


def floor_atol(golden, rtol, scale=None):
    """Near-zero floor: rtol times the smallest non-zero statistic in the check, or times scale."""
    if scale is not None:
        return rtol * scale
    magnitude = golden.abs()
    magnitude = magnitude[magnitude > 0]
    return rtol * magnitude.min().item() if magnitude.numel() else 0.0


def row_slot(golden_tile, tile, row=0):
    """(golden, device) of tile rows `row` to `row + 3`: a statistic, then three zero rows."""
    return golden_tile[row : row + 4].flatten(), tile[row : row + 4].flatten()


VARIANTS = [
    pytest.param(formats, name, id=f"{name}-{formats.input_format.name}")
    for name, scenario in SCENARIOS.items()
    for formats in FORMATS
    if not scenario.large_mean or formats.input_format == DataFormat.Float32
]


@pytest.mark.quasar
@pytest.mark.parametrize("formats, scenario_name", VARIANTS)
def test_sfpu_welfords_two_pass_quasar(formats, scenario_name):
    """Shifted two-pass per-column mean / population variance (the _two_pass_* helpers)."""
    scenario = SCENARIOS[scenario_name]
    scenario.validate()
    dest_acc = dest_acc_for(formats.input_format)
    torch_format = format_dict[formats.input_format]
    tile_count = scenario.tile_count
    dims = [TILE_DIM, tile_count * TILE_DIM]

    block = make_stimuli(tile_count, torch_format, scenario.large_mean)
    src_A = tilize_block(
        block.flatten(), dims, stimuli_format=formats.input_format
    ).flatten()
    src_B = torch.zeros_like(src_A)

    configuration = TestConfig(
        "sources/quasar/sfpu_welfords_two_pass_quasar_test.cpp",
        formats,
        templates=[
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(),
            TWO_PASS_STATS(
                two_pass_mode=scenario.mode,
                two_pass_dual=scenario.dual,
                two_pass_finalize=scenario.finalize,
                two_pass_retain_anchor=scenario.retain_anchor,
                two_pass_average_variance=scenario.average_variance,
                two_pass_group_a=scenario.group_a,
                two_pass_group_b=scenario.group_b,
                two_pass_final_dst=scenario.final_dst,
                two_pass_state_dst=scenario.state_dst,
                two_pass_tiles_per_block=scenario.tiles_per_block,
                two_pass_block_tiles=scenario.block_tiles,
                two_pass_partial_last_tile=scenario.partial_last_tile,
                two_pass_start_row=scenario.start_row,
                two_pass_num_rows=scenario.num_rows,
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
    golden = two_pass_golden(scenario, src_A, formats, dims)

    def tiles(tile):
        return tile_view(golden, tile), tile_view(res, tile)

    checks = []
    if scenario.mode == STREAM:
        first = tiles(scenario.final_tile())
        second = tiles(scenario.final_tile() + 1)
        if scenario.finalize == ROW:
            checks.append(("mean", *row_slot(*first)))
            checks.append(("var", *row_slot(*second)))
        elif scenario.finalize == ROW_VAR_ONLY:
            checks.append(
                ("mean_tile_untouched", first[0].flatten(), first[1].flatten())
            )
            checks.append(("var", *row_slot(*second)))
        elif scenario.finalize == RAW:
            checks.append(("mean", *raw_slot(*first, scenario.group_a)))
            checks.append(("var", *raw_slot(*second, scenario.group_a)))
        elif scenario.finalize == SPLIT:
            checks.append(("anchor", *row_slot(*first)))
            checks.append(("anchor_minus_mean", *row_slot(*first, FACE_DIM)))
            checks.append(("var", *row_slot(*second)))
        else:
            group = scenario.group_a
            # The total mean cancels column means of up to ~4 that went through Dest centred on
            # one lane, so its error scales with them, not with the near-zero result.
            column_means = selected_rows(block, scenario, range(tile_count)).mean(dim=0)
            checks.append(
                (
                    "mean",
                    *scalar_slot(*first, group, range(GROUP_UNITS)),
                    column_means.abs().mean().item(),
                )
            )
            checks.append(("var", *scalar_slot(*second, group, range(1))))
    elif scenario.mode == COMBINE:
        checks.append(("mean", *row_slot(*tiles(scenario.final_dst))))
        checks.append(("var", *row_slot(*tiles(scenario.final_dst + 1))))
        checks.append(("state_mean", *raw_slot(*tiles(scenario.state_dst), 0)))
        checks.append(("state_m2", *raw_slot(*tiles(scenario.state_dst + 1), 0)))
    else:
        state = tiles(scenario.state_dst)
        state_2 = tiles(scenario.state_dst + 1)
        checks.append(("mean_a", *raw_slot(*state, scenario.group_a)))
        checks.append(("var_a", *raw_slot(*state_2, scenario.group_a)))
        checks.append(("mean_b", *raw_slot(*state, scenario.group_b)))
        checks.append(("m2_b", *raw_slot(*state_2, scenario.group_b)))

    rtol = LARGE_MEAN_RTOL if scenario.large_mean else RTOL[formats.output_format]
    failed = []
    for name, golden_lanes, device_lanes, *scale in checks:
        atol = 0.0 if scenario.large_mean else floor_atol(golden_lanes, rtol, *scale)
        if not passed_test(
            golden_lanes.to(torch.float32),
            device_lanes.to(torch.float32),
            DataFormat.Float32,
            custom_atol=atol,
            custom_rtol=rtol,
        ):
            failed.append(name)
    assert not failed, f"two-pass {scenario_name}: {failed} mismatch against golden"
