# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.golden_generators import PackRowsGolden, get_golden_generator
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    format_tile_sizes,
)
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    NUM_BLOCKS,
    NUM_ROWS_TO_PACK,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
    generate_input_dim,
)
from helpers.unpack import unpack_res_tiles
from helpers.utils import passed_test, result_tensor

max_tiles = 4
tile_dim = 32

# The result buffer holds this byte before the kernel runs, so a datum the kernel does not write stays recognizable.
POISON_BYTE = 0xA5


class _PoisonedResultStimuli(StimuliConfig):
    """StimuliConfig that fills the result buffer with POISON_BYTE right after the inputs are written."""

    def write(self, location="0,0"):
        super().write(location)
        self.clear_result_buffer(location, POISON_BYTE)


dimension_combinations = [
    [m, n]
    for m in range(tile_dim, max_tiles * tile_dim + 1, tile_dim)
    for n in range(tile_dim, max_tiles * tile_dim + 1, tile_dim)
    if m * n <= max_tiles * tile_dim * tile_dim
]


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Bfp8_b,
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Int32,
        ],
        same=True,
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    # 51: the Blackhole row pack reads four rows per PACR, so its last PACR takes three.
    num_rows_to_pack=[1, 16, 50, 64]
    + ([51] if get_chip_architecture() == ChipArchitecture.BLACKHOLE else []),
    dimensions=dimension_combinations,
)
def test_pack_rows(
    formats,
    dest_acc,
    num_rows_to_pack,
    dimensions,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    row_num_datums = 16

    try:
        num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
            DestSync.Half,
            dest_acc,
            formats,
            dimensions,
            [32, 32],  # tile_dimensions (pack_rows uses 32x32 tiles)
            BlocksCalculationAlgorithm.Standard,
        )
    except ValueError as e:
        # Skip test cases where tile count is not evenly divisible by block size
        pytest.skip(f"Skipping incompatible dimension: {str(e)}")

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dimensions,
    )

    golden_tensor = None
    if not is_perf:
        generate_golden = get_golden_generator(PackRowsGolden)
        golden_tensor = generate_golden(
            src_A,
            formats.output_format,
            dimensions,
            num_rows_to_pack=num_rows_to_pack,
            tile_count=tile_cnt_A,
        )

    # Calculate expected output size per tile
    output_elements_per_tile = num_rows_to_pack * row_num_datums

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=dict(
            test_name="sources/pack_rows_test.cpp",
            formats=formats,
            templates=[
                generate_input_dim(dimensions, dimensions),
            ],
            runtimes=[
                NUM_BLOCKS(num_blocks),
                NUM_TILES_IN_BLOCK(num_tiles_in_block),
                NUM_ROWS_TO_PACK(num_rows_to_pack),
                TILE_COUNT(tile_cnt_A),
            ],
            variant_stimuli=(StimuliConfig if is_perf else _PoisonedResultStimuli)(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=tile_cnt_A,
            ),
            dest_acc=dest_acc,
            unpack_to_dest=formats.input_format.is_32_bit(),
        ),
    )
    if is_perf:
        return
    res_from_L1 = outcome.result

    res_tensor = result_tensor(res_from_L1, formats.output_format)

    extracted_data = [
        res_tensor[
            i * 1024 : i * 1024 + output_elements_per_tile
        ]  # Each tile has 1024 elements in result tensor
        for i in range(tile_cnt_A)
    ]

    res_tensor_sliced = (
        torch.cat(extracted_data)
        if extracted_data
        else torch.tensor([], dtype=res_tensor.dtype)
    )

    assert len(res_tensor_sliced) == len(golden_tensor)

    assert passed_test(golden_tensor, res_tensor_sliced, formats.output_format)

    # Nothing past the requested rows of a tile slot is written: the rest of every slot still decodes as the poison (a Bfp8_b slot also holds its exponent section, so it is not checked).
    slot_elements = 1024
    poison_tensor = result_tensor(
        unpack_res_tiles(
            bytes([POISON_BYTE])
            * (tile_cnt_A * format_tile_sizes[formats.output_format]),
            formats.output_format,
            tile_cnt_A,
            False,
            4,
            16,
        ),
        formats.output_format,
    )
    for i in range(0 if formats.output_format == DataFormat.Bfp8_b else tile_cnt_A):
        tail = slice(
            i * slot_elements + output_elements_per_tile, (i + 1) * slot_elements
        )
        assert torch.equal(
            res_tensor[tail], poison_tensor[tail]
        ), f"tile {i}: datums past the first {num_rows_to_pack} rows were written"
