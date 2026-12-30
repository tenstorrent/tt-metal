# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
TopK SFPU Test for Quasar Architecture

Tests the hardware TopK operation using iterative bitonic merge algorithm
on the Quasar simulator. Validates extraction of top K values from input
tensors across multiple rows, verifying both sorted values and corresponding
index tracking.

This is a Quasar-specific wrapper around the shared topk test infrastructure.
It uses the shared C++ test source (sources/topk_test.cpp) which already has
ARCH_BLACKHOLE / else branches for Quasar support.

Input Layout:
- First half of columns: Value tiles to search for top K elements
- Second half of columns: Index tiles (integer format) tracking original positions

Algorithm:
- Processes each row independently through TOPK_NUM_ITERATIONS of pairwise merges
- First iteration transposes to column-major and performs local sort
- Subsequent iterations merge sorted pairs, halving tile count each time
- Final output contains K values and K indices per row in specified sort order
"""

import sys

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    TOPK_INDEX_FORMAT,
    FoldLayout,
    SfpuModel,
    TopKDest,
    TopKSpec,
    TopKStage,
    get_golden,
)
from helpers.llk_params import DestAccumulation, TopKSortDirection
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import PerfRunType, create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig, skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_SYNC,
    INPUT_DIMENSIONS,
    LOOP_FACTOR,
    TILE_COUNT,
    TOPK,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    MAX_FACE_R_DIM,
    MAX_TILE_ELEMENTS,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import _RECORD_TEST_ORDER, format_dict, passed_test, result_tensor
from test_topk import _adversarial_value_bits

NUM_STAGES = 2  # Values and Indices stage
ELEMENTS_PER_TILE = MAX_TILE_ELEMENTS
TILE_DIMENSIONS = (DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM)


def _transpose_tiles(tensor: torch.Tensor) -> torch.Tensor:
    """Transpose every 32x32 tile of a tilized tensor, in place in the tile order: swap
    faces 1 and 2 and transpose within each face. A permutation, so bits survive."""
    faces = tensor.reshape(-1, 2, 2, MAX_FACE_R_DIM, FACE_C_DIM)
    return faces.transpose(1, 2).transpose(-1, -2).reshape(tensor.shape)


def topk_golden(src_A, formats, K, sort_direction, input_dimensions):
    """The heavyweight golden laid out as the result is checked: per row of tiles, a tile of
    the K values then a tile of their indices, as uint16 bits in the output's dtype, tilized
    and no longer transposed."""
    num_rows, num_cols = input_dimensions
    half = num_cols // NUM_STAGES
    torch_format = format_dict[formats.output_format]
    values = src_A.reshape(num_rows, num_cols)[:, :half].flatten()
    indices = torch.arange(half, dtype=torch.int32).repeat(num_rows)
    operands = [
        tilize_block(values, [num_rows, half], formats.input_format).flatten(),
        tilize_block(indices, [num_rows, half], TOPK_INDEX_FORMAT).flatten(),
    ]
    stages = {}
    for stage, out_format in (
        (TopKStage.VALUES, formats.output_format),
        (TopKStage.INDICES, TOPK_INDEX_FORMAT),
    ):
        stages[stage] = get_golden(TopKSpec(K, sort_direction, stage), QUASAR).run(
            operands,
            [formats.input_format, TOPK_INDEX_FORMAT],
            out_format,
            layout=FoldLayout(half // DEFAULT_TILE_C_DIM),
            sfpu_model=SfpuModel.Simplified,
        )
    value_tiles = (
        stages[TopKStage.VALUES].to(torch_format).reshape(-1, ELEMENTS_PER_TILE)
    )
    index_tiles = (
        stages[TopKStage.INDICES]
        .to(torch.int32)
        .to(torch.uint16)
        .view(torch_format)
        .reshape(-1, ELEMENTS_PER_TILE)
    )
    golden = torch.stack([value_tiles, index_tiles], dim=1).flatten()
    return _transpose_tiles(golden)


def transform_result_tensor_to_right_form(
    res_tensor, formats, K=32, input_dimensions=[32, 64]
):
    # Cut the result tensor to the actual expected golden size. Ignore the rest.
    num_rows_tensor, num_cols_tensor = (
        input_dimensions[0],
        K * NUM_STAGES,
    )  # K values + K indices

    res_tensor = res_tensor[0 : num_rows_tensor * num_cols_tensor]

    num_tiles_in_input = (num_rows_tensor * num_cols_tensor) // ELEMENTS_PER_TILE

    if num_tiles_in_input < NUM_STAGES:
        raise ValueError(
            f"Expected at least 1 tile for values and 1 tile for indices (total 2 tiles), but got {num_tiles_in_input} tiles."
        )

    # We need to transpose the result to return it to the original row-wise order.
    return _transpose_tiles(res_tensor)


def prepare_input_tensor_for_topk(src_A, formats, input_dimensions=[32, 128]):
    num_rows_tensor, num_cols_tensor = input_dimensions
    num_tiles_in_input = (num_rows_tensor * num_cols_tensor) // ELEMENTS_PER_TILE

    if num_tiles_in_input < NUM_STAGES * 2:
        raise ValueError(
            f"Expected at least 2 tiles for values and 2 tiles for indices (total 4 tiles), but got {num_tiles_in_input} tiles."
        )

    # Clone to avoid modifying the original tensor.
    src_A = src_A.clone()

    # These will be used as indices for the topk operation, and we want them to be in a known order for easier validation.
    # Create indices as uint16 and preserve bit representation when assigning to float tensor.
    for row in range(num_rows_tensor):
        indices_start_idx = row * num_cols_tensor + num_cols_tensor // NUM_STAGES
        indices_end_idx = indices_start_idx + num_cols_tensor // NUM_STAGES

        uint16_indices = torch.arange(
            0, num_cols_tensor // NUM_STAGES, dtype=torch.int16
        ).to(torch.uint16)

        src_A[indices_start_idx:indices_end_idx] = uint16_indices.view(src_A.dtype)

    return tilize_block(src_A, input_dimensions, formats.input_format).flatten()


def make_unique_value_input(src_A, input_dimensions=[32, 128]):
    src_A = src_A.clone()
    num_rows_tensor, num_cols_tensor = input_dimensions
    values_per_row = num_cols_tensor // NUM_STAGES

    unique_values = torch.arange(values_per_row, dtype=torch.float32).to(src_A.dtype)
    for row in range(num_rows_tensor):
        values_start_idx = row * num_cols_tensor
        values_end_idx = values_start_idx + values_per_row
        src_A[values_start_idx:values_end_idx] = unique_values

    return src_A


def validate_topk_indices(
    res_tensor,
    golden_tensor,
    original_input_tensor,
    formats,
    input_dimensions=[32, 128],
    K=32,
    stable_sort=False,
    atol=0.01,
):
    num_rows_tensor, num_cols_tensor = (
        input_dimensions[0],
        K * NUM_STAGES,
    )  # K values + K indices
    num_tiles_in_input = (num_rows_tensor * num_cols_tensor) // ELEMENTS_PER_TILE

    if num_tiles_in_input < NUM_STAGES:
        raise ValueError(
            f"Expected at least 1 tile for values and 1 tile for indices (total 2 tiles), but got {num_tiles_in_input} tiles."
        )

    # Untilize both result and golden tensors to get them back to the original layout for easier comparison.
    res_tensor_untilized = untilize_block(
        res_tensor, formats.output_format, [num_rows_tensor, num_cols_tensor]
    ).flatten()
    golden_tensor_untilized = untilize_block(
        golden_tensor, formats.output_format, [num_rows_tensor, num_cols_tensor]
    ).flatten()
    original_input_tensor_untilized = untilize_block(
        original_input_tensor, formats.input_format, input_dimensions
    ).flatten()

    values_offset = 0
    indices_offset = num_cols_tensor // 2  # Indices stored in second half of row.

    for row_idx in range(input_dimensions[0]):
        for datum in range(K):  # Check top K values/indices for each row.
            result_and_golden_value_idx = (
                row_idx * num_cols_tensor + values_offset + datum
            )
            result_and_golden_index_idx = (
                row_idx * num_cols_tensor + indices_offset + datum
            )

            # Values: interpret as float
            result_value = res_tensor_untilized[result_and_golden_value_idx].item()
            golden_value = golden_tensor_untilized[result_and_golden_value_idx].item()

            # Indices: reinterpret float bits as uint16 as that's how we encoded them in the input tensor.
            result_index = (
                res_tensor_untilized[
                    result_and_golden_index_idx : result_and_golden_index_idx + 1
                ]
                .view(torch.uint16)
                .item()
            )
            golden_index = (
                golden_tensor_untilized[
                    result_and_golden_index_idx : result_and_golden_index_idx + 1
                ]
                .view(torch.uint16)
                .item()
            )

            original_input_value_idx = row_idx * input_dimensions[1] + result_index
            original_input_value = original_input_tensor_untilized[
                original_input_value_idx
            ].item()

            # Check if the result index actually points to the same value in the result tensor as in the input tensor.
            if result_value != original_input_value:
                print(
                    f"Index-value mismatch at row {row_idx}, datum {datum}:",
                    file=sys.stderr,
                )
                print(
                    f"  Result value: {result_value} with index {result_index} does not match original input value: {original_input_value} at the same index.",
                    file=sys.stderr,
                )
                return False

            if result_index != golden_index:
                if (
                    torch.isclose(
                        torch.tensor(result_value),
                        torch.tensor(golden_value),
                        atol=atol,
                    )
                    and stable_sort is False
                ):
                    # When doing topk with unstable sort, we can encounter cases where the values are extremely close/same.
                    # In those cases golden has its own way of deciding which index to pick first, and hardware might pick a different one.
                    # What we get in the end is that the same values are in the topk, but maybe in a different order, which means different indices.
                    # This is not an issue, just the difference between golden and hardware when handling ties in values.
                    continue
                else:
                    print(f"Mismatch at row {row_idx}, datum {datum}:", file=sys.stderr)
                    print(
                        f"  Result value: {result_value}, Result index: {result_index}",
                        file=sys.stderr,
                    )
                    print(
                        f"  Golden value: {golden_value}, Golden index: {golden_index}",
                        file=sys.stderr,
                    )
                    return False
    return True


def get_value_tiles_from_topk_tensor(
    tensor: torch.Tensor, K: int = 32, input_dimensions=[32, 128]
):
    # Get the value tiles from the topk result tensor. This is useful for validating the topk values separately from the indices,
    # since indices can differ in tie cases but values should still match.
    num_rows, num_cols = input_dimensions[0], K * NUM_STAGES  # K values + K indices
    num_tile_rows = num_rows // TILE_DIMENSIONS[0]
    num_tile_cols = num_cols // TILE_DIMENSIONS[1]
    num_value_tiles_per_row = (
        K // TILE_DIMENSIONS[1]
    )  # Number of tiles that contain the top K values in each row.

    tiles = []

    for tile_row in range(num_tile_rows):
        for tile_col in range(num_value_tiles_per_row):
            # In tilized format, tiles are stored in row-major order
            tile_index = tile_row * num_tile_cols + tile_col
            start_idx = tile_index * ELEMENTS_PER_TILE
            end_idx = start_idx + ELEMENTS_PER_TILE
            tiles.append(tensor[start_idx:end_idx])

    return torch.cat(tiles)


def run_topk_quasar_case(
    formats: InputOutputFormat,
    input_dimensions: list,
    K: int,
    sort_direction: TopKSortDirection,
    stable_sort: bool,
    unique_values: bool = False,
    value_range: tuple = (0.0, 1.0),
    split_phase: int = 0,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor: int = 1,
    is_perf: bool = False,
    perf_report=None,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    sfpu_false_spec = StimuliSpec.uniform(low=value_range[0], high=value_range[1])
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    if unique_values:
        src_A = make_unique_value_input(src_A, input_dimensions)

    skip_if_direct_golden_unsupported("the heavyweight top-k golden")
    golden_tensor = topk_golden(src_A, formats, K, sort_direction, input_dimensions)

    src_A = prepare_input_tensor_for_topk(src_A, formats, input_dimensions)

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=dict(
            test_name="sources/quasar/sfpu_topk_quasar_test.cpp",
            formats=formats,
            templates=[
                LOOP_FACTOR(loop_factor),
                DEST_SYNC(),
                TOPK(
                    topk_k=K,
                    topk_matrix_width=input_dimensions[1],
                    topk_sort_direction=sort_direction,
                    topk_stable_sort=stable_sort,
                    topk_split_phase=split_phase,
                ),
            ],
            runtimes=[
                INPUT_DIMENSIONS(input_dimensions[0] // 32, input_dimensions[1] // 32),
                TILE_COUNT(tile_cnt_A),
            ],
            variant_stimuli=StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=tile_cnt_A,
            ),
            dest_acc=DestAccumulation.No,
            unpack_to_dest=False,
        ),
    )

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format)

    res_tensor = transform_result_tensor_to_right_form(
        res_tensor, formats, K, input_dimensions
    )

    assert len(res_tensor) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    if input_dimensions[1] == 128 and not _RECORD_TEST_ORDER:
        assert validate_topk_indices(
            res_tensor, golden_tensor, src_A, formats, input_dimensions, K, stable_sort
        )

    res_values = get_value_tiles_from_topk_tensor(res_tensor, K, input_dimensions)
    golden_values = get_value_tiles_from_topk_tensor(golden_tensor, K, input_dimensions)

    assert passed_test(
        golden_values, res_values, formats.output_format, print_errors=True
    )


# The sweep axes, shared with perf_topk_quasar.py so a change here cannot silently leave perf
# behind. perf narrows them explicitly rather than re-typing its own copies.
TOPK_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
    ]
)
TOPK_INPUT_DIMENSIONS = [
    [32, 128],
    [64, 128],
    [256, 128],
    [32, 256],
    [32, 512],
    [32, 1024],
]
TOPK_K = [32]
TOPK_SORT_DIRECTIONS = [TopKSortDirection.Descending, TopKSortDirection.Ascending]
TOPK_STABLE_SORT = [False, True]

# Run the local sort as two calls split at this phase, instead of one call over phases 0..LOGK-1.
# K is 32 everywhere above, so a single call always asks for phases 0..4 and the LLK always takes
# its one fused phase 0..3 body. Splitting is what reaches the other bodies ckernel_sfpu_topk.h
# instantiates: the partial ranges 0..0, 0..1 and 0..2, which the DeepSeek grouped gate drives in
# production by passing log_topk_groups as the end phase, and the resumed single-phase bodies 1, 2
# and 3, which topk_local_sort's i_start_phase argument allows but no in-tree caller passes today.
# 1, 2 and 3 cover all six between them. Not an axis of the sweep above: the split must not change
# the result, so each case is checked against the same golden an unsplit run produces.
TOPK_SPLIT_PHASES = [1, 2, 3]


@pytest.mark.quasar
@parametrize(
    formats=TOPK_FORMATS,
    input_dimensions=TOPK_INPUT_DIMENSIONS,
    K=TOPK_K,
    sort_direction=TOPK_SORT_DIRECTIONS,
    stable_sort=TOPK_STABLE_SORT,
)
def test_topk_quasar(
    formats: InputOutputFormat,
    input_dimensions: list,
    K: int,
    sort_direction: TopKSortDirection,
    stable_sort: bool,
):
    if stable_sort:
        pytest.skip(
            "Quasar LLK implements no stable-sort bitonic network; ttnn rejects stable sort on Quasar by design."
        )

    run_topk_quasar_case(
        formats,
        input_dimensions,
        K,
        sort_direction,
        stable_sort,
    )


@pytest.mark.quasar
@parametrize(
    formats=TOPK_FORMATS,
    # One shape: the split is a property of the local sort, which runs per tile pair, so wider
    # inputs re-run the same code. Sort direction is kept because phase 3 is the only phase that
    # reads it, and split 3 is what moves phase 3 onto the resumed path.
    input_dimensions=[[32, 128]],
    K=TOPK_K,
    sort_direction=TOPK_SORT_DIRECTIONS,
    split_phase=TOPK_SPLIT_PHASES,
)
def test_topk_quasar_split_phase(
    formats: InputOutputFormat,
    input_dimensions: list,
    K: int,
    sort_direction: TopKSortDirection,
    split_phase: int,
):
    run_topk_quasar_case(
        formats,
        input_dimensions,
        K,
        sort_direction,
        stable_sort=False,
        split_phase=split_phase,
    )


@pytest.mark.quasar
def test_topk_quasar_unique_indices():
    run_topk_quasar_case(
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        [32, 128],
        32,
        TopKSortDirection.Descending,
        False,
        unique_values=True,
    )


# The topk network compares floats with SFPSWAP. In its int32 compare mode (imm12 bit 0 = 0) the
# fp32 bit patterns of two negative values compare in reverse order, so cover all-negative and
# mixed-sign rows on both a single-iteration and a multi-iteration (merge + rebuild) shape.
@pytest.mark.quasar
@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
        ]
    ),
    input_dimensions=[
        [32, 128],
        [32, 1024],
    ],
    sort_direction=[TopKSortDirection.Descending, TopKSortDirection.Ascending],
    value_range=[(-1.0, 0.0), (-1.0, 1.0)],
)
def test_topk_quasar_signed_values(
    formats: InputOutputFormat,
    input_dimensions: list,
    sort_direction: TopKSortDirection,
    value_range: tuple,
):
    run_topk_quasar_case(
        formats,
        input_dimensions,
        32,
        sort_direction,
        False,
        value_range=value_range,
    )


# =============================================================================
# 32-bit Dest network: unstable, fused-key and rank-stamped modes
# =============================================================================
#
# sources/quasar/sfpu_topk_dest32_quasar_test.cpp unpacks Float32 value tiles and Int32 index tiles
# straight to a 32-bit Dest (Quasar cannot datacopy a 16-bit integer into a 32-bit Dest), already
# transposed by the host, one 2-tile slab per tile row (W == 128, as the Blackhole fused and
# rank-stamped coverage). Values are bf16 numbers widened exactly to fp32, so the stable modes' tag
# bits are free; the result's value words must come back as exact [bf16 | 0x0000] words.
#
# The stable modes promise torch's stable order: ties broken index-ascending, -0.0 in the +0.0 tie
# class (it comes back as +0.0). bf16 denormals reach Dest unflushed and sort as the values they are.

DEST32_INPUT_DIMENSIONS_W = 128
DEST32_K = 32
DEST32_FORMATS = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
DEST32_SORT_MODES = ("unstable", "fused", "rank_stamped")
DEST32_TIE_CLASSES = ["neg_ties", "mixed_sign_ties", "tie_straddle_k", "signed_zero"]


def _dest32_canon_bits(bits_u16):
    """bf16 bits as the stable modes order and return them: -0.0 folded into +0.0, all else kept."""
    b = bits_u16.to(torch.int32)
    b = torch.where(b == 0x8000, torch.zeros_like(b), b)
    return b.to(torch.uint16)


def _dest32_device_input(row_bits_u16, num_rows):
    """The L1 image: per row, the bf16 values widened to fp32 then an Int32 index iota, tilized and
    transposed tile by tile into the column-major order the network sorts in."""
    w_values = DEST32_INPUT_DIMENSIONS_W // NUM_STAGES
    values = row_bits_u16.view(torch.bfloat16).to(torch.float32)
    indices = (
        torch.arange(w_values, dtype=torch.int32)
        .repeat(num_rows, 1)
        .view(torch.float32)
    )
    rows = torch.cat([values, indices], dim=1).flatten()
    dims = [num_rows, DEST32_INPUT_DIMENSIONS_W]
    tilized = tilize_block(rows, dims, DataFormat.Float32).flatten()
    # transform_result_tensor_to_right_form transposes every tile; transposition is an involution.
    return transform_result_tensor_to_right_form(
        tilized, DEST32_FORMATS, w_values, dims
    )


def _dest32_golden(src_A, num_rows, K, sort_direction):
    """Per-row (value words as int64, indices) of the heavyweight golden, read back from its
    result tiles as the device's are. Each slab of src_A holds its value tiles, then its index
    tiles, which are Int32 words in the Float32 buffer."""
    value_tiles = DEST32_INPUT_DIMENSIONS_W // NUM_STAGES // DEFAULT_TILE_C_DIM
    slabs = src_A.reshape(num_rows // DEFAULT_TILE_R_DIM, -1, MAX_TILE_ELEMENTS)
    operands = [
        slabs[:, :value_tiles].flatten(),
        slabs[:, value_tiles:].flatten().view(torch.int32),
    ]
    stages = {
        stage: get_golden(
            TopKSpec(K, sort_direction, stage, dest=TopKDest.DEST32), QUASAR
        ).run(
            operands,
            [DataFormat.Float32, DataFormat.Int32],
            DataFormat.Int32,
            dest_acc=True,
            # The words are bit patterns, not sign-magnitude integers.
            twos_complement=True,
            layout=FoldLayout(value_tiles),
            sfpu_model=SfpuModel.Simplified,
        )
        for stage in TopKStage
    }
    # The kernel packs each slab's value tile, then its index tile, as 32-bit words.
    golden = torch.stack(
        [
            stages[stage].to(torch.int32).reshape(-1, MAX_TILE_ELEMENTS)
            for stage in (TopKStage.VALUES, TopKStage.INDICES)
        ],
        dim=1,
    ).flatten()
    return _dest32_device_result(golden.view(torch.float32), num_rows, K)


def _dest32_device_result(res_tensor, num_rows, K):
    """Per-row (value words as int64, indices) of the device result, back in row-major order."""
    res_tensor = transform_result_tensor_to_right_form(
        res_tensor, DEST32_FORMATS, K, [num_rows, DEST32_INPUT_DIMENSIONS_W]
    )
    untilized = untilize_block(
        res_tensor, DataFormat.Float32, [num_rows, K * NUM_STAGES]
    ).flatten()
    words = untilized.reshape(num_rows, K * NUM_STAGES).contiguous().view(torch.int32)
    value_words = words[:, :K].to(torch.int64) & 0xFFFFFFFF
    indices = words[:, K:].to(torch.int64)
    return value_words, indices


def run_topk_dest32_case(
    row_bits_u16: torch.Tensor,
    sort_direction: TopKSortDirection,
    sort_mode: str,
    tag_bits: int = 16,
    label: str = "",
):
    skip_if_direct_golden_unsupported("the heavyweight top-k golden")
    num_rows = row_bits_u16.shape[0]
    K = DEST32_K
    input_dimensions = [num_rows, DEST32_INPUT_DIMENSIONS_W]

    filler_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    _, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=DataFormat.Float32,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=DataFormat.Float32,
        input_dimensions_B=input_dimensions,
        spec_A=filler_spec,
        spec_B=filler_spec,
    )
    src_A = _dest32_device_input(row_bits_u16, num_rows)

    configuration = TestConfig(
        test_name="sources/quasar/sfpu_topk_dest32_quasar_test.cpp",
        formats=DEST32_FORMATS,
        templates=[
            DEST_SYNC(),
            TOPK(
                topk_k=K,
                topk_matrix_width=DEST32_INPUT_DIMENSIONS_W,
                topk_sort_direction=sort_direction,
                topk_fused_stable=sort_mode == "fused",
                topk_rank_stamped=sort_mode == "rank_stamped",
                topk_tag_bits=tag_bits,
            ),
        ],
        runtimes=[
            INPUT_DIMENSIONS(num_rows // 32, DEST32_INPUT_DIMENSIONS_W // 32),
            TILE_COUNT(tile_cnt_A),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            DataFormat.Float32,
            src_B,
            DataFormat.Float32,
            DataFormat.Float32,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=True,
    )

    res_from_L1 = configuration.run().result
    if _RECORD_TEST_ORDER:
        return
    res_tensor = result_tensor(res_from_L1, DataFormat.Float32)
    value_words, indices = _dest32_device_result(res_tensor, num_rows, K)
    golden_words, golden_indices = _dest32_golden(src_A, num_rows, K, sort_direction)

    for row in range(num_rows):
        row_bits = row_bits_u16[row]
        exp_words, exp_idx = golden_words[row], golden_indices[row]
        if sort_mode == "unstable":
            # No tie order: the K indices must be distinct and in range (checked first, so a stray one
            # cannot index the row), the K values must be the golden's, and each index must point at
            # its value.
            idx = indices[row]
            ok = (
                idx.unique().numel() == K
                and bool(((idx >= 0) & (idx < row_bits.numel())).all())
                and torch.equal(value_words[row], exp_words)
                and torch.equal(
                    (_dest32_canon_bits(row_bits).to(torch.int64) << 16)[idx],
                    value_words[row],
                )
            )
        else:
            ok = torch.equal(indices[row], exp_idx) and torch.equal(
                value_words[row], exp_words
            )
        if ok:
            continue
        pytest.fail(
            "\n".join(
                [
                    f"topk dest32 mismatch: {label} mode={sort_mode} tag_bits={tag_bits} "
                    f"direction={sort_direction.name} row={row}",
                    f"  expected indices:     {exp_idx.tolist()}",
                    f"  expected value words: {[f'{w:08X}' for w in exp_words.tolist()]}",
                    f"  result indices:       {indices[row].tolist()}",
                    f"  result value words:   {[f'{w:08X}' for w in value_words[row].tolist()]}",
                ]
            )
        )


def _dest32_random_row_bits(num_rows, value_range, seed):
    """Uniform bf16 values in value_range, one row of W / 2 values per tensor row."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    lo, hi = value_range
    w_values = DEST32_INPUT_DIMENSIONS_W // NUM_STAGES
    u = torch.rand((num_rows, w_values), generator=generator)
    return (lo + u * (hi - lo)).to(torch.bfloat16).view(torch.uint16)


@pytest.mark.quasar
@parametrize(
    num_rows=[32, 64],
    sort_direction=[TopKSortDirection.Descending, TopKSortDirection.Ascending],
    sort_mode=list(DEST32_SORT_MODES),
)
def test_topk_quasar_dest32(
    num_rows: int,
    sort_direction: TopKSortDirection,
    sort_mode: str,
):
    """Uniform signed bf16 values; ties are rare, so this pins the network, not the tie order."""
    row_bits = _dest32_random_row_bits(num_rows, (-1.0, 1.0), seed=num_rows)
    run_topk_dest32_case(row_bits, sort_direction, sort_mode, label="uniform")


# Bit-pattern stimuli from the Blackhole adversarial suite (test_topk.py): tie pileups, signed zeros
# with bf16 denormals, and infinities. Quasar's SFPSWAP has no sign-magnitude compare, so these are
# the cases the int32 key transform has to get right. NaN payloads are left out: their order is not
# defined by torch's stable sort. "rank_stamped_tag6" is the rank-stamped mode with a 6-bit tag field
# (fp32 keys with free low mantissa bits; the MoE gate's field), on the tie classes.
DEST32_ADVERSARIAL_CASES = [
    (mode, stimuli_class)
    for mode in ("fused", "rank_stamped")
    for stimuli_class in (*DEST32_TIE_CLASSES, "infinities")
] + [("rank_stamped_tag6", stimuli_class) for stimuli_class in DEST32_TIE_CLASSES]


@pytest.mark.quasar
@parametrize(
    sort_direction=[TopKSortDirection.Descending, TopKSortDirection.Ascending],
    mode_class=DEST32_ADVERSARIAL_CASES,
)
def test_topk_quasar_dest32_adversarial(
    sort_direction: TopKSortDirection,
    mode_class: tuple,
):
    mode, stimuli_class = mode_class
    sort_mode, tag_bits = (
        ("rank_stamped", 6) if mode == "rank_stamped_tag6" else (mode, 16)
    )
    num_rows = 32
    row_bits = _adversarial_value_bits(
        stimuli_class, num_rows, DEST32_INPUT_DIMENSIONS_W // NUM_STAGES
    )
    run_topk_dest32_case(
        row_bits, sort_direction, sort_mode, tag_bits, label=f"class={stimuli_class}"
    )
