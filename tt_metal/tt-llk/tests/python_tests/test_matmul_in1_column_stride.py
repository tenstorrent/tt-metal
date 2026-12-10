# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity
from helpers.param_config import flat_axes, max_dest_tiles, parametrize
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    MATH_FIDELITY,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test

FLOAT16_B = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
BFP8_B = InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b)
DEST_ACC_MODES = (DestAccumulation.No, DestAccumulation.Yes)
# in1 column stride = KT: 1 is the contiguous baseline, 20 is K640 MLA, 3 an odd non-power of two.
STRIDE_KT_DIMS = (1, 3, 4, 8, 20)


def _ct_dims(dest_acc):
    """cols_per_batch: one tile, half of the SyncHalf Dest section, and the full section."""
    dest_tiles = max_dest_tiles(dest_acc, DestSync.Half)
    return (1, dest_tiles // 2, dest_tiles)


IN1_COLUMN_STRIDE_AXES = ("formats", "math_fidelity", "dest_acc", "kt_dim", "ct_dim")
# The stride x cols_per_batch grid at Float16_b / LoFi, then HiFi2 and Bfp8_b at the contiguous
# baseline and the K640 stride with half a Dest section. Shared with the perf module.
IN1_COLUMN_STRIDE_SWEEP = [
    (FLOAT16_B, MathFidelity.LoFi, dest_acc, kt_dim, ct_dim)
    for dest_acc in DEST_ACC_MODES
    for kt_dim in STRIDE_KT_DIMS
    for ct_dim in _ct_dims(dest_acc)
] + [
    (formats, math_fidelity, dest_acc, kt_dim, _ct_dims(dest_acc)[1])
    for formats, math_fidelity in (
        (FLOAT16_B, MathFidelity.HiFi2),
        (BFP8_B, MathFidelity.LoFi),
        (BFP8_B, MathFidelity.HiFi2),
    )
    for dest_acc in DEST_ACC_MODES
    for kt_dim in (1, 20)
]


@skip_for_quasar
@parametrize(**flat_axes(IN1_COLUMN_STRIDE_AXES, IN1_COLUMN_STRIDE_SWEEP))
def test_matmul_in1_column_stride_and_restore(
    formats,
    math_fidelity,
    dest_acc,
    kt_dim,
    ct_dim,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    """Strided in1 columns, then contiguous columns without unpacker reinit.

    The in1 column stride is kt_dim, and ct_dim output columns (up to a full Dest
    section) exercise address stepping in both destination modes.
    The second result uses different data so stale/repeated output cannot pass.
    """
    a_shape, b_shape = (32, kt_dim * 32), (kt_dim * 32, ct_dim * 32)
    # Small binary fractions keep products and running sums exactly representable
    # in LoFi / 16-bit destination mode and in Bfp8_b, isolating address errors from rounding.
    generator = torch.Generator().manual_seed(42)
    a = torch.randint(-1, 2, a_shape, generator=generator).to(torch.bfloat16) / 8
    b_strided = (
        torch.randint(-1, 2, b_shape, generator=generator).to(torch.bfloat16) / 8
    )
    b_contiguous = (
        torch.randint(-1, 2, b_shape, generator=generator).to(torch.bfloat16) / 8
    )

    def tiled(tensor, shape):
        return tilize_block(
            tensor, dimensions=shape, stimuli_format=formats.input_format
        ).flatten()

    # Reorder complete tiles, preserving the face layout inside each tile.
    # Logical B[k, c] is stored at c * kt_dim + k in phase 0.
    strided_tiles = (
        tiled(b_strided, b_shape)
        .reshape(kt_dim, ct_dim, 1024)
        .permute(1, 0, 2)
        .contiguous()
        .flatten()
    )
    contiguous_tiles = tiled(b_contiguous, b_shape)
    # Keep wrong-stride reads inside allocated stimulus memory if restoration breaks.
    in1 = torch.cat(
        [strided_tiles, contiguous_tiles, torch.zeros_like(contiguous_tiles)]
    )
    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=dict(
            test_name="sources/matmul_in1_column_stride_test.cpp",
            formats=formats,
            templates=[MATH_FIDELITY(math_fidelity), THROTTLE_LEVEL(0)],
            runtimes=[
                NUM_FACES(),
                TILE_COUNT(2 * ct_dim),
                CRK_TILE_DIMM(ct_dim, 1, kt_dim),
            ],
            variant_stimuli=StimuliConfig(
                tiled(a, a_shape),
                formats.input_format,
                in1,
                formats.input_format_B,
                formats.output_format,
                tile_count_A=kt_dim,
                tile_count_B=3 * kt_dim * ct_dim,
                tile_count_res=2 * ct_dim,
            ),
            dest_acc=dest_acc,
        ),
    )
    if is_perf:
        return
    result = torch.tensor(outcome.result, dtype=torch.bfloat16)
    expected_numel = 2 * ct_dim * 1024
    assert (
        result.numel() == expected_numel
    ), f"Result size mismatch: expected {expected_numel} elements, got {result.numel()}"
    golden = get_golden_generator(MatmulGolden)

    def golden_operand(tensor, shape, stimuli_format):
        # MatmulGolden reads a block-float operand as its L1 tile image.
        return tiled(tensor, shape) if stimuli_format.is_block_float() else tensor

    for phase, b in enumerate((b_strided, b_contiguous)):
        expected = golden(
            golden_operand(a, a_shape, formats.input_format),
            golden_operand(b, b_shape, formats.input_format_B),
            formats.output_format,
            math_fidelity,
            input_A_dimensions=a_shape,
            input_B_dimensions=b_shape,
            tilize=True,
            input_A_format=formats.input_format,
            input_B_format=formats.input_format_B,
        )
        actual = result[phase * ct_dim * 1024 : (phase + 1) * ct_dim * 1024]
        assert passed_test(expected, actual, formats.output_format), (
            "Strided matmul mismatch"
            if phase == 0
            else "Contiguous matmul after stride restore mismatch"
        )
