# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Isolated SFPU add (binary): UNPACK2 (UNP_S) x2 -> SrcS -> SFPU -> PACK1 -> L1.
No MATH kernel. Two operands unpacked to SrcS slices 0 and 1, added by SFPU,
result packed from SrcS slice 2 to L1.
"""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import BinarySFPUGolden, get_golden_generator
from helpers.llk_params import MathOperation, format_dict
from helpers.param_config import (
    flat_axes,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    parametrize,
    quasar_mx_smoke,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
)
from helpers.utils import passed_test, result_tensor

# Safety factor applied to format maxima when clamping add operands.
# Ensures |a| + |b| stays within representable range with headroom for rounding /
# quantization (two operands each capped at 45% of max -> sum <= 90% of max).
ADD_RANGE_SAFETY_FACTOR = 0.45

SFPU_ADD_FORMATS = input_output_formats(
    [
        DataFormat.Float16,
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
    # The MX pair is on the input side: these operands reach the SFPU through UNP_S
    # into SrcS, a decode port the unpack test (UnpA/UnpB) does not cover.
) + quasar_mx_smoke(DataFormat.MxFp8P, DataFormat.Float16_b)

SFPU_ADD_FLAT_NAMES = ("formats", "dest_acc", "input_dimensions")

SFPU_ADD_COMBINATIONS = [
    (fmt, dest_acc, runtime(input_dimensions))
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        SFPU_ADD_FORMATS
    )
    for input_dimensions in [[32, 32], [64, 64]]
]

SFPU_ADD_INT_FORMATS = input_output_formats([DataFormat.Int32], same=True)

SFPU_ADD_INT_COMBINATIONS = [
    (fmt, dest_acc, runtime(input_dimensions))
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        SFPU_ADD_INT_FORMATS
    )
    for input_dimensions in [[32, 32], [64, 64]]
]


@pytest.mark.quasar
@parametrize(**flat_axes(SFPU_ADD_FLAT_NAMES, SFPU_ADD_COMBINATIONS))
def test_isolate_sfpu_add_quasar(formats, dest_acc, input_dimensions):
    """
    Test isolated SFPU add (binary): UNPACK2 (UNP_S) x2 -> SrcS -> SFPU -> PACK1 -> L1.
    No MATH kernel (stub only). Two input operands unpacked to SrcS, added, packed.
    """

    torch.manual_seed(42)

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    min_magnitude, max_magnitude = compute_safe_input_magnitude_range(
        formats.input_format,
        formats.output_format,
        input_magnitude_cap=format_elem_max(formats.input_format)
        * ADD_RANGE_SAFETY_FACTOR,
        output_magnitude_cap=format_elem_max(formats.output_format)
        * ADD_RANGE_SAFETY_FACTOR,
    )
    src_A = apply_log_uniform_magnitudes(
        src_A,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=3,
    )
    src_B = apply_log_uniform_magnitudes(
        src_B,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=3,
    )

    num_faces = 4

    # Golden: use BinarySFPUGolden so we can swap ops for future binary kernels.
    # SrcS path is untilized, so skip_tilize=True. Concatenate full tensors:
    # [all A tiles | all B tiles], then index by tile count offset.
    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_tensor = generate_golden(
        MathOperation.SfpuElwadd,
        torch.cat([src_A, src_B]),
        0,  # src1_idx: first tile of A
        tile_cnt_A,  # src2_idx: first tile of B
        0,  # dst_idx: write result starting at tile 0
        tile_cnt_A * 32,  # num_iterations: 32 rows per tile
        [input_dimensions[0] * 2, input_dimensions[1]],
        formats.output_format,
        skip_tilize=True,
        input_format=formats.input_format,
    )[
        : src_A.numel()
    ]  # Extract only the result region (A's tiles)

    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_add_quasar_test.cpp",
        formats,
        templates=[],
        runtimes=[
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
        ),
        unpack_to_srcs=True,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


# Ids whose output format is the SrcS layout of the input format: the packer converts nothing, so the
# stored sum is the result and the golden below is exact. Mixed pairs (Float32 -> Float16, Float16 -> Float16_b,
# MX -> Float16_b) add the packer's conversion, which this check does not model.
SFPU_ADD_EXACT_COMBINATIONS = [
    (fmt, dest_acc, input_dimensions)
    for fmt, dest_acc, input_dimensions in SFPU_ADD_COMBINATIONS
    if fmt.input_format == fmt.output_format
]


def _toward_zero(sum_fp32: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    """The fp32 sums stored the way SFPSTORE narrows them: toward zero, never to nearest."""
    if fmt == DataFormat.Float32:
        return sum_fp32
    if fmt == DataFormat.Float16_b:
        bits = (
            sum_fp32.contiguous().view(torch.int32) & -65536
        )  # keep the top 16 bits: sign, 8 exponent, 7 mantissa
        return bits.view(torch.float32).to(torch.bfloat16)
    nearest = sum_fp32.to(torch.float16)
    too_big = nearest.float().abs() > sum_fp32.abs()
    stepped = torch.nextafter(nearest, torch.zeros_like(nearest))
    return torch.where(too_big, stepped, nearest)


@pytest.mark.quasar
@parametrize(**flat_axes(SFPU_ADD_FLAT_NAMES, SFPU_ADD_EXACT_COMBINATIONS))
def test_isolate_sfpu_add_exact_quasar(formats, dest_acc, input_dimensions):
    """
    The SrcS float add result matches an exact model of its arithmetic bit for bit: every sum is formed in
    fp32 and narrowed to the SrcS layout toward zero (SFPSTORE does not round, ckernel_defs.h DstRoundingMode).
    test_isolate_sfpu_add_quasar compares within a tolerance, which a Float32 or Float16 add that truncated
    each sum to bf16 would also pass; this one fails it (Float16_b, already bf16, cannot tell the two apart).
    """

    torch.manual_seed(42)

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    min_magnitude, max_magnitude = compute_safe_input_magnitude_range(
        formats.input_format,
        formats.output_format,
        input_magnitude_cap=format_elem_max(formats.input_format)
        * ADD_RANGE_SAFETY_FACTOR,
        output_magnitude_cap=format_elem_max(formats.output_format)
        * ADD_RANGE_SAFETY_FACTOR,
    )
    src_A, src_B = (
        apply_log_uniform_magnitudes(
            src,
            min_magnitude=min_magnitude,
            max_magnitude=max_magnitude,
            cast_to_format=formats.input_format,
            alternate_sign_every_n=3,
        )
        for src in (src_A, src_B)
    )

    torch_format = format_dict[formats.output_format]
    exact_sum = src_A.to(torch.float32) + src_B.to(torch.float32)
    golden_tensor = _toward_zero(exact_sum, formats.output_format).to(torch_format)
    # The same sums rounded to nearest, only to say which narrowing the device used if the exact model fails.
    nearest_tensor = exact_sum.to(torch_format)

    num_faces = 4
    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_add_quasar_test.cpp",
        formats,
        templates=[],
        runtimes=[
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
        ),
        unpack_to_srcs=True,
        dest_acc=dest_acc,
    )

    res_tensor = result_tensor(
        configuration.run().result, formats.output_format, golden_tensor
    )

    # The SrcS path is untilized and the operands are plain row-major tensors, so element i of the
    # result is src_A[i] + src_B[i].
    def bits(t):
        return t.contiguous().view(
            torch.int16 if t.element_size() == 2 else torch.int32
        )

    differs = bits(res_tensor) != bits(golden_tensor)
    assert not differs.any(), (
        f"{int(differs.sum())} of {res_tensor.numel()} sums differ from the exact fp32 sum narrowed toward zero "
        f"({int((bits(res_tensor) != bits(nearest_tensor)).sum())} differ from the sum rounded to nearest); "
        f"first: result {res_tensor[differs][:4].tolist()} golden {golden_tensor[differs][:4].tolist()}"
    )


@pytest.mark.quasar
@parametrize(**flat_axes(SFPU_ADD_FLAT_NAMES, SFPU_ADD_INT_COMBINATIONS))
def test_isolate_sfpu_add_int_quasar(formats, dest_acc, input_dimensions):
    """Int32 out = in0 + in1 on the SrcS path, wrapping like 2's complement Int32."""

    torch.manual_seed(42)

    # Full Int32 range with both signs, so both overflow wrap and sign handling are covered.
    iinfo = torch.iinfo(format_dict[formats.input_format])
    spec = StimuliSpec.uniform(low=float(iinfo.min), high=float(iinfo.max - 1))
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    num_faces = 4

    # SrcS path is untilized, so skip_tilize=True; A and B are concatenated and indexed by tile offset.
    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_tensor = generate_golden(
        MathOperation.SfpuElwadd,
        torch.cat([src_A, src_B]),
        0,  # src1_idx: first tile of A
        tile_cnt_A,  # src2_idx: first tile of B
        0,  # dst_idx: write result starting at tile 0
        tile_cnt_A * 32,  # num_iterations: 32 rows per tile
        [input_dimensions[0] * 2, input_dimensions[1]],
        formats.output_format,
        skip_tilize=True,
        input_format=formats.input_format,
    )[: src_A.numel()]

    configuration = TestConfig(
        "sources/quasar/isolate_sfpu_add_quasar_test.cpp",
        formats,
        templates=[],
        runtimes=[
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            twos_complement=True,
        ),
        unpack_to_srcs=True,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=format_dict[formats.output_format])
    assert passed_test(golden_tensor, res_tensor, formats.output_format)
