# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    ApproximationMode,
    DataCopyType,
    DestAccumulation,
    DestSync,
    MathOperation,
    PerfRunType,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import parametrize, resolve_quasar_sfpu_variant, runtime
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_op_types import op_types_templates, op_types_twin
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    APPROX_MODE,
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TYPECAST_FORMATS,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_constants import MAX_NUM_FACES
from helpers.utils import passed_test, result_tensor
from quasar.test_eltwise_unary_sfpu_quasar import (
    DEST_SYNC_MODES,
    TENSOR_DIMS,
    _dest_acc_for_typecast_formats,
    _prepare_typecast_input,
    _skip_ttsim_int32_to_int8,
    run_eltwise_unary_sfpu_quasar,
    typecast_formats,
)


def _has_int32_endpoint(formats: InputOutputFormat) -> bool:
    return DataFormat.Int32 in (formats.input_format, formats.output_format)


def _sign_magnitude_typecast_formats():
    """Pairs the shared runner drives with its sign-magnitude integer staging. Int32 is
    two's complement on Quasar, so its pairs run in test_eltwise_unary_typecast_int32_quasar.
    """
    return [f for f in typecast_formats() if not _has_int32_endpoint(f)]


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.Typecast],
    formats=_sign_magnitude_typecast_formats(),
    dest_acc=_dest_acc_for_typecast_formats,
    approx_mode=[ApproximationMode.No],
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_typecast_quasar(
    mathop,
    formats,
    dest_acc,
    approx_mode,
    dest_sync,
    input_dimensions,
):
    """Typecast family: same unary SFPU kernel, paired with BH typecast module."""
    run_eltwise_unary_sfpu_quasar(
        formats,
        dest_acc,
        mathop,
        approx_mode,
        input_dimensions,
        dest_sync,
    )


# Int32 is two's complement in L1 and in Dest (unpack-to-dest copies the bits),
# so these pairs stage and read back Int32 as two's complement, with negative values. Int32 -> Int16 also runs
# negative values: only an Int32 result is decoded as two's complement, so its Int16 result decodes as
# sign-magnitude, as Quasar stores Int16 in L1. Int16 -> Int32 keeps its stimuli non-negative (the
# twos_complement switch stages every integer input, and an Int16 input is sign-magnitude in L1), and so do the
# UInt16 pairs (a negative golden is unrepresentable there).
_INT32_TYPECAST_PAIRS = [
    InputOutputFormat(DataFormat.Int32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Int32),
    InputOutputFormat(DataFormat.Int32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Int32),
    InputOutputFormat(DataFormat.Int32, DataFormat.UInt16),
    InputOutputFormat(DataFormat.UInt16, DataFormat.Int32),
    InputOutputFormat(DataFormat.Int32, DataFormat.Int16),
    InputOutputFormat(DataFormat.Int16, DataFormat.Int32),
    # An 8-bit result is stored as a whole word in the 32-bit Dest and narrowed by the packer.
    InputOutputFormat(DataFormat.Int32, DataFormat.Int8),
    InputOutputFormat(DataFormat.Int32, DataFormat.UInt8),
]

# The 8-bit outputs saturate: Int8 is sign-magnitude, so [-127, 127], and UInt8 clamps negatives to 0.
_EIGHT_BIT_OUTPUT_RANGE = {
    DataFormat.Int8: (-127, 127),
    DataFormat.UInt8: (0, 255),
}

# Planted last, after the shared helper's leading Float16_b RNE ties: -1 is 0xFFFFFFFF in two's complement
# and -(2**31 - 1) read as sign-magnitude. An Int32 source also gets INT32_MIN, which sign-magnitude cannot hold.
_INT32_SIGN_SEEDS = (-1, 1, -2, 0)
_INT32_MIN = -(2**31)
# A float source that rounds to zero from below must store 0, not the sign-magnitude -0 (INT32_MIN once
# converted to two's complement).
_FLOAT_NEG_ZERO_SEEDS = (-0.0, -0.3)


def _prepare_int32_typecast_input(src_A, src_B, formats: InputOutputFormat):
    values = _prepare_typecast_input(
        src_A, src_B, formats.input_format, formats.output_format
    )
    endpoints = (formats.input_format, formats.output_format)
    if formats.input_format == DataFormat.Int16 or DataFormat.UInt16 in endpoints:
        return values.abs()
    seeds = _INT32_SIGN_SEEDS
    if formats.input_format != DataFormat.Int32:
        seeds += _FLOAT_NEG_ZERO_SEEDS
    elif formats.output_format != DataFormat.Int16:
        # INT32_MIN has no Int16 value, so Int32 -> Int16 keeps the in-range sign seeds only.
        seeds += (_INT32_MIN,)
    flat = values.flatten()
    flat[-len(seeds) :] = torch.tensor(seeds, dtype=flat.dtype)
    return flat.reshape(values.shape)


def _run_typecast_tiles(
    variant,
    dest_sync,
    src_A,
    src_B,
    tile_cnt,
    *,
    twos_complement,
    result_twos_complement=None,
) -> list:
    """Typecast `tile_cnt` tiles of `src_A` on the resolved Quasar route and return the result."""
    formats = variant.formats
    num_faces = MAX_NUM_FACES
    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": "sources/quasar/eltwise_unary_sfpu_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_OP(mathop=MathOperation.Typecast),
                APPROX_MODE(ApproximationMode.No),
                DATA_COPY_TYPE(DataCopyType.A2D),
                UNPACKER_ENGINE_SEL(
                    UnpackerEngine.UnpDest
                    if variant.unpack_to_dest
                    else UnpackerEngine.UnpA
                ),
                DEST_SYNC(dest_sync),
                TYPECAST_FORMATS(
                    input_format=variant.sfpu_src, output_format=variant.sfpu_dst
                ),
                *op_types_templates(),
            ],
            "runtimes": [
                TILE_COUNT(tile_cnt),
                NUM_FACES(num_faces),
                TEST_FACE_DIMS(),
                DEST_INDEX(0),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt,
                tile_count_B=tile_cnt,
                tile_count_res=tile_cnt,
                num_faces=num_faces,
                twos_complement=twos_complement,
                result_twos_complement=result_twos_complement,
            ),
            "unpack_to_dest": variant.unpack_to_dest,
            "dest_acc": variant.dest_acc,
        },
    )
    variant.apply_formats(configuration.formats_config)
    return configuration.run().result


@pytest.mark.quasar
@parametrize(
    formats=_INT32_TYPECAST_PAIRS,
    dest_sync=list(DEST_SYNC_MODES),
    input_dimensions=runtime(list(TENSOR_DIMS)),
)
def test_eltwise_unary_typecast_int32_quasar(formats, dest_sync, input_dimensions):
    """Int32 typecast pairs with two's-complement Int32 staging and negative values."""
    _skip_ttsim_int32_to_int8(MathOperation.Typecast, formats)
    dest_acc = DestAccumulation.Yes  # a 32-bit endpoint needs a 32-bit Dest
    variant = resolve_quasar_sfpu_variant(MathOperation.Typecast, formats, dest_acc)
    assert variant is not None, f"no Quasar SFPU variant for Typecast {formats}"
    formats = variant.formats

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    src_A = _prepare_int32_typecast_input(src_A, src_B, formats)
    # Integer-valued stimuli apart from the -0.3 seed, which truncation and RNE both take to 0, so the
    # torch cast is the exact conversion (RNE narrows to bf16).
    golden_values = src_A.to(torch.float32)
    if formats.output_format in _EIGHT_BIT_OUTPUT_RANGE:
        # The planted seeds include negatives and INT32_MIN, which the 8-bit outputs saturate.
        golden_values = golden_values.clamp(
            *_EIGHT_BIT_OUTPUT_RANGE[formats.output_format]
        )
    golden_tensor = golden_values.to(format_dict[formats.output_format])

    res_from_L1 = _run_typecast_tiles(
        variant,
        dest_sync,
        src_A,
        src_B,
        tile_cnt_A,
        twos_complement=True,
        # Only an Int32 result is two's complement. Int8 and Int16 are sign-magnitude in L1.
        result_twos_complement=formats.output_format == DataFormat.Int32,
    )
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# UInt16 -> UInt8 saturates at 255 on Quasar (int32_to_uint8 rounds and narrows), like the other 8-bit
# outputs here. Blackhole keeps the low byte instead. The sweep stays in 0..255, so it never sees an input
# with a bit above bit 7. Every high byte with a spread of low bytes reaches all of those bits and both
# saturation edges; it includes Blackhole's int_edges UInt16 values (128, 256, 257, 32767, 32768, 65534, ...).
_UINT16_TO_UINT8_LOW_BYTES = (
    0,
    1,
    2,
    0x0F,
    0x10,
    0x3F,
    0x40,
    0x7E,
    0x7F,
    0x80,
    0x81,
    0xBF,
    0xC0,
    0xF0,
    0xFE,
    0xFF,
)
_UINT16_TO_UINT8_VALUES = [
    (high << 8) | low for high in range(256) for low in _UINT16_TO_UINT8_LOW_BYTES
]


@pytest.mark.quasar
@parametrize(dest_acc=[DestAccumulation.No, DestAccumulation.Yes])
def test_eltwise_unary_typecast_uint16_to_uint8_wide_range_quasar(dest_acc):
    """UInt16 -> UInt8 over the whole UInt16 range, in a 16-bit and a 32-bit Dest."""
    formats = InputOutputFormat(DataFormat.UInt16, DataFormat.UInt8)
    variant = resolve_quasar_sfpu_variant(MathOperation.Typecast, formats, dest_acc[0])
    assert variant is not None, f"no Quasar SFPU variant for Typecast {formats}"

    input_dimensions = [64, 64]
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    values = _UINT16_TO_UINT8_VALUES
    assert len(values) == src_A.numel()
    src_A = torch.tensor(values, dtype=src_A.dtype)
    golden = [min(v, 255) for v in values]

    result = [
        int(v)
        for v in _run_typecast_tiles(
            variant, DestSync.Half, src_A, src_B, tile_cnt_A, twos_complement=False
        )
    ]
    assert len(result) == len(
        golden
    ), f"expected {len(golden)} result elements, got {len(result)}"
    mismatches = [(v, g, r) for v, g, r in zip(values, golden, result) if g != r]
    assert not mismatches, (
        f"{len(mismatches)} UInt16->UInt8 mismatches; first (input, expected, got): "
        f"{[(hex(v), g, r) for v, g, r in mismatches[:16]]}"
    )


# The same tests built with SFPU_OP_TYPES: every pair runs through its Dest op type. The pairs that have none
# (typecast_has_dest_op_type in sfpu_operations_quasar.h) do not build and are left out. All four are in a 32-bit
# Dest: a bf16 source, an 8-bit result of a 16-bit source, and Float32 to UInt16.
_NO_OP_TYPE_PAIRS_32BIT_DEST = [
    (DataFormat.Float16_b, DataFormat.Int32),
    (DataFormat.Float16_b, DataFormat.UInt8),
    (DataFormat.UInt16, DataFormat.UInt8),
    (DataFormat.Float32, DataFormat.UInt16),
]


def _typecast_has_op_type(formats, dest_acc=DestAccumulation.Yes, **_) -> bool:
    return (
        dest_acc != DestAccumulation.Yes
        or (formats.input_format, formats.output_format)
        not in _NO_OP_TYPE_PAIRS_32BIT_DEST
    )


test_eltwise_unary_typecast_op_types_quasar = op_types_twin(
    test_eltwise_unary_typecast_quasar, keep=_typecast_has_op_type
)
test_eltwise_unary_typecast_int32_op_types_quasar = op_types_twin(
    test_eltwise_unary_typecast_int32_quasar, keep=_typecast_has_op_type
)
