# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import infer_data_formats, unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    UntilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    PackUntilizeBenchmark,
    PerfRunType,
)
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_FACES,
    PACK_UNTILIZE_BENCHMARK,
    PACK_UNTILIZE_DATUM_SIZES,
    TILE_COUNT,
    TILE_DST_CT_OFFSET,
    UNTILIZE_ROW_DATUMS,
    generate_input_dim,
)
from helpers.utils import passed_test, result_tensor


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,  # Test Float32 with both 32bit mode dest (full precision) and 16bit mode dest (precision loss)
            DataFormat.Int32,
            DataFormat.Bfp8_b,
            DataFormat.Fp8_e4m3,
        ]  # Pack Untilize doesn't work for block float formats (Bfp8_b); we only include as input format in our test
    ),
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=[[64, 64], [32, 128], [128, 128], [32, 64]],
    #  TODO add DestSync::Full tests when we have a solution for the static_assert in _llk_pack_untilize_init_ that requires block_ct_dim to be less or equal to 8,
    #  which is currently a limitation for testing DestSync::Full with the Untilize blocks calculation algorithm.
    dest_sync=[DestSync.Half],
    tile_dst_ct_offset=[0],  # Non-zero offsets are tracked in #1449
)
def test_pack_untilize(
    formats,
    dest_acc,
    input_dimensions,
    dest_sync,
    tile_dst_ct_offset,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    block_ct_dim=None,
    compile_time_formats=False,
    benchmark=PackUntilizeBenchmark.Functional,
    row_datums=32,
):
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    benchmark_is_perf = benchmark != PackUntilizeBenchmark.Functional
    if is_perf != benchmark_is_perf:
        raise ValueError(f"is_perf={is_perf} does not match benchmark={benchmark!r}")
    if not is_perf and loop_factor != 1:
        raise ValueError("Functional pack-untilize runs require loop_factor=1")
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    if TestConfig.WITH_COVERAGE and input_dimensions == [64, 512]:
        pytest.skip(
            "Skipping large dimension test in coverage mode, check issue: #1063 on TT-LLK repo"
        )

    if get_chip_architecture() != ChipArchitecture.BLACKHOLE and (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ):
        pytest.skip(
            "Pack Untilize does not support Fp8_e4m3 on non-Blackhole architectures"
        )

    if formats.output_format == DataFormat.Bfp8_b:
        pytest.skip("Pack Untilize does not support Bfp8_b format")

    if (formats.input_format == DataFormat.Int32) ^ (
        formats.output_format == DataFormat.Int32
    ):
        pytest.skip("Pack Untilize does not support mixing Int32 with other formats")

    data_formats = infer_data_formats(
        formats.input_format,
        formats.output_format,
        dest_acc,
        False,
    )

    # Handling a hardware limitation: cannot convert 8-bit exponent datums to Float16 without storing them as intermediate Float32 in dest register.
    # For wormhole architecture, gasket cannot perform this conversion and packer takes input Float32 (from dest register) converting to Float16_A.
    # For blackhole architecture, gasket is able to convert Float32 to Float16_A before packing (reduces work on packer).`
    if (
        formats.input_format == DataFormat.Float16
        and data_formats.pack_src.is_32_bit()
        and dest_acc == DestAccumulation.No
    ):
        pytest.skip(
            "Due to hardware limitation, cannot convert 8-bit exponent datums to Float16 without storing them as intermediate Float32 in dest register. Therefore using dest_acc=No is not supported in this case."
        )

    # TODO: Checkout issue #1405 on tt-llk.
    if (
        get_chip_architecture() == ChipArchitecture.WORMHOLE
        and formats.input_format
        in (DataFormat.Float16_b, DataFormat.Float16, DataFormat.Bfp8_b)
        and formats.output_format == DataFormat.Float32
        and dest_acc == DestAccumulation.No
        and input_dimensions == [64, 512]
    ):
        pytest.skip("Wormhole pack_untilize does not support this format combination.")

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    generate_golden = get_golden_generator(UntilizeGolden)

    golden_tensor = generate_golden(src_A, formats.output_format, input_dimensions)
    if row_datums < 32:
        golden_tensor = golden_tensor.reshape(
            input_dimensions[0], input_dimensions[1] // 32, 32
        )[:, :, :row_datums].flatten()

    functional_unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    # _llk_pack_untilize_init_ has a static_assert that checks if block_ct_dim is less or equal to 8.
    # TODO: Update this logic to accept more than 8 tiles per block if the static_assert changes in the future.
    if block_ct_dim is None:
        _, block_ct_dim = get_num_blocks_and_num_tiles_in_block(
            dest_sync,
            dest_acc,
            formats,
            input_dimensions,
            TILE_DIMENSIONS,
            BlocksCalculationAlgorithm.Untilize,
        )

    unpack_to_dest = (
        # Match perf_fast_untilize: its Float32 baseline unpacks through
        # SrcA and performs A2D datacopy instead of unpacking to Dest.
        False
        if benchmark == PackUntilizeBenchmark.FastUntilizeBaseline
        else functional_unpack_to_dest
    )

    test_config_kwargs = {
        "test_name": "sources/pack_untilize_test.cpp",
        "formats": formats,
        "templates": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                block_ct_dim,
            ),
            DEST_SYNC(dest_sync),
            TILE_DST_CT_OFFSET(tile_dst_ct_offset),
            PACK_UNTILIZE_BENCHMARK(benchmark),
            NUM_FACES(4),
            TILE_COUNT(tile_cnt_A),
            LOOP_FACTOR(loop_factor),
            *([UNTILIZE_ROW_DATUMS(row_datums)] if row_datums < 32 else []),
            *(
                [PACK_UNTILIZE_DATUM_SIZES(formats, dest_acc, unpack_to_dest)]
                if get_chip_architecture() == ChipArchitecture.BLACKHOLE
                else []
            ),
        ],
        "runtimes": [],
        "variant_stimuli": StimuliConfig(
            None if is_perf else src_A,
            formats.input_format,
            None if is_perf else src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            sfpu=False,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
        "compile_time_formats": compile_time_formats,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    if row_datums < 32:
        res_from_L1 = res_from_L1[: len(golden_tensor)]

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


_ALL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float16,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ]
)
_SMOKE_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Fp8_e4m3),
]
# Full and split rows, output rows not contiguous in L1; the 68-tile row exceeds the packer's output offset window for 32-bit data.
_ROW_DIMENSIONS = [
    [32, 32],
    [64, 32],
    [32, 96],
    [32, 256],
    [32, 512],
    [32, 64],
    [32, 192],
    [32, 320],
    [64, 128],
    [32, 2176],
]


def _row_block_ct_dim(input_dimensions):
    return [
        {32: 1, 96: 0, 256: 0, 512: 0, 64: 1, 192: 3, 320: 5, 128: 2, 2176: 4}[
            input_dimensions[1]
        ]
    ]


# narrow_row: every tile row keeps its first row_datums datums; widths 5 and 21 give byte sizes mostly not a multiple of 16.
_NARROW_DIMENSIONS = [[32, 32], [64, 32], [32, 64], [32, 128]]
_NARROW_ROW_DATUMS = [5, 8, 16, 21, 24]


@skip_for_wormhole
@parametrize(
    formats=_SMOKE_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_ROW_DIMENSIONS,
    block_ct_dim=_row_block_ct_dim,
)
def test_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim):
    _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim)


@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=_ALL_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_ROW_DIMENSIONS,
    block_ct_dim=_row_block_ct_dim,
)
def test_pack_untilize_rows_all_formats(
    formats, dest_acc, input_dimensions, block_ct_dim
):
    _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim)


@skip_for_wormhole
@parametrize(
    formats=_SMOKE_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_NARROW_DIMENSIONS,
    row_datums=_NARROW_ROW_DATUMS,
)
def test_pack_untilize_narrow_row(formats, dest_acc, input_dimensions, row_datums):
    test_pack_untilize(
        formats, dest_acc, input_dimensions, DestSync.Half, 0, row_datums=row_datums
    )


@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=_ALL_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_NARROW_DIMENSIONS,
    row_datums=_NARROW_ROW_DATUMS,
)
def test_pack_untilize_narrow_row_all_formats(
    formats, dest_acc, input_dimensions, row_datums
):
    test_pack_untilize(
        formats, dest_acc, input_dimensions, DestSync.Half, 0, row_datums=row_datums
    )


def _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim):
    if dest_acc == DestAccumulation.Yes and block_ct_dim > 4:
        pytest.skip("A 32-bit DEST half holds four tiles")
    if (
        formats.output_format == DataFormat.Fp8_e4m3
        and block_ct_dim == 1
        and block_ct_dim * 32 < input_dimensions[1]
    ):
        pytest.skip(
            "An Fp8_e4m3 block row of one tile pads the next 32 bytes, https://github.com/tenstorrent/tt-metal/issues/59140"
        )
    if (
        formats.output_format == DataFormat.Fp8_e4m3
        and block_ct_dim % 2 == 1
        and block_ct_dim > 1
        and block_ct_dim * 32 < input_dimensions[1]
    ):
        pytest.skip(
            "An Fp8_e4m3 odd block of a wider row pads the next block, https://github.com/tenstorrent/tt-metal/issues/59140"
        )
    test_pack_untilize(
        formats,
        dest_acc,
        input_dimensions,
        DestSync.Half,
        0,
        block_ct_dim=block_ct_dim or None,
    )
