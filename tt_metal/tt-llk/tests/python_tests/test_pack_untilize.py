# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_untilize_common import FAST_UNTILIZE_EXTENDED_CT_DIMS, FAST_UNTILIZE_RT_DIMS
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import (
    effective_dest_acc,
    infer_data_formats,
    unpacks_to_dest,
)
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    UntilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PackUntilizeBenchmark,
    PerfRunType,
)
from helpers.param_config import (
    input_output_formats,
    max_dest_tiles,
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
    TILE_COUNT,
    TILE_DST_CT_OFFSET,
    generate_input_dim,
)
from helpers.utils import passed_test, result_tensor

# Rows wider than one Dest section, as production untilizes them (up to 16 tiles), at
# the row counts fast untilize sweeps. Shared with perf_pack_untilize.py.
PACK_UNTILIZE_WIDE_RT_DIMS = FAST_UNTILIZE_RT_DIMS
PACK_UNTILIZE_WIDE_CT_DIMS = FAST_UNTILIZE_EXTENDED_CT_DIMS
# _llk_pack_untilize_init_ static_asserts block_ct_dim <= 8.
PACK_UNTILIZE_MAX_BLOCK_CT_DIM = 8


def pack_untilize_block_ct_dim(formats, dest_acc, full_ct_dim, dest_sync=DestSync.Half):
    """Largest block that divides the row and fits one Dest section at the Dest
    width the kernel runs with (the kernel static_asserts both)."""
    dest_acc = effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
    cap = min(max_dest_tiles(dest_acc, dest_sync), PACK_UNTILIZE_MAX_BLOCK_CT_DIM)
    return max(d for d in range(1, min(full_ct_dim, cap) + 1) if full_ct_dim % d == 0)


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
    input_dimensions=[[64, 64], [32, 128], [128, 128], [32, 64]]
    + [
        [rt * 32, ct * 32]
        for rt in PACK_UNTILIZE_WIDE_RT_DIMS
        for ct in PACK_UNTILIZE_WIDE_CT_DIMS
    ],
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

    full_ct_dim = input_dimensions[1] // TILE_DIMENSIONS[1]
    if block_ct_dim is None:
        block_ct_dim = pack_untilize_block_ct_dim(
            formats, dest_acc, full_ct_dim, dest_sync
        )
    multi_block_row = block_ct_dim < full_ct_dim

    # #1063 was reported at [96, 288] and guarded at [64, 512]: both are multi-block rows.
    if TestConfig.WITH_COVERAGE and multi_block_row:
        pytest.skip(
            "Skipping multi-block rows in coverage mode, check issue: #1063 on TT-LLK repo"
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

    # TODO: Checkout issue #1405 on tt-llk. It fails on rows split into blocks of 6 or
    # 8 tiles (first seen at [64, 512]); blocks of up to 4 tiles pass.
    if (
        get_chip_architecture() == ChipArchitecture.WORMHOLE
        and formats.input_format
        in (DataFormat.Float16_b, DataFormat.Float16, DataFormat.Bfp8_b)
        and formats.output_format == DataFormat.Float32
        and dest_acc == DestAccumulation.No
        and multi_block_row
        and block_ct_dim > 4
    ):
        pytest.skip(
            "Wormhole pack_untilize does not support this format combination on rows split into blocks of more than 4 tiles."
        )

    # Blackhole rounds the row slice a block writes up to 64 B with zeros. A slice of an
    # odd number of 1 B Fp8_e4m3 tiles ends 32 B short, so the row's last block zeroes
    # the first tile of the next row, which an earlier block already wrote.
    block_row_bytes = block_ct_dim * TILE_DIMENSIONS[1] * formats.output_format.size
    if multi_block_row and block_row_bytes % 64 != 0:
        pytest.skip(
            "Blackhole pack_untilize overwrites the next row when a block's row slice is not a multiple of 64 B."
        )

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

    functional_unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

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
        "unpack_to_dest": (
            # Match perf_fast_untilize: its Float32 baseline unpacks through
            # SrcA and performs A2D datacopy instead of unpacking to Dest.
            False
            if benchmark == PackUntilizeBenchmark.FastUntilizeBaseline
            else functional_unpack_to_dest
        ),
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

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
