# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_untilize_common import (
    FAST_UNTILIZE_CT_DIMS,
    FAST_UNTILIZE_RT_DIMS,
    fast_untilize_dest_acc_modes,
    fast_untilize_formats,
)
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.format_config import DataFormat
from helpers.llk_params import (
    DestSync,
    PackUntilizeBenchmark,
    PerfRunType,
)
from helpers.param_config import input_output_formats, parametrize
from test_pack_untilize import (
    PACK_UNTILIZE_FULL_TILE,
    PACK_UNTILIZE_TINY_CT_DIMS,
    PACK_UNTILIZE_TINY_RT_DIMS,
    PACK_UNTILIZE_WIDE_CT_DIMS,
    PACK_UNTILIZE_WIDE_RT_DIMS,
    pack_untilize_block_ct_dim,
    pack_untilize_tile_dimensions,
)
from test_pack_untilize import test_pack_untilize as run_pack_untilize

STANDARD_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ]
)
PACK_UNTILIZE_RUN_TYPES = [
    PerfRunType.L1_TO_L1,
    PerfRunType.UNPACK_ISOLATE,
    PerfRunType.MATH_ISOLATE,
    PerfRunType.PACK_ISOLATE,
]


def pack_untilize_benchmarks():
    benchmarks = [PackUntilizeBenchmark.Standard]
    if get_chip_architecture() == ChipArchitecture.BLACKHOLE:
        benchmarks.append(PackUntilizeBenchmark.FastUntilizeBaseline)
    return benchmarks


def pack_untilize_formats(benchmark):
    return (
        STANDARD_FORMATS
        if benchmark == PackUntilizeBenchmark.Standard
        else fast_untilize_formats()
    )


def pack_untilize_dest_acc_modes(benchmark, formats):
    if benchmark == PackUntilizeBenchmark.Standard:
        return get_valid_dest_accumulation_modes(formats)
    return fast_untilize_dest_acc_modes(formats)


def pack_untilize_perf_tile_dimensions(benchmark, formats):
    if benchmark == PackUntilizeBenchmark.Standard:
        return pack_untilize_tile_dimensions(formats)
    return [PACK_UNTILIZE_FULL_TILE]


def pack_untilize_rt_dims(benchmark, tile_dimensions):
    if tile_dimensions != PACK_UNTILIZE_FULL_TILE:
        return PACK_UNTILIZE_TINY_RT_DIMS
    if benchmark == PackUntilizeBenchmark.Standard:
        return list(range(1, 9))
    return FAST_UNTILIZE_RT_DIMS


def pack_untilize_ct_dims(benchmark, tile_dimensions, full_rt_dim):
    if tile_dimensions != PACK_UNTILIZE_FULL_TILE:
        return PACK_UNTILIZE_TINY_CT_DIMS
    if benchmark == PackUntilizeBenchmark.Standard:
        wide = (
            PACK_UNTILIZE_WIDE_CT_DIMS
            if full_rt_dim in PACK_UNTILIZE_WIDE_RT_DIMS
            else []
        )
        return list(range(1, 9)) + wide
    return FAST_UNTILIZE_CT_DIMS


@pytest.mark.perf
@parametrize(
    benchmark=pack_untilize_benchmarks,
    formats=pack_untilize_formats,
    dest_acc=pack_untilize_dest_acc_modes,
    tile_dimensions=pack_untilize_perf_tile_dimensions,
    full_rt_dim=pack_untilize_rt_dims,
    full_ct_dim=pack_untilize_ct_dims,
    dest_sync=[DestSync.Half],
    run_types=[PACK_UNTILIZE_RUN_TYPES],
    # 32 like perf_pack_untilize_quasar and the loop_factor=32 rows of
    # perf_fast_untilize, so paired rows amortize the loop's fixed cost alike.
    loop_factor=[32],
    compile_time_formats=lambda benchmark: [
        benchmark == PackUntilizeBenchmark.FastUntilizeBaseline
    ],
    is_perf=[True],
)
def test_perf_pack_untilize(
    perf_report,
    benchmark,
    formats,
    dest_acc,
    tile_dimensions,
    full_rt_dim,
    full_ct_dim,
    dest_sync,
    run_types,
    loop_factor,
    compile_time_formats,
    is_perf,
):
    block_ct_dim = pack_untilize_block_ct_dim(formats, dest_acc, full_ct_dim, dest_sync)
    dimensions = [full_rt_dim * tile_dimensions[0], full_ct_dim * tile_dimensions[1]]

    run_pack_untilize(
        formats,
        dest_acc,
        tile_dimensions,
        dimensions,
        dest_sync,
        tile_dst_ct_offset=0,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        block_ct_dim=block_ct_dim,
        compile_time_formats=compile_time_formats,
        benchmark=benchmark,
    )
