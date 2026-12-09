# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.compressed_utils import (
    DEEPSEEK_T420,
    assign_clustered,
    assign_interleaved,
    assign_random,
    generate_exact_assignment,
)
from helpers.llk_params import CustomMmDestLayout, DestSync
from helpers.param_config import parametrize
from helpers.perf.blaze import PERF_MEASUREMENT_AXES
from helpers.tile_constants import DEFAULT_TILE_C_DIM
from test_matmul_custom_compressed import (
    COMPRESSION_GRANULARITY,
    DEEPSEEK_IN0_BLOCKS,
    DEEPSEEK_SHAPES,
    IN0_BLOCK_CASES,
    IN0_BLOCK_FORMATS,
    LAYOUT_SHAPES,
    LAYOUTS,
    MULTI_FORMATS,
    SHAPES,
    SINGLE_FORMATS,
    WIDE_CASES,
    run_tile_compressed,
)

PERF_FORMATS = ("bfp4", "bfp2", "bfp0")
PERF_SEED = 0


def _perf_kwargs(perf_report, run_types, loop_factor, is_perf, compression_case):
    return dict(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        compression_case=compression_case,
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=SINGLE_FORMATS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_single(
    perf_report, shape, formats, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = assign_clustered(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"single:{','.join(formats)}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_random(
    perf_report, shape, formats, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = assign_random(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"random:{','.join(formats)}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_clustered(
    perf_report, shape, formats, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = assign_clustered(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"clustered:{','.join(formats)}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
    interleave_n=[1, 2, 4, 8, 16, 32],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_interleaved(
    perf_report, shape, formats, interleave_n, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = assign_interleaved(
        K, N, formats, COMPRESSION_GRANULARITY, interleave_n
    )
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"interleaved:{','.join(formats)}:n={interleave_n}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    shape=DEEPSEEK_SHAPES,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_deepseek(
    perf_report, shape, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = generate_exact_assignment(K, N, DEEPSEEK_T420, seed=PERF_SEED)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"deepseek:seed={PERF_SEED}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize(
    "M,rt_dim,K,N,dest_layout,dest_sync,in0_format",
    [pytest.param(*case[1:], id=case[0]) for case in IN0_BLOCK_CASES],
)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_matmul_custom_compressed_in0_block(
    perf_report,
    M,
    rt_dim,
    K,
    N,
    dest_layout,
    dest_sync,
    in0_format,
    run_types,
    loop_factor,
    is_perf,
):
    assignment = assign_random(K, N, IN0_BLOCK_FORMATS, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        dest_layout=dest_layout,
        dest_sync=dest_sync,
        rt_dim=rt_dim,
        in0_format=in0_format,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"in0_block:random:{','.join(IN0_BLOCK_FORMATS)}:in0={in0_format.name}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    shape=DEEPSEEK_SHAPES,
    in0_block=DEEPSEEK_IN0_BLOCKS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_deepseek_in0_block(
    perf_report, shape, in0_block, run_types, loop_factor, is_perf
):
    _, K, N = shape
    M, rt_dim, in0_format = in0_block
    assignment = generate_exact_assignment(K, N, DEEPSEEK_T420, seed=PERF_SEED)
    ct = N // DEFAULT_TILE_C_DIM
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        dest_layout=CustomMmDestLayout.Default,
        dest_sync=DestSync.Half if rt_dim * ct <= 8 else DestSync.Full,
        rt_dim=rt_dim,
        in0_format=in0_format,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"deepseek:seed={PERF_SEED}:in0={in0_format.name}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    shape=LAYOUT_SHAPES,
    dest_layout=LAYOUTS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_matmul_custom_compressed_layouts(
    perf_report, shape, dest_layout, run_types, loop_factor, is_perf
):
    M, K, N = shape
    assignment = assign_random(K, N, PERF_FORMATS, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        dest_layout=dest_layout,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"layouts:{','.join(PERF_FORMATS)}",
        ),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize(
    "M,K,N,dest_layout,dest_sync",
    [pytest.param(*case[1:], id=case[0]) for case in WIDE_CASES],
)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_matmul_custom_compressed_wide(
    perf_report, M, K, N, dest_layout, dest_sync, run_types, loop_factor, is_perf
):
    assignment = assign_random(K, N, PERF_FORMATS, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        dest_layout=dest_layout,
        dest_sync=dest_sync,
        **_perf_kwargs(
            perf_report,
            run_types,
            loop_factor,
            is_perf,
            f"wide:random:{','.join(PERF_FORMATS)}",
        ),
    )
