# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    PerfRunType,
    ReducePool,
)
from helpers.param_config import flat_axes, parametrize
from helpers.perf.core import PerfReport
from helpers.perf.schema import LOOP_FACTOR_COLUMN, MARKER, TILE_CNT_COLUMN
from quasar.test_unpack_reduce_col_tilizeA_strided_quasar import (
    PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS,
    UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
)
from quasar.test_unpack_reduce_col_tilizeA_strided_quasar import (
    test_unpack_reduce_col_tilizeA_strided_quasar as run_unpack_reduce_col_tilizeA_strided,
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS,
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_reduce_col_tilizeA_strided_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_unpack_reduce_col_tilizeA_strided(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        pool_type,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# MATH_ISOLATE unpacks no data in its tile loop (it only sets dvalid), so its SrcB scaler is loaded once in INIT. These ids
# run MATH_ISOLATE alone, with no L1_TO_L1 or UNPACK_ISOLATE launch before it, to cover a run that cannot lean on an earlier
# launch's SrcB. They report into a throwaway PerfReport, so no perf sweep records these cells and the module's report
# keeps one column schema. One Max combination per input format keeps the run short.
MATH_ISOLATE_ALONE_COMBINATIONS = [
    combination
    for fmt in (DataFormat.Float16_b, DataFormat.Float32)
    for combination in [
        next(
            c
            for c in PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS
            if c[0].input_format == fmt
            and c[0].output_format == fmt
            and c[4] == ReducePool.Max
        )
    ]
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        MATH_ISOLATE_ALONE_COMBINATIONS,
    ),
    run_types=[[PerfRunType.MATH_ISOLATE]],
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_reduce_col_tilizeA_strided_quasar_math_isolate_alone(
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    report = PerfReport()
    run_unpack_reduce_col_tilizeA_strided(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        pool_type,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=report,
    )

    # The report never leaves this test, so check here what the run measured. MATH_ISOLATE alone: its INIT zone
    # (which holds the SrcB scaler load) and its TILE_LOOP zone are each present once with a cycle count above
    # zero, TILE_LOOP carries the loop factor and tile count that were requested, and no other run type was
    # measured.
    frame = report.frame()
    mean_columns = [c for c in frame.columns if c.startswith("mean(")]
    assert mean_columns and all(
        c.startswith("mean(MATH_ISOLATE") for c in mean_columns
    ), f"only MATH_ISOLATE should have been measured, got {mean_columns}"
    cycles_column = "mean(MATH_ISOLATE)"
    assert (
        cycles_column in frame.columns
    ), f"no {cycles_column} in {list(frame.columns)}"
    for zone in ("INIT", "TILE_LOOP"):
        rows = frame[frame[MARKER] == zone]
        assert len(rows) == 1, f"expected one {zone} row, got {len(rows)}"
        assert rows[cycles_column].iloc[0] > 0, f"{zone} cycle count is not above zero"
    tile_loop = frame[frame[MARKER] == "TILE_LOOP"]
    expected_tiles = (input_dimensions[0] // tile_dimensions[0]) * (
        input_dimensions[1] // tile_dimensions[1]
    )
    assert tile_loop[LOOP_FACTOR_COLUMN].iloc[0] == loop_factor
    assert tile_loop[TILE_CNT_COLUMN].iloc[0] == expected_tiles


# The profiler marker ids hash __FILE__ and __LINE__ of each zone. The kernel source keeps the lines the zones had before the
# MATH_ISOLATE blocks were added with `#line` directives, so the ELFs of the other run types keep their marker ids. These
# are those lines, per thread and zone. The test below reads the kernel source (no compile, no device), applies the `#line`
# directives and compares: an edit that moves a zone, or a `#line` value that is out of step, fails here. Update the table
# only when the marker ids are meant to change, and recompute all four `#line` values then.
STRIDED_KERNEL_ZONE_LINES = {
    ("LLK_TRISC_UNPACK", "INIT"): 43,
    ("LLK_TRISC_UNPACK", "TILE_LOOP"): 61,
    ("LLK_TRISC_MATH", "INIT"): 121,
    ("LLK_TRISC_MATH", "TILE_LOOP"): 137,
    ("LLK_TRISC_PACK", "INIT"): 198,
    ("LLK_TRISC_PACK", "TILE_LOOP"): 219,
}


@pytest.mark.quasar
def test_strided_reduce_kernel_zone_lines():
    source = (
        Path(__file__).resolve().parents[2]
        / "sources"
        / "quasar"
        / "unpack_reduce_col_tilizeA_strided_quasar_test.cpp"
    )
    zone_lines = {}
    thread = None
    delta = 0
    line_directives = 0
    for number, text in enumerate(source.read_text().splitlines(), start=1):
        thread_match = re.match(r"#ifdef (LLK_TRISC_\w+)", text)
        if thread_match:
            thread = thread_match.group(1)
        line_match = re.match(r"#line (\d+)", text)
        if line_match:
            # The next physical line gets the number in the directive.
            delta = int(line_match.group(1)) - (number + 1)
            line_directives += 1
            continue
        zone_match = re.search(r'START_PERF_MEASURE\("(\w+)"\)', text)
        if zone_match:
            zone_lines[(thread, zone_match.group(1))] = number + delta
    assert (
        line_directives == 4
    ), f"expected four #line directives, got {line_directives}"
    assert zone_lines == STRIDED_KERNEL_ZONE_LINES, (
        "profiler marker lines of the strided reduce kernel moved; recompute all four #line values "
        f"so the zone lines match {STRIDED_KERNEL_ZONE_LINES}, got {zone_lines}"
    )
