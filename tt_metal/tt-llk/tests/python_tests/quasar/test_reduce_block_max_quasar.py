# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

# Standalone tt-llk test for the experimental Quasar block reduce_max_row kernel. A block of
# `block_ct_dim` operand tiles (laid out along the width dimension) is row-max reduced into a single
# result tile; `rows_per_dest` blocks share one Dest section (block r -> DEST[r]). Drives the
# runtime-block_ct_dim LLK lib path. After the uninit, a follow-on datacopy checks that the uninit
# cleared the unpack transpose and the pack REDUCE_ROW mask.
# Named after the WH/BH runtime family (test_reduce_block_max_runtime) so the comparer pairs them.
# perf_reduce_block_max_quasar.py reuses test_reduce_block_max_runtime_quasar with is_perf=True.

import pytest
import torch
from helpers.data_format_inference import dest_acc_for, infer_data_formats
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    FoldLayout,
    ReduceSpec,
    get_golden,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PerfRunType,
    ReduceDimension,
    ReducePool,
)
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import (
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    REDUCE_BLOCK_CT_DIM,
    REDUCE_ROWS_PER_DEST,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

# Keep 3 as an example of an odd block_ct_dim.
BLOCK_CT_DIMS = [1, 2, 3, 4, 8, 16]

TILE_DIMENSIONS = [(32, 32), (16, 32), (8, 32), (4, 32)]

# Block reduces per Dest section. The Quasar SDPA reduce_c reduces REDUCE_GRANULARITY rows of a
# Q chunk into DEST[0..granularity) per acquire: the largest divisor of Sq_chunk_t up to
# dst_size / 2 = 4 (bf16 Dest), so 1, 2 or 4. The main sweep crosses the ends with every block width
# and tile shape; the dest-depth test runs all three over several sections.
ROWS_PER_DEST = [1, 2, 4]


def rows_per_dest_for(formats):
    """Main-sweep rows_per_dest: SDPA's Float16_b runs 1 and 4, Float32 input stays at 1."""
    return [1, 4] if formats.input_format == DataFormat.Float16_b else [1]


def _follow_on_tile(tile_size):
    """Operand of the follow-on datacopy: exact in bf16 and not symmetric within a face, so a
    transposed unpack or a REDUCE_ROW-masked pack changes it."""
    return (torch.arange(tile_size) % 128).to(torch.float32)


# Float32 input runs on a 16-bit Dest only; the block max-row LLK static_asserts against a 32-bit Dest.
@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b])
    + [InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b)],
    block_ct_dim=runtime(BLOCK_CT_DIMS),
    tile_dimensions=runtime(TILE_DIMENSIONS),
    rows_per_dest=rows_per_dest_for,
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_acc=lambda formats: [dest_acc_for(formats.output_format)],
)
def test_reduce_block_max_runtime_quasar(
    formats,
    block_ct_dim,
    tile_dimensions,
    rows_per_dest,
    dest_sync,
    dest_acc,
    num_rows=1,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    """*num_rows* Dest sections of *rows_per_dest* blocks of block_ct_dim tiles; each block is
    reduced into its own result tile. ``is_perf=True`` returns after ``configuration.run(perf_report)``.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    tile_shape = construct_tile_shape(tile_dimensions)
    total_rows = num_rows * rows_per_dest

    # Constant tiles (layout-invariant, no tilize), ascending within a row; each row's max is below
    # every earlier row's, so a stale max left in Dest by an earlier row, or a row reduced into the
    # wrong DEST tile, wins and fails.
    tile_size = tile_shape.total_tile_size()
    row_inputs = [
        torch.cat(
            [
                torch.full((tile_size,), 0.1 * (k + 1) + (total_rows - 1 - row))
                for k in range(block_ct_dim)
            ]
        )
        for row in range(total_rows)
    ]
    follow_on = _follow_on_tile(tile_size)
    # The follow-on operand is the tile after the last block (index TILE_CNT).
    src_A = torch.cat(row_inputs + [follow_on])

    # Scaler tile: 1.0 (identity for MAX pool), resident in F0.
    src_B = torch.full((tile_shape.total_tile_size(),), 1)

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight reduce golden")
    if not is_perf and should_compute_direct_golden():
        # Row-max reduce of every tile, MAX-folded across the block into one
        # result tile, once per row of blocks.
        golden = get_golden(ReduceSpec(ReduceDimension.Row, ReducePool.Max), QUASAR)
        num_faces = tile_shape.total_num_faces()
        stimuli_A, stimuli_B = golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
        )
        # The follow-on tile after the blocks is a plain datacopy, checked below.
        reduce_tiles = total_rows * block_ct_dim
        tile_bytes = len(stimuli_A) // (reduce_tiles + 1)
        # A Float32 input does not name its 16-bit Dest family, so pass the one
        # the harness configures.
        dest_format = (
            None
            if dest_acc == DestAccumulation.Yes
            else infer_data_formats(
                formats.input_format, formats.output_format, dest_acc
            ).unpack_A_dst
        )
        golden_tensor = golden.run(
            [stimuli_A[: reduce_tiles * tile_bytes], stimuli_B],
            formats.input_format,
            formats.output_format,
            dest_acc=dest_acc,
            dest_format=dest_format,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            num_faces_r_dim=tile_shape.num_faces_r_dim,
            layout=FoldLayout(block_ct_dim),
        )

    test_config_kwargs = dict(
        test_name="sources/quasar/reduce_block_max_row_quasar_test.cpp",
        formats=formats,
        templates=[
            UNPACKER_ENGINE_SEL(),
            DEST_SYNC(dest_sync),
            REDUCE_ROWS_PER_DEST(rows_per_dest),
            LOOP_FACTOR(loop_factor),
        ],
        runtimes=[
            REDUCE_BLOCK_CT_DIM(block_ct_dim),
            # Operand tiles per loop: perf divides TILE_LOOP by loop_factor * tile_cnt.
            TILE_COUNT(block_ct_dim * total_rows),
            NUM_BLOCKS(num_rows),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(tile_shape.total_num_faces()),
        ],
        variant_stimuli=StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=block_ct_dim * total_rows + 1,
            tile_count_B=1,
            tile_count_res=total_rows + 1,
            num_faces=tile_shape.total_num_faces(),
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=False,
        dest_acc=dest_acc,
    )
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    reduce_datums = total_rows * tile_size
    assert len(res_from_L1) == reduce_datums + tile_size, (
        f"result has {len(res_from_L1)} datums, expected {total_rows} reduced tiles "
        f"and one follow-on tile of {tile_size}"
    )

    res_tensor = result_tensor(
        res_from_L1[:reduce_datums], formats.output_format, golden_tensor
    )

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=tile_shape,
        print_errors=True,
    ), "Assert against golden failed"

    # The follow-on datacopy must return its operand unchanged. The values are exact in every
    # output format, so compare exactly.
    follow_on_res = torch.tensor(res_from_L1[reduce_datums:], dtype=torch.float32)
    mismatched = int((follow_on_res != follow_on).sum())
    assert mismatched == 0, (
        f"follow-on datacopy after the uninit differs in {mismatched} of {tile_size} datums: "
        "the uninit left the unpack transpose or the pack REDUCE_ROW mask set"
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    block_ct_dim=runtime([3, 8]),
    num_rows=runtime(list(DEST_DEPTH_BLOCK_COUNTS)),
    rows_per_dest=ROWS_PER_DEST,
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_reduce_block_max_runtime_dest_depth_quasar(
    formats,
    block_ct_dim,
    num_rows,
    rows_per_dest,
    dest_sync,
):
    """4 and 8 Dest sections of rows_per_dest blocks: block r of a later section reduces into DEST[r]."""
    test_reduce_block_max_runtime_quasar(
        formats,
        block_ct_dim,
        (32, 32),
        rows_per_dest=rows_per_dest,
        dest_sync=dest_sync,
        dest_acc=DestAccumulation.No,
        num_rows=num_rows,
    )
