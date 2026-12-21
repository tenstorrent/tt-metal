# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Main's matmul math from llk_math_matmul.h and from its copy mm_main_rm (llk_math_matmul_main_rm_lib.h) on the same cells.

Both arms run matmul_test.cpp on the same operands, with one MOP per tile and with the row MOP; the two results must be equal element by element
and both must pass the golden. The copy is a separate source (test_matmul_main_rm_copy_drift.py pins its text); this test pins that it computes the same.
"""

import pytest
import torch
from conftest import blackhole_only
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import generate_tile_dims, matmul_fits_l1
from helpers.perf.blaze import compile_only
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_MAIN_RM_COPY,
    MATMUL_ROW_MOP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    PERF_RUN_TYPE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test

FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]
# (ct, rt, kt): both reuse directions, a single tile, a deeper K, and blocks that fit a 32-bit DEST half
DIMS = [(1, 1, 1), (4, 1, 2), (1, 4, 2), (2, 2, 3), (3, 1, 4), (1, 3, 4)]


def _run(use_copy, row_mop, math_fidelity, formats, dest_acc, dims, stimuli):
    ct_dim, rt_dim, kt_dim = dims
    src_A, tile_cnt_A, src_B, tile_cnt_B, tilized_A, tilized_B = stimuli
    matmul_dims = generate_tile_dims(
        (
            [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
        )
    )
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DestSync.Half),
            THROTTLE_LEVEL(),
            MATMUL_MAIN_RM_COPY(use_copy),
            *([MATMUL_ROW_MOP()] if row_mop else []),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            compile_only(DEST_INDEX()),
            compile_only(PARTIAL_FACE()),
            compile_only(IN_TILE_DIMS()),
            compile_only(NUM_BLOCKS()),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            TILE_COUNT(matmul_dims.rt_dim * matmul_dims.ct_dim * matmul_dims.kt_dim),
            compile_only(UNPACK_TRANS_WITHIN_FACE(Transpose.No)),
            compile_only(NUM_TILES_IN_BLOCK(matmul_dims.rt_dim * matmul_dims.ct_dim)),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )
    return configuration.run().result


@blackhole_only
@pytest.mark.parametrize("row_mop", [False, True], ids=["tile_mop", "row_mop"])
@pytest.mark.parametrize(
    "dest_acc",
    [DestAccumulation.No, DestAccumulation.Yes],
    ids=lambda d: f"acc_{d.name}",
)
@pytest.mark.parametrize(
    "formats", FORMATS, ids=lambda f: f"{f.input_format.name}-{f.output_format.name}"
)
@pytest.mark.parametrize(
    "math_fidelity",
    [MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    ids=lambda m: m.name,
)
@pytest.mark.parametrize("dims", DIMS, ids=lambda d: f"{d[0]}x{d[1]}x{d[2]}")
def test_matmul_main_rm_copy(math_fidelity, formats, dest_acc, dims, row_mop):
    ct_dim, rt_dim, kt_dim = dims
    # a 16-bit DEST half holds 8 tiles, a 32-bit one 4
    if rt_dim * ct_dim > (4 if dest_acc == DestAccumulation.Yes else 8):
        pytest.skip("block does not fit a DEST half")
    if not matmul_fits_l1(formats, rt_dim, ct_dim, kt_dim):
        pytest.skip(f"matmul {rt_dim}x{ct_dim}x{kt_dim} does not fit in L1")

    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]
    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    golden_tensor = get_golden_generator(MatmulGolden)(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )
    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        tilized_A, tilized_B = src_A, src_B
    stimuli = (src_A, tile_cnt_A, src_B, tile_cnt_B, tilized_A, tilized_B)

    torch_format = format_dict[formats.output_format]
    results = {}
    for use_copy in (False, True):
        res = _run(use_copy, row_mop, math_fidelity, formats, dest_acc, dims, stimuli)
        assert len(res) == len(golden_tensor)
        results[use_copy] = torch.tensor(res, dtype=torch_format)
        assert passed_test(
            golden_tensor, results[use_copy], formats.output_format
        ), f"{'copy' if use_copy else 'original'} arm fails against the golden"
    assert torch.equal(
        results[False], results[True]
    ), "main's matmul math and its copy gave different results on the same cell"
