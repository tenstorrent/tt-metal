# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Blackhole matmul cells that build with MATMUL_FORM_KEYS and the block they run (MATMUL_BLOCK), so the keyed branches of matmul_test.cpp compile in a test:
the DEST flip write (MATMUL_KEEP_FLIP_WRITE against matmul_keep_flip_write, a static_assert in the kernel; a cell on main's form, MATMUL_TRUE_MAIN, keeps main's flip write and must not define it) and the unfused post (MATMUL_UNFUSED_POST).
"""

from functools import partial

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
    MATMUL_FORM_KEYS,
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

# math fidelity, formats, DEST accumulate, (rt, ct, kt), unfuse_one_tile:
# the flip write is kept for a Bfp8_b output at LoFi and HiFi2 and not otherwise, and the Bfp8_b to Float32 one tile block at HiFi2 takes main's separate post
FORM_KEY_CELLS = [
    (
        MathFidelity.LoFi,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        (1, 2, 2),
        False,
    ),
    (
        MathFidelity.LoFi,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
        DestAccumulation.No,
        (1, 2, 2),
        False,
    ),
    (
        MathFidelity.HiFi2,
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
        DestAccumulation.No,
        (2, 2, 1),
        False,
    ),
    (
        MathFidelity.HiFi3,
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
        DestAccumulation.No,
        (2, 2, 1),
        False,
    ),
    (
        MathFidelity.HiFi2,
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float32),
        DestAccumulation.Yes,
        (1, 1, 1),
        True,
    ),
    # unfused post cells with a 16-bit DEST: main's section end keeps the base write of the flip
    (
        MathFidelity.HiFi2,
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
        DestAccumulation.No,
        (1, 3, 1),
        True,
    ),
    (
        MathFidelity.HiFi2,
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        DestAccumulation.No,
        (4, 2, 1),
        True,
    ),
]


@blackhole_only
@pytest.mark.parametrize(
    "math_fidelity,formats,dest_acc,dims,unfuse_one_tile",
    FORM_KEY_CELLS,
    ids=[
        f"{cell[0].name}-{cell[1].input_format.name}-{cell[1].output_format.name}-acc_{cell[2].name}-{cell[3][0]}x{cell[3][1]}x{cell[3][2]}"
        for cell in FORM_KEY_CELLS
    ],
)
def test_matmul_form_keys(math_fidelity, formats, dest_acc, dims, unfuse_one_tile):
    rt_dim, ct_dim, kt_dim = dims
    dest_sync = DestSync.Half
    torch_format = format_dict[formats.output_format]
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
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    generate_golden = partial(
        get_golden_generator(MatmulGolden),
        src_A,
        src_B,
        formats.output_format,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )
    golden_tensor = generate_golden(math_fidelity=math_fidelity)
    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        tilized_A = src_A
        tilized_B = src_B

    # the keys with the block the cell runs, as the kernel's static_assert reads them
    keys = [
        key.with_block(ct_dim, rt_dim, kt_dim, dest_acc)
        for key in MATMUL_FORM_KEYS.for_block(
            formats,
            kt_dim,
            ct_dim,
            rt_dim,
            math_fidelity=math_fidelity,
            dest_sync=dest_sync,
            dest_acc=dest_acc,
            unfuse_one_tile=unfuse_one_tile,
        )
    ]
    assert keys, "no form keys on Blackhole"
    assert any(key.unfused_post for key in keys) == unfuse_one_tile
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            *keys,
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            compile_only(DEST_INDEX()),
            compile_only(PARTIAL_FACE()),
            compile_only(IN_TILE_DIMS()),
            compile_only(NUM_BLOCKS()),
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
        uses_pack_api_shim=True,
    )
    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
    # the default tolerance also passes a kernel that runs the LoFi phase only, so above LoFi the result must be nearer the golden of its own fidelity than the LoFi one
    if math_fidelity != MathFidelity.LoFi:
        error = (res_tensor - golden_tensor).abs().mean().item()
        lofi_golden = generate_golden(math_fidelity=MathFidelity.LoFi)
        lofi_error = (res_tensor - lofi_golden).abs().mean().item()
        assert (
            error < lofi_error
        ), f"mean error {error:.4g} against the {math_fidelity.name} golden, {lofi_error:.4g} against the LoFi golden"
