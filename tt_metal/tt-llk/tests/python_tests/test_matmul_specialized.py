# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
import torch
from helpers.bfp_format_utils import bfp8b_to_float16b
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.device import BootMode
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    FACE_DIM,
    TILE_DIM,
    MatmulGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DestAccumulation,
    DestSync,
    MathFidelity,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import generate_tile_dims
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    convert_to_l1_view,
    generate_face_matmul_data,
    generate_stimuli,
)
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

pytestmark = pytest.mark.skipif(
    get_chip_architecture() != ChipArchitecture.BLACKHOLE,
    reason="Blackhole-only specialized matmul LLKs",
)


@dataclass
class MATMUL_SPEC_MODE(TemplateParameter):
    spec_mode: int

    def convert_to_cpp(self) -> str:
        return f"#define MATMUL_SPEC_MODE {self.spec_mode}"


@dataclass
class SPEC_MATMUL_CONFIG(TemplateParameter):
    spec_ct_dim: int
    spec_rt_dim: int
    spec_kt_dim: int
    spec_row_mop: bool = False
    spec_k_gt_1: bool = False
    spec_in0_fmt: DataFormat | None = None
    spec_in1_fmt: DataFormat | None = None
    spec_dst_fmt: DataFormat | None = None

    def convert_to_cpp(self) -> str:
        def _fmt(f):
            return f"DataFormat::{f.name}" if f is not None else "DataFormat::Invalid"

        return "\n".join(
            [
                f"#define SPEC_CT_DIM {self.spec_ct_dim}",
                f"#define SPEC_RT_DIM {self.spec_rt_dim}",
                f"#define SPEC_KT_DIM {self.spec_kt_dim}",
                f"#define SPEC_ROW_MOP {'true' if self.spec_row_mop else 'false'}",
                f"#define SPEC_K_GT_1 {'true' if self.spec_k_gt_1 else 'false'}",
                f"#define SPEC_IN0_FMT {_fmt(self.spec_in0_fmt)}",
                f"#define SPEC_IN1_FMT {_fmt(self.spec_in1_fmt)}",
                f"#define SPEC_DST_FMT {_fmt(self.spec_dst_fmt)}",
            ]
        )


def _transpose_in1_tiles(src_B, input_B_dimensions):
    rows, cols = input_B_dimensions
    tiles = src_B.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
    return tiles.permute(0, 3, 2, 1).reshape(src_B.shape)


def _run_specialized_matmul(
    mode: int,
    math_fidelity: MathFidelity,
    formats: InputOutputFormat,
    dest_acc: DestAccumulation,
    dest_sync: DestSync,
    rt_dim: int,
    ct_dim: int,
    kt_dim: int,
    transpose: Transpose = Transpose.No,
    throttle_level: int = 0,
    row_mop: bool = False,
    k_gt_1: bool | None = None,
    pass_formats_static: bool = True,
    boot_mode: BootMode = BootMode.DEFAULT,
):
    if k_gt_1 is None:
        k_gt_1 = kt_dim > 1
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

    golden_B, golden_B_format = src_B, formats.input_format
    if transpose == Transpose.Yes:
        if golden_B_format == DataFormat.Bfp8_b:
            golden_B = bfp8b_to_float16b(golden_B, input_B_dimensions)
            golden_B_format = DataFormat.Float16_b
        golden_B = _transpose_in1_tiles(golden_B, input_B_dimensions)

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        golden_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=golden_B_format,
    )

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

    outcome = execute_llk(
        is_perf=False,
        perf_report=None,
        run_types=None,
        loop_factor=1,
        boot_mode=boot_mode,
        test_config_kwargs=dict(
            test_name="sources/matmul_specialized_test.cpp",
            formats=formats,
            templates=[
                MATMUL_SPEC_MODE(mode),
                SPEC_MATMUL_CONFIG(
                    spec_ct_dim=ct_dim,
                    spec_rt_dim=rt_dim,
                    spec_kt_dim=kt_dim,
                    spec_row_mop=row_mop,
                    spec_k_gt_1=k_gt_1,
                    spec_in0_fmt=formats.input_format if pass_formats_static else None,
                    spec_in1_fmt=formats.input_format if pass_formats_static else None,
                    spec_dst_fmt=formats.output_format if pass_formats_static else None,
                ),
                MATH_FIDELITY(math_fidelity),
                THROTTLE_LEVEL(throttle_level),
                DEST_SYNC(dest_sync),
                UNPACK_TRANS_FACES(transpose),
                UNPACK_TRANS_WITHIN_FACE(transpose),
                IN_TILE_DIMS(TILE_DIM, TILE_DIM, TILE_DIM, TILE_DIM),
                PARTIAL_FACE(partial_a=False, partial_b=False, partial_face_pack=False),
                NUM_FACES(4, 4, 4),
                NUM_BLOCKS(1),
                LOOP_FACTOR(1),
                DEST_INDEX(0),
            ],
            runtimes=[
                TILE_COUNT(matmul_dims.output_tile_cnt),
                CRK_TILE_DIMM(
                    matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim
                ),
                NUM_TILES_IN_BLOCK(matmul_dims.output_tile_cnt),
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
        ),
    )

    res = result_tensor(outcome.result, formats.output_format, golden_tensor)
    assert passed_test(golden_tensor, res, formats.output_format)


@pytest.mark.parametrize("math_fidelity", ALL_MATH_FIDELITIES)
@pytest.mark.parametrize(
    "formats,dest_acc",
    [
        (
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
        ),
        (InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b), DestAccumulation.No),
        (
            InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
            DestAccumulation.Yes,
        ),
    ],
)
@pytest.mark.parametrize("dest_sync", [DestSync.Half, DestSync.Full])
@pytest.mark.parametrize("kt_dim", [1, 4, 8])
@pytest.mark.parametrize("transpose", [Transpose.No, Transpose.Yes])
def test_matmul_1x1_dedicated(
    math_fidelity, formats, dest_acc, dest_sync, kt_dim, transpose
):
    _run_specialized_matmul(
        mode=1,
        math_fidelity=math_fidelity,
        formats=formats,
        dest_acc=dest_acc,
        dest_sync=dest_sync,
        rt_dim=1,
        ct_dim=1,
        kt_dim=kt_dim,
        transpose=transpose,
    )


@pytest.mark.parametrize("math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi4])
@pytest.mark.parametrize("throttle_level", [1, 4, 5])
def test_matmul_1x1_throttled(math_fidelity, throttle_level):
    _run_specialized_matmul(
        mode=1,
        math_fidelity=math_fidelity,
        formats=InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        dest_acc=DestAccumulation.No,
        dest_sync=DestSync.Half,
        rt_dim=1,
        ct_dim=1,
        kt_dim=4,
        throttle_level=throttle_level,
    )


@pytest.mark.parametrize(
    "rt_dim,ct_dim,dest_sync",
    [
        (1, 1, DestSync.Half),
        (1, 2, DestSync.Half),
        (2, 1, DestSync.Half),
        (2, 2, DestSync.Half),
        (2, 4, DestSync.Half),
        (4, 2, DestSync.Half),
        (1, 8, DestSync.Half),
        (8, 1, DestSync.Half),
        (2, 8, DestSync.Full),
        (8, 2, DestSync.Full),
        (1, 16, DestSync.Full),
        (16, 1, DestSync.Full),
    ],
)
@pytest.mark.parametrize("math_fidelity", ALL_MATH_FIDELITIES)
@pytest.mark.parametrize(
    "formats,dest_acc",
    [
        (
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
        ),
        (InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b), DestAccumulation.No),
    ],
)
@pytest.mark.parametrize("kt_dim", [1, 4])
def test_matmul_block_static_config(
    rt_dim, ct_dim, dest_sync, math_fidelity, formats, dest_acc, kt_dim
):
    _run_specialized_matmul(
        mode=2,
        math_fidelity=math_fidelity,
        formats=formats,
        dest_acc=dest_acc,
        dest_sync=dest_sync,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=kt_dim,
    )


@pytest.mark.parametrize("rt_dim,ct_dim", [(1, 4), (2, 4), (4, 2)])
@pytest.mark.parametrize("math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi4])
@pytest.mark.parametrize("row_mop", [False, True])
@pytest.mark.parametrize("transpose", [Transpose.No, Transpose.Yes])
def test_matmul_block_static_row_mop_and_transpose(
    rt_dim, ct_dim, math_fidelity, row_mop, transpose
):
    _run_specialized_matmul(
        mode=2,
        math_fidelity=math_fidelity,
        formats=InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        dest_acc=DestAccumulation.No,
        dest_sync=DestSync.Half,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=4,
        row_mop=row_mop,
        transpose=transpose,
    )


@pytest.mark.parametrize("rt_dim,ct_dim", [(1, 4), (2, 2)])
@pytest.mark.parametrize(
    "math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi4]
)
def test_matmul_block_static_f32_runtime_fmts(rt_dim, ct_dim, math_fidelity):
    _run_specialized_matmul(
        mode=2,
        math_fidelity=math_fidelity,
        formats=InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        dest_acc=DestAccumulation.Yes,
        dest_sync=DestSync.Half,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=2,
        pass_formats_static=False,
    )


@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize(
    "rt_dim,ct_dim,dest_sync",
    [
        (1, 1, DestSync.Half),
        (1, 2, DestSync.Half),
        (2, 1, DestSync.Half),
        (2, 4, DestSync.Half),
        (4, 2, DestSync.Half),
        (1, 8, DestSync.Half),
        (8, 1, DestSync.Half),
        (1, 16, DestSync.Full),
        (16, 1, DestSync.Full),
    ],
)
@pytest.mark.parametrize("math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi4])
@pytest.mark.parametrize(
    "formats",
    [
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
    ],
)
@pytest.mark.parametrize("kt_dim", [1, 8])
def test_matmul_fused_k(
    mode, rt_dim, ct_dim, dest_sync, math_fidelity, formats, kt_dim
):
    _run_specialized_matmul(
        mode=mode,
        math_fidelity=math_fidelity,
        formats=formats,
        dest_acc=DestAccumulation.No,
        dest_sync=dest_sync,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=kt_dim,
    )


@pytest.mark.parametrize(
    "rt_dim,ct_dim,dest_sync",
    [
        (1, 1, DestSync.Half),
        (1, 4, DestSync.Half),
        (1, 8, DestSync.Half),
        (2, 1, DestSync.Half),
        (2, 4, DestSync.Half),
        (4, 2, DestSync.Half),
        (4, 3, DestSync.Full),
        (1, 16, DestSync.Full),
    ],
)
@pytest.mark.parametrize(
    "math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi4]
)
@pytest.mark.parametrize(
    "formats",
    [
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
    ],
)
@pytest.mark.parametrize("transpose", [Transpose.No, Transpose.Yes])
def test_matmul_no_mop_static(
    rt_dim, ct_dim, dest_sync, math_fidelity, formats, transpose
):
    _run_specialized_matmul(
        mode=5,
        math_fidelity=math_fidelity,
        formats=formats,
        dest_acc=DestAccumulation.No,
        dest_sync=dest_sync,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=8,
        transpose=transpose,
    )


def _tile_num_faces(tile_r: int, tile_c: int) -> int:
    return (1 if tile_r <= FACE_DIM else 2) * (1 if tile_c <= FACE_DIM else 2)


def _run_specialized_matmul_tiny(
    mode: int,
    math_fidelity: MathFidelity,
    in0_tile: tuple[int, int],
    in1_tile: tuple[int, int],
    rt_dim: int,
    ct_dim: int,
    kt_dim: int,
    dest_sync: DestSync = DestSync.Half,
    boot_mode: BootMode = BootMode.DEFAULT,
):
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    dest_acc = DestAccumulation.No
    in0_r, in0_c = in0_tile
    in1_r, in1_c = in1_tile
    out_r, out_c = in0_r, in1_c

    num_faces_in0 = _tile_num_faces(in0_r, in0_c)
    num_faces_in1 = _tile_num_faces(in1_r, in1_c)
    num_faces = _tile_num_faces(out_r, out_c)

    in0_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    in1_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    in0 = generate_face_matmul_data(
        num_faces=num_faces_in0,
        stimuli_format=formats.input_format,
        input_dimensions=in0_dimensions,
        wide_tile=in0_c > FACE_DIM,
        face_r_dim=in0_r if in0_r < FACE_DIM else FACE_DIM,
    )
    in1 = generate_face_matmul_data(
        num_faces=num_faces_in1,
        stimuli_format=formats.input_format,
        input_dimensions=in1_dimensions,
        wide_tile=in1_c > FACE_DIM,
    )

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        in0,
        in1,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    tilized_in0 = tilize_block(
        in0, dimensions=in0_dimensions, stimuli_format=formats.input_format
    )
    tilized_in1 = tilize_block(
        in1, dimensions=in1_dimensions, stimuli_format=formats.input_format
    )
    tilized_in0_l1_view = convert_to_l1_view(
        tilized_in0, in0_dimensions, tile_dimensions=[in0_r, in0_c]
    )
    tilized_in1_l1_view = convert_to_l1_view(
        tilized_in1, in1_dimensions, tile_dimensions=[in1_r, in1_c]
    )

    tile_cnt_in0 = rt_dim * kt_dim
    tile_cnt_in1 = kt_dim * ct_dim
    output_tile_cnt = rt_dim * ct_dim

    outcome = execute_llk(
        is_perf=False,
        perf_report=None,
        run_types=None,
        loop_factor=1,
        boot_mode=boot_mode,
        test_config_kwargs=dict(
            test_name="sources/matmul_specialized_test.cpp",
            formats=formats,
            templates=[
                MATMUL_SPEC_MODE(mode),
                SPEC_MATMUL_CONFIG(
                    spec_ct_dim=ct_dim,
                    spec_rt_dim=rt_dim,
                    spec_kt_dim=kt_dim,
                    spec_row_mop=False,
                    spec_k_gt_1=kt_dim > 1,
                    spec_in0_fmt=formats.input_format,
                    spec_in1_fmt=formats.input_format,
                    spec_dst_fmt=formats.output_format,
                ),
                MATH_FIDELITY(math_fidelity),
                THROTTLE_LEVEL(0),
                DEST_SYNC(dest_sync),
                UNPACK_TRANS_FACES(Transpose.No),
                UNPACK_TRANS_WITHIN_FACE(Transpose.No),
                IN_TILE_DIMS(in0_r, in0_c, in1_r, in1_c),
                PARTIAL_FACE(
                    partial_a=in0_r < TILE_DIM,
                    partial_b=in1_r < TILE_DIM,
                    partial_face_math=in0_r < FACE_DIM,
                    partial_face_pack=out_r < TILE_DIM,
                ),
                NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
                NUM_BLOCKS(1),
                LOOP_FACTOR(1),
                DEST_INDEX(0),
            ],
            runtimes=[
                TILE_COUNT(output_tile_cnt),
                CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
                NUM_TILES_IN_BLOCK(output_tile_cnt),
            ],
            variant_stimuli=StimuliConfig(
                tilized_in0_l1_view.flatten(),
                formats.input_format,
                tilized_in1_l1_view.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_in0,
                tile_count_B=tile_cnt_in1,
                tile_count_res=output_tile_cnt,
            ),
            dest_acc=dest_acc,
        ),
    )

    torch_format = format_dict[formats.output_format]
    res_tensor = torch.tensor(outcome.result, dtype=torch_format)
    golden_l1 = convert_to_l1_view(
        golden_tensor,
        (in0_dimensions[0], in1_dimensions[1]),
        tile_dimensions=[out_r, out_c],
    )
    assert len(res_tensor) == len(golden_l1)
    num_elements_per_tile = out_r * out_c
    for i in range(output_tile_cnt):
        start = i * (TILE_DIM * TILE_DIM)
        assert passed_test(
            golden_l1[start : start + num_elements_per_tile],
            res_tensor[start : start + num_elements_per_tile],
            formats.output_format,
        ), f"Tile {i}/{output_tile_cnt} mismatch for {in0_tile}x{in1_tile}"


@pytest.mark.parametrize(
    "mode,rt_dim,ct_dim",
    [
        (1, 1, 1),
        (2, 1, 4),
        (2, 2, 4),
        (2, 4, 2),
        (3, 2, 4),
        (5, 1, 1),
        (5, 1, 4),
        (5, 2, 4),
        (5, 4, 2),
    ],
)
@pytest.mark.parametrize(
    "in0_tile,in1_tile",
    [
        ((32, 32), (32, 16)),  # #68586 4-group DEST alternation + linear_dst
        ((16, 32), (32, 32)),  # 2-face short A
        ((16, 32), (32, 16)),  # 1-face output
    ],
)
@pytest.mark.parametrize("math_fidelity", [MathFidelity.LoFi, MathFidelity.HiFi4])
def test_matmul_specialized_tiny_tiles(
    mode, rt_dim, ct_dim, in0_tile, in1_tile, math_fidelity
):
    _run_specialized_matmul_tiny(
        mode=mode,
        math_fidelity=math_fidelity,
        in0_tile=in0_tile,
        in1_tile=in1_tile,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=4,
    )
