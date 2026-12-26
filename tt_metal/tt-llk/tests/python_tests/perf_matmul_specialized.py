# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    Transpose,
)
from helpers.perf.blaze import execute_llk
from helpers.perf.core import PerfReport
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_ROW_MOP,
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

pytestmark = pytest.mark.skipif(
    get_chip_architecture() != ChipArchitecture.BLACKHOLE,
    reason="Blackhole-only specialized matmul LLKs",
)


@dataclass
class MATMUL_SPEC_MODE(TemplateParameter):
    mode: int

    def convert_to_cpp(self) -> str:
        return f"#define MATMUL_SPEC_MODE {self.mode}"


@dataclass
class SPEC_MATMUL_CONFIG(TemplateParameter):
    ct_dim: int
    rt_dim: int
    kt_dim: int
    row_mop: bool = False
    k_gt_1: bool = False
    in0_fmt: DataFormat | None = None
    in1_fmt: DataFormat | None = None
    dst_fmt: DataFormat | None = None

    def convert_to_cpp(self) -> str:
        def _fmt(f):
            return f"DataFormat::{f.name}" if f is not None else "DataFormat::Invalid"

        return "\n".join(
            [
                f"#define SPEC_CT_DIM {self.ct_dim}",
                f"#define SPEC_RT_DIM {self.rt_dim}",
                f"#define SPEC_KT_DIM {self.kt_dim}",
                f"#define SPEC_ROW_MOP {'true' if self.row_mop else 'false'}",
                f"#define SPEC_K_GT_1 {'true' if self.k_gt_1 else 'false'}",
                f"#define SPEC_IN0_FMT {_fmt(self.in0_fmt)}",
                f"#define SPEC_IN1_FMT {_fmt(self.in1_fmt)}",
                f"#define SPEC_DST_FMT {_fmt(self.dst_fmt)}",
            ]
        )


def _run_perf_pair(
    perf_report,
    mode: int,
    label: str,
    fmt: InputOutputFormat,
    acc: DestAccumulation,
    sync: DestSync,
    fid: MathFidelity,
    rt: int,
    ct: int,
    kt: int,
    loop_factor: int = 64,
    in0_tile_dims=(32, 32),
    in1_tile_dims=(32, 32),
):
    in0_r, in0_c = in0_tile_dims
    in1_r, in1_c = in1_tile_dims
    dims_a = [rt * in0_r, kt * in0_c]
    dims_b = [kt * in1_r, ct * in1_c]
    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, cnt_A, src_B, cnt_B = generate_stimuli(
        fmt.input_format,
        dims_a,
        fmt.input_format,
        dims_b,
        spec_A=spec,
        spec_B=spec,
    )
    til_A = (
        src_A
        if fmt.input_format == DataFormat.Bfp8_b
        else tilize_block(src_A, dims_a, fmt.input_format)
    )
    til_B = (
        src_B
        if fmt.input_format == DataFormat.Bfp8_b
        else tilize_block(src_B, dims_b, fmt.input_format)
    )
    out_tiles = rt * ct
    num_faces_a = (in0_r // 16) * (in0_c // 16)
    num_faces_b = (in1_r // 16) * (in1_c // 16)
    num_faces_out = (in0_r // 16) * (in1_c // 16)

    def _run_one(test_name, extra_tpls):
        local_report = PerfReport()
        execute_llk(
            is_perf=True,
            perf_report=local_report,
            run_types=[PerfRunType.L1_TO_L1],
            loop_factor=loop_factor,
            test_config_kwargs=dict(
                test_name=test_name,
                formats=fmt,
                templates=extra_tpls
                + [
                    MATH_FIDELITY(fid),
                    THROTTLE_LEVEL(0),
                    DEST_SYNC(sync),
                    UNPACK_TRANS_FACES(Transpose.No),
                    UNPACK_TRANS_WITHIN_FACE(Transpose.No),
                    IN_TILE_DIMS(in0_r, in0_c, in1_r, in1_c),
                    PARTIAL_FACE(
                        partial_a=(in0_r < 32),
                        partial_b=(in1_r < 32),
                        partial_face_pack=(in0_r < 32),
                    ),
                    NUM_FACES(num_faces_a, num_faces_b, num_faces_out),
                    NUM_BLOCKS(1),
                    LOOP_FACTOR(loop_factor),
                    DEST_INDEX(0),
                ],
                runtimes=[
                    TILE_COUNT(out_tiles),
                    CRK_TILE_DIMM(ct, rt, kt),
                    NUM_TILES_IN_BLOCK(out_tiles),
                ],
                variant_stimuli=StimuliConfig(
                    til_A.flatten(),
                    fmt.input_format,
                    til_B.flatten(),
                    fmt.input_format,
                    fmt.output_format,
                    tile_count_A=cnt_A,
                    tile_count_B=cnt_B,
                    tile_count_res=out_tiles,
                ),
                dest_acc=acc,
            ),
        )
        df = local_report.frame()
        out = {}
        mean_col = next(
            (c for c in df.columns if c.startswith("mean(") and "L1_TO_L1" in c),
            next((c for c in df.columns if c.startswith("mean")), None),
        )
        for _, row in df.iterrows():
            m = str(row["marker"])
            if mean_col is not None:
                out[m] = float(row[mean_col])
        return out

    gen = _run_one("sources/matmul_test.cpp", [MATMUL_ROW_MOP(False)])
    spc = _run_one(
        "sources/matmul_specialized_test.cpp",
        [
            MATMUL_SPEC_MODE(mode),
            SPEC_MATMUL_CONFIG(
                ct_dim=ct,
                rt_dim=rt,
                kt_dim=kt,
                row_mop=False,
                k_gt_1=(kt > 1),
                in0_fmt=fmt.input_format,
                in1_fmt=fmt.input_format,
                dst_fmt=fmt.output_format,
            ),
        ],
    )
    gi, gl = gen.get("INIT", 0), gen.get("TILE_LOOP", 0)
    si, sl = spc.get("INIT", 0), spc.get("TILE_LOOP", 0)
    print(
        f"[MODE {mode}] {label:<28} | INIT {gi:6.0f} -> {si:6.0f} ({(si-gi)/max(gi,1)*100:+5.1f}%) | "
        f"LOOP {gl:8.0f} -> {sl:8.0f} ({(sl-gl)/max(gl,1)*100:+5.1f}%)"
    )


@pytest.mark.parametrize(
    "label,fmt,acc,sync,fid,kt",
    [
        (
            "Half 1x1 k=32 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            32,
        ),
        (
            "Half 1x1 k=32 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            32,
        ),
        (
            "Half 1x1 k=32 F16b HiFi2",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.HiFi2,
            32,
        ),
        (
            "Half 1x1 k=4  F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            4,
        ),
        (
            "Full 1x1 k=32 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Full,
            MathFidelity.LoFi,
            32,
        ),
        (
            "Full 1x1 k=32 F16b HiFi4",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Full,
            MathFidelity.HiFi4,
            32,
        ),
    ],
)
def test_perf_matmul_1x1_dedicated(perf_report, label, fmt, acc, sync, fid, kt):
    _run_perf_pair(perf_report, 1, label, fmt, acc, sync, fid, rt=1, ct=1, kt=kt)


@pytest.mark.parametrize(
    "label,fmt,acc,sync,fid,rt,ct,kt",
    [
        (
            "Half 1x2 k=16 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            2,
            16,
        ),
        (
            "Half 2x1 k=16 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            2,
            1,
            16,
        ),
        (
            "Half 2x2 k=16 F16b HiFi2",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.HiFi2,
            2,
            2,
            16,
        ),
        (
            "Half 2x4 k=16 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            2,
            4,
            16,
        ),
        (
            "Half 4x2 k=16 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            4,
            2,
            16,
        ),
        (
            "Half 2x4 k=16 Bfp8 HiFi4",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.HiFi4,
            2,
            4,
            16,
        ),
        (
            "Half 1x8 k=16 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            8,
            16,
        ),
        (
            "Full 2x8 k=16 Bfp8 HiFi4",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Full,
            MathFidelity.HiFi4,
            2,
            8,
            16,
        ),
        (
            "Full 1x16 k=8 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Full,
            MathFidelity.LoFi,
            1,
            16,
            8,
        ),
    ],
)
def test_perf_matmul_block_static(perf_report, label, fmt, acc, sync, fid, rt, ct, kt):
    _run_perf_pair(perf_report, 2, label, fmt, acc, sync, fid, rt=rt, ct=ct, kt=kt)


@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize(
    "label,fmt,acc,sync,fid,rt,ct,kt",
    [
        (
            "Half 1x1 k=32 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            1,
            32,
        ),
        (
            "Half 1x2 k=32 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            2,
            32,
        ),
        (
            "Half 2x1 k=32 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            2,
            1,
            32,
        ),
        (
            "Half 4x2 k=16 Bfp8 LoFi",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            4,
            2,
            16,
        ),
        (
            "Half 8x1 k=16 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            8,
            1,
            16,
        ),
    ],
)
def test_perf_matmul_fused_k(perf_report, mode, label, fmt, acc, sync, fid, rt, ct, kt):
    _run_perf_pair(perf_report, mode, label, fmt, acc, sync, fid, rt=rt, ct=ct, kt=kt)


@pytest.mark.parametrize(
    "label,fmt,acc,sync,fid,rt,ct,kt",
    [
        (
            "Half 1x1 k=8 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            1,
            8,
        ),
        (
            "Half 2x1 k=8 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            2,
            1,
            8,
        ),
        (
            "Half 1x4 k=8 F16b LoFi",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.LoFi,
            1,
            4,
            8,
        ),
        (
            "Half 2x4 k=8 Bfp8 HiFi4",
            InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.HiFi4,
            2,
            4,
            8,
        ),
        (
            "Half 1x8 k=8 F16b HiFi2",
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            DestAccumulation.No,
            DestSync.Half,
            MathFidelity.HiFi2,
            1,
            8,
            8,
        ),
    ],
)
def test_perf_matmul_no_mop_static(perf_report, label, fmt, acc, sync, fid, rt, ct, kt):
    _run_perf_pair(perf_report, 5, label, fmt, acc, sync, fid, rt=rt, ct=ct, kt=kt)
