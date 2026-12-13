# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Fused multiply + reduce-to-scalar LLK test (experimental, Blackhole only).

Exercises the experimental ``mul_reduce_scalar`` LLKs
(``llk_math_mul_reduce_scalar.h`` / ``llk_unpack_mul_reduce_scalar.h``):

    result = sum_over_all_tiles_and_elements(A * B)

stored in element ``[0]`` of the output tile. Per the op's contract (Compute
API doc + on-silicon gtest), only element ``[0]`` is defined — the packer's
other lanes are unspecified — so the test validates the reduced scalar alone.

Kernel B is held at 1.0 (matching the on-silicon gtest and the
``fuser_config/fpu_reduce_scalar.yaml`` recipe), so the multiply reduces to
``sum(A)``. Coverage: bf16 (num_tiles up to 8, the DEST half-sync capacity)
plus native fp32 DEST (up to 4 tiles), for LoFi/HiFi2/HiFi4, across the full 32x32
tile (num_faces=4) and the 16x32 (num_faces=2) / 16x16 (num_faces=1) "tiny
tiles" (mirroring the on-silicon MulReduceScalarTinyTile gtest suite), plus
1x32 to 8x32 tiles with short faces, which the gtest does not cover.

The element-wise op is a parameter. For ELWADD and ELWSUB, B ~ U[0, 0.25],
so the sum stays positive and away from cancellation.
"""

import torch
from conftest import blackhole_only
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import FidelityMasking
from helpers.llk_params import (
    DestAccumulation,
    MathFidelity,
    MathOperation,
    format_dict,
)
from helpers.param_config import parametrize
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_variant_parameters import (
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    TEST_FACE_DIMS,
    TILE_COUNT,
)
from helpers.tile_constants import MAX_TILE_ELEMENTS
from helpers.tile_shape import construct_tile_shape
from helpers.utils import Tolerance, tolerances

# Inputs are always bf16; only the DEST/output precision varies.
FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
]

# Full 32x32 tile (4 faces) plus the tiny tiles: 16x32 (2 faces, num_faces=2)
# and 16x16 (1 face, num_faces=1), and 1x32 to 8x32 tiles with short faces.
# The reduce collapses every element to [0] regardless of tile geometry.
TILE_DIMENSIONS = [[32, 32], [16, 32], [16, 16], [1, 32], [2, 32], [4, 32], [8, 32]]

# LoFi is the fidelity DeepSeek's RMSNorm runs this op at; HiFi2/HiFi4 cover the
# higher-precision builds.
MATH_FIDELITIES = [MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi4]

# Stale-row poison for SrcA and SrcB (see mul_reduce_scalar_test.cpp).
POISON_TILES = 2
SRCA_POISON_VALUE = 100.0
SRCB_POISON_VALUE = 25.0


GOLDEN_OPS = {
    MathOperation.Elwmul: torch.mul,
    MathOperation.Elwadd: torch.add,
    MathOperation.Elwsub: torch.sub,
}

# With an fp32 DEST the golden matches the card bit for bit, so the check can
# be far tighter than the shared 5%. LoFi sits 3-5% below the exact sum, so this
# tolerance tells LoFi from HiFi. A bf16 DEST keeps the shared tolerance: its
# per-step rounding leaves up to ~2.3% of residual.
TOLERANCES = {
    DataFormat.Float16_b: tolerances[DataFormat.Float16_b],
    DataFormat.Float32: Tolerance(atol=0.01, rtol=0.005),
}

FIDELITY_PHASES = {
    MathFidelity.LoFi: 1,
    MathFidelity.HiFi2: 2,
    MathFidelity.HiFi3: 3,
    MathFidelity.HiFi4: 4,
}


class MulReduceScalarGolden(FidelityMasking):
    """Reference model of the kernel's three FPU passes, with fidelity masking.

    1. Element-wise: C = A op B, written to DEST. Only ELWMUL takes fidelity
       phases. The kernel runs ELWADD and ELWSUB at LoFi, and add/sub do not
       mask their operands.
    2. Column reduce: MOVD2A copies each tile from DEST into SrcA at the bf16
       math format, truncating an fp32 DEST. Each face is GAPOOLed against a
       SrcB of ones, every fidelity phase masks the SrcA mantissa, and the 16
       per-column sums accumulate in DEST[0].
    3. Scalar collapse: the 16 column sums go back through SrcB/SrcA at bf16
       and through one more GAPOOL, so they are masked a second time.

    At LoFi each mask keeps the hidden bit plus 4 mantissa bits, so steps 2 and
    3 each truncate the result low by up to 2^-4. A plain fp32 sum misses this.
    With an fp32 DEST this model matched the Blackhole card bit for bit on
    every variant of the sweep. A bf16 DEST also rounds each accumulation step,
    which leaves up to ~2.3% of residual against this model.
    """

    # The kernel configures SrcA/SrcB at the bf16 input format for both DEST modes.
    SRC_FORMAT = DataFormat.Float16_b

    def _to_src(self, dest):
        """MOVD2A/MOVD2B: DEST -> bf16 source register, truncating fp32."""
        bits = dest.to(torch.float32).contiguous().view(torch.int32) & ~0xFFFF
        return bits.view(torch.float32)

    def _gapool(self, operand, phases):
        """One GAPOOL against a SrcB of ones: per-column sums of the masked
        SrcA rows, one partial per fidelity phase, as DEST accumulates them."""
        operand = self._to_src(operand)
        ones = torch.ones_like(operand)
        for phase in range(phases):
            masked, ones_masked = self._apply_fidelity_masking(
                self.SRC_FORMAT, operand, ones, phase
            )
            yield (masked.to(torch.float32) * ones_masked.to(torch.float32)).sum(dim=0)

    def __call__(
        self, src_a, src_b, mathop, math_fidelity, formats, face_r_dim
    ) -> float:
        phases = FIDELITY_PHASES[math_fidelity]
        dest_acc = dest_acc_for(formats.output_format) == DestAccumulation.Yes
        dest_dtype = torch.float32 if dest_acc else torch.bfloat16

        # 1. Element-wise phase into DEST.
        if mathop == MathOperation.Elwmul:
            product = torch.zeros(src_a.shape, dtype=torch.float32)
            for phase in range(phases):
                masked_a, masked_b = self._apply_fidelity_masking(
                    formats.input_format, src_a, src_b, phase
                )
                product += masked_a.to(torch.float32) * masked_b.to(torch.float32)
        else:
            product = GOLDEN_OPS[mathop](
                src_a.to(torch.float32), src_b.to(torch.float32)
            )
        dest = product.to(dest_dtype)

        # 2. Column reduce: one GAPOOL per face of face_r_dim rows by 16
        # columns, accumulated into DEST[0]. Only the per-column grouping
        # matters for the result; the face order sets the DEST rounding order.
        column_sums = torch.zeros(16, dtype=dest_dtype)
        for face in dest.view(-1, face_r_dim, 16):
            for partial in self._gapool(face, phases):
                column_sums = (column_sums.to(torch.float32) + partial).to(dest_dtype)

        # 3. Scalar collapse: the transposed column sums are GAPOOLed once more.
        scalar = torch.zeros(1, dtype=dest_dtype)
        for partial in self._gapool(column_sums.view(16, 1), phases):
            scalar = (scalar.to(torch.float32) + partial).to(dest_dtype)
        return float(scalar.item())


def _num_tiles_for_format(formats):
    """DEST half-sync holds 8 bf16 tiles or 4 fp32 tiles; every multiply-phase
    product must be resident before the reduce phase consumes it. The cap is in
    DEST tile-slots, so it applies to tiny tiles too (matching the gtest)."""
    return (
        [1, 2, 3, 4]
        if dest_acc_for(formats.output_format) == DestAccumulation.Yes
        else [1, 2, 3, 7, 8]
    )


# mul_reduce_scalar is a Blackhole-only experimental LLK
@blackhole_only
@parametrize(
    formats=FORMATS,
    math_fidelity=MATH_FIDELITIES,
    num_tiles=_num_tiles_for_format,
    tile_dimensions=TILE_DIMENSIONS,
    mathop=list(GOLDEN_OPS),
)
def test_mul_reduce_scalar(
    formats,
    math_fidelity,
    num_tiles,
    tile_dimensions,
    mathop,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    tile_shape = construct_tile_shape(tile_dimensions)
    elements_per_tile = tile_shape.total_tile_size()
    dest_acc = dest_acc_for(formats.output_format)
    input_dimensions = [num_tiles * tile_dimensions[0], tile_dimensions[1]]

    # A ~ U[0, 1] mirrors the on-silicon gtest and keeps the accumulated sum
    # well inside bf16's dynamic range for the larger tile counts. Passing
    # tile_dimensions puts the generator in dense mode (real tiny-tile layout).
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
        spec_A=StimuliSpec.uniform(low=0.0, high=1.0),
        spec_B=StimuliSpec.uniform(low=0.0, high=0.25),
    )
    # ELWMUL: B == 1.0 everywhere (matching the gtest and fpu_reduce_scalar.yaml):
    # A * B == A, so the fused op reduces to sum(A) over all tiles/elements.
    # ELWADD and ELWSUB keep B ~ U[0, 0.25] (see the module docstring).
    if mathop == MathOperation.Elwmul:
        src_B = torch.ones(
            tile_cnt_B * elements_per_tile, dtype=format_dict[formats.input_format]
        )

    golden_scalar = None
    if not is_perf:
        golden_scalar = MulReduceScalarGolden()(
            src_A, src_B, mathop, math_fidelity, formats, tile_shape.face_r_dim
        )

    # The SrcA poison, then the SrcB poison, follow the input tiles in buffer_A as full tiles.
    poison = torch.cat(
        [
            torch.full((POISON_TILES * MAX_TILE_ELEMENTS,), value, dtype=src_A.dtype)
            for value in (SRCA_POISON_VALUE, SRCB_POISON_VALUE)
        ]
    )

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=dict(
            test_name="sources/mul_reduce_scalar_test.cpp",
            formats=formats,
            templates=[
                MATH_FIDELITY(math_fidelity),
                MATH_OP(mathop=mathop),
            ],
            runtimes=[
                TILE_COUNT(num_tiles),
                NUM_FACES_R_DIM(tile_shape.num_faces_r_dim, tile_shape.num_faces_r_dim),
                NUM_FACES_C_DIM(tile_shape.num_faces_c_dim, tile_shape.num_faces_c_dim),
                TEST_FACE_DIMS(face_r_dim=tile_shape.face_r_dim),
            ],
            variant_stimuli=StimuliConfig(
                torch.cat([src_A, poison]),
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A + len(poison) // elements_per_tile,
                tile_count_B=tile_cnt_B,
                tile_count_res=1,
                num_faces=tile_shape.total_num_faces(),
                face_r_dim=tile_shape.face_r_dim,
                tile_dimensions=tile_dimensions,
                use_dense_tile_dimensions=True,
                sfpu=False,
            ),
            dest_acc=dest_acc,
        ),
    )
    if is_perf:
        return
    res_from_L1 = outcome.result

    assert (
        len(res_from_L1) == elements_per_tile
    ), f"Expected one {elements_per_tile}-element output tile, got {len(res_from_L1)}"

    # The reduced scalar lives in element [0]; every other lane is unspecified.
    device_scalar = float(res_from_L1[0])
    tol = TOLERANCES[formats.output_format]
    assert abs(device_scalar - golden_scalar) <= tol.atol + tol.rtol * abs(
        golden_scalar
    ), (
        f"mul_reduce_scalar mismatch: device={device_scalar} golden={golden_scalar} "
        f"(op={mathop.name}, num_tiles={num_tiles}, tile={tile_dimensions}, fidelity={math_fidelity.name})"
    )
