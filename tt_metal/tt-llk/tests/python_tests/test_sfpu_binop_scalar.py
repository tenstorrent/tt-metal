# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import skip_if_32bit_input_without_dest_acc
from helpers.format_config import DataFormat
from helpers.golden_generators import ScalarBinopGolden, get_golden_generator
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    MathOperation,
    PerfRunType,
    Transpose,
    VectorMode,
    format_dict,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_accuracy_budget import assert_against_contract
from helpers.sfpu_domains import (
    SPECIALS_READY_OPS,
    edge_spec,
    specials_after_nan_sign_gate,
    specials_safe,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    calculate_tile_and_face_counts,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    APPROX_MODE,
    ITERATIONS,
    LOOP_FACTOR,
    NUM_FACES,
    SFPU_BINOP_MODE,
    SFPU_UNARY_SCALAR,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    VECTOR_MODE,
    fp32_bits,
)
from helpers.tile_constants import MAX_FACE_ELEMENTS, MAX_TILE_ELEMENTS

# The scalar is a swept axis: zero, unity, a sign flip, a large multiplier, and a value
# small enough to matter against the tolerance. Kept deliberately small -- inputs are
# uniform(-1, 1), so |scalar| <= 8 keeps every op's result inside the range where the
# default bf16 tolerance is meaningful.
#
# Split across two tests rather than swept in one: the full axis is 6 scalars x 5 ops x
# 2 formats x 2 dest modes, which is more hardware variants than presubmit should spend on
# one kernel parameter. Presubmit drives the ops at a single representative scalar and the
# remaining values run nightly.
_PRESUBMIT_SCALAR = 2.0

#: The approximation mode this kernel compiles, and so the one its contract names.
_APPROX_MODE = ApproximationMode.No
_SCALARS = (0.0, 1.0, 2.0, -2.0, 8.0, 0.25)
_NIGHTLY_SCALARS = tuple(s for s in _SCALARS if s != _PRESUBMIT_SCALAR)

# ScalarDiv is the one op whose scalar is not the value the kernel sees: the host inverts the
# divisor at compile time and the kernel only multiplies, so `d` never reaches the device.
# That also means a divide-by-zero cannot be reached through this op at all -- 1/0 would be
# computed on the host -- so 0.0 is not a legal divisor here rather than an untested edge.
_ZERO_DIVISOR_UNREACHABLE = (
    "ScalarDiv inverts the divisor on the host; d=0 is not a device path"
)


def _scalar_bits_for(mathop, scalar):
    """The 32-bit pattern the kernel is given for *mathop* at *scalar*."""
    if mathop == MathOperation.ScalarDiv:
        return fp32_bits(1.0 / scalar)
    return fp32_bits(scalar)


# Keep inputs small and bounded so the bf16 result stays accurate across all five scalar
# ops (add/sub/mul/div/rsub) and both dest-accumulation modes.
_DEFAULT_TENSOR_SPEC = StimuliSpec.uniform(low=-1.0, high=1.0)

# The faces each VectorMode makes the SFPU dispatch process. The other faces keep
# the datacopied input.
_PROCESSED_FACES = {
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.RC: (0, 1, 2, 3),
}


def _processed_mask(vector_mode, num_elements):
    """Bool mask over the flat, tile- and face-ordered operand: True where the op ran."""
    face = (torch.arange(num_elements) % MAX_TILE_ELEMENTS) // MAX_FACE_ELEMENTS
    return torch.isin(face, torch.tensor(_PROCESSED_FACES[vector_mode]))


def _run_sfpu_binop_scalar(
    formats,
    dest_acc,
    mathop,
    scalar=_PRESUBMIT_SCALAR,
    input_dimensions=[32, 32],
    spec_A=None,
    vector_mode=VectorMode.RC,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    iterations=8,
):
    """Drive one scalar binop variant.

    Functional runs use ``spec_A`` (or the default bounded tensor), generate a golden,
    and check the full result. Perf runs require ``perf_report`` and skip stimuli,
    golden generation, and result checks, so ``spec_A`` is ignored.

    ``vector_mode`` selects the faces the op runs on; the other faces must come back
    as the datacopied input. ``input_dimensions`` and ``loop_factor`` set the shared
    kernel's tile and outer loops. ``run_types`` selects measured perf paths. ``iterations`` is a catalog
    placeholder; the SFPU operation itself uses eight iterations per face.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    scalar_bits = _scalar_bits_for(mathop, scalar)
    tile_cnt_A, tile_cnt_B, faces_to_generate = calculate_tile_and_face_counts(
        input_dimensions, input_dimensions, face_r_dim=16, num_faces=4
    )

    src_A = src_B = golden = None
    if not is_perf:
        torch.manual_seed(0)
        spec_a = _DEFAULT_TENSOR_SPEC if spec_A is None else spec_A

        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
            spec_A=spec_a,
        )

        generate_golden = get_golden_generator(ScalarBinopGolden)
        golden = generate_golden(
            mathop, src_A, scalar_bits, formats.output_format, dest_acc
        )

    templates = [
        SFPU_BINOP_MODE(mathop),
        SFPU_UNARY_SCALAR(scalar_bits),
        VECTOR_MODE(vector_mode),
        APPROX_MODE(_APPROX_MODE),
        ITERATIONS(iterations),
        TILE_COUNT(tile_cnt_A),
        LOOP_FACTOR(loop_factor),
        NUM_FACES(num_faces=faces_to_generate),
        UNPACK_TRANS_FACES(Transpose.No),
        UNPACK_TRANS_WITHIN_FACE(Transpose.No),
    ]

    test_config_kwargs = {
        "test_name": "sources/sfpu_binop_scalar_test.cpp",
        "formats": formats,
        "templates": templates,
        "runtimes": [],
        "variant_stimuli": StimuliConfig(
            None if src_A is None else src_A.flatten(),
            formats.input_format,
            None if src_B is None else src_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
        ),
        # Perf retains Float32 with a 16-bit Dest, which must unpack directly to Dest;
        # the functional sweep skips that unsupported comparison pipeline.
        "unpack_to_dest": formats.input_format.is_32_bit(),
        "dest_acc": dest_acc,
        "compile_time_formats": True,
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
    res_from_L1 = res_from_L1[: len(golden)]

    assert len(res_from_L1) == len(
        golden
    ), "Result tensor and golden tensor are not of the same length"

    torch_format = format_dict[formats.output_format]
    golden_tensor = torch.tensor(golden, dtype=torch_format).flatten()
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format).flatten()
    # Faces the vector mode skips hold the datacopied input, which is exact in both formats.
    skipped = ~_processed_mask(vector_mode, golden_tensor.numel())
    golden_tensor[skipped] = src_A.flatten()[: golden_tensor.numel()].to(torch_format)[
        skipped
    ]

    # The whole contract, step budget included, as the binary and ternary drivers gate:
    # every Scalar* row was measured over this driver's own variants. The mode the
    # kernel compiled: an unset query dimension would not match a row keyed on it.
    assert_against_contract(
        mathop,
        formats,
        dest_acc,
        golden_tensor,
        res_tensor,
        approx_mode=_APPROX_MODE,
    )


_SCALAR_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
    ],
    same=True,
)

_SCALAR_OPS = [
    MathOperation.ScalarAdd,
    MathOperation.ScalarSub,
    MathOperation.ScalarMul,
    MathOperation.ScalarDiv,
    MathOperation.ScalarRsub,
]

_SFPU_BINOP_SCALAR_BASE_SWEEP = dict(
    formats=_SCALAR_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=_SCALAR_OPS,
)

# Production passes VectorMode.C / R only to add_unary_tile and mul_unary_tile
# (sdpa LSE sigmoid_sub, bge_m3 encoder sdpa); the other ops run RC only.
_PARTIAL_VECTOR_MODE_OPS = (MathOperation.ScalarAdd, MathOperation.ScalarMul)


def _vector_modes(mathop):
    if mathop in _PARTIAL_VECTOR_MODE_OPS:
        return [VectorMode.RC, VectorMode.R, VectorMode.C]
    return [VectorMode.RC]


# Shared with perf_sfpu_binop_scalar.py. The nightly variants below keep the base
# sweep: they vary the scalar or the tensor stimuli, not the face selection.
SFPU_BINOP_SCALAR_SWEEP = dict(
    **_SFPU_BINOP_SCALAR_BASE_SWEEP,
    vector_mode=_vector_modes,
)


def _skip_unsupported(formats, dest_acc, mathop, scalar):
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)
    if (
        formats.input_format == DataFormat.Float16_b
        and dest_acc == DestAccumulation.Yes
    ):
        pytest.skip("Float16_b not supported with DestAccumulation.Yes")
    if mathop == MathOperation.ScalarDiv and scalar == 0.0:
        pytest.skip(_ZERO_DIVISOR_UNREACHABLE)


@parametrize(**SFPU_BINOP_SCALAR_SWEEP)
def test_sfpu_binop_scalar(formats, dest_acc, mathop, vector_mode):
    _skip_unsupported(formats, dest_acc, mathop, _PRESUBMIT_SCALAR)
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=_PRESUBMIT_SCALAR,
        vector_mode=vector_mode,
    )


@pytest.mark.nightly
@parametrize(
    **_SFPU_BINOP_SCALAR_BASE_SWEEP,
    input_dimensions=[[96, 96]],
    loop_factor=[4],
)
def test_sfpu_binop_scalar_multi_tile(
    formats, dest_acc, mathop, input_dimensions, loop_factor
):
    """Check full and partial DEST blocks across repeated functional tile loops."""
    _skip_unsupported(formats, dest_acc, mathop, _PRESUBMIT_SCALAR)
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=_PRESUBMIT_SCALAR,
        input_dimensions=input_dimensions,
        loop_factor=loop_factor,
    )


@pytest.mark.nightly
@parametrize(
    **_SFPU_BINOP_SCALAR_BASE_SWEEP,
    scalar=list(_NIGHTLY_SCALARS),
)
def test_sfpu_binop_scalar_values(formats, dest_acc, mathop, scalar):
    """The rest of the scalar axis: zero, unity, a sign flip and a fractional multiplier."""
    _skip_unsupported(formats, dest_acc, mathop, scalar)
    _run_sfpu_binop_scalar(formats, dest_acc, mathop, scalar=scalar)


# Edge values on the *tensor* operand. All five ops are x (+|-|*|/) c for a compile-time c,
# which is smooth in x -- no pole, no knee -- so cat A and cat D contribute nothing and
# edge_spec() returns None unless specials are on. Cat B is their entire edge story, which is
# why this test only exists now the scalar ops are enrolled in SPECIALS_READY_OPS.
#
# Two of the eight (format, dest_acc) pairs survive both gates, and they are complementary
# rather than redundant -- between them they cover both sides of the delivery split:
#
#   Float32->Float32   dest_acc=Yes  unpack-to-dest, so a real -0.0 arrives
#   Float16_b->Float16_b dest_acc=No datacopy, so -0.0 arrives as +0.0 and is not sent
#
# The other six are excluded by _skip_unsupported (Float32 needs a 32-bit dest, Float16_b
# cannot use one) or by specials_safe.
#
# Still out of scope, and both need a per-op tolerance first -- the default bf16 tolerance is
# only meaningful while the result stays in range: |scalar| > 8, and +/-tiny / +/-large on the
# tensor operand. That is the pattern sfpu_accuracy_budget_*.yaml uses for pow and xlogy.
@pytest.mark.nightly
@parametrize(**_SFPU_BINOP_SCALAR_BASE_SWEEP)
def test_sfpu_binop_scalar_edges(formats, dest_acc, mathop):
    """Drive IEEE specials through the tensor operand of each scalar binop."""
    _skip_unsupported(formats, dest_acc, mathop, _PRESUBMIT_SCALAR)

    # Both gates, as everywhere else: SPECIALS_READY_OPS says the *golden* defines a result
    # for a non-finite input, specials_safe() says the *pipeline* delivers one intact.
    specials = mathop in SPECIALS_READY_OPS and specials_safe(
        formats.input_format, formats.output_format, dest_acc
    )

    # The unary sweep's gate, same rule and same helper: ScalarRsub builds `c - x` through
    # SFPMAD, so a NaN operand comes back as a NaN of the kernel's own making rather than the
    # one it was handed. See sfpu_domains.GENERATED_NAN_SIGN_OPS.
    specials = specials_after_nan_sign_gate(
        mathop,
        formats.input_format,
        formats.output_format,
        dest_acc,
        specials,
        TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE,
    )

    spec_A = edge_spec(
        mathop,
        formats.input_format,
        formats.output_format,
        specials=specials,
        dest_acc=dest_acc,
    )
    if spec_A is None:
        pytest.skip(
            reason=f"{mathop.name} has no edge values for this pipeline "
            "(smooth in x, and specials not preserved here)"
        )

    _run_sfpu_binop_scalar(
        formats, dest_acc, mathop, scalar=_PRESUBMIT_SCALAR, spec_A=spec_A
    )
