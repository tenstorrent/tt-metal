# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import skip_if_32bit_input_without_dest_acc
from helpers.data_format_inference import dest_acc_for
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
    integer_specials,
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
    SFPU_CLOBBER_LREGS,
    SFPU_INPUT_OFFSET,
    SFPU_UNARY_SCALAR,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    VECTOR_MODE,
    fp32_bits,
)
from helpers.tile_constants import FACE_C_DIM, MAX_FACE_ELEMENTS, MAX_TILE_ELEMENTS
from helpers.utils import result_tensor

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

#: BinopScalar has no approximation mode, but the contract rows and the perf schema are keyed on one.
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


def _scalar_bits_for(mathop, scalar, data_format):
    """The 32-bit pattern the kernel is given for *mathop* at *scalar*."""
    if data_format.is_integer():
        return scalar & 0xFFFFFFFF
    if mathop == MathOperation.ScalarDiv:
        return fp32_bits(1.0 / scalar)
    return fp32_bits(scalar)


# Keep inputs small and bounded so the bf16 result stays accurate across all five scalar
# ops (add/sub/mul/div/rsub) and both dest-accumulation modes.
_DEFAULT_TENSOR_SPEC = StimuliSpec.uniform(low=-1.0, high=1.0)


def _integer_operand(data_format, num_elements):
    """Integers over the whole 32-bit range, led by its extremes. A StimuliSpec cannot
    draw them: it samples in float and never delivers the signed minimum."""
    edges = integer_specials(data_format)
    operand = torch.randint(min(edges), max(edges) + 1, (num_elements,))
    operand[: len(edges)] = torch.tensor(edges)
    return operand.to(format_dict[data_format])


# The faces each VectorMode makes the SFPU dispatch process. The other faces keep
# the datacopied input.
_PROCESSED_FACES = {
    VectorMode.None_: (0,),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.RC: (0, 1, 2, 3),
}

# An SFPU vector is every second column of a band of four rows: the even ones, then the odd ones.
_VECTOR_ROWS = 4
_VECTOR_COL_STEP = 2


def _processed_mask(vector_mode, iterations, num_elements):
    """Bool mask over the flat, tile- and face-ordered operand: True where the op ran."""
    lane = torch.arange(num_elements)
    face = lane % MAX_TILE_ELEMENTS // MAX_FACE_ELEMENTS
    row = lane % MAX_FACE_ELEMENTS // FACE_C_DIM
    col = lane % FACE_C_DIM
    vector = row // _VECTOR_ROWS * _VECTOR_COL_STEP + col % _VECTOR_COL_STEP
    in_face = torch.isin(face, torch.tensor(_PROCESSED_FACES[vector_mode]))
    return in_face & (vector < iterations)


# As in sources/sfpu_binop_scalar_test.cpp.
_OUT_OF_PLACE_TILE = 2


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
    input_offset=0,
):
    """Drive one scalar binop variant.

    Functional runs use ``spec_A`` (or the default bounded tensor), generate a golden,
    and check the full result. Perf runs require ``perf_report`` and skip stimuli,
    golden generation, and result checks, so ``spec_A`` is ignored. An integer format
    draws its operand over the whole 32-bit range instead and must match bit for bit.

    ``vector_mode`` selects the faces the op runs on and ``iterations`` the SFPU vectors of
    each one; the other lanes must come back as the datacopied input. An ``input_offset``
    other than 0 runs the op once, from the tile that far from ``_OUT_OF_PLACE_TILE`` into it;
    the input must fit one Dest block. ``input_dimensions`` and ``loop_factor`` set the shared
    kernel's tile and outer loops. ``run_types`` selects measured perf paths.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    is_integer = formats.input_format.is_integer()
    scalar_bits = _scalar_bits_for(mathop, scalar, formats.input_format)
    tile_cnt_A, tile_cnt_B, faces_to_generate = calculate_tile_and_face_counts(
        input_dimensions, input_dimensions, face_r_dim=16, num_faces=4
    )

    src_A = src_B = golden = None
    if not is_perf:
        torch.manual_seed(0)
        if is_integer:
            src_A = _integer_operand(
                formats.input_format, tile_cnt_A * MAX_TILE_ELEMENTS
            )
            src_B = torch.zeros_like(src_A)
        else:
            src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
                stimuli_format_A=formats.input_format,
                input_dimensions_A=input_dimensions,
                stimuli_format_B=formats.input_format,
                input_dimensions_B=input_dimensions,
                spec_A=_DEFAULT_TENSOR_SPEC if spec_A is None else spec_A,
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
        *([] if input_offset == 0 else [SFPU_INPUT_OFFSET(input_offset)]),
        # Constants an earlier test left behind would hide an init that does not program them.
        *([] if is_perf else [SFPU_CLOBBER_LREGS()]),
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
            # The integer kernels work in two's complement.
            twos_complement=formats.input_format == DataFormat.Int32,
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

    res_tensor = result_tensor(
        configuration.run().result, formats.output_format, golden
    )
    processed = _processed_mask(vector_mode, iterations, golden.numel())
    if input_offset != 0:
        golden = golden.roll(-input_offset * MAX_TILE_ELEMENTS)
        tile = torch.arange(golden.numel()) // MAX_TILE_ELEMENTS
        processed &= tile == _OUT_OF_PLACE_TILE
    # Lanes the call skips hold the datacopied input, which is exact in every format.
    golden_tensor = torch.where(processed, golden, src_A.flatten().to(golden.dtype))

    if is_integer:
        wrong = int((res_tensor != golden_tensor).sum())
        assert wrong == 0, f"{wrong} of {golden_tensor.numel()} lanes differ"
        return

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


_INTEGER_FORMATS = input_output_formats(
    [DataFormat.Int32, DataFormat.UInt32], same=True
)

# Div needs the reciprocal, so it has no integer kernel.
_INTEGER_OPS = [op for op in _SCALAR_OPS if op != MathOperation.ScalarDiv]

# The second fills all 32 bits: Mul splits both operands into chunks that each have to count.
_INTEGER_SCALARS = [5, -0x35A7C2E9]

# Vectors of each visited face, where a call covers less than a tile: 2 under R are rows 0..3
# of all 32 columns, 1 under None_ the even columns of face 0's rows 0..3.
_PARTIAL_ITERATIONS = {
    VectorMode.R: [8, 2],
    VectorMode.C: [8],
    VectorMode.None_: [8, 1],
}


@parametrize(
    formats=_SCALAR_FORMATS + _INTEGER_FORMATS,
    dest_acc=lambda formats: [dest_acc_for(formats.input_format)],
    mathop=lambda formats: (
        _INTEGER_OPS if formats.input_format.is_integer() else _SCALAR_OPS
    ),
    vector_mode=list(_PARTIAL_ITERATIONS),
    iterations=lambda vector_mode: _PARTIAL_ITERATIONS[vector_mode],
)
def test_sfpu_binop_scalar_partial_face(
    formats, dest_acc, mathop, vector_mode, iterations
):
    """A call that covers part of the tile leaves the other lanes alone."""
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=(
            _INTEGER_SCALARS[-1]
            if formats.input_format.is_integer()
            else _PRESUBMIT_SCALAR
        ),
        vector_mode=vector_mode,
        iterations=iterations,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    mathop=[MathOperation.ScalarAdd],
    vector_mode=[VectorMode.RC, VectorMode.R, VectorMode.C, VectorMode.None_],
    iterations=list(range(1, 9)),
)
def test_sfpu_binop_scalar_iterations(
    formats, dest_acc, mathop, vector_mode, iterations
):
    """Every ITERATIONS the *_unary_tile calls document, under every vector_mode.

    The walk is the same for each op and format, so one of each stands for the rest.
    """
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=_PRESUBMIT_SCALAR,
        vector_mode=vector_mode,
        iterations=iterations,
    )


# Shared with perf_sfpu_binop_scalar.py.
SFPU_BINOP_SCALAR_INT_SWEEP = dict(
    formats=_INTEGER_FORMATS,
    dest_acc=[DestAccumulation.Yes],
    mathop=_INTEGER_OPS,
    scalar=_INTEGER_SCALARS,
)


@parametrize(**SFPU_BINOP_SCALAR_INT_SWEEP)
def test_sfpu_binop_scalar_int(formats, dest_acc, mathop, scalar):
    """Integer add, sub, mul and rsub wrap modulo 2**32 over the whole input range."""
    _run_sfpu_binop_scalar(formats, dest_acc, mathop, scalar=scalar)


_OUT_OF_PLACE_ITERATIONS = {
    VectorMode.RC: 8,
    VectorMode.C: 8,
    VectorMode.R: 2,
    VectorMode.None_: 1,
}


@parametrize(
    # One 16-bit Dest and one 32-bit, float and integer.
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Int32], same=True),
    # Rsub on Float16_b captures the rounding constants, and Mul on Int32 reads the ones init programs.
    mathop=[MathOperation.ScalarRsub, MathOperation.ScalarMul],
    # The tiles after and before the output. Before it, the row offset is negative and has to wrap around Dest.
    input_offset=[1, -1],
    vector_mode=list(_OUT_OF_PLACE_ITERATIONS),
)
def test_sfpu_binop_scalar_out_of_place(formats, mathop, input_offset, vector_mode):
    """The op writes one Dest tile from another, and leaves the rest of Dest alone."""
    _run_sfpu_binop_scalar(
        formats,
        dest_acc_for(formats.input_format),
        mathop,
        scalar=(
            _INTEGER_SCALARS[-1]
            if formats.input_format.is_integer()
            else _PRESUBMIT_SCALAR
        ),
        input_dimensions=[64, 64],
        vector_mode=vector_mode,
        iterations=_OUT_OF_PLACE_ITERATIONS[vector_mode],
        input_offset=input_offset,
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
# Two of the four (format, dest_acc) pairs survive both gates, and they are complementary
# rather than redundant -- between them they cover both sides of the delivery split:
#
#   Float32->Float32   dest_acc=Yes  unpack-to-dest, so a real -0.0 arrives
#   Float16_b->Float16_b dest_acc=No datacopy, so -0.0 arrives as +0.0 and is not sent
#
# The other two are excluded by _skip_unsupported (Float32 needs a 32-bit dest) and by
# specials_safe (a 16-bit input loses -inf and NaN on its way into one).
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
