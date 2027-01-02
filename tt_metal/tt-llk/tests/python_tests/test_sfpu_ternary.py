# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import struct

import numpy as np
import pytest
import torch
from conftest import blackhole_only, skip_for_quasar
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import skip_if_32bit_input_without_dest_acc
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TernarySFPUGolden,
    WhereGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    MathOperation,
    PerfRunType,
    Transpose,
    VectorMode,
    format_dict,
)
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.perf.blaze import compile_only
from helpers.perf.core import (
    ALL_PERF_RUN_TYPES,
    create_test_or_perf_config,
)
from helpers.sfpu_accuracy_budget import assert_against_contract
from helpers.sfpu_domains import (
    _OP_DOMAIN_REGISTRY,
    Operand,
    edge_spec,
    exclude_undefined_pair,
    for_op,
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
    DEST_SYNC,
    ITERATIONS,
    LERP_FAST_INTERPOLATE,
    LOOP_FACTOR,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PERF_RUN_TYPE,
    SFPU_CLOBBER_LREGS,
    SFPU_TERNARY_SCALAR,
    SFPU_TERNARY_TILES,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    VECTOR_MODE,
)
from helpers.tile_constants import (
    FACE_C_DIM,
    MAX_FACE_ELEMENTS,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
    MAX_TILE_ELEMENTS,
)

_SCALAR_VALUE = 2.0

# Default approx mode. The clobber test overrides it.
_APPROX_MODE = ApproximationMode.No
_SCALAR_VALUE_BITS = struct.unpack("<I", struct.pack("<f", _SCALAR_VALUE))[0]
# Fixed. The kernel reads this constexpr.
_SFPU_ITERATIONS = 8
# [64, 64] only. [128, 64] shares this ULP key and raised the Wormhole Float32 ceiling.
_INPUT_DIMENSIONS = [[64, 64]]


def torch_equal_nan(a, b):
    return torch.all((a == b) | (torch.isnan(a) & torch.isnan(b)))


def _ternary_default_specs(mathop, input_format):
    """Per-operand defaults for *mathop*: its registered domain, else the built-in one.

    Callers of _run_sfpu_ternary override any operand to reach an edge the defaults
    exclude (e.g. the c -> 0 pole that addcdiv and snake_beta pin away from).
    """
    if mathop in _OP_DOMAIN_REGISTRY:
        specs = exclude_undefined_pair(mathop, for_op(mathop, input_format))
        return specs.spec_A, specs.spec_B, specs.spec_C

    # addcdiv and snake_beta divide by c, so c is held away from zero.
    divide_by_c = mathop in (MathOperation.SfpuAddcdiv, MathOperation.SfpuSnakeBeta)
    spec_ab = StimuliSpec.uniform(low=-1.0, high=1.0)
    spec_c = (
        StimuliSpec.uniform(low=1.0, high=2.0)
        if divide_by_c
        else StimuliSpec.uniform(low=-1.0, high=1.0)
    )
    return spec_ab, spec_ab, spec_c


def _sfpu_ternary_compile_params(
    mathop, approx_mode, tile_count, loop_factor, faces_to_generate
):
    return [
        MATH_OP(mathop=mathop),
        SFPU_TERNARY_SCALAR(_SCALAR_VALUE_BITS),
        APPROX_MODE(approx_mode),
        ITERATIONS(_SFPU_ITERATIONS),
        TILE_COUNT(tile_count),
        LOOP_FACTOR(loop_factor),
        NUM_FACES(num_faces=faces_to_generate),
        UNPACK_TRANS_FACES(Transpose.No),
        UNPACK_TRANS_WITHIN_FACE(Transpose.No),
        # The kernel runs the op over all rows and columns of the tile.
        VECTOR_MODE(VectorMode.RC),
    ]


def _run_sfpu_ternary(
    formats,
    dest_acc,
    mathop,
    input_dimensions=[64, 64],
    spec_A=None,
    spec_B=None,
    spec_C=None,
    approx_mode=_APPROX_MODE,
    clobber_lregs=False,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    explicit_inputs=None,
    check_result=None,
    fast_interpolate=False,
):
    """Drive sources/sfpu_ternary_test.cpp for one functional check or one perf row."""
    if run_types is None:
        run_types = ALL_PERF_RUN_TYPES if is_perf else []
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    tile_count, _, faces_to_generate = calculate_tile_and_face_counts(
        input_dimensions,
        input_dimensions,
        face_r_dim=MAX_FACE_R_DIM,
        num_faces=MAX_NUM_FACES,
    )

    if is_perf:
        # Literal list: the perf schema gate reads templates= and runtimes= lists.
        templates = [
            MATH_OP(mathop=mathop),
            SFPU_TERNARY_SCALAR(_SCALAR_VALUE_BITS),
            APPROX_MODE(approx_mode),
            ITERATIONS(_SFPU_ITERATIONS),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_FACES(num_faces=faces_to_generate),
            UNPACK_TRANS_FACES(Transpose.No),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            VECTOR_MODE(VectorMode.RC),
            SFPU_CLOBBER_LREGS(clobber_lregs),
            LERP_FAST_INTERPOLATE(fast_interpolate),
            DEST_SYNC(),
        ]
        runtimes = []
        # C must exist so L1_TO_L1 builds the third Operand; values are unused.
        perf_c = torch.zeros(input_dimensions)
        stimuli = StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count,
            tile_count_res=tile_count,
            buffer_C=perf_c.flatten(),
            stimuli_C_format=formats.input_format,
            tile_count_C=tile_count,
        )
    else:
        if explicit_inputs is not None:
            # Caller-built operands and golden replace the spec-driven ones.
            src_A, src_B, src_C, golden = explicit_inputs
            tile_cnt_A = tile_cnt_B = tile_cnt_C = tile_count
        else:
            # The specs below carry no seed; seed here so a near-tolerance variant cannot pass by luck.
            torch.manual_seed(0)

            default_A, default_B, default_C = _ternary_default_specs(
                mathop, formats.input_format
            )
            spec_a = spec_A if spec_A is not None else default_A
            spec_b = spec_B if spec_B is not None else default_B
            spec_c = spec_C if spec_C is not None else default_C

            src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
                stimuli_format_A=formats.input_format,
                input_dimensions_A=input_dimensions,
                stimuli_format_B=formats.input_format,
                input_dimensions_B=input_dimensions,
                spec_A=spec_a,
                spec_B=spec_b,
            )

            src_C, tile_cnt_C, _, _ = generate_stimuli(
                stimuli_format_A=formats.input_format,
                input_dimensions_A=input_dimensions,
                stimuli_format_B=formats.input_format,
                input_dimensions_B=input_dimensions,
                spec_A=spec_c,
                spec_B=spec_c,
            )

            generate_golden = get_golden_generator(TernarySFPUGolden)
            golden = generate_golden(
                mathop,
                src_A,
                src_B,
                src_C,
                _SCALAR_VALUE_BITS,
                formats.output_format,
            )

        templates = _sfpu_ternary_compile_params(
            mathop, approx_mode, tile_count, 1, faces_to_generate
        ) + [
            DEST_SYNC(),
        ]
        if clobber_lregs:
            templates.append(SFPU_CLOBBER_LREGS())
        if fast_interpolate:
            templates.append(LERP_FAST_INTERPOLATE())
        # Not named runtimes: that assignment would add block columns to the perf schema.
        functional_runtime_params = [
            NUM_BLOCKS(tile_cnt_A),
            NUM_TILES_IN_BLOCK(1),
        ]
        runtimes = functional_runtime_params
        stimuli = StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            src_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            buffer_C=src_C.flatten(),
            stimuli_C_format=formats.input_format,
            tile_count_C=tile_cnt_C,
        )

    # A 32-bit input unpacks straight to Dest.
    unpack_to_dest = formats.input_format.is_32_bit()

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs={
            "test_name": "sources/sfpu_ternary_test.cpp",
            "formats": formats,
            "templates": templates,
            "runtimes": runtimes,
            "variant_stimuli": stimuli,
            "unpack_to_dest": unpack_to_dest,
            "dest_acc": dest_acc,
            "compile_time_formats": True,
        },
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

    if check_result is not None:
        check_result(golden_tensor, res_tensor)
        return

    # Pass approx_mode so a contract row keyed approx "No" still matches.
    assert_against_contract(
        mathop, formats, dest_acc, golden_tensor, res_tensor, approx_mode=approx_mode
    )


# The kernel's float literal, as fp32.
_LN_PI = 1.1447298858

# Float32 bound, in ULPs of the largest term entering the kernel's last add. Blackhole measured
# 1 (mac: SFPMAD is not an IEEE fused multiply-add for fp32 products; lgamma is exact). Wormhole
# runs in CI only, so its bound is what a truncating or unfused SFPMAD reaches on these stimuli
# (lgamma's two dependent adds reach 4).
_F32_SCALE_ULPS = {ChipArchitecture.BLACKHOLE: 1, ChipArchitecture.WORMHOLE: 4}


def _to_bf16_half_away(x32):
    """fp32 -> bf16, rounding ties away from zero.

    sfpi's RoundMode::Nearest is NearestAway on Wormhole and Blackhole, and the packer matched it
    on Blackhole (the mac tie 0.962890625 becomes 0.96484375 there, not the even 0.9609375).
    """
    bits = x32.to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    rounded = ((bits & 0xFFFFFFFF) + 0x8000) & 0xFFFF0000
    rounded = torch.where(rounded >= 2**31, rounded - 2**32, rounded)
    return rounded.to(torch.int32).view(torch.float32).to(torch.bfloat16)


def _round_to_output(golden32, output_format):
    """The kernel's fp32 result as the output format stores it."""
    if output_format == DataFormat.Float16_b:
        return _to_bf16_half_away(golden32)
    return golden32.to(format_dict[output_format])


def _kernel_mirror_check(formats, dest_acc, scale, special=None):
    """check_result for a golden that repeats the kernel's fp32 arithmetic and its rounding.

    - Float16_b with bf16 Dest: the kernel's own bf16 rounding, which the golden repeats: 0 ULP.
    - Float16_b with fp32 Dest: the packer rounds instead: <= 1 ULP (Blackhole measured 0).
    - Float32: <= _F32_SCALE_ULPS ULPs of *scale* (float64), the largest term entering the last
      add, so a lane the add cancels is held to its operands' precision.
    *special* masks lanes that must be +inf exactly; every other lane must be finite.
    """

    def check_result(golden_tensor, res_tensor):
        finite = torch.ones_like(golden_tensor, dtype=torch.bool)
        if special is not None:
            assert torch.isposinf(
                res_tensor[special]
            ).all(), f"expected +inf on every special lane, got {res_tensor[special].unique()}"
            finite = ~special
        res, golden = res_tensor[finite], golden_tensor[finite]
        assert torch.isfinite(res).all(), "inf or nan on a finite lane"
        if formats.output_format == DataFormat.Float16_b:
            max_ulp = 1 if dest_acc == DestAccumulation.Yes else 0
            ulp_diff = (_ordered_bits(res) - _ordered_bits(golden)).abs()
            assert (
                ulp_diff.max() <= max_ulp
            ), f"max ULP diff {ulp_diff.max()} exceeds {max_ulp}"
            return
        max_ulp = _F32_SCALE_ULPS[get_chip_architecture()]
        error = (res.to(torch.float64) - golden.to(torch.float64)).abs() / _ulp_of(
            scale[finite], torch.float32
        )
        assert (
            error.max() <= max_ulp
        ), f"error {error.max():.3f} ULP of the largest add term exceeds {max_ulp}"

    return check_result


def _mac_inputs(formats, input_dimensions):
    """a, b, c uniform in [-1, 1) and a golden that rounds a * b + c once to fp32, then to the output.

    bf16 products are exact in fp32, so on Float16_b the golden is the kernel's result bit
    for bit. Returns the operands, golden, the max(|a * b|, |c|) scale for the Float32 bound
    and no special lanes.
    """
    torch_format = format_dict[formats.input_format]
    count = input_dimensions[0] * input_dimensions[1]
    generator = torch.Generator().manual_seed(0)
    src_A, src_B, src_C = (
        (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1).to(
            torch_format
        )
        for _ in range(3)
    )
    a64, b64, c64 = (t.to(torch.float64) for t in (src_A, src_B, src_C))
    golden = _round_to_output(
        (a64 * b64 + c64).to(torch.float32), formats.output_format
    )
    scale = torch.maximum((a64 * b64).abs(), c64.abs())
    return (
        (src_A, src_B, src_C, golden),
        scale,
        None,
    )


def _lgamma_adjusted_inputs(formats, input_dimensions):
    """Operands as ttnn.lgamma feeds lgamma_adjusted_tile, plus a golden mirroring the kernel.

    in0 = lgamma(z) with z = 1 - x below 0.5 (the Stirling step's output), in1 = log|sin(pi x)|,
    in2 = x. Random lanes keep x off the poles and take the kernel's fp32 arithmetic: x < 0.5
    gives (ln(pi) - in1) - in0, otherwise in0. Six lanes in every 512 hit the special arms and
    expect +inf, written directly:
    - x = 0, -1, -2 with in1 = -inf: poles;
    - x = -1e37 with in0 = +inf and in1 = -inf: an overflowing pole, NaN (inf - inf) unless
      the pole override wins. Only the Float32 variant (unpacked straight to Dest) catches a
      missing override: through the FPU datacopy Blackhole returned +inf there without it;
    - x = +inf with in0 = 0: +inf only through the infinite-input override (production feeds
      Stirling's NaN there, a finite in0 just keeps the unpack path free of NaN);
    - x = -inf with in0 = +inf and in1 = -inf: both overrides.
    Returns the operands, golden, the scale for the Float32 bound and the special-lane mask.
    """
    torch_format = format_dict[formats.input_format]
    count = input_dimensions[0] * input_dimensions[1]
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(count, generator=generator, dtype=torch.float64) * 10 - 4).to(
        torch_format
    )
    x64 = x.to(torch.float64)
    x64 = torch.where((x64 <= 0) & ((x64 - x64.round()).abs() < 0.05), x64 + 0.25, x64)
    x = x64.to(torch_format)
    x64 = x.to(torch.float64)
    z = torch.where(x64 < 0.5, 1.0 - x64, x64)
    src_A = torch.lgamma(z).to(torch_format)
    src_B = torch.log(torch.sin(torch.pi * x64).abs()).to(torch_format)
    src_C = x

    inf = torch.inf
    # (x, in0, in1) per special lane.
    specials = torch.tensor(
        [
            [0.0, 0.0, -inf],
            [-1.0, 0.0, -inf],
            [-2.0, 0.6931471805599453, -inf],
            [-1e37, inf, -inf],
            [inf, 0.0, 0.0],
            [-inf, inf, -inf],
        ],
        dtype=torch.float64,
    )
    lane = torch.arange(count) % 512
    special = lane < len(specials)
    picked = specials[lane[special]].to(torch_format)
    src_C[special], src_A[special], src_B[special] = picked.unbind(dim=1)

    stirling, log_sin, x32 = (t.to(torch.float32) for t in (src_A, src_B, src_C))
    reflected = (torch.tensor(_LN_PI, dtype=torch.float32) - log_sin) - stirling
    golden = torch.where(x32 < 0.5, reflected, stirling)
    golden[special] = inf
    scale = torch.maximum(
        torch.maximum(src_A.to(torch.float64).abs(), src_B.to(torch.float64).abs()),
        torch.tensor(_LN_PI, dtype=torch.float64),
    )
    return (
        (src_A, src_B, src_C, _round_to_output(golden, formats.output_format)),
        scale,
        special,
    )


# Ops checked against a kernel-mirroring golden instead of the accuracy contract.
_KERNEL_MIRROR_INPUTS = {
    MathOperation.SfpuMac: _mac_inputs,
    MathOperation.SfpuLgammaAdjusted: _lgamma_adjusted_inputs,
}


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Bfp8_b,
        ],
        same=True,
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=[
        MathOperation.SfpuAddcmul,
        MathOperation.SfpuAddcdiv,
        MathOperation.SfpuLerp,
        MathOperation.SfpuMac,
        MathOperation.SfpuSnakeBeta,
        MathOperation.SfpuLgammaAdjusted,
    ],
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_sfpu_ternary(formats, dest_acc, mathop, input_dimensions):
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)
    if (
        formats.input_format == DataFormat.Bfp8_b
        and mathop != MathOperation.SfpuAddcmul
    ):
        pytest.skip("Bfp8_b is only supported for addcmul")

    explicit_inputs = check_result = None
    if mathop in _KERNEL_MIRROR_INPUTS:
        explicit_inputs, scale, special = _KERNEL_MIRROR_INPUTS[mathop](
            formats, input_dimensions
        )
        check_result = _kernel_mirror_check(formats, dest_acc, scale, special)
    _run_sfpu_ternary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=input_dimensions,
        explicit_inputs=explicit_inputs,
        check_result=check_result,
    )


# Newton init must program vConstFloatPrgm0 itself (tt-llk#1701 items 2 and 5).
_TERNARY_RECIP_NEWTON_OPS = [
    MathOperation.SfpuAddcdiv,
    MathOperation.SfpuSnakeBeta,
]


# Wormhole programs the reciprocal constants in both modes, so this is Blackhole-only.
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=_TERNARY_RECIP_NEWTON_OPS,
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_sfpu_ternary_approx_after_lreg_clobber(
    formats, dest_acc, mathop, input_dimensions
):
    """Clobber SFPU registers before APPROX_MODE=Yes, or 1/c is about 47.6x too large."""
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    _run_sfpu_ternary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=input_dimensions,
        approx_mode=ApproximationMode.Yes,
        clobber_lregs=True,
    )


# Operand C only. A and B stay in their random domains.
_TERNARY_EDGE_OPS = [
    MathOperation.SfpuAddcdiv,
    MathOperation.SfpuAddcmul,
    MathOperation.SfpuLerp,
    MathOperation.SfpuSnakeBeta,
]

# Divides by c, so the numerator stays off zero and the edge is the pole rather than 0/0.
_TERNARY_DIVIDES_BY_C = frozenset(
    {MathOperation.SfpuAddcdiv, MathOperation.SfpuSnakeBeta}
)

# Different seeds so a == b cannot hide a kernel that reads the wrong operand.
_TERNARY_NONZERO_A = StimuliSpec.uniform(intervals=[(-1.0, -0.5), (0.5, 1.0)], seed=0)
_TERNARY_NONZERO_B = StimuliSpec.uniform(intervals=[(-1.0, -0.5), (0.5, 1.0)], seed=1)


@pytest.mark.nightly
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=_TERNARY_EDGE_OPS,
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_sfpu_ternary_edges(formats, dest_acc, mathop, input_dimensions):
    """Drive each ternary op's operand-C pole or knee, where it has one."""
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    spec_C = edge_spec(
        mathop,
        formats.input_format,
        formats.output_format,
        operand=Operand.C,
        dest_acc=dest_acc,
    )
    if spec_C is None:
        pytest.skip(
            reason=f"{mathop.name} has no operand-C edge (no pole, no knee) for this "
            "pipeline"
        )

    nonzero = mathop in _TERNARY_DIVIDES_BY_C
    _run_sfpu_ternary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=input_dimensions,
        spec_A=_TERNARY_NONZERO_A if nonzero else None,
        spec_B=_TERNARY_NONZERO_B if nonzero else None,
        spec_C=spec_C,
    )


def _ordered_bits(x):
    """Bit patterns of *x* mapped to ints that increase with value, so differences are ULPs."""
    bits = x.view(torch.int32 if x.dtype == torch.float32 else torch.int16)
    bits = bits.to(torch.int64)
    return torch.where(bits < 0, -(2**31) - bits, bits)


# Opposite-sign operands near the Float32 max, where end - input overflows.
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=MathOperation.SfpuLerp,
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_sfpu_lerp_large_opposite_sign(formats, dest_acc, mathop, input_dimensions):
    """lerp(a=+-m, b=-+m, c) stays finite and matches an overflow-free float64 golden."""
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    torch_format = format_dict[formats.input_format]
    count = input_dimensions[0] * input_dimensions[1]
    idx = torch.arange(count)
    magnitude = torch.tensor([2.0**127, 3.0e38], dtype=torch.float64)[(idx // 2) % 2]
    sign = 1.0 - 2.0 * (idx % 2).to(torch.float64)
    weights = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)

    src_A = (sign * magnitude).to(torch_format)
    src_B = (-sign * magnitude).to(torch_format)
    src_C = weights[(idx // 4) % 5].to(torch_format)

    # (1 - c) * a + c * b cannot overflow for |a|, |b| <= m and c in [0, 1].
    c64 = src_C.to(torch.float64)
    golden = ((1.0 - c64) * src_A.to(torch.float64) + c64 * src_B.to(torch.float64)).to(
        format_dict[formats.output_format]
    )

    def check_result(golden_tensor, res_tensor):
        assert torch.isfinite(res_tensor).all(), "lerp produced inf or nan"
        ulp_diff = (_ordered_bits(res_tensor) - _ordered_bits(golden_tensor)).abs()
        max_ulp = 0 if formats.output_format == DataFormat.Float16_b else 1
        assert (
            ulp_diff.max() <= max_ulp
        ), f"max ULP diff {ulp_diff.max()} exceeds {max_ulp}"

    _run_sfpu_ternary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=input_dimensions,
        explicit_inputs=(src_A, src_B, src_C, golden),
        check_result=check_result,
    )


def _ulp_of(magnitude, torch_format):
    """Spacing of *torch_format* at *magnitude* (float64), clamped to the normal range."""
    finfo = torch.finfo(torch_format)
    clamped = magnitude.abs().clamp(min=finfo.tiny, max=finfo.max)
    return torch.ldexp(
        torch.full_like(clamped, finfo.eps), torch.frexp(clamped).exponent - 1
    )


# FAST_INTERPOLATE lerp: weight in [0, 1] only.
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=MathOperation.SfpuLerp,
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_sfpu_lerp_fast_interpolate(formats, dest_acc, mathop, input_dimensions):
    """c == 0 -> a and c == 1 -> b bit-exact, finite for opposite-sign operands up to
    the format max. Float16_b equals the rounded float64 golden (within 1 ULP with
    fp32 Dest); Float32 is within 1 ULP of max(|a|, |b|) everywhere."""
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    torch_format = format_dict[formats.input_format]
    count = input_dimensions[0] * input_dimensions[1]
    idx = torch.arange(count)
    generator = torch.Generator().manual_seed(0)
    # First half random in [-1, 1], second half +-m / -+m near the format max.
    random_a = torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1
    random_b = torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1
    magnitude = torch.tensor([2.0**127, 3.0e38], dtype=torch.float64)[(idx // 2) % 2]
    sign = 1.0 - 2.0 * (idx % 2).to(torch.float64)
    large = idx >= count // 2
    src_A = torch.where(large, sign * magnitude, random_a).to(torch_format)
    src_B = torch.where(large, -sign * magnitude, random_b).to(torch_format)
    # Every fourth lane has weight 0, the next one weight 1.
    weights = torch.rand(count, generator=generator, dtype=torch.float64)
    weights = torch.where(idx % 4 == 0, 0.0, torch.where(idx % 4 == 1, 1.0, weights))
    src_C = weights.to(torch_format)

    a64, b64, c64 = (t.to(torch.float64) for t in (src_A, src_B, src_C))
    output_format = format_dict[formats.output_format]
    golden = ((1.0 - c64) * a64 + c64 * b64).to(output_format)

    def check_result(golden_tensor, res_tensor):
        assert torch.isfinite(res_tensor).all(), "lerp produced inf or nan"
        assert torch.equal(
            res_tensor[c64 == 0], src_A[c64 == 0].to(output_format)
        ), "c == 0 must return a"
        assert torch.equal(
            res_tensor[c64 == 1], src_B[c64 == 1].to(output_format)
        ), "c == 1 must return b"
        if formats.output_format == DataFormat.Float16_b:
            ulp_diff = (_ordered_bits(res_tensor) - _ordered_bits(golden_tensor)).abs()
            # fp32 Dest adds a packer bf16 rounding on top of the kernel's fp32 rounding.
            max_ulp = 1 if dest_acc == DestAccumulation.Yes else 0
            assert (
                ulp_diff.max() <= max_ulp
            ), f"max ULP diff {ulp_diff.max()} exceeds {max_ulp}"
            return
        exact = (1.0 - c64) * a64 + c64 * b64
        error = (res_tensor.to(torch.float64) - exact).abs() / _ulp_of(
            torch.maximum(a64.abs(), b64.abs()), output_format
        )
        assert (
            error.max() <= 1.0
        ), f"error {error.max():.3f} ULP of max(|a|, |b|) exceeds 1"

    _run_sfpu_ternary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=input_dimensions,
        explicit_inputs=(src_A, src_B, src_C, golden),
        check_result=check_result,
        fast_interpolate=True,
    )


def _skip_where_config(formats, dest_acc):
    """where's supported (format, dest_acc) pairs. Shared by the functional tests and perf."""
    if formats.input_format == DataFormat.Float32 and dest_acc == DestAccumulation.No:
        pytest.skip("DataFormat.Float32 not supported with DestAccumulation.No")
    if (
        formats.input_format == DataFormat.Float16_b
        and dest_acc == DestAccumulation.Yes
    ):
        pytest.skip("DataFormat.Float16_b not supported with DestAccumulation.Yes")


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Int32,
        ],
        same=True,
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=MathOperation.SfpuWhere,
    test_case=["mixed", "all_ones", "all_zeros"],
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_ttnn_where(
    formats,
    dest_acc,
    mathop,
    test_case,
    input_dimensions,
):
    _skip_where_config(formats, dest_acc)

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    src_C, tile_cnt_C, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    if test_case == "all_ones":
        src_A = torch.ones_like(src_A)
    elif test_case == "all_zeros":
        src_A = torch.zeros_like(src_A)

    golden_generator = get_golden_generator(WhereGolden)
    golden = golden_generator(src_A, src_B, src_C)

    configuration = TestConfig(
        "sources/sfpu_ternary_test.cpp",
        formats,
        templates=_sfpu_ternary_compile_params(
            mathop, _APPROX_MODE, tile_cnt_A, 1, MAX_NUM_FACES
        )
        + [
            DEST_SYNC(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[NUM_BLOCKS(tile_cnt_A), NUM_TILES_IN_BLOCK(1)],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            src_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            buffer_C=src_C.flatten(),
            stimuli_C_format=formats.input_format,
            tile_count_C=tile_cnt_C,
        ),
        unpack_to_dest=formats.input_format.is_32_bit(),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    res_from_L1 = configuration.run().result
    res_from_L1 = res_from_L1[: len(golden)]

    assert len(res_from_L1) == len(
        golden
    ), "Result tensor and golden tensor are not of the same length"

    golden_tensor = torch.tensor(
        golden,
        dtype=(
            format_dict[formats.output_format]
            if formats.output_format in [DataFormat.Float16_b, DataFormat.Float32]
            else torch.bfloat16
        ),
    )
    res_tensor = torch.tensor(
        res_from_L1,
        dtype=(
            format_dict[formats.output_format]
            if formats.output_format in [DataFormat.Float16_b, DataFormat.Float32]
            else torch.bfloat16
        ),
    )

    assert torch_equal_nan(golden_tensor, res_tensor), "Assert against golden failed"


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Int32,
        ],
        same=True,
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    mathop=MathOperation.SfpuWhere,
    input_dimensions=_INPUT_DIMENSIONS,
)
def test_ttnn_where_mcw(
    formats,
    dest_acc,
    mathop,
    input_dimensions,
):
    height, width = input_dimensions
    _skip_where_config(formats, dest_acc)

    pattern = torch.arange(height * width) % 2
    C = pattern.view(height, width).to(format_dict[formats.input_format])

    T = torch.ones(height, width, dtype=format_dict[formats.input_format]) * 2
    F = torch.ones(height, width, dtype=format_dict[formats.input_format]) * 11

    golden_generator = get_golden_generator(WhereGolden)
    golden = golden_generator(C, T, F)
    tile_count = height * width // (32 * 32)

    configuration = TestConfig(
        "sources/sfpu_ternary_test.cpp",
        formats,
        templates=_sfpu_ternary_compile_params(
            mathop, _APPROX_MODE, tile_count, 1, MAX_NUM_FACES
        )
        + [
            DEST_SYNC(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[NUM_BLOCKS(tile_count), NUM_TILES_IN_BLOCK(1)],
        variant_stimuli=StimuliConfig(
            C.flatten(),
            formats.input_format,
            T.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count,
            tile_count_res=tile_count,
            buffer_C=F.flatten(),
            stimuli_C_format=formats.input_format,
            tile_count_C=tile_count,
        ),
        unpack_to_dest=formats.input_format.is_32_bit(),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    res_from_L1 = configuration.run().result
    res_from_L1 = res_from_L1[: len(golden)]

    golden_tensor = torch.tensor(
        golden,
        dtype=(
            format_dict[formats.output_format]
            if formats.output_format in [DataFormat.Float16_b, DataFormat.Float32]
            else torch.bfloat16
        ),
    )

    golden_tensor = golden_tensor.flatten()

    res_tensor = torch.tensor(
        res_from_L1,
        dtype=(
            format_dict[formats.output_format]
            if formats.output_format in [DataFormat.Float16_b, DataFormat.Float32]
            else torch.bfloat16
        ),
    )

    assert len(res_tensor) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"
    assert torch_equal_nan(golden_tensor, res_tensor), "Assert against golden failed"


# =============================================================================
# where_tile on raw words. Each operand's words go to L1 as they are, and every result word is checked against a
# model of the op and of the words' path through Dest.
# =============================================================================

# The formats where_tile takes, each on the Dest ttnn runs it on: Float16_b on a 16-bit Dest, the rest on a 32-bit one.
_WHERE_WORD_FORMATS = [
    DataFormat.Float16_b,
    DataFormat.Float32,
    DataFormat.Int32,
    DataFormat.UInt32,
]

# Dest tiles (condition, true value, false value, result) of the call: in place on the condition, as ttnn's ternary
# kernels call it; out of place, above or below the operands; on the true value's tile; and with the condition and the
# true value on one tile, as argmax keeps its running maximum.
_WHERE_TILES = {
    "in_place": (0, 1, 2, 0),
    "out_of_place": (0, 1, 2, 3),
    "out_below": (1, 2, 3, 0),
    "on_true": (0, 1, 2, 1),
    "shared_condition": (0, 0, 1, 0),
}
_WHERE_IN_PLACE = _WHERE_TILES["in_place"]

_BF16_SIGN = 0x8000
_BF16_MAGNITUDE = 0x7FFF
_BF16_INF = 0x7F80
_BF16_SMALLEST_NORMAL = 0x0080
_BF16_ONE = 0x3F80
_BF16_WORDS = 1 << 16
_FP32_SIGN = 0x80000000
_FP32_ONE = 0x3F800000
# Lane patterns repeat every this many lanes, which doesn't divide a tile, so no two tiles hold the same words.
_WHERE_PATTERN_PERIOD = 127
# 32-bit patterns step the upper half of the word, the exponent and the top of the mantissa of a float.
_WHERE_PATTERN_SHIFT_32 = 16

# 32-bit condition and value words for every 32-bit format: zeros of both signs (sign-magnitude -0 is two's complement
# INT32_MIN), subnormals, the smallest normals, +-1, infinities, NaN payloads of both signs (0xFFFFFFFF is also -1),
# words with only their low or only their high half set, and the ends of the integer ranges.
_WHERE_EDGE_WORDS_32 = [
    0x00000000,
    0x80000000,
    0x00000001,
    0x007FFFFF,
    0x80000001,
    0x807FFFFF,
    0x00800000,
    0x80800000,
    0x3F800000,
    0xBF800000,
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0x7F800001,
    0x7FFFFFFF,
    0xFFC00000,
    0xFF800001,
    0xFFFFFFFF,
    0x0000FFFF,
    0xFFFF0000,
    0x00010000,
    0x00008000,
    0x7FFFFFFE,
    0x80000002,
    0xFFFFFFFE,
]
# Random 32-bit words staged after the edge words.
_WHERE_RANDOM_TILES_32 = 7
_WHERE_SEED = 0


def _where_word_dtype(data_format):
    return np.uint16 if data_format == DataFormat.Float16_b else np.uint32


def _where_selects_true(data_format, words):
    """Lanes whose condition word selects the true value. A bf16 zero of either sign or subnormal selects the false
    value; a 32-bit word selects it only when all 32 bits are 0, so -0.0 and subnormals select the true value.
    """
    if data_format == DataFormat.Float16_b:
        return (words & _BF16_MAGNITUDE) >= _BF16_SMALLEST_NORMAL
    return words != 0


def _where_packed(data_format, words):
    """Selected words as they come back to L1. bf16 goes through SrcA and the packer: a zero or subnormal comes back
    as +0 and a NaN as the infinity of its sign. 32-bit words come back unchanged, NaN payloads included.
    """
    if data_format != DataFormat.Float16_b:
        return words
    magnitude = words & _BF16_MAGNITUDE
    words = np.where(magnitude > _BF16_INF, (words & _BF16_SIGN) | _BF16_INF, words)
    return np.where(magnitude < _BF16_SMALLEST_NORMAL, 0, words).astype(np.uint16)


def _where_expected(data_format, tiles, cond, true, false, walked=True):
    """The result words of a call on Dest *tiles*: A, B and C are copied to the first three in order, so a tile named
    twice holds the later copy. Lanes outside *walked* keep the words of the operand on the result's tile.
    """
    dest = {}
    for tile, words in zip(tiles[:3], (cond, true, false)):
        dest[tile] = words
    selected = np.where(
        _where_selects_true(data_format, dest[tiles[0]]),
        dest[tiles[1]],
        dest[tiles[2]],
    )
    if walked is not True:
        selected = np.where(walked, selected, dest[tiles[3]])
    return _where_packed(data_format, selected)


def _run_where_words(
    data_format,
    tiles,
    cond,
    true,
    false,
    vector_mode=VectorMode.RC,
    iterations=_SFPU_ITERATIONS,
):
    """Run where_tile once per tile on raw words (*cond*, *true*, *false*: one row of 1024 words per tile) over the
    shape *vector_mode* and *iterations* map to, and return the result words as they come back to L1.
    """
    tile_count = cond.shape[0]
    dtype = _where_word_dtype(data_format)
    formats = input_output_formats([data_format], same=True)[0]
    templates = [
        (
            ITERATIONS(iterations)
            if isinstance(param, ITERATIONS)
            else VECTOR_MODE(vector_mode) if isinstance(param, VECTOR_MODE) else param
        )
        for param in _sfpu_ternary_compile_params(
            MathOperation.SfpuWhere, _APPROX_MODE, tile_count, 1, MAX_NUM_FACES
        )
    ] + [DEST_SYNC()]
    if tiles != _WHERE_IN_PLACE:
        templates.append(compile_only(SFPU_TERNARY_TILES(*tiles)))

    def staged(words):
        return np.ascontiguousarray(words, dtype=dtype).tobytes()

    # Not named runtimes: that name would add block columns to the perf schema.
    block_runtimes = [NUM_BLOCKS(tile_count), NUM_TILES_IN_BLOCK(1)]
    # Functional only: create_test_or_perf_config adds the L1_TO_L1 run type the kernel reads.
    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=[],
        test_config_kwargs={
            "test_name": "sources/sfpu_ternary_test.cpp",
            "formats": formats,
            "templates": templates,
            "runtimes": block_runtimes,
            "variant_stimuli": StimuliConfig(
                staged(cond),
                data_format,
                staged(true),
                data_format,
                data_format,
                tile_count_A=tile_count,
                tile_count_B=tile_count,
                tile_count_res=tile_count,
                buffer_C=staged(false),
                stimuli_C_format=data_format,
                tile_count_C=tile_count,
            ),
            "unpack_to_dest": data_format.is_32_bit(),
            "dest_acc": dest_acc_for(data_format),
            "compile_time_formats": True,
        },
    )
    configuration.run()
    raw = configuration.variant_stimuli.collect_raw_result_bytes(
        TestConfig.TENSIX_LOCATION
    )
    return np.frombuffer(raw, dtype=dtype).reshape(tile_count, MAX_TILE_ELEMENTS)


def _assert_where_words(cond, true, false, got, want):
    """Every result word is its word of *want*."""
    wrong = np.flatnonzero(got.reshape(-1) != want.reshape(-1))
    cond, true, false = (x.reshape(-1) for x in (cond, true, false))
    got, want = got.reshape(-1), want.reshape(-1)
    assert (
        wrong.size == 0
    ), f"{wrong.size} of {got.size} words differ; first " + ", ".join(
        f"lane {i}: where({cond[i]:#x}, {true[i]:#x}, {false[i]:#x}) -> {got[i]:#x}, want {want[i]:#x}"
        for i in wrong[:8]
    )


def _where_value_pattern(data_format, lanes, base):
    """*lanes* normal words of *data_format* that differ from lane to lane and tile to tile, from *base* up."""
    step = np.arange(lanes) % _WHERE_PATTERN_PERIOD
    if data_format == DataFormat.Float16_b:
        return (base + step).astype(np.uint16)
    return (base + (step << _WHERE_PATTERN_SHIFT_32)).astype(np.uint32)


def _where_condition_words(data_format):
    """Condition words: every bf16 word, or the 32-bit edge words and random words, in whole tiles."""
    if data_format == DataFormat.Float16_b:
        return np.arange(_BF16_WORDS, dtype=np.uint16)
    rng = np.random.default_rng(_WHERE_SEED)
    edges = np.resize(
        np.array(_WHERE_EDGE_WORDS_32, dtype=np.uint32), MAX_TILE_ELEMENTS
    )
    random_words = rng.integers(
        0, 1 << 32, size=_WHERE_RANDOM_TILES_32 * MAX_TILE_ELEMENTS, dtype=np.uint64
    ).astype(np.uint32)
    return np.concatenate([edges, random_words])


@skip_for_quasar
@parametrize(
    data_format=_WHERE_WORD_FORMATS,
    tiles=list(_WHERE_TILES),
)
def test_where_condition_words(data_format, tiles):
    """Every bf16 word, and the 32-bit edge and random words, as the condition, against true and false values that
    differ from lane to lane. With the condition on the true value's tile, the words are both.
    """
    tiles = _WHERE_TILES[tiles]
    cond = _where_condition_words(data_format)
    lanes = cond.size
    if data_format == DataFormat.Float16_b:
        true = _where_value_pattern(data_format, lanes, _BF16_ONE)
        false = _where_value_pattern(data_format, lanes, _BF16_ONE | _BF16_SIGN)
    else:
        true = _where_value_pattern(data_format, lanes, _FP32_ONE)
        false = _where_value_pattern(data_format, lanes, _FP32_ONE | _FP32_SIGN)
    if tiles[1] == tiles[0]:
        true = cond
    cond, true, false = (x.reshape(-1, MAX_TILE_ELEMENTS) for x in (cond, true, false))
    got = _run_where_words(data_format, tiles, cond, true, false)
    _assert_where_words(
        cond, true, false, got, _where_expected(data_format, tiles, cond, true, false)
    )


# bf16 covers every word as the true value and as the false value in two runs of 64 tiles each, the 32-bit formats
# the edge and random words in one.
_WHERE_BF16_VALUE_RUNS = 2


def _where_value_runs(data_format):
    return list(
        range(_WHERE_BF16_VALUE_RUNS if data_format == DataFormat.Float16_b else 1)
    )


@skip_for_quasar
@parametrize(
    data_format=_WHERE_WORD_FORMATS,
    tiles=["in_place", "out_of_place"],
    run=runtime(_where_value_runs),
)
def test_where_value_words(data_format, tiles, run):
    """Each value word selected once as the true value and once as the false value: even lanes take the true value,
    odd lanes the false one, and lanes 2k and 2k + 1 hold word k in the operand they select.
    """
    tiles = _WHERE_TILES[tiles]
    if data_format == DataFormat.Float16_b:
        words = np.arange(_BF16_WORDS, dtype=np.uint16)
        words = words[run::_WHERE_BF16_VALUE_RUNS]
        one = _BF16_ONE
    else:
        words = _where_condition_words(data_format)
        words = words[: words.size // 2]
        one = _FP32_ONE if data_format == DataFormat.Float32 else 1
    dtype = _where_word_dtype(data_format)
    lanes = 2 * words.size
    selects_true = np.arange(lanes) % 2 == 0
    cond = np.where(selects_true, one, 0).astype(dtype)
    # The operand a lane doesn't select holds the previous word, so reading the wrong one fails.
    paired = np.repeat(words, 2)
    other = np.repeat(np.roll(words, 1), 2)
    true = np.where(selects_true, paired, other).astype(dtype)
    false = np.where(selects_true, other, paired).astype(dtype)
    cond, true, false = (x.reshape(-1, MAX_TILE_ELEMENTS) for x in (cond, true, false))
    got = _run_where_words(data_format, tiles, cond, true, false)
    _assert_where_words(
        cond, true, false, got, _where_expected(data_format, tiles, cond, true, false)
    )


# The faces of each tile a vector mode walks.
_WHERE_VECTOR_MODE_FACES = {
    VectorMode.RC: (0, 1, 2, 3),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.None_: (0,),
}
# Rows a face walk covers: whole bands of four, two vectors each.
_WHERE_DEST_VECTOR_ROWS = 4
_WHERE_VECTORS_PER_BAND = 2
# (vector mode, iterations) pairs the shapes of the math coverage table come from: the whole tile, the vector modes'
# faces, and one or two faces of 8 and 4 rows.
_WHERE_SHAPES = {
    "RC_8": (VectorMode.RC, 8),
    "R_8": (VectorMode.R, 8),
    "C_8": (VectorMode.C, 8),
    "None_8": (VectorMode.None_, 8),
    "R_4": (VectorMode.R, 4),
    "R_2": (VectorMode.R, 2),
    "None_4": (VectorMode.None_, 4),
    "None_2": (VectorMode.None_, 2),
}
# Dest tiles of the partial-shape runs: the result goes to an operand's tile, so every lane outside the walk has a
# known word to keep.
_WHERE_SHAPE_TILES = {
    "in_place": _WHERE_TILES["in_place"],
    "on_true": _WHERE_TILES["on_true"],
    "on_false": (0, 1, 2, 2),
}
_WHERE_SHAPE_TILE_COUNT = 4


def _where_walked_lanes(vector_mode, iterations):
    """The lanes of a tile, in L1 order, that the shape with_legacy_shape maps *vector_mode* and *iterations* to
    covers."""
    rows = _WHERE_DEST_VECTOR_ROWS * -(-iterations // _WHERE_VECTORS_PER_BAND)
    lane = np.arange(MAX_TILE_ELEMENTS)
    face = lane // MAX_FACE_ELEMENTS
    row = (lane % MAX_FACE_ELEMENTS) // FACE_C_DIM
    return np.isin(face, _WHERE_VECTOR_MODE_FACES[vector_mode]) & (row < rows)


@skip_for_quasar
@parametrize(
    data_format=_WHERE_WORD_FORMATS,
    shape=list(_WHERE_SHAPES),
    tiles=list(_WHERE_SHAPE_TILES),
)
def test_where_shapes(data_format, shape, tiles):
    """Over the whole tile and part of it, the result written in place on the condition, on the true value or on the
    false value: the condition words of test_where_condition_words against lane-varying values, and every lane
    outside the walk keeps the word of the operand on the result's tile."""
    vector_mode, iterations = _WHERE_SHAPES[shape]
    tiles = _WHERE_SHAPE_TILES[tiles]
    lanes = _WHERE_SHAPE_TILE_COUNT * MAX_TILE_ELEMENTS
    words = _where_condition_words(data_format)
    # Even lanes: for bf16 every 32nd word, all exponents of both signs, for 32-bit the edge words and the first random
    # ones. Odd lanes: 0, so every region of every tile selects both values.
    sampled = lanes // 2
    words = (
        words[:: words.size // sampled]
        if data_format == DataFormat.Float16_b
        else words[:sampled]
    )
    cond = np.zeros(lanes, dtype=words.dtype)
    cond[::2] = words
    if data_format == DataFormat.Float16_b:
        true = _where_value_pattern(data_format, lanes, _BF16_ONE)
        false = _where_value_pattern(data_format, lanes, _BF16_ONE | _BF16_SIGN)
    else:
        true = _where_value_pattern(data_format, lanes, _FP32_ONE)
        false = _where_value_pattern(data_format, lanes, _FP32_ONE | _FP32_SIGN)
    cond, true, false = (x.reshape(-1, MAX_TILE_ELEMENTS) for x in (cond, true, false))
    got = _run_where_words(
        data_format, tiles, cond, true, false, vector_mode, iterations
    )
    walked = _where_walked_lanes(vector_mode, iterations)
    _assert_where_words(
        cond,
        true,
        false,
        got,
        _where_expected(data_format, tiles, cond, true, false, walked),
    )
