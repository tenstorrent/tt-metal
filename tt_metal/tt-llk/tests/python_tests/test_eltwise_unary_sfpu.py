# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import math
import re
import struct
import subprocess
from itertools import product
from pathlib import Path

import pytest
import torch
from conftest import (
    skip_for_blackhole,
    skip_for_quasar,
    skip_for_wormhole,
    wormhole_only,
)
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import distinct_dest_accumulation_modes
from helpers.data_format_inference import (
    dest_acc_for,
    effective_dest_acc,
    unpacks_to_dest,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TilizeGolden,
    UnarySFPUGolden,
    UntilizeGolden,
    get_golden_generator,
    truncate_to_dest_width,
)
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    FastMode,
    FusedSort,
    MathOperation,
    PerfRunType,
    StableSort,
    Transpose,
    VectorMode,
    format_dict,
)
from helpers.param_config import (
    build_param_id,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import ALL_PERF_RUN_TYPES, create_test_or_perf_config
from helpers.sfpu_accuracy_budget import accuracy_contract
from helpers.sfpu_dispatch_constants import RAND_FROM, RAND_SCALE
from helpers.sfpu_domains import (
    _UNARY_OPS_NOT_SWEPT,
    SHIFT_EDGE_AMOUNTS,
    SPECIALS_READY_OPS,
    edge_spec,
    exclude_undefined,
    for_op_pipeline,
    negative_zero_delivered,
    op_edge_points,
    op_threshold,
    sfpu_unary_ops,
    specials_after_nan_sign_gate,
    specials_safe,
    swept_unary_ops,
    unpacks_to_dest,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    DistributionKind,
    StimuliSpec,
    calculate_tile_and_face_counts,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    APPROX_MODE,
    CLAMP_NEGATIVE,
    DEST_SYNC,
    FAST_MODE,
    FUSED_SORT,
    INP_FLOAT32,
    INP_FLOAT32_ARM,
    ITERATIONS,
    LOOP_FACTOR,
    MATH_OP,
    MM_THROTTLE,
    NUM_FACES,
    SFPU_CUMSUM_COMPENSATED,
    SFPU_INPUT_OFFSET,
    SFPU_POLYGAMMA_ORDER,
    SFPU_RELU_MAX_THRESHOLD,
    SFPU_RELU_MIN_INT_THRESHOLD,
    SFPU_SCAN_CHAIN,
    SFPU_SHIFT_AMOUNT,
    SFPU_SOFTPLUS_PARAMS,
    STABLE_SORT,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    VECTOR_MODE,
    DestSync,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    MAX_FACE_ELEMENTS,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
    MAX_TILE_ELEMENTS,
)
from helpers.ulp import FLUSH_SUBNORMAL_OUTPUTS, ulp_distance
from helpers.utils import passed_test, result_tensor

SUPPORTED_FAST_MODE_OPS = [
    MathOperation.Rsqrt,
    MathOperation.Sqrt,
]

# The unary op sweep: two coverage profiles, one test. Every op takes its stimuli from its
# registered domain in _OP_DOMAIN_REGISTRY; the profiles differ only in how much of the
# format/mode matrix each op is worth. BROAD_SWEEP_OPS gets the full format matrix, both
# approximation modes and the multi-block tile shape; STANDARD_SWEEP_OPS is every other
# registered unary op, on Float16_b + Float32 with approximation off (STANDARD_APPROX_OPS
# run it on too). To opt an op out of
# the sweep entirely, list it in sfpu_domains._UNARY_OPS_NOT_SWEPT.

BROAD_SWEEP_OPS = [
    MathOperation.Abs,
    MathOperation.Atanh,
    MathOperation.Asinh,
    MathOperation.Acosh,
    MathOperation.Cos,
    MathOperation.Log,
    MathOperation.Log1p,
    MathOperation.Reciprocal,
    MathOperation.Sin,
    MathOperation.Sqrt,
    MathOperation.Rsqrt,
    MathOperation.Square,
    MathOperation.Tanh,
    MathOperation.Celu,
    MathOperation.Silu,
    MathOperation.Tanhshrink,
    MathOperation.Floor,
    MathOperation.Ceil,
    MathOperation.Trunc,
    MathOperation.Frac,
    MathOperation.Gelu,
    MathOperation.GeluTanh,
    MathOperation.Neg,
    MathOperation.Fill,
    MathOperation.Elu,
    MathOperation.Exp,
    MathOperation.Exp2,
    MathOperation.Hardsigmoid,
    MathOperation.Threshold,
    MathOperation.ReluMax,
    MathOperation.ReluMin,
]

# Every registered unary SFPU op that the broad profile does not already cover, minus the
# ops sfpu_domains marks as deliberately unswept. Sorted so the parametrize ids are stable
# across runs.
STANDARD_SWEEP_OPS = sorted(
    swept_unary_ops() - set(BROAD_SWEEP_OPS),
    key=lambda op: op.name,
)

# Standard-profile ops that also run with approximation on: their kernels read APPROX_MODE and
# perf_eltwise_unary_sfpu.py times both modes.
STANDARD_APPROX_OPS = [
    MathOperation.GeluDerivative,
    MathOperation.I1,
    MathOperation.Polygamma,
    MathOperation.Rdiv,
]

BROAD_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
    ]
)

# The standard profile keeps the two formats that exercise the SFPU's own math without
# a block-float or 16-bit-exponent path in the way: bf16 for the 16-bit dst rounding
# and fp32 for full precision.
STANDARD_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

# 128x256 is 32 tiles, so it runs several Dest blocks and swaps Dest halves between them.
# The single-block path (64x64 fits in one) is left to the standard profile and the 64x64
# edge sweeps below.
BROAD_DIMENSIONS = [[128, 256]]
STANDARD_DIMENSIONS = [[64, 64]]

# Bfp4_b is only exercised as an input format, so the input is pinned to Bfp4_b here
# rather than building the full matrix and skipping the 6 non-Bfp4_b-input combos.
FORMATS_BFP4_B = [
    InputOutputFormat(DataFormat.Bfp4_b, output_format)
    for output_format in [
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
        DataFormat.Bfp4_b,
    ]
]


def _sweep_params(formats, mathops, approx_modes, input_dimensions):
    """Build (formats, approx_mode, mathop, fast_mode, dest_acc, input_dimensions) tuples.

    Fast-mode-capable ops are swept with FastMode.No and FastMode.Yes; every other op
    runs with FastMode.No only. dest_acc sweeps both values, except where TestConfig
    promotes No to Yes for the format combination; those run as Yes only.
    """
    fast_ops = [op for op in mathops if op in SUPPORTED_FAST_MODE_OPS]
    non_fast_ops = [op for op in mathops if op not in SUPPORTED_FAST_MODE_OPS]
    params = []
    for fmt in formats:
        dest_accs = distinct_dest_accumulation_modes(
            fmt, [DestAccumulation.No, DestAccumulation.Yes]
        )
        params += product(
            [fmt],
            approx_modes,
            fast_ops,
            [FastMode.No, FastMode.Yes],
            dest_accs,
            input_dimensions,
        )
        params += product(
            [fmt],
            approx_modes,
            non_fast_ops,
            [FastMode.No],
            dest_accs,
            input_dimensions,
        )
    return params


def _assert_broad_profile_valid():
    """Check the hand-maintained half of the sweep configuration.

    STANDARD_SWEEP_OPS is derived as the complement of BROAD_SWEEP_OPS, so only the
    hand-written lists can go wrong: duplicate entries, non-unary ops, and stale
    _UNARY_OPS_NOT_SWEPT exemptions.
    """
    duplicates = sorted(
        {op.name for op in BROAD_SWEEP_OPS if BROAD_SWEEP_OPS.count(op) > 1}
    )
    assert not duplicates, (
        "These ops are listed more than once in BROAD_SWEEP_OPS and would run their "
        f"whole matrix twice: {duplicates}"
    )
    not_unary = sorted(op.name for op in set(BROAD_SWEEP_OPS) - sfpu_unary_ops())
    assert not not_unary, (
        "These broad-profile ops are classified as having no unary SFPU kernel "
        f"(sfpu_domains._NON_SFPU_UNARY_OPS): {not_unary}"
    )
    stale_exemptions = sorted(
        op.name for op in set(_UNARY_OPS_NOT_SWEPT) - sfpu_unary_ops()
    )
    assert not stale_exemptions, (
        "These ops are exempted in sfpu_domains._UNARY_OPS_NOT_SWEPT but are not unary "
        f"SFPU ops, so the exemption does nothing: {stale_exemptions}"
    )


# The broad profile sweeps the full float matrix and the Bfp4_b input formats over the
# same op list — Bfp4_b is a second format axis, not a second op set. The standard
# profile is bf16/fp32 only, one tile shape, approx mode off except for STANDARD_APPROX_OPS.
UNARY_SWEEP_PARAMS = (
    _sweep_params(
        BROAD_FORMATS,
        BROAD_SWEEP_OPS,
        [ApproximationMode.No, ApproximationMode.Yes],
        BROAD_DIMENSIONS,
    )
    + _sweep_params(
        FORMATS_BFP4_B,
        BROAD_SWEEP_OPS,
        [ApproximationMode.No, ApproximationMode.Yes],
        BROAD_DIMENSIONS,
    )
    + _sweep_params(
        STANDARD_FORMATS,
        STANDARD_SWEEP_OPS,
        [ApproximationMode.No],
        STANDARD_DIMENSIONS,
    )
    + _sweep_params(
        STANDARD_FORMATS,
        STANDARD_APPROX_OPS,
        [ApproximationMode.Yes],
        STANDARD_DIMENSIONS,
    )
)


_assert_broad_profile_valid()


def _assert_dest_acc_ids_match_kernels():
    """Every sweep id must name the Dest width its kernel is built with.

    TestConfig promotes dest_acc to Yes for an outlier format combination, so a dest_acc:No id for
    one would run the dest_acc:Yes kernel while the golden and tolerances assume No.
    """
    promoted = sorted(
        {
            f"{formats.input_format.name}->{formats.output_format.name}"
            for formats, _, _, _, dest_acc, _ in UNARY_SWEEP_PARAMS
            if effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
            != dest_acc
        }
    )
    assert not promoted, (
        "These format combinations are swept with a dest_acc the kernel does not run with "
        f"(TestConfig promotes it): {promoted}"
    )


_assert_dest_acc_ids_match_kernels()


def _gate_unspecified_nan_sign(mathop, formats, dest_acc, specials):
    """*specials*, minus the cells where the golden would assert an unspecified NaN sign.

    Blackhole is untouched -- its SFPMAD guarantees the canonical 0x7fc00000, so the golden's
    canonicalisation is sound there. The rule itself lives in sfpu_domains, shared with
    test_sfpu_binop_scalar's copy of this sweep.
    """
    return specials_after_nan_sign_gate(
        mathop,
        formats.input_format,
        formats.output_format,
        dest_acc,
        specials,
        TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE,
    )


def bh_unless_fp32_skip_reason(formats, dest_acc, arch):
    """Why a driver calling :func:`_skip_bh_unless_fp32` skips this variant on *arch*,
    or ``None``: Blackhole with dest_acc=No only supports Float32->Float32. The exact-op
    guard in test_sfpu_accuracy_budget.py asks it at the table's architecture."""
    if (
        dest_acc == DestAccumulation.No
        and arch == ChipArchitecture.BLACKHOLE
        and formats != InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    ):
        return "This combination is not supported on BH architecture"
    return None


def _skip_bh_unless_fp32(formats, dest_acc):
    reason = bh_unless_fp32_skip_reason(formats, dest_acc, TestConfig.CHIP_ARCH)
    if reason:
        pytest.skip(reason=reason)


_UNARY_SWEEP_ARGNAMES = (
    "formats",
    "approx_mode",
    "mathop",
    "fast_mode",
    "dest_acc",
    "input_dimensions",
)


@pytest.mark.nightly
@pytest.mark.parametrize("dest_sync", [DestSync.Half])
@pytest.mark.parametrize(
    ",".join(_UNARY_SWEEP_ARGNAMES),
    UNARY_SWEEP_PARAMS,
    ids=[build_param_id(_UNARY_SWEEP_ARGNAMES, p) for p in UNARY_SWEEP_PARAMS],
)
def test_eltwise_unary_sfpu(
    formats: list[InputOutputFormat],
    approx_mode: ApproximationMode,
    mathop: MathOperation,
    fast_mode: FastMode,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
    dest_sync: DestSync,
):
    """Every float unary SFPU op, over its registered domain.

    Stimuli come from the per-op registry for every op; the sweep envelope (which profile
    the op is in) is the only thing that varies. See BROAD_SWEEP_OPS.
    """
    broad = mathop in BROAD_SWEEP_OPS

    # The broad profile's formats all run on Blackhole at dest_acc=No; the standard
    # profile allows only Float32->Float32 there.
    if not broad:
        _skip_bh_unless_fp32(formats, dest_acc)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        approx_mode,
        mathop,
        fast_mode,
        input_dimensions,
        dest_sync=dest_sync,
    )


# Approximate reciprocal with a 32-bit Dest on Wormhole runs the precise two-step path.
_RECIPROCAL_APPROX_MAX_ULP = 1


@wormhole_only
def test_reciprocal_approx_fp32_accuracy():
    """Approximate FP32 reciprocal must retain accuracy comparable to the precise path."""
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    input_dimensions = [32, 32]
    result, golden = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=DestAccumulation.Yes,
        approx_mode=ApproximationMode.Yes,
        mathop=MathOperation.Reciprocal,
        input_dimensions=input_dimensions,
        src_A=torch.linspace(
            1.0, 2.0, input_dimensions[0] * input_dimensions[1], dtype=torch.float32
        ),
        return_golden=True,
    )
    distance = ulp_distance(golden, result, flush_subnormals=FLUSH_SUBNORMAL_OUTPUTS)
    assert (
        int(distance.max()) <= _RECIPROCAL_APPROX_MAX_ULP
    ), f"approximate reciprocal reached {int(distance.max())} ULP"


# Deliberate edge values. The random sweep above lands near knees and poles but never on
# them; this lands on them, using the shared metadata in sfpu_domains: domain singularities
# (cat A), op knees and rounding ties (cat D), and IEEE specials where the pipeline can carry
# them (cat B). It is one spec_A on the same driver, and edge_spec() is keyed off the op, so
# adding an op to the registry auto-enrols it here. The format axis is the standard profile;
# what varies is whether specials can be injected, which specials_safe() decides per
# (input, output, dest_acc).

_EDGE_SWEEP_OPS = sorted(swept_unary_ops(), key=lambda o: o.name)

# What the cat-A/cat-D probes found on Wormhole, recorded as non-strict xfails so each case
# still executes and reports XPASS if the behaviour changes.
#
# Five of the six recorded divergences are fixed in the kernels: Sign and Heaviside on -0.0 in
# #55306, and Sqrt, Rsqrt and SqrtCustom here. Only Reciprocal on 1/NaN is left, with its
# reason in _EDGE_DIVERGENCE_REASON. Wormhole and Blackhole only; Quasar carries its own
# kernels, and a failure there is a divergence to fix at the kernel rather than record here.
#
# This sweep does not settle the signed-zero results: passed_test() treats -0.0 and +0.0 as
# equal, and it runs ApproximationMode.No only. test_sqrt_family_negative_zero_regression
# reads the raw 32-bit result on both approximation modes instead.
#
# Reciprocal is derived rather than listed: it diverges on exactly the combinations that
# deliver the NaN probe, so the set stays right if the format axis changes.
_EDGE_KNOWN_DIVERGENCES = {
    MathOperation.Reciprocal: tuple(
        (fmt.input_format, fmt.output_format, dest_acc)
        for fmt in input_output_formats([DataFormat.Float16_b, DataFormat.Float32])
        for dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
        if specials_safe(fmt.input_format, fmt.output_format, dest_acc)
    ),
}

_EDGE_DIVERGENCE_REASON = {
    MathOperation.Reciprocal: "1/NaN returns +0; IEEE, torch and the golden all give NaN. "
    "Every other special agrees, so this is the NaN probe alone, and it diverges on every "
    "combination that delivers one. Not prescribed by the ISA, and a guard costs the op "
    "1.44x, so it is left unfixed.",
}


def _assert_signed_zero_partition_valid():
    """None of the signed-zero ops may carry edge divergences any more.

    Sign and Heaviside held the two unpack_to_dest combinations and Signbit the complementary
    six, and the partition between them was the evidence that -0.0 reaches the LREG on exactly
    those two. Sqrt and Rsqrt held the same two. All of it is gone, for the different reasons
    recorded below. Asserting their absence at collection keeps a table edit from skipping the
    reasoning: an entry here would be a non-strict xfail that XPASSes every run.
    """
    fixed_or_not_delivered = {
        MathOperation.Sign: (
            "sign(-0.0) returns 0 now. calculate_sign takes its zero arm on sfpi::abs(v), "
            "which puts -0.0 inside the documented SFPSETCC contract, so this was fixed rather than "
            "reclassified -- an entry here means the kernel regressed."
        ),
        MathOperation.Heaviside: (
            "heaviside(-0.0) returns the scalar now. Its zero arm ignores the sign bit, as Sign's "
            "does (SFPLZ NOSGN on Wormhole, sfpi::abs(v) on Blackhole), for the same SFPSETCC "
            "reasoning."
        ),
        MathOperation.Signbit: (
            "Signbit's divergences were a stimulus limitation, not a kernel defect. An entry "
            "here means the delivery gate changed -- re-derive it rather than restoring it."
        ),
        MathOperation.Sqrt: (
            "sqrt(-0.0) returns -0.0 now. In ckernel_sfpu_sqrt.h, Wormhole's exact sqrt copies "
            "x's sign onto the result at the end of its branch; approximate sqrt, and Blackhole's "
            "exact sqrt, return x from the zero-magnitude arm. An entry here means one of those "
            "regressed. test_sqrt_family_negative_zero_regression is what actually pins the sign, "
            "since this sweep cannot tell the two zeros apart."
        ),
        MathOperation.Rsqrt: (
            "rsqrt(-0.0) returns -inf now, from the v_else of the refinement guard in "
            "ckernel_sfpu_sqrt.h. Same regression test as Sqrt."
        ),
    }

    for op, why in fixed_or_not_delivered.items():
        assert op not in _EDGE_KNOWN_DIVERGENCES, why


_assert_signed_zero_partition_valid()


@pytest.mark.nightly
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    mathop=_EDGE_SWEEP_OPS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_edges(
    request,
    formats: list[InputOutputFormat],
    mathop: MathOperation,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    _skip_bh_unless_fp32(formats, dest_acc)

    # Two independent gates, and both have to pass: _SPECIALS_READY_OPS says the *golden*
    # defines a result for non-finite inputs, specials_safe() says the *pipeline* delivers
    # them intact. Neither implies the other.
    specials = mathop in SPECIALS_READY_OPS and specials_safe(
        formats.input_format, formats.output_format, dest_acc
    )

    specials = _gate_unspecified_nan_sign(mathop, formats, dest_acc, specials)

    # Marked after the gate: the one recorded divergence left is Reciprocal's on the NaN
    # probe, so where the gate has taken cat B away the probe is not sent and the entry
    # would be a non-strict xfail that XPASSes every run.
    diverges_here = (formats.input_format, formats.output_format, dest_acc) in (
        _EDGE_KNOWN_DIVERGENCES.get(mathop, ())
    )
    if diverges_here and specials:
        request.node.add_marker(
            pytest.mark.xfail(reason=_EDGE_DIVERGENCE_REASON[mathop], strict=False)
        )

    spec_A = edge_spec(
        mathop,
        formats.input_format,
        formats.output_format,
        specials=specials,
        dest_acc=dest_acc,
    )
    if spec_A is None:
        # Smooth everywhere: no singularity, no knee, and specials not carryable here, so the
        # random sweep above already covers everything an edge probe could add.
        pytest.skip(
            reason=f"{mathop.name} has no edge values for this pipeline "
            f"(no domain boundary, no op knee, specials not preserved)"
        )

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=spec_A,
    )


# sqrt_custom(+/-inf): strict assertions on two named values, outside the edge sweep because
# the sweep cannot distinguish the two NaNs it would have to. Float32 -> Float32 at dest_acc=Yes,
# because a 16-bit output narrows NaN to inf and could not show a regression.
#
# Wormhole and Blackhole only, and no Quasar expectation is recorded here: this test cannot run
# there at all. The driver it builds pulls in llk_sfpu/ckernel_sfpu_mask.h, which has no Quasar
# copy, and nothing collects it either -- it sits outside python_tests/quasar/, carries no
# `quasar` marker, and is nightly, each of which the Quasar and ttsim runners exclude.
#
# The -inf half pins the NEGATIVE_INFINITY_SAFE instantiation, which calculate_sqrt_custom opts
# into and nothing in production does. erfinv, asin and acos take the default and still get
# -inf; that is deliberate and unreachable for them, and priced in ckernel_sfpu_sqrt_custom.h.
@pytest.mark.nightly
def test_sqrt_custom_infinity_regression(request):
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    dest_acc = DestAccumulation.Yes
    input_dimensions = [32, 32]

    # If this ever goes False the pipeline stopped delivering +inf and the assertion below
    # would pass vacuously -- fail loudly instead of quietly testing nothing.
    assert specials_safe(formats.input_format, formats.output_format, dest_acc), (
        "Float32 -> Float32 at dest_acc=Yes no longer carries specials; re-derive the "
        "combination this regression test runs on before editing it."
    )

    num_elements = input_dimensions[0] * input_dimensions[1]
    # A finite control alongside the probe: if the guard is ever widened to pass everything
    # through, sqrt_custom(4.0) stops being 2.0 and this catches it in the same run.
    src_A = torch.full((num_elements,), 4.0, dtype=torch.float32)
    src_A[0] = float("inf")
    src_A[1] = float("-inf")
    src_B = torch.zeros(num_elements, dtype=torch.float32)

    res = torch.tensor(
        eltwise_unary_sfpu(
            formats=formats,
            dest_acc=dest_acc,
            approx_mode=ApproximationMode.No,
            mathop=MathOperation.SqrtCustom,
            fast_mode=FastMode.No,
            input_dimensions=input_dimensions,
            src_A=src_A,
            src_B=src_B,
            unpack_to_dest=True,
            check_golden=False,
        ),
        dtype=torch.float32,
    )

    assert res[0] == float("inf"), (
        f"sqrt_custom(+inf) returned {res[0]!r}, expected +inf. The non-finite guard in "
        "ckernel_sfpu_sqrt_custom.h is what prevents this. See tt-metal issue #52930."
    )
    assert torch.isnan(res[1]), (
        f"sqrt_custom(-inf) returned {res[1].item()!r}, expected NaN. The NEGATIVE_INFINITY_SAFE "
        "arm in ckernel_sfpu_sqrt_custom.h is what produces this; a -inf means the arm did not "
        "fire, and a +inf means the qNaN it writes is not a positive one."
    )
    # Tolerance, not equality: sqrt_custom is an approximation, so the band only has to
    # separate a computed 2.0 from a passed-through 4.0.
    assert torch.allclose(res[2:], torch.tensor(2.0), rtol=1e-3, atol=0.0), (
        f"sqrt_custom(4.0) is no longer ~2.0 on the lanes around the probes "
        f"(max deviation {(res[2:] - 2.0).abs().max().item():.6g}); the non-finite guard's "
        "predicate has been widened to divert finite lanes."
    )


# sqrt(-0) and rsqrt(-0), read back as raw bit patterns. Outside the edge sweep because
# passed_test() treats -0.0 and +0.0 as equal, so only an integer comparison can tell them
# apart, and because the sweep runs ApproximationMode.No while _calculate_sqrt_body_ has a
# second copy of these guards under APPROXIMATE. Float32 -> Float32 at dest_acc=Yes is the only
# pipeline that delivers a real -0.0 and returns 32 bits intact.
#
# FastMode.No pins default-mode behavior, including the negative-input clamp. Fast sqrt
# does not preserve signed zero, and fast rsqrt skips the negative-input clamp; these
# modes are selected by sqrt_tile<true> and rsqrt_tile<RsqrtMode::Fast>, respectively.
@pytest.mark.nightly
@pytest.mark.parametrize(
    "approx_mode",
    [ApproximationMode.No, ApproximationMode.Yes],
    ids=lambda m: f"approx_{m.name}",
)
@pytest.mark.parametrize(
    "mathop, negative_zero_bits, positive_zero_bits",
    [
        # IEEE: sqrt(-0) = -0, sqrt(+0) = +0.
        (MathOperation.Sqrt, 0x80000000, 0x00000000),
        # IEEE: rsqrt(-0) = -inf, rsqrt(+0) = +inf.
        (MathOperation.Rsqrt, 0xFF800000, 0x7F800000),
    ],
    ids=lambda v: v.name if isinstance(v, MathOperation) else f"0x{v:08X}",
)
def test_sqrt_family_negative_zero_regression(
    mathop, negative_zero_bits, positive_zero_bits, approx_mode
):
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    dest_acc = DestAccumulation.Yes
    input_dimensions = [32, 32]

    # If this ever goes False the pipeline stopped delivering -0.0 and the -0.0 assertion
    # below would really be testing +0.0 -- fail loudly rather than quietly testing nothing.
    assert negative_zero_delivered(formats.input_format, dest_acc), (
        "Float32 at dest_acc=Yes no longer delivers a real -0.0 to the LREG; re-derive the "
        "combination this regression test runs on before editing it."
    )

    num_elements = input_dimensions[0] * input_dimensions[1]
    # -0.0 and +0.0 side by side, so a guard that sets a sign rather than carrying the input's
    # fails one of the two.
    src_A = torch.full((num_elements,), 4.0, dtype=torch.float32)
    src_A[0] = -0.0
    src_A[1] = 0.0
    # A negative that must stay NaN: catches the zero-magnitude arm being widened.
    src_A[2] = -1.0
    src_B = torch.zeros(num_elements, dtype=torch.float32)

    res = torch.tensor(
        eltwise_unary_sfpu(
            formats=formats,
            dest_acc=dest_acc,
            approx_mode=approx_mode,
            mathop=mathop,
            fast_mode=FastMode.No,
            input_dimensions=input_dimensions,
            src_A=src_A,
            src_B=src_B,
            unpack_to_dest=True,
            check_golden=False,
        ),
        dtype=torch.float32,
    )
    bits = res.view(torch.int32)
    op = mathop.name.lower()

    assert bits[0].item() & 0xFFFFFFFF == negative_zero_bits, (
        f"{op}(-0.0) returned 0x{bits[0].item() & 0xFFFFFFFF:08X} ({res[0].item()!r}), "
        f"expected 0x{negative_zero_bits:08X}. See the signed-zero arms in "
        "ckernel_sfpu_sqrt.h."
    )
    assert bits[1].item() & 0xFFFFFFFF == positive_zero_bits, (
        f"{op}(+0.0) returned 0x{bits[1].item() & 0xFFFFFFFF:08X} ({res[1].item()!r}), "
        f"expected 0x{positive_zero_bits:08X}."
    )
    assert torch.isnan(res[2]), (
        f"{op}(-1.0) returned {res[2].item()!r}, expected NaN; the zero-magnitude arm is "
        "swallowing ordinary negative inputs."
    )
    # The rest of the tile is 4.0, catching a guard that fires on every lane.
    expected = 2.0 if mathop == MathOperation.Sqrt else 0.5
    assert torch.allclose(res[3:], torch.tensor(expected), rtol=1e-2, atol=0.0), (
        f"{op}(4.0) is no longer ~{expected} on the lanes around the probes "
        f"(max deviation {(res[3:] - expected).abs().max().item():.6g})."
    )


# Exact edge results: every negative other than -0 gives the canonical NaN; +inf and +/-0 map
# to themselves.
_SQRT_EDGE_PROBES = (
    # (input bits, expected output bits); None means any NaN.
    (0xFFC00001, 0x7FC00000),  # -qNaN with payload
    (0xFF800001, 0x7FC00000),  # -sNaN
    (0xFFFFFFFF, 0x7FC00000),  # -NaN, all payload bits
    (0xFF800000, 0x7FC00000),  # -inf
    (0xFF7FFFFF, 0x7FC00000),  # -FLT_MAX
    (0x80000001, 0x7FC00000),  # -min subnormal
    (0x807FFFFF, 0x7FC00000),  # -max subnormal
    (0xBF800000, 0x7FC00000),  # -1.0
    (0x7F800000, 0x7F800000),  # +inf
    (0x7FC00001, None),  # +qNaN with payload
    (0x80000000, 0x80000000),  # -0
    (0x00000000, 0x00000000),  # +0
)


@pytest.mark.nightly
@wormhole_only
@pytest.mark.parametrize(
    "approx_mode",
    [ApproximationMode.No, ApproximationMode.Yes],
    ids=lambda m: f"approx_{m.name}",
)
def test_sqrt_edge_specials_bit_exact(approx_mode):
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    dest_acc = DestAccumulation.Yes
    input_dimensions = [32, 32]
    num_elements = input_dimensions[0] * input_dimensions[1]

    probe_bits = torch.tensor(
        [b - (1 << 32) if b >= 1 << 31 else b for b, _ in _SQRT_EDGE_PROBES],
        dtype=torch.int32,
    )
    src_A = torch.full((num_elements,), 4.0, dtype=torch.float32)
    src_A[: len(_SQRT_EDGE_PROBES)] = probe_bits.view(torch.float32)
    src_B = torch.zeros(num_elements, dtype=torch.float32)

    res = torch.tensor(
        eltwise_unary_sfpu(
            formats=formats,
            dest_acc=dest_acc,
            approx_mode=approx_mode,
            mathop=MathOperation.Sqrt,
            fast_mode=FastMode.No,
            input_dimensions=input_dimensions,
            src_A=src_A,
            src_B=src_B,
            unpack_to_dest=True,
            check_golden=False,
        ),
        dtype=torch.float32,
    )
    bits = res.view(torch.int32)

    mismatches = []
    for lane, (in_bits, want) in enumerate(_SQRT_EDGE_PROBES):
        got = bits[lane].item() & 0xFFFFFFFF
        ok = torch.isnan(res[lane]).item() if want is None else got == want
        if not ok:
            want_str = "NaN" if want is None else f"0x{want:08X}"
            mismatches.append(
                f"sqrt(0x{in_bits:08X}) = 0x{got:08X}, expected {want_str}"
            )
    assert not mismatches, "; ".join(mismatches)
    filler = res[len(_SQRT_EDGE_PROBES) :]
    if approx_mode == ApproximationMode.Yes:
        # The 10-bit algorithm's sqrt(4) is 2 * (1 + 8.8e-4).
        assert torch.allclose(filler, torch.tensor(2.0), rtol=2.0**-10, atol=0.0)
    else:
        # sqrt(4) = 2 exactly, so a weakened refinement shows up bitwise.
        filler_bits = filler.view(torch.int32)
        off = (filler_bits != 0x40000000).nonzero().flatten()
        assert off.numel() == 0, (
            f"sqrt(4.0) != 0x40000000 on {off.numel()} lanes, "
            f"first 0x{filler_bits[off[0]].item() & 0xFFFFFFFF:08X}"
            if off.numel()
            else ""
        )


# The ULP sweep's Float32 inputs sit on the bf16 lattice (|x| <= 1 - 2**-8), so it never reaches
# erfinv's fp32 tail polynomial (|x| > 0.99954). These fp32 inputs walk the whole tail.
_ERFINV_TAIL_MAX_ULP = 256


@wormhole_only
def test_erfinv_fp32_tail_ulp():
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    input_dimensions = [64, 64]
    # x = +/-(1 - k * 2**-24), k = 1, 5, ..., 8189: the neighbours of +/-1 up to the u = -7 break.
    magnitude = 1.0 - torch.arange(1, 8192, 4, dtype=torch.float64) * 2.0**-24
    src_A = torch.cat([magnitude, -magnitude]).to(torch.float32)

    res = torch.tensor(
        eltwise_unary_sfpu(
            formats=formats,
            dest_acc=DestAccumulation.Yes,
            approx_mode=ApproximationMode.No,
            mathop=MathOperation.Erfinv,
            fast_mode=FastMode.No,
            input_dimensions=input_dimensions,
            src_A=src_A,
            src_B=torch.zeros_like(src_A),
            unpack_to_dest=True,
            check_golden=False,
        ),
        dtype=torch.float32,
    )

    golden = torch.erfinv(src_A.to(torch.float64)).to(torch.float32)
    steps = ulp_distance(golden, res)
    worst = int(steps.argmax())
    assert int(steps.max()) <= _ERFINV_TAIL_MAX_ULP, (
        f"erfinv fp32 tail: max {int(steps.max())} ULP at x={src_A[worst].item()!r} "
        f"(got {res[worst].item()!r}, expected {golden[worst].item()!r})"
    )


def _fp16_lanes(mask, x, got, limit=4):
    """The first *limit* lanes of *mask* as ``x -> got``."""
    return ", ".join(
        f"{x[i].item()!r} -> {got[i].item()!r}"
        for i in mask.nonzero().flatten()[:limit].tolist()
    )


# For x >= 0, hardmish(x) is x; this checks every positive normal fp16. dest_acc=Yes is a 32-bit Dest, the control.
# Blackhole skips dest_acc=No because Float16 input with dest accumulation off is unsupported there.
@pytest.mark.parametrize(
    "dest_acc",
    [DestAccumulation.No, DestAccumulation.Yes],
    ids=lambda d: f"dest_acc_{d.name}",
)
def test_hardmish_float16_dest_identity_branch(dest_acc: DestAccumulation):
    formats = InputOutputFormat(DataFormat.Float16, DataFormat.Float16)
    _skip_bh_unless_fp32(formats, dest_acc)

    # 32 tiles, so blocks divide evenly at both Dest widths (8 or 4 tiles per half).
    input_dimensions = [256, 128]
    num_elements = input_dimensions[0] * input_dimensions[1]

    # 0x0400..0x7BFF: every positive normal fp16, ending at 65504. Subnormals are left out
    # because the unpack flushes them, which is the unpack and not the op.
    probes = torch.arange(0x0400, 0x7C00, dtype=torch.int16).view(torch.float16)
    # Quadratic-branch inputs exact in fp16 and bf16, so they show the op ran whatever the round.
    sentinels = {-0.5: -0.375, -1.0: -0.5, -1.5: -0.375, -4.0: 0.0}
    num_sentinel_lanes = num_elements - probes.numel()
    sentinel_in = torch.tensor(list(sentinels), dtype=torch.float16).repeat(
        num_sentinel_lanes // len(sentinels)
    )
    sentinel_out = torch.tensor(list(sentinels.values()), dtype=torch.float16).repeat(
        num_sentinel_lanes // len(sentinels)
    )
    src_fp16 = torch.cat([probes, sentinel_in])
    src_A = src_fp16.to(torch.float32)
    src_B = torch.zeros(num_elements, dtype=torch.float32)

    res = torch.tensor(
        eltwise_unary_sfpu(
            formats=formats,
            dest_acc=dest_acc,
            approx_mode=ApproximationMode.No,
            mathop=MathOperation.Hardmish,
            fast_mode=FastMode.No,
            input_dimensions=input_dimensions,
            src_A=src_A,
            src_B=src_B,
            unpack_to_dest=False,
            check_golden=False,
        ),
        dtype=torch.float32,
    ).to(torch.float16)
    assert res.numel() == num_elements, "result and stimulus differ in length"

    # By value: -4.0 answers a zero whose sign the kernel does not pin.
    res_sentinel = res[probes.numel() :]
    off = res_sentinel != sentinel_out
    num_off = int(off.sum())
    assert num_off == 0, (
        f"hardmish missed {num_off} of {off.numel()} quadratic-branch sentinels "
        f"(dest_acc={dest_acc.name}), e.g. hardmish({sentinel_in[off][0].item()!r}) = "
        f"{res_sentinel[off][0].item()!r}, expected {sentinel_out[off][0].item()!r}. The "
        "op did not run on fp16 values, so the identity-branch checks would prove nothing."
    )

    x, got = probes, res[: probes.numel()]
    wrong = got.view(torch.int16) != x.view(torch.int16)
    num_wrong = int(wrong.sum())
    nonfinite = wrong & ~torch.isfinite(got)
    assert num_wrong == 0, (
        f"hardmish(x) != x on {num_wrong} of {x.numel()} positive fp16 inputs "
        f"(dest_acc={dest_acc.name}), e.g. {_fp16_lanes(wrong, x, got)}; "
        f"{int(nonfinite.sum())} non-finite: {_fp16_lanes(nonfinite, x, got) or 'none'}. "
        "For x >= 0 hardmish is the identity; a mismatch on a 16-bit Dest is the result being "
        "rounded to bf16 although the Dest holds fp16a. See ckernel_sfpu_hardmish.h."
    )


# Integer unary SFPU ops. Each has a dedicated integer kernel and runs through the
# shared driver with the input unpacked straight to DST (dest_acc=Yes is required for
# the 32-bit int path). Golden is exact (no PCC/tolerance).
_INT_UNARY_OPS = [
    MathOperation.LeftShift,
    MathOperation.RightShift,
    MathOperation.UnaryMaxInt32,
    MathOperation.UnaryMinInt32,
    MathOperation.UnaryMaxUint32,
    MathOperation.UnaryMinUint32,
    # relu_min is the only entry that is not an integer-only op. sfpu_operations.h selects
    # the vInt branch of _relu_min_ at runtime on math_format == Int32, and nothing else
    # drives that branch -- the float sweeps all take the vFloat one -- so without this the
    # integer half of the kernel, including its 2's-complement to sign+magnitude threshold
    # conversion, has no coverage at all.
    MathOperation.ReluMin,
]

# Ops whose kernel interprets DST as unsigned; run them under UInt32.
_UINT32_INT_UNARY_OPS = {
    MathOperation.UnaryMaxUint32,
    MathOperation.UnaryMinUint32,
}


def _int_unary_stimuli_spec(mathop):
    # Shifts use a fixed shift of 3, so keep inputs small-positive: x << 3 must stay
    # inside the positive int32 range (Dst is sign-magnitude, so hitting the sign bit
    # would diverge from the two's-complement golden).
    if mathop in (MathOperation.LeftShift, MathOperation.RightShift):
        return StimuliSpec.uniform(low=0.0, high=1_000_000.0)

    # Unary max/min compare against a fixed scalar, and a uniform draw reaches that scalar
    # with probability ~0, so the tie would never be driven. Take the exact value from
    # op_edge_points() and pair it with a deterministic spread either side.
    edges = [int(v) for v in op_edge_points(mathop)]
    if not edges:
        raise AssertionError(
            f"{mathop.name} has no op_edge_points() entry, so the int sweep cannot probe "
            "its comparison scalar — add one in sfpu_domains._OP_EDGES"
        )
    straddle = [float(v + d) for v in edges for d in (-1, 0, 1)]
    # Positive-only keeps signed and unsigned interpretations identical (safe under
    # sign-magnitude Dst).
    spread = [float(v) for v in range(0, 2001, 125)]
    return StimuliSpec.custom(values=straddle + spread, seed=0)


@skip_for_quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.GeluTanh],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
def test_eltwise_unary_sfpu_gelu_tanh_bf16_dest(formats, dest_acc, mathop):
    # Both signs, past the logistic underflow; Blackhole BF16 DEST runs the generated kernel.
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        [64, 64],
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-16.0, high=16.0),
    )


@parametrize(
    mathop=_INT_UNARY_OPS,
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_int(
    mathop: MathOperation,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    int_format = (
        DataFormat.UInt32 if mathop in _UINT32_INT_UNARY_OPS else DataFormat.Int32
    )
    formats = InputOutputFormat(int_format, int_format)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=_int_unary_stimuli_spec(mathop),
    )


_INT32_MAX = 2**31 - 1
_INT32_MIN = -(2**31)

# Both signs are swept. Every threshold reaches the vInt branch; what the negative half alone
# reaches is the overflow-safe compare it is split on, and Wormhole's hand-built threshold
# encoding. The negative extreme stops short of INT_MIN: CustomStrategy clamps stimuli at
# info.min + 1, so no input could straddle it.
_RELU_MIN_INT_THRESHOLDS = [-(_INT32_MAX - 1), -1000, -5, -1, 0, 5, 1000, _INT32_MAX]


def _relu_min_int_stimuli_spec(threshold: int) -> StimuliSpec:
    """Values straddling *threshold*, plus both ends of int32.

    Built around the threshold rather than a fixed span, so the clamp actually fires for a
    negative threshold. The range ends exercise the compare between far-apart operands.
    """
    # Straddling the boundary, then a decade either side of it. Offsets that leave the
    # stimuli range are dropped rather than folded onto its ends, which is what the thresholds
    # at the extremes would otherwise turn most of them into.
    offsets = (-1000, -100, -10, -2, -1, 0, 1, 2, 10, 100, 1000)
    candidates = [threshold + d for d in offsets] + [-_INT32_MAX, _INT32_MAX]
    values = sorted({v for v in candidates if -_INT32_MAX <= v <= _INT32_MAX})
    return StimuliSpec.custom(values=[float(v) for v in values], seed=0)


@parametrize(
    threshold=_RELU_MIN_INT_THRESHOLDS,
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_relu_min_int_threshold(
    threshold: int,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    """relu_min on Int32 against both signs of threshold.

    The negative half is the point, and the golden is an exact integer max, so a wrong
    threshold shows up as a wrong clamp value rather than a tolerance miss.

    Int32 stimuli are two's complement, which is how ttnn feeds the device -- see
    use_int32_twos_complement in test_sfpu_reduce.py. Under this file's sign-magnitude
    default a kernel that reads Dst in the other encoding would pass instead.
    """
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        MathOperation.ReluMin,
        FastMode.No,
        input_dimensions,
        spec_A=_relu_min_int_stimuli_spec(threshold),
        relu_min_int_threshold=threshold,
        twos_complement=True,
    )


# Cat F: relu_max's threshold, which SFPU_RELU_MAX_THRESHOLD makes reachable, probed where the
# kernel's two SFPSWAP folds (max(min(x, t), 0)) meet the values a sign-magnitude total order
# ranks differently from IEEE: both NaN signs, both zeros, the infinities, the subnormal extremes,
# and the threshold itself with its two fp neighbours. The thresholds are the ones production
# passes -- relu6's 6.0 -- plus the two the sweep's fixed 5.0 cannot reach: zero, where the
# relu clamp alone decides, and a negative one, where every lane must come out +0.0.
#
# The gate is exact bits, not the op's tolerance: relu_max's result is always one of its input,
# the threshold or +0.0, so there is no rounding to allow for, and a tolerance would pass a -0.0
# for a +0.0 and a flushed subnormal for the subnormal.
_RELU_MAX_THRESHOLDS = [6.0, 0.0, -1.0, -0.0]

_FP32_MIN_SUBNORMAL = struct.unpack("<f", struct.pack("<I", 0x00000001))[0]
_FP32_MAX_SUBNORMAL = struct.unpack("<f", struct.pack("<I", 0x007FFFFF))[0]
_NEGATIVE_NAN = struct.unpack("<f", struct.pack("<I", 0xFFC00000))[0]


def _relu_max_probe_spec(threshold, formats, dest_acc):
    """The probe values for one (threshold, pipeline), as a per-face custom spec.

    Each group is added only where the pipeline delivers it intact, on the same rules the
    edge sweep uses: specials_safe() for the non-finites and negative_zero_delivered() for
    -0.0. The subnormals go in on the unpack-to-dest path (32-bit input, dest_acc=Yes) only;
    measured on Blackhole they read back as +0.0 there too (both signs, both extremes), and
    the golden's FTZ model (_flush_subnormals_of_dtype) says the same, so what the probe pins
    is that the flush is unchanged, not that a subnormal survives.
    """
    torch_format = format_dict[formats.input_format]
    t = torch.tensor([threshold], dtype=torch_format)
    above = torch.nextafter(t, torch.tensor([float("inf")], dtype=torch_format)).item()
    below = torch.nextafter(t, torch.tensor([float("-inf")], dtype=torch_format)).item()

    values = [
        threshold,
        above,
        below,
        -threshold,
        2.0 * threshold,
        0.0,
        1.0,
        -1.0,
        3.0,
        -3.0,
    ]
    if specials_safe(formats.input_format, formats.output_format, dest_acc):
        values += [float("inf"), float("-inf"), float("nan"), _NEGATIVE_NAN]
    if negative_zero_delivered(formats.input_format, dest_acc):
        values.append(-0.0)
    if unpacks_to_dest(formats.input_format, dest_acc):
        values += [
            _FP32_MIN_SUBNORMAL,
            -_FP32_MIN_SUBNORMAL,
            _FP32_MAX_SUBNORMAL,
            -_FP32_MAX_SUBNORMAL,
        ]
    return StimuliSpec.custom(values=values, seed=0)


QUICK_GELU_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.QuickGelu],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


@skip_for_quasar
@skip_for_wormhole
@parametrize(**QUICK_GELU_SWEEP)
def test_eltwise_unary_sfpu_quick_gelu(formats, dest_acc, mathop):
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        [64, 64],
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-16.0, high=16.0),
    )


# Cumsum, Cumprod and Rand have no sfpu_domains entry, so the registry-driven sweeps leave them
# out; these sweeps are their functional runs, and perf_eltwise_unary_sfpu.py measures the same
# ones. 128x64 is 8 tiles, two Dest blocks on a 32-bit Dest; 64x64 is 4 tiles, one block.
_SCAN_RAND_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32], same=True
)
_SCAN_RAND_DIMENSIONS = [[128, 64], [64, 64]]


def cumsum_compensated_modes(mathop, formats):
    """ttnn.cumsum runs CumsumMode::Compensated for Float32 input and output, and the plain
    scan otherwise; the plain fp32 scan stays reachable (integral image, disable_compensation).
    """
    if mathop == MathOperation.Cumsum and (
        formats.input_format == formats.output_format == DataFormat.Float32
    ):
        return [False, True]
    return [False]


# scan_chain=True chains the tiles of each Dest block, so every tile but the first runs
# first = false (SFPU_SCAN_CHAIN). cumsum_compensated=True runs the Kahan cumsum
# (SFPU_CUMSUM_COMPENSATED).
SCAN_SWEEP = dict(
    formats=_SCAN_RAND_FORMATS,
    mathop=[MathOperation.Cumsum, MathOperation.Cumprod],
    dest_acc=lambda formats: distinct_dest_accumulation_modes(
        formats, [DestAccumulation.No, DestAccumulation.Yes]
    ),
    scan_chain=[False, True],
    cumsum_compensated=cumsum_compensated_modes,
    input_dimensions=_SCAN_RAND_DIMENSIONS,
)

# rand stores fp32 draws, so it runs on a 32-bit Dest only, as the rand op configures it; on a
# 16-bit Dest most of the tile is left unwritten.
RAND_SWEEP = dict(
    formats=_SCAN_RAND_FORMATS,
    mathop=[MathOperation.Rand],
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=_SCAN_RAND_DIMENSIONS,
)

# Both signs, so a chain sees cancellation (cumsum) and sign flips (cumprod). Cumprod's factors stay
# near 1 so a 256-row chained product neither underflows nor overflows.
_SCAN_STIMULI = {
    MathOperation.Cumsum: StimuliSpec.uniform(-1.0, 1.0),
    MathOperation.Cumprod: StimuliSpec.uniform(intervals=[(-1.1, -0.9), (0.9, 1.1)]),
}


def _column_scan_golden(
    mathop, src_A, formats, dest_acc, input_dimensions, scan_chain, cumsum_compensated
):
    """Row-major golden of the column scan, tile by tile in L1 order.

    Each tile is scanned top to bottom. With *scan_chain*, a tile other than the first of
    its Dest block continues the previous tile's last row, as the kernel's carried
    registers do; otherwise every chain starts from 0 (cumsum) or 1 (cumprod).

    On a 16-bit Dest every stored row loses its low mantissa bits while the carried
    values stay fp32 in the SFPU registers: the plain scan's SFPSTORE truncates, and the
    compensated cumsum rounds to nearest first.
    """
    rows, cols = input_dimensions
    dest_acc = effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
    x = src_A.to(torch.float32).flatten()
    if dest_acc == DestAccumulation.No and formats.input_format == DataFormat.Float32:
        x = truncate_to_dest_width(x, DataFormat.Float16_b)
    x = x.to(torch.float64).reshape(rows, cols)
    scan = torch.cumsum if mathop == MathOperation.Cumsum else torch.cumprod
    combine = torch.add if mathop == MathOperation.Cumsum else torch.mul
    tile_r, tile_c = DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM
    tiles_per_row = cols // tile_c
    block = max_dest_tiles(dest_acc)
    out = torch.empty_like(x)
    carry = None
    for tile in range((rows // tile_r) * tiles_per_row):
        r, c = tile_r * (tile // tiles_per_row), tile_c * (tile % tiles_per_row)
        result = scan(x[r : r + tile_r, c : c + tile_c], dim=0)
        if scan_chain and tile % block != 0:
            result = combine(result, carry)
        out[r : r + tile_r, c : c + tile_c] = result
        carry = result[-1]
    out = out.flatten().to(torch.float32)
    if dest_acc == DestAccumulation.No:
        if cumsum_compensated:
            out = out.to(torch.bfloat16).to(torch.float32)
        else:
            out = truncate_to_dest_width(out, DataFormat.Float16_b)
    return out.to(format_dict[formats.output_format])


def _column_scan_tolerance(formats, dest_acc, contract):
    """The scan's gate: the op's contract (the 5% default) except on Float32 output, where
    it sits near the fp32 scan's own error (about 1e-5 on these stimuli) so a scan that
    loses bf16-level precision fails. A 16-bit Dest leaves one bf16 step (rtol 2**-7) for a
    row the fp32 sums land on the other side of a truncation boundary."""
    if formats.output_format != DataFormat.Float32:
        return contract.tolerance_kwargs()
    dest_acc = effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
    rtol = 1e-4 if dest_acc == DestAccumulation.Yes else 2.0**-7
    return {"custom_atol": 1e-3, "custom_rtol": rtol}


@skip_for_quasar
@parametrize(**SCAN_SWEEP)
def test_eltwise_unary_sfpu_column_scan(
    formats, dest_acc, mathop, scan_chain, cumsum_compensated, input_dimensions
):
    # The scan runs down each tile's columns, so unlike the element-wise ops L1 has to hold
    # real tilized tiles: tilize the row-major stimuli the golden reads, and untilize the
    # result before comparing.
    src_A, _, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=_SCAN_STIMULI[mathop],
    )
    golden_tensor = _column_scan_golden(
        mathop,
        src_A,
        formats,
        dest_acc,
        input_dimensions,
        scan_chain,
        cumsum_compensated,
    )
    res_from_L1 = eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        input_dimensions,
        src_A=get_golden_generator(TilizeGolden)(
            src_A, input_dimensions, formats.input_format
        ),
        check_golden=False,
        scan_chain=scan_chain,
        cumsum_compensated=cumsum_compensated,
    )
    res_tensor = get_golden_generator(UntilizeGolden)(
        result_tensor(res_from_L1, formats.output_format, golden_tensor),
        formats.output_format,
        input_dimensions,
    )
    contract = accuracy_contract(
        mathop,
        output_format=formats.output_format,
        input_format=formats.input_format,
        approx_mode=ApproximationMode.No,
        dest_acc=dest_acc,
        arch=TestConfig.CHIP_ARCH,
    )
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        **_column_scan_tolerance(formats, dest_acc, contract),
    ), "Assert against golden failed"


@skip_for_quasar
@parametrize(**RAND_SWEEP)
def test_eltwise_unary_sfpu_rand(formats, dest_acc, mathop, input_dimensions):
    # No element-wise golden: check that every element is a draw from [from, from + scale]. The
    # input lies outside that interval, so an element rand did not overwrite fails the check.
    res = torch.tensor(
        eltwise_unary_sfpu(
            "sources/eltwise_unary_sfpu_test.cpp",
            formats,
            dest_acc,
            ApproximationMode.No,
            mathop,
            FastMode.No,
            input_dimensions,
            spec_A=StimuliSpec.uniform(-8.0, -4.0),
            check_golden=False,
        ),
        dtype=torch.float32,
    )

    # Written as the in-range test, so a NaN (false against both bounds) counts as outside.
    in_range = (res >= RAND_FROM) & (res <= RAND_FROM + RAND_SCALE)
    outside = (~in_range).sum().item()
    assert outside == 0, (
        f"{outside} of {res.numel()} elements are outside [{RAND_FROM}, "
        f"{RAND_FROM + RAND_SCALE}] or not finite: rand left them unwritten or drew out "
        "of range"
    )
    # A bf16 draw from [1, 3] has about 193 representable values (128 in [1, 2), 65 in
    # [2, 3]), a Float32 one far more; a stuck PRNG gives far fewer.
    distinct = res.unique().numel()
    assert distinct >= 64, f"only {distinct} distinct draws in {res.numel()} elements"


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    threshold=_RELU_MAX_THRESHOLDS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_relu_max_threshold(
    formats: list[InputOutputFormat],
    threshold: float,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    """relu_max against production's thresholds, checked bit for bit on the probe table.

    The golden is sfpu_relu_max: min under the SFPU's total order, then the relu clamp, so
    it pins the order of the two folds as well as the values -- a kernel that clamped first
    would return the threshold for a negative threshold and keep a -NaN, and fail here.
    """
    _skip_bh_unless_fp32(formats, dest_acc)

    res_tensor, golden_tensor = eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        MathOperation.ReluMax,
        FastMode.No,
        input_dimensions,
        spec_A=_relu_max_probe_spec(threshold, formats, dest_acc),
        relu_max_threshold=threshold,
        return_golden=True,
    )

    torch_format = format_dict[formats.output_format]
    int_format = torch.int32 if torch_format == torch.float32 else torch.int16
    res_bits = res_tensor.to(torch_format).contiguous().view(int_format)
    golden_bits = (
        golden_tensor.to(torch_format).contiguous().view(int_format)
        if isinstance(golden_tensor, torch.Tensor)
        else torch.tensor(golden_tensor, dtype=torch_format).view(int_format)
    )
    mismatch = torch.nonzero(res_bits != golden_bits).flatten()
    mask = 0xFFFFFFFF if int_format == torch.int32 else 0xFFFF
    assert mismatch.numel() == 0, (
        f"{mismatch.numel()} lane(s) differ from sfpu_relu_max bit for bit; first: "
        + ", ".join(
            f"[{i}] got {int(res_bits[i]) & mask:#x} want {int(golden_bits[i]) & mask:#x}"
            for i in mismatch[:8].tolist()
        )
    )


# Cat E: the shift amount itself, which SFPU_SHIFT_AMOUNT makes reachable. The amounts are
# shared with the binary shift sweep through sfpu_domains.SHIFT_EDGE_AMOUNTS.
_UNARY_SHIFT_OPS = [MathOperation.LeftShift, MathOperation.RightShift]

# Negatives collapse to one: the amount is emitted unsigned, so they all take the same
# out-of-range path. One is kept to pin that wrap.
_UNARY_SHIFT_AMOUNTS = [n for n in SHIFT_EDGE_AMOUNTS if n >= 0] + [-1]

# Powers of two, a few odd values and zero, applied with both signs; _INT32_MAX is the int32 end
# the custom stimuli deliver (they clamp INT32_MIN to -_INT32_MAX).
_SHIFT_STIMULUS_MAGNITUDES = [
    0,
    1,
    2,
    3,
    7,
    255,
    256,
    1023,
    65535,
    65536,
    2**30,
    _INT32_MAX,
]


def _shift_stimulus_values(mathop, shift_amount):
    """Both signs of each magnitude, minus left shifts that would leave int32."""
    values = set()
    for m in _SHIFT_STIMULUS_MAGNITUDES:
        for v in (m, -m):
            if mathop == MathOperation.LeftShift and 0 <= shift_amount < 32:
                if not _INT32_MIN <= v << shift_amount <= _INT32_MAX:
                    continue
            values.add(v)
    return [float(v) for v in sorted(values)]


@pytest.mark.nightly
@parametrize(
    mathop=_UNARY_SHIFT_OPS,
    shift_amount=_UNARY_SHIFT_AMOUNTS,
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_int_shift(
    mathop: MathOperation,
    shift_amount: int,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    """The unary shifts over _UNARY_SHIFT_AMOUNTS, on two's-complement Int32 operands of both signs.

    Two's complement is what ttnn feeds and the kernels' raw I32 loads expect.
    """
    values = _shift_stimulus_values(mathop, shift_amount)
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=StimuliSpec.custom(values=values, seed=0),
        shift_amount=shift_amount,
        twos_complement=True,
    )


# Negative two's-complement operands pin the arithmetic right shift; 32 and 63 clamp to 31 (-1 for
# every negative lane). The nightly sweep above covers these amounts and all values but
# -(2**31 - 2**7); this test keeps them in the PR gate.
_RIGHT_SHIFT_SIGNED_VALUES = [
    -1, -2, -3, -255, -256, -65536, -(2**30), -(2**31 - 2**7), 0, 1, 7, 2**30
]  # fmt: skip
_RIGHT_SHIFT_SIGNED_AMOUNTS = [0, 1, 7, 31, 32, 63]


@parametrize(
    mathop=[MathOperation.RightShift],
    shift_amount=_RIGHT_SHIFT_SIGNED_AMOUNTS,
)
def test_eltwise_unary_sfpu_int_right_shift_signed(
    mathop: MathOperation, shift_amount: int
):
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        InputOutputFormat(DataFormat.Int32, DataFormat.Int32),
        DestAccumulation.Yes,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        [64, 64],
        spec_A=StimuliSpec.custom(
            values=[float(v) for v in _RIGHT_SHIFT_SIGNED_VALUES], seed=0
        ),
        shift_amount=shift_amount,
        twos_complement=True,
    )


# Every polygamma order ttnn accepts. psi^(n)(x) ~ (n-1)! / x^n for large x, so each order is
# swept from 0.5 up to where the result is 2^-125, just inside the normal range. The bottom of
# that range is where the unscaled partial sums sit n! below the result, and atol is 0 because
# any absolute tolerance would accept a zero there.
_POLYGAMMA_ORDERS = list(range(1, 12))


def _polygamma_stimuli_spec(order):
    high = (math.factorial(order - 1) * 2.0**125) ** (1.0 / order)
    return StimuliSpec(distribution=DistributionKind.LOG_UNIFORM, low=0.5, high=high)


@pytest.mark.nightly
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    polygamma_order=_POLYGAMMA_ORDERS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_polygamma_order(
    formats: InputOutputFormat,
    polygamma_order: int,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    _skip_bh_unless_fp32(formats, dest_acc)
    if formats.input_format == DataFormat.Float32 and dest_acc == DestAccumulation.No:
        pytest.skip(
            reason="Float32 reaches a 16-bit Dest as Float16_b, which is swept already"
        )
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        MathOperation.Polygamma,
        FastMode.No,
        input_dimensions,
        spec_A=_polygamma_stimuli_spec(polygamma_order),
        custom_atol=0.0,
        # atol is 0 so a flushed lane fails outright at a relative error of 1. The rtol is loose
        # because the sweep reaches the last binades before underflow, where the Euler-Maclaurin
        # corrections themselves flush: measured worst case there is 2.0% for float32 at order 11
        # and 1.4% for bfloat16, against 32.6 float32 ULP and 0.74 bfloat16 ULP above 2^-100.
        custom_rtol=0.05 if formats.output_format == DataFormat.Float32 else 0.02,
        polygamma_order=polygamma_order,
        return_golden=True,
    )


# beta 1 / threshold 20 is the unit-beta loop with no threshold predicate
# (threshold >= 16). The other three are the remaining bf16 loops.
_SOFTPLUS_PARAMS = [
    pytest.param(1.0, 20.0, id="unit_beta"),
    pytest.param(2.0, 20.0, id="beta2"),
    pytest.param(-1.0, 20.0, id="beta_neg"),
    pytest.param(1.0, 5.0, id="threshold5"),
]


@pytest.mark.parametrize("softplus_beta,softplus_threshold", _SOFTPLUS_PARAMS)
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_softplus_params(
    formats: InputOutputFormat,
    softplus_beta: float,
    softplus_threshold: float,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    """One calculate_softplus loop per pair. The golden uses the same beta and threshold."""
    _skip_bh_unless_fp32(formats, dest_acc)
    if formats.input_format == DataFormat.Float32 and dest_acc == DestAccumulation.No:
        pytest.skip(
            reason="Float32 reaches a 16-bit Dest as Float16_b, which is swept already"
        )
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        MathOperation.Softplus,
        FastMode.No,
        input_dimensions,
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-40.0, high=40.0),
        custom_atol=0.0,
        custom_rtol=(1.1e-3 if formats.output_format == DataFormat.Float32 else 0.02),
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    approx_mode=[ApproximationMode.No],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_signbit(
    formats: list[InputOutputFormat],
    approx_mode: ApproximationMode,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    _skip_bh_unless_fp32(formats, dest_acc)

    # Sample both signs, avoiding 0 to sidestep -0.0 / rounding ambiguity.
    spec_A = StimuliSpec.uniform(intervals=[(-100.0, -0.5), (0.5, 100.0)])

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        approx_mode,
        MathOperation.Signbit,
        FastMode.No,
        input_dimensions,
        spec_A=spec_A,
        gate_on_step_budget=True,
    )


# Both int32 extremes, both signs and zero. INT_MIN is deliverable because the words go in
# as two's complement; StimuliSpec would clamp it to INT_MIN + 1, so the input is built here.
_SIGNBIT_INT32_VALUES = [-(2**31), -100, -5, -1, 0, 1, 5, 100, 2**31 - 1]
UINT32_MASK = 0xFFFFFFFF
MAX_REPORTED_MISMATCHES = 8


def test_eltwise_unary_sfpu_signbit_int32():
    """signbit on Int32 returns bit 31 of every two's-complement input word as 0 or 1.

    The values repeat over every lane rather than heading each face, so neighbouring rows
    differ: a body run under another op's SFPLOADMACRO program stores a value derived from
    the wrong row, and the exact compare catches it.
    """
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    dest_acc = DestAccumulation.Yes
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    values = torch.tensor(_SIGNBIT_INT32_VALUES, dtype=torch.int32)
    src_A = values.repeat(num_elements // values.numel() + 1)[:num_elements]

    golden_tensor = get_golden_generator(UnarySFPUGolden)(
        MathOperation.Signbit,
        src_A,
        formats.output_format,
        dest_acc,
        formats.input_format,
        input_dimensions,
    )

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=dest_acc,
        approx_mode=ApproximationMode.No,
        mathop=MathOperation.Signbit,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        src_A=src_A,
        src_B=src_A.clone(),
        twos_complement=True,
        unpack_to_dest=True,
        check_golden=False,
    )

    res_tensor = torch.tensor(res_from_L1, dtype=torch.int64)
    golden = golden_tensor.to(torch.int64)
    assert res_tensor.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(res_tensor != golden).flatten()
    assert mismatch.numel() == 0, (
        f"{mismatch.numel()} of {golden.numel()} words differ from bit 31 of the input; first: "
        + ", ".join(
            f"[{i}] in {int(src_A[i])} got {int(res_tensor[i]) & UINT32_MASK:#x} want {int(golden[i])}"
            for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
        )
    )


# Words a float load/store could alter: both int32 extremes, -1, float NaN/inf/subnormal bit
# patterns and mixed-byte words.
_IDENTITY_INT32_VALUES = [
    -(2**31),
    -(2**31) + 1,
    -559038737,  # 0xDEADBEEF
    -4194303,  # 0xFFC00001, negative NaN
    -8388608,  # 0xFF800000, -inf
    -1,
    0,
    1,  # smallest subnormal
    8388607,  # 0x007FFFFF, largest subnormal
    305419896,  # 0x12345678
    2139095040,  # 0x7F800000, +inf
    2143289344,  # 0x7FC00000, quiet NaN
    2**31 - 1,
]


# The Blackhole harness keeps identity on the vFloat copy only (sfpu_operations.h).
@skip_for_blackhole
def test_eltwise_unary_sfpu_identity_int32():
    """Identity on Int32 Dest takes the vUInt copy and returns every input word unchanged.

    The 13-value period differs from the row stride, so a row stored to its neighbour's
    slot is caught by the exact compare.
    """
    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    values = torch.tensor(_IDENTITY_INT32_VALUES, dtype=torch.int32)
    src_A = values.repeat(num_elements // values.numel() + 1)[:num_elements]

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=DestAccumulation.Yes,
        approx_mode=ApproximationMode.No,
        mathop=MathOperation.Identity,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        src_A=src_A,
        src_B=src_A.clone(),
        twos_complement=True,
        unpack_to_dest=True,
        check_golden=False,
    )

    res_tensor = torch.tensor(res_from_L1, dtype=torch.int64) & UINT32_MASK
    golden = src_A.to(torch.int64) & UINT32_MASK
    assert res_tensor.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(res_tensor != golden).flatten()
    assert (
        mismatch.numel() == 0
    ), f"{mismatch.numel()} of {golden.numel()} words changed; first: " + ", ".join(
        f"[{i}] in {int(golden[i]):#x} got {int(res_tensor[i]):#x}"
        for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
    )


# Predicate ops (write 1.0/0.0). Finite-only stimuli give constant output (PCC
# undefined), so drive them with a spec interleaving +inf / -inf / nan and finite values.
ISINF_ISNAN_MATHOPS = [
    MathOperation.Isinf,
    MathOperation.Isposinf,
    MathOperation.Isneginf,
    MathOperation.Isnan,
    MathOperation.Isfinite,
]


# The predicates a bf16 input at dest_acc=Yes cannot answer. That unpack path hands the
# SFPU a NaN as the infinity of its own sign (measured on Wormhole with both NaN signs
# driven: Identity writes +inf on every +NaN lane and -inf on every -NaN lane, while +inf
# and -inf arrive intact), and which predicates that breaks follows from it rather than
# being a blanket property of the pipeline: is_nan reads 0 on every NaN lane, is_inf 1,
# is_pos_inf 1 on +NaN and is_neg_inf 1 on -NaN, where the golden says the opposite. Only
# is_finite survives, being 0 for an infinity and a NaN alike. (A stimulus of one NaN sign
# hides half of that: torch's bf16 cast gives 0xFFFF, and is_pos_inf then read clean.)
#
# Skipping the whole op list here withheld is_finite as well; it is swept now, so a
# regression in the inf path is caught on a bf16 input instead of only on Float32.
_ISINF_ISNAN_BF16_DEST_UNSUPPORTED = [
    MathOperation.Isinf,
    MathOperation.Isneginf,
    MathOperation.Isnan,
    MathOperation.Isposinf,
]


def isinf_isnan_skip_reason(formats, mathop, dest_acc):
    """Why the isinf/isnan sweep skips this variant, or ``None``. The driver and the
    exact-op guard in test_sfpu_accuracy_budget.py both ask it, so the guard's
    exclusions cannot drift from the skip."""
    if (
        formats.input_format == DataFormat.Float16_b
        and dest_acc == DestAccumulation.Yes
        and mathop in _ISINF_ISNAN_BF16_DEST_UNSUPPORTED
    ):
        return (
            "bf16->fp32 dest unpack delivers a NaN as the infinity of its sign, so "
            "this predicate cannot be evaluated on this pipeline"
        )
    return None


#: A positive quiet NaN's bit pattern in each stimulus dtype, as the signed integer view
#: of that width. The NaNs are written as bits because neither a cast nor a negation says
#: which sign the kernel is fed: torch's fp32 -> bfloat16 cast canonicalises every NaN to
#: 0xFFFF, sign set, and bfloat16 arithmetic drops a NaN's sign.
_QUIET_NAN_BITS = {
    torch.bfloat16: (torch.int16, 0x7FC0),
    torch.float32: (torch.int32, 0x7FC00000),
}


#: The words either side of each predicate's bound (max finite and min NaN, both signs, plus the
#: max-payload +NaN for fp32), so an LSB slip in a bound flips a lane.
_ISINF_ISNAN_EDGE_BITS_FP32 = (
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x7F800001,
    0xFF800001,
    0x7FFFFFFF,
)
_ISINF_ISNAN_EDGE_BITS_BF16 = (0x7F7F, 0xFF7F, 0x7F81, 0xFF81)
_BF16_BITS = 16


def _isinf_isnan_edge_bits(dtype, fp32_dest_keeps_all_bits):
    """The edge words as *dtype*-width signed ints: the fp32 words only where a Float32 input
    unpacks straight to a 32-bit Dest, else the bf16 words widened (all the SFPU sees there).
    """
    int_dtype = _QUIET_NAN_BITS[dtype][0]
    width = torch.iinfo(int_dtype).bits
    if width == 32 and fp32_dest_keeps_all_bits:
        words = _ISINF_ISNAN_EDGE_BITS_FP32
    else:
        words = tuple(w << (width - _BF16_BITS) for w in _ISINF_ISNAN_EDGE_BITS_BF16)
    return torch.tensor(
        [w - (1 << width) if w >> (width - 1) else w for w in words], dtype=int_dtype
    )


def _isinf_isnan_stimuli_spec(fp32_dest_keeps_all_bits):
    def dist(size, dtype, generator):
        # Finite ramp in [-5, 5] with regular +inf / -inf / NaN injected so every
        # face carries all special classes plus finite values. The NaN lanes alternate
        # +NaN and -NaN: the bf16 -> 32-bit Dest unpack turns a NaN into the infinity of
        # its sign, so one sign alone would hide what half the predicates see.
        idx = torch.arange(size, dtype=torch.float32)
        x = ((idx % 11) - 5.0).to(dtype)
        x[0::7] = float("inf")
        x[1::7] = float("-inf")
        int_dtype, positive_nan = _QUIET_NAN_BITS[dtype]
        sign_bit = 1 << (torch.iinfo(int_dtype).bits - 1)
        bits = x.view(int_dtype)
        bits[2::14] = positive_nan
        bits[9::14] = positive_nan - sign_bit  # the same pattern with the sign bit set
        # Every face also carries each edge word, cycled through one lane in seven.
        edge = _isinf_isnan_edge_bits(dtype, fp32_dest_keeps_all_bits)
        edge_lanes = slice(3, None, 7)
        bits[edge_lanes] = edge[torch.arange(bits[edge_lanes].numel()) % edge.numel()]
        return x

    return StimuliSpec(distribution=dist, seed=0)


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    approx_mode=[ApproximationMode.No],
    mathop=ISINF_ISNAN_MATHOPS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_isinf_isnan(
    formats: list[InputOutputFormat],
    approx_mode: ApproximationMode,
    mathop: MathOperation,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    _skip_bh_unless_fp32(formats, dest_acc)

    # bf16->fp32 dest unpack (non-32-bit input + dest_acc=Yes) delivers a NaN as the
    # infinity of its sign, which every predicate but is_finite can see; it is swept here.
    # See _ISINF_ISNAN_BF16_DEST_UNSUPPORTED.
    reason = isinf_isnan_skip_reason(formats, mathop, dest_acc)
    if reason:
        pytest.skip(reason=reason)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        approx_mode,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=_isinf_isnan_stimuli_spec(
            unpacks_to_dest(formats.input_format, dest_acc)
        ),
        gate_on_step_budget=True,
    )


# calculate_comp answers these with integer interval tests on the raw bits, so the
# patterns at each interval end (+-0, denormals, +-inf, NaN payloads) are fed exactly.
_COMPARE_ZERO_OPS = [
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanZero,
    MathOperation.LessThanEqualZero,
    MathOperation.GreaterThanEqualZero,
]

# fmt: off
_COMPARE_ZERO_FP32_BITS = (
    0x00000000, 0x80000000,  # +0, -0
    0x00000001, 0x80000001,  # smallest denormals
    0x007FFFFF, 0x807FFFFF,  # largest denormals
    0x00800000, 0x80800000,  # smallest normals
    0x3F800000, 0xBF800000,  # +-1
    0x7F7FFFFF, 0xFF7FFFFF,  # largest finite
    0x7F800000, 0xFF800000,  # +-inf
    0x7F800001, 0xFF800001,  # the NaNs next to +-inf
    0x7FC00000, 0xFFC00000,  # quiet NaNs
    0x7FFFFFFF, 0xFFFFFFFF,  # largest NaN payloads: INT_MAX and -1
)

# The same 20 classes in bf16. A period of 20 on 16-lane face rows varies every row.
_COMPARE_ZERO_BF16_BITS = (
    0x0000, 0x8000,  # +0, -0
    0x0001, 0x8001,  # smallest denormals
    0x007F, 0x807F,  # largest denormals
    0x0080, 0x8080,  # smallest normals
    0x3F80, 0xBF80,  # +-1
    0x7F7F, 0xFF7F,  # largest finite
    0x7F80, 0xFF80,  # +-inf
    0x7F81, 0xFF81,  # the NaNs next to +-inf
    0x7FC0, 0xFFC0,  # quiet NaNs
    0x7FFF, 0xFFFF,  # largest NaN payloads
)
# fmt: on


def _compare_zero_stimuli_spec():
    # -2..2 with every third lane on 0: a uniform draw almost never lands on zero, which would leave
    # eqz and nez constant. Drawn from the seeded generator the harness carries from face to face,
    # so no two tiles hold the same values and an out-of-place read of the wrong tile shows.
    def dist(size, dtype, generator):
        x = torch.randint(-2, 3, (size,), generator=generator).to(torch.float32)
        x[0::3] = 0.0
        return x.to(dtype)

    return StimuliSpec(distribution=dist, seed=0)


def _compare_zero_bit_stimulus(input_format, num_elements):
    """The pattern list for *input_format*, repeated over every lane."""
    if input_format == DataFormat.Float32:
        bits = torch.tensor(_COMPARE_ZERO_FP32_BITS, dtype=torch.int64).to(torch.int32)
        values = bits.view(torch.float32)
    else:
        bits = torch.tensor(_COMPARE_ZERO_BF16_BITS, dtype=torch.int32).to(torch.int16)
        values = bits.view(torch.bfloat16)
    return values.repeat(num_elements // values.numel() + 1)[:num_elements]


# One 32-iteration call over the tile, and VectorMode::RC at 8 iterations per face, as eqz_tile
# and the rest run; the harness maps both to RC at 8 per face. Shared with
# perf_eltwise_unary_sfpu.py.
COMPARE_ZERO_DISPATCH = dict(
    vector_mode=[VectorMode.None_, VectorMode.RC],
    iterations=lambda vector_mode: [8] if vector_mode == VectorMode.RC else [32],
)


@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    ],
    mathop=_COMPARE_ZERO_OPS,
    dest_acc=lambda formats: [dest_acc_for(formats.input_format)],
    **COMPARE_ZERO_DISPATCH,
)
def test_eltwise_unary_sfpu_compare_zero_bit_patterns(
    formats: InputOutputFormat,
    mathop: MathOperation,
    dest_acc: DestAccumulation,
    vector_mode: VectorMode,
    iterations: int,
):
    """Each comparison-to-zero op against IEEE, exactly, on a 32-bit Dest (Float32)
    and a 16-bit Dest (Float16_b via SrcA: denormals flush, in the golden too)."""
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    src_A = _compare_zero_bit_stimulus(formats.input_format, num_elements)
    input_bits = src_A.view(
        torch.int16 if src_A.dtype == torch.bfloat16 else torch.int32
    )
    delivered = src_A
    if not unpacks_to_dest(formats.input_format, dest_acc):
        tiny = torch.finfo(src_A.dtype).tiny
        delivered = torch.where(src_A.abs() < tiny, torch.zeros_like(src_A), src_A)

    golden = get_golden_generator(UnarySFPUGolden)(
        mathop,
        delivered,
        formats.output_format,
        dest_acc,
        formats.input_format,
        input_dimensions,
    ).to(torch.float32)

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=dest_acc,
        approx_mode=ApproximationMode.No,
        mathop=mathop,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        # raw words: the bf16 host packer would rewrite every NaN payload to 0x7FC0/0xFFC0
        src_A=input_bits.numpy().tobytes(),
        src_B=torch.zeros_like(src_A),
        iterations=iterations,
        vector_mode=vector_mode,
        check_golden=False,
    )

    res_tensor = torch.tensor(res_from_L1, dtype=torch.float32)
    assert res_tensor.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(res_tensor != golden).flatten()
    bits_mask = (1 << (8 * src_A.element_size())) - 1
    assert mismatch.numel() == 0, (
        f"{mismatch.numel()} of {golden.numel()} lanes differ from IEEE; first: "
        + ", ".join(
            f"[{i}] in {int(input_bits[i]) & bits_mask:#x} got {res_tensor[i].item()} "
            f"want {golden[i].item()}"
            for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
        )
    )


@wormhole_only
@pytest.mark.parametrize("mathop", ISINF_ISNAN_MATHOPS, ids=lambda op: op.name)
def test_eltwise_unary_sfpu_isinf_isnan_mm_throttle(mathop: MathOperation):
    """The MM_THROTTLE build (``dst_reg++`` body, ADDR_MOD_6 untouched) on the fp32 edge words,
    with a hostile ADDR_MOD_6 between init and body. Its math ELF must keep every compiler
    replay window below the FPU's replay slots."""
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    dest_acc = DestAccumulation.Yes
    input_dimensions = [64, 64]
    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=_isinf_isnan_stimuli_spec(
            unpacks_to_dest(formats.input_format, dest_acc)
        ),
        mm_throttle=1,
    )

    tile_cnt_A, tile_cnt_B, _ = calculate_tile_and_face_counts(
        input_dimensions,
        input_dimensions,
        face_r_dim=MAX_FACE_R_DIM,
        num_faces=MAX_NUM_FACES,
    )
    configuration = build_eltwise_unary_sfpu_config(
        formats,
        dest_acc,
        ApproximationMode.No,
        mathop,
        input_dimensions,
        None,
        None,
        tile_cnt_A,
        tile_cnt_B,
        mm_throttle=1,
    )
    _assert_replay_below_fpu_slots(configuration)


# ckernel::math::replay_buf_offset on Wormhole: replay slots from here up hold a throttled
# matmul's MOP body, so SFPU code built with MM_THROTTLE must not record over them.
WH_REPLAY_BUF_OFFSET = 16


def _assert_replay_below_fpu_slots(configuration):
    """Every ``ttreplay start,len`` in the variant's math ELF ends at or below
    WH_REPLAY_BUF_OFFSET. sfpi places unrolled loop bodies in the replay buffer from slot 0
    on its own, so only the built ELF shows how far they reach."""
    configuration.generate_variant_hash()
    artefacts = Path(TestConfig.ARTEFACTS_DIR).resolve()
    elf = (
        artefacts
        / configuration.test_name
        / configuration.variant_id
        / "elf"
        / "math.elf"
    ).resolve()
    objdump = Path(TestConfig.OBJDUMP).resolve()
    # Both paths come from the harness; refuse anything outside the artefacts tree or not an objdump binary.
    assert (
        elf.is_relative_to(artefacts) and elf.is_file()
    ), f"unexpected math ELF path {elf}"
    assert objdump.is_file() and objdump.name.endswith(
        "objdump"
    ), f"unexpected objdump {objdump}"
    dump = subprocess.run(
        [str(objdump), "-d", "--no-show-raw-insn", "--", str(elf)],
        shell=False,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    windows = [
        (int(m.group(1)), int(m.group(2)))
        for m in re.finditer(r"\bttreplay\s+(\d+),\s*(\d+),", dump)
    ]
    overlapping = sorted({(s, n) for s, n in windows if s + n > WH_REPLAY_BUF_OFFSET})
    assert not overlapping, (
        f"replay windows (start, len) {overlapping} in {elf} reach the FPU replay slots "
        f"[{WH_REPLAY_BUF_OFFSET}, 32)"
    )


# Both ends of the int32 range, both signs and zero, in two's complement. INT32_MIN is the
# word where a sign-magnitude reading (-0) and a compare that subtracts its operands go wrong.
_COMPARE_ZERO_INT32_VALUES = [
    -(2**31),
    -(2**31) + 1,
    -5,
    -1,
    0,
    1,
    5,
    2**31 - 2,
    2**31 - 1,
]

_COMPARE_ZERO_INT32_GOLDEN = {
    MathOperation.EqualZero: lambda x: x == 0,
    MathOperation.NotEqualZero: lambda x: x != 0,
    MathOperation.LessThanZero: lambda x: x < 0,
    MathOperation.GreaterThanZero: lambda x: x > 0,
    MathOperation.LessThanEqualZero: lambda x: x <= 0,
    MathOperation.GreaterThanEqualZero: lambda x: x >= 0,
}


# Wormhole's calculate_comp_int is a different kernel. At INT32_MIN its sign-magnitude load
# reads the word as 0, so eqz / nez / ltz / gez are wrong there; gtz / lez are right, because
# that and a compare overflow cancel.
_COMPARE_ZERO_INT32_WORMHOLE_WRONG = {
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanEqualZero,
}
_COMPARE_ZERO_INT32_WORMHOLE_REASON = (
    "Wormhole calculate_comp_int reads INT32_MIN as 0; fix tracked in tt-metal #60989"
)


@parametrize(mathop=_COMPARE_ZERO_OPS, **COMPARE_ZERO_DISPATCH)
def test_eltwise_unary_sfpu_compare_zero_int32_range_ends(
    request, mathop: MathOperation, vector_mode: VectorMode, iterations: int
):
    """Each Int32 comparison-to-zero op, exactly, on two's-complement words that include
    both ends of the range. The values repeat over every lane, so neighbouring rows differ.
    """
    if (
        TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE
        and mathop in _COMPARE_ZERO_INT32_WORMHOLE_WRONG
    ):
        request.node.add_marker(
            pytest.mark.xfail(reason=_COMPARE_ZERO_INT32_WORMHOLE_REASON, strict=True)
        )

    formats = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    values = torch.tensor(_COMPARE_ZERO_INT32_VALUES, dtype=torch.int32)
    src_A = values.repeat(num_elements // values.numel() + 1)[:num_elements]
    golden = _COMPARE_ZERO_INT32_GOLDEN[mathop](src_A.to(torch.int64)).to(torch.int64)

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=DestAccumulation.Yes,  # a 32-bit Dest, which Int32 needs
        approx_mode=ApproximationMode.No,
        mathop=mathop,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        src_A=src_A,
        src_B=src_A.clone(),
        twos_complement=True,
        unpack_to_dest=True,
        iterations=iterations,
        vector_mode=vector_mode,
        check_golden=False,
    )

    res_tensor = torch.tensor(res_from_L1, dtype=torch.int64)
    assert res_tensor.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(res_tensor != golden).flatten()
    assert (
        mismatch.numel() == 0
    ), f"{mismatch.numel()} of {golden.numel()} words differ; first: " + ", ".join(
        f"[{i}] in {int(src_A[i])} got {int(res_tensor[i]) & UINT32_MASK:#x} want {int(golden[i])}"
        for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
    )


# eqz_tile_uint32 / nez_tile_uint32 (32-bit Dest) and eqz_tile_uint16 / nez_tile_uint16 (16-bit
# Dest), on both ends of each range. A word with bit 31 or bit 15 set must still read as non-zero.
_COMPARE_ZERO_UNSIGNED_VALUES = {
    DataFormat.UInt32: [0, 1, 5, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 2, 2**32 - 1],
    DataFormat.UInt16: [0, 1, 5, 2**15 - 1, 2**15, 2**15 + 1, 2**16 - 2, 2**16 - 1],
}

_COMPARE_ZERO_UNSIGNED_GOLDEN = {
    MathOperation.EqualZero: lambda x: x == 0,
    MathOperation.NotEqualZero: lambda x: x != 0,
}


@skip_for_quasar
@parametrize(
    data_format=list(_COMPARE_ZERO_UNSIGNED_VALUES),
    mathop=list(_COMPARE_ZERO_UNSIGNED_GOLDEN),
    **COMPARE_ZERO_DISPATCH,
)
def test_eltwise_unary_sfpu_compare_zero_unsigned(
    data_format: DataFormat,
    mathop: MathOperation,
    vector_mode: VectorMode,
    iterations: int,
):
    """eqz / nez on UInt32 and UInt16, exactly. The values repeat over every lane, so
    neighbouring rows differ."""
    formats = InputOutputFormat(data_format, data_format)
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    values = torch.tensor(_COMPARE_ZERO_UNSIGNED_VALUES[data_format], dtype=torch.int64)
    src_A = values.repeat(num_elements // values.numel() + 1)[:num_elements]
    golden = _COMPARE_ZERO_UNSIGNED_GOLDEN[mathop](src_A).to(torch.int64)

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=dest_acc_for(data_format),
        approx_mode=ApproximationMode.No,
        mathop=mathop,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        src_A=src_A,
        src_B=src_A.clone(),
        iterations=iterations,
        vector_mode=vector_mode,
        check_golden=False,
    )

    res_tensor = torch.tensor(res_from_L1, dtype=torch.int64)
    assert res_tensor.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(res_tensor != golden).flatten()
    assert (
        mismatch.numel() == 0
    ), f"{mismatch.numel()} of {golden.numel()} words differ; first: " + ", ".join(
        f"[{i}] in {int(src_A[i]):#x} got {int(res_tensor[i]):#x} want {int(golden[i])}"
        for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
    )


# Ops whose behaviour turns on a comparison against a fixed scalar. A random float sweep
# reaches such a scalar with probability ~0, so the tie -- the one input where a `>` / `>=`
# slip is visible -- never gets driven. The 0/1 ops are here because their output would
# otherwise be constant; the clamps are here for the tie itself. Thresholds come from
# op_threshold().
_THRESHOLD_OPS = [
    MathOperation.LogicalNotUnary,
    MathOperation.UnaryEq,
    MathOperation.UnaryNe,
    MathOperation.ReluMin,
    MathOperation.ReluMax,
]


def _threshold_op_stimuli_spec(mathop):
    # Force a regular subset onto the op's threshold so the tie branch fires and, for the
    # 0/1 ops, the output is non-constant.
    #
    # The threshold comes from op_threshold() rather than a local literal, which could drift
    # from the dispatch constant the golden reads with no test noticing. Deliberately NOT
    # op_edge_points()[0]: that held only while every entry was exactly (threshold,), and the
    # clamp entries now straddle their cutoff, so index 0 is a probe beside the threshold.
    threshold = op_threshold(mathop)
    if threshold is None:
        raise AssertionError(
            f"{mathop.name} has no op_threshold() entry, so the threshold sweep cannot "
            "land on its comparison threshold — add one in sfpu_domains._OP_EDGES"
        )

    def dist(size, dtype, generator):
        idx = torch.arange(size, dtype=torch.float32)
        # Spread *relative to* the threshold: {t-2, t-1, t, t+1, t+2}. An absolute
        # {-2, -1, 0, 1, 2} spread works only for a threshold near zero -- against
        # relu_min's 5.0 every value sat on the clamped side and the golden went constant,
        # which is the same defect the widened domains fixed. Unchanged for logical_not,
        # whose threshold is 0.0.
        x = threshold + ((idx % 5) - 2.0)
        x[0::3] = threshold  # guaranteed threshold hits
        return x.to(dtype)

    return StimuliSpec(distribution=dist, seed=0)


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    approx_mode=[ApproximationMode.No],
    mathop=_THRESHOLD_OPS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=[[64, 64]],
)
def test_eltwise_unary_sfpu_threshold(
    formats: list[InputOutputFormat],
    approx_mode: ApproximationMode,
    mathop: MathOperation,
    dest_acc: DestAccumulation,
    input_dimensions: list[int],
):
    _skip_bh_unless_fp32(formats, dest_acc)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        approx_mode,
        mathop,
        FastMode.No,
        input_dimensions,
        spec_A=_threshold_op_stimuli_spec(mathop),
        gate_on_step_budget=True,
    )


# Production dispatches a unary SFPU op one face at a time: exp_tile, sigmoid_tile and the
# other SFPU_OP_CHAIN unary ops run VectorMode::RC at 8 iterations per face, and
# ttnn.sigmoid also asks for C (left face column), the kda kernels R (top face row). The other
# unary sweeps make one 32-iteration call over the tile (VectorMode::None), so they never
# reach the per-face walk or the 8-iteration functor bodies. Each op lists the modes its
# production callers pass.
_UNARY_VECTOR_MODES = {
    MathOperation.EqualZero: [VectorMode.RC],
    MathOperation.Exp: [VectorMode.RC, VectorMode.C, VectorMode.R],
    MathOperation.Gelu: [VectorMode.RC],
    MathOperation.GreaterThanEqualZero: [VectorMode.RC],
    MathOperation.GreaterThanZero: [VectorMode.RC],
    MathOperation.GeluTanh: [VectorMode.RC],
    MathOperation.LessThanEqualZero: [VectorMode.RC],
    MathOperation.LessThanZero: [VectorMode.RC],
    MathOperation.Log: [VectorMode.RC],
    MathOperation.Lrelu: [VectorMode.RC],
    MathOperation.NotEqualZero: [VectorMode.RC],
    MathOperation.Prelu: [VectorMode.RC],
    MathOperation.Reciprocal: [VectorMode.RC, VectorMode.C],
    MathOperation.Rsqrt: [VectorMode.RC],
    MathOperation.Sigmoid: [VectorMode.RC, VectorMode.C, VectorMode.R],
    MathOperation.Silu: [VectorMode.RC],
    MathOperation.Sqrt: [VectorMode.RC],
    MathOperation.Tanh: [VectorMode.RC],
}

# The faces each vector mode processes at 8 iterations per face or fewer.
_UNARY_FACES = {
    VectorMode.RC: (0, 1, 2, 3),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.None_: (0,),
}


# Shared with perf_eltwise_unary_sfpu.py. Float16_b only and approximation off: the vector
# mode changes the dispatch around the op, not its format handling. Approximate Exp in
# particular is left out: its clamped path (production's default) always runs RC, and the
# unclamped one is wrong below -88 (test_exponential_clamp_negative).
UNARY_VECTOR_MODE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b]),
    approx_mode=[ApproximationMode.No],
    mathop=sorted(_UNARY_VECTOR_MODES, key=lambda op: op.name),
    fast_mode=lambda mathop: (
        [FastMode.No, FastMode.Yes]
        if mathop in SUPPORTED_FAST_MODE_OPS
        else [FastMode.No]
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    vector_mode=lambda mathop: _UNARY_VECTOR_MODES[mathop],
    iterations=[8],  # a per-face call walks one face's 8 rows
    input_dimensions=[[64, 64]],
)


@parametrize(**UNARY_VECTOR_MODE_SWEEP)
def test_eltwise_unary_sfpu_vector_mode(
    formats: InputOutputFormat,
    approx_mode: ApproximationMode,
    mathop: MathOperation,
    fast_mode: FastMode,
    dest_acc: DestAccumulation,
    vector_mode: VectorMode,
    iterations: int,
    input_dimensions: list[int],
):
    if mathop not in BROAD_SWEEP_OPS:
        _skip_bh_unless_fp32(formats, dest_acc)

    eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        approx_mode,
        mathop,
        fast_mode,
        input_dimensions,
        iterations=iterations,
        vector_mode=vector_mode,
    )


# The ops llk::sfpu::CompareZero runs, one per CompareZeroMode.
_COMPARE_ZERO_MODES = [
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanZero,
    MathOperation.LessThanEqualZero,
    MathOperation.GreaterThanEqualZero,
]

# The ops that run on llk::sfpu op classes, which can read one Dest tile and write another.
_OUT_OF_PLACE_OPS = [MathOperation.Lrelu, MathOperation.Prelu, *_COMPARE_ZERO_MODES]

# As in sources/eltwise_unary_sfpu_test.cpp.
_OUT_OF_PLACE_TILE = 2


@skip_for_quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    mathop=_OUT_OF_PLACE_OPS,
    # The tiles after and before the output. Before it, the row offset is negative and has to wrap around Dest.
    input_offset=[1, -1],
    vector_mode=[VectorMode.RC, VectorMode.R, VectorMode.C, VectorMode.None_],
    # Fewer than 8 stop short of the face's last row.
    iterations=lambda vector_mode: [8, 4, 2] if vector_mode == VectorMode.R else [8],
)
def test_eltwise_unary_sfpu_out_of_place(
    formats: InputOutputFormat,
    mathop: MathOperation,
    input_offset: int,
    vector_mode: VectorMode,
    iterations: int,
):
    # In place, a lane the op fails to store can still hold the right value, as Prelu's positive
    # lanes do. Out of place it holds the output tile's own.
    result, golden = eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc_for(formats.input_format),
        ApproximationMode.No,
        mathop,
        input_dimensions=[64, 64],
        spec_A=(
            _compare_zero_stimuli_spec() if mathop in _COMPARE_ZERO_MODES else None
        ),
        iterations=iterations,
        vector_mode=vector_mode,
        input_offset=input_offset,
        return_golden=True,
    )
    # The runner gates on the op's wider tolerance. Here every lane, written or not, is held to
    # 1 ULP: the Float16_b Dest store truncates where the golden rounds to nearest.
    assert passed_test(golden, result, formats.output_format, max_ulp=1)


_COMPARE_ZERO_FLOAT_FORMATS = [DataFormat.Float32, DataFormat.Float16_b]


@skip_for_quasar
@parametrize(
    data_format=[
        *_COMPARE_ZERO_FLOAT_FORMATS,
        DataFormat.Int32,
        *_COMPARE_ZERO_UNSIGNED_VALUES,
    ],
    mathop=lambda data_format: (
        list(_COMPARE_ZERO_UNSIGNED_GOLDEN)
        if data_format in _COMPARE_ZERO_UNSIGNED_VALUES
        else _COMPARE_ZERO_MODES
    ),
    input_offset=[1, -1],
)
def test_eltwise_unary_sfpu_compare_zero_out_of_place(
    data_format: DataFormat, mathop: MathOperation, input_offset: int
):
    """Each comparison against zero out of place on its format's edge words, exactly: tile
    _OUT_OF_PLACE_TILE gets the result for the tile input_offset away, the others keep their input.
    """
    formats = InputOutputFormat(data_format, data_format)
    dest_acc = dest_acc_for(data_format)
    input_dimensions = [64, 64]
    num_elements = input_dimensions[0] * input_dimensions[1]
    written = torch.arange(num_elements) // MAX_TILE_ELEMENTS == _OUT_OF_PLACE_TILE
    shift = -input_offset * MAX_TILE_ELEMENTS
    is_float = data_format in _COMPARE_ZERO_FLOAT_FORMATS

    if is_float:
        # The tiles the op does not write come back as they went in, and Blackhole reads an
        # all-ones result word as a readback timeout. The in-place tests cover that word.
        bits = [b for b in _COMPARE_ZERO_FP32_BITS if b != UINT32_MASK]
        src_A = _compare_zero_bit_stimulus(data_format, num_elements)
        if data_format == DataFormat.Float32:
            values = (
                torch.tensor(bits, dtype=torch.int64)
                .to(torch.int32)
                .view(torch.float32)
            )
            src_A = values.repeat(num_elements // values.numel() + 1)[:num_elements]
        input_bits = src_A.view(
            torch.int16 if src_A.dtype == torch.bfloat16 else torch.int32
        )
        read = src_A.to(torch.float64)
        if not unpacks_to_dest(data_format, dest_acc):
            read = torch.where(read.abs() < torch.finfo(src_A.dtype).tiny, 0.0, read)
        src_kwargs = dict(
            src_A=input_bits.numpy().tobytes(), src_B=torch.zeros_like(src_A)
        )
        golden_op = _COMPARE_ZERO_INT32_GOLDEN[mathop]
    else:
        values = (
            _COMPARE_ZERO_INT32_VALUES
            if data_format == DataFormat.Int32
            else _COMPARE_ZERO_UNSIGNED_VALUES[data_format]
        )
        values = torch.tensor(
            [v for v in values if v & UINT32_MASK != UINT32_MASK], dtype=torch.int64
        )
        lane = torch.arange(num_elements)
        # One lane further along per tile, so no two tiles hold the same words and a read of
        # the wrong tile shows.
        src_A = values[(lane + lane // MAX_TILE_ELEMENTS) % values.numel()]
        read = src_A.clone()
        if (
            data_format == DataFormat.Int32
            and TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE
        ):
            # As in place: Wormhole's Int32 load reads INT32_MIN as 0 (tt-metal #60989).
            read = torch.where(read == -(2**31), 0, read)
        src_kwargs = dict(src_A=src_A, src_B=src_A.clone(), twos_complement=True)
        golden_op = {
            **_COMPARE_ZERO_INT32_GOLDEN,
            **_COMPARE_ZERO_UNSIGNED_GOLDEN,
        }[mathop]

    result_of_input = golden_op(read.roll(shift)).to(read.dtype)

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=dest_acc,
        approx_mode=ApproximationMode.No,
        mathop=mathop,
        fast_mode=FastMode.No,
        input_dimensions=input_dimensions,
        iterations=8,
        vector_mode=VectorMode.RC,
        input_offset=input_offset,
        check_golden=False,
        **src_kwargs,
    )

    if is_float:
        res = torch.tensor(res_from_L1, dtype=torch.float64)
        golden = torch.where(written, result_of_input, read)
        # A NaN in a tile the op does not write is up to the copy through Dest, which a 16-bit Dest
        # does not keep as NaN.
        same = (res == golden) | (~written & read.isnan())
    else:
        mask = (1 << (8 * (4 if data_format.is_32_bit() else 2))) - 1
        res = torch.tensor(res_from_L1, dtype=torch.int64) & mask
        golden = torch.where(written, result_of_input, src_A) & mask
        same = res == golden
    assert res.shape == golden.shape, "Result and golden differ in length"
    mismatch = torch.nonzero(~same).flatten()
    assert (
        mismatch.numel() == 0
    ), f"{mismatch.numel()} of {golden.numel()} lanes differ; first: " + ", ".join(
        f"[{i}] got {res[i].item()} want {golden[i].item()}"
        for i in mismatch[:MAX_REPORTED_MISMATCHES].tolist()
    )


def eltwise_unary_sfpu(
    test_name="sources/eltwise_unary_sfpu_test.cpp",
    formats: list[InputOutputFormat] | None = None,
    dest_acc=None,
    approx_mode=None,
    mathop=None,
    fast_mode: FastMode = FastMode.No,
    input_dimensions: list[int] | None = None,
    dest_sync: DestSync = DestSync.Half,
    spec_A=None,
    shift_amount=None,
    relu_min_int_threshold=None,
    relu_max_threshold=None,
    polygamma_order=None,
    softplus_beta=None,
    softplus_threshold=None,
    twos_complement=False,
    gate_on_step_budget=False,
    *,
    clamp_negative=True,
    iterations=32,
    vector_mode=VectorMode.None_,
    stable_sort=StableSort.No,
    fused_sort=FusedSort.No,
    loop_factor=1,
    src_A=None,
    src_B=None,
    tile_cnt_A=None,
    tile_cnt_B=None,
    unpack_to_dest=None,
    is_perf=False,
    perf_report=None,
    run_types=None,
    collect_result=False,
    check_golden=True,
    return_golden=False,
    custom_atol=None,
    custom_rtol=None,
    mm_throttle=None,
    scan_chain=False,
    cumsum_compensated=False,
    input_offset=0,
):
    """Shared unary SFPU runner for functional, perf, and accuracy.

    Stimuli come from the op's own domain unless *src_A* / *src_B* (with their tile
    counts) are given. *unpack_to_dest* defaults to ``unpacks_to_dest(input, dest_acc)``.

    *is_perf* runs every *run_types* entry under *perf_report* and returns ``None``,
    unless *collect_result* also reads the L1_TO_L1 result back.

    *check_golden=False* returns the raw L1 result without a golden check.
    *return_golden* returns ``(res_tensor, golden_tensor)`` instead, for callers that
    want a stricter gate than the op's tolerance; it needs *check_golden*.

    *gate_on_step_budget* is for a caller whose hand-built stimulus the op's step
    budget was measured on (``MEASURED_ON_SWEEP`` in test_sfpu_accuracy_budget.py): it
    gates on the whole contract rather than only its tolerance arm.

    *custom_atol* / *custom_rtol* replace the contract's gate for a caller whose stimulus
    needs a tolerance the op's registry row does not describe (the polygamma order sweep).

    *mm_throttle* defines ``MM_THROTTLE`` to that level in the kernel build.

    *scan_chain* chains cumsum / cumprod down the tiles of each Dest block (SFPU_SCAN_CHAIN).
    *cumsum_compensated* runs cumsum's Kahan path (SFPU_CUMSUM_COMPENSATED).

    *input_offset* runs the op out of place, on ``_OUT_OF_PLACE_TILE`` only, reading the tile
    that many tiles after it (SFPU_INPUT_OFFSET). The input has to fit one Dest block.
    """
    torch.manual_seed(0)
    torch.set_printoptions(precision=10)

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if return_golden and not check_golden:
        raise ValueError("return_golden needs check_golden=True")

    if src_A is None:
        # The op's own signed domain, not generate_stimuli's positive-only format default,
        # which would leave the x<0 branch, the knees and the saturation tails unreached.
        if spec_A is None:
            try:
                spec_A = exclude_undefined(
                    mathop,
                    for_op_pipeline(
                        mathop,
                        formats.input_format,
                        formats.output_format,
                        approx_mode=approx_mode,
                    ).spec_A,
                )
            except KeyError:
                # An op with no domain entry can only run un-gated; its perf run
                # measures generate_stimuli's default stimuli.
                if check_golden:
                    raise
        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
            spec_A=spec_A,
        )
    else:
        computed_A, computed_B, _ = calculate_tile_and_face_counts(
            input_dimensions,
            input_dimensions,
            face_r_dim=MAX_FACE_R_DIM,
            num_faces=MAX_NUM_FACES,
        )
        if tile_cnt_A is None:
            tile_cnt_A = computed_A
        if tile_cnt_B is None:
            tile_cnt_B = computed_B
        if src_B is None:
            src_B = torch.zeros_like(src_A)

    golden_tensor = None
    if check_golden:
        generate_golden = get_golden_generator(UnarySFPUGolden)
        golden_tensor = generate_golden(
            mathop,
            src_A,
            formats.output_format,
            dest_acc,
            formats.input_format,
            input_dimensions,
            **({} if shift_amount is None else {"shift_amount": shift_amount}),
            **(
                {}
                if relu_min_int_threshold is None
                else {"relu_min_int_threshold": relu_min_int_threshold}
            ),
            **(
                {}
                if relu_max_threshold is None
                else {"relu_max_threshold": relu_max_threshold}
            ),
            **({} if polygamma_order is None else {"polygamma_order": polygamma_order}),
            **(
                {}
                if softplus_beta is None
                else {
                    "softplus_beta": softplus_beta,
                    "softplus_threshold": softplus_threshold,
                }
            ),
        )
        if input_offset or iterations <= 8:
            # Lanes the op does not write keep the datacopied input (exact when the formats match).
            lane = torch.arange(golden_tensor.numel())
            written = torch.ones_like(lane, dtype=torch.bool)
            if input_offset:
                written &= lane // MAX_TILE_ELEMENTS == _OUT_OF_PLACE_TILE
                # Line each tile's result up with the tile that reads it.
                golden_tensor = golden_tensor.roll(-input_offset * MAX_TILE_ELEMENTS)
            if iterations <= 8:
                face = lane % MAX_TILE_ELEMENTS // MAX_FACE_ELEMENTS
                written &= torch.isin(face, torch.tensor(_UNARY_FACES[vector_mode]))
                # An iteration is 32 lanes, and each pair of them fills four rows.
                written &= lane % MAX_FACE_ELEMENTS < 32 * iterations
            golden_tensor = torch.where(
                written, golden_tensor, src_A.flatten().to(golden_tensor.dtype)
            )

    configuration = build_eltwise_unary_sfpu_config(
        formats,
        dest_acc,
        approx_mode,
        mathop,
        input_dimensions,
        src_A,
        src_B,
        tile_cnt_A,
        tile_cnt_B,
        test_name=test_name,
        fast_mode=fast_mode,
        dest_sync=dest_sync,
        shift_amount=shift_amount,
        relu_min_int_threshold=relu_min_int_threshold,
        relu_max_threshold=relu_max_threshold,
        polygamma_order=polygamma_order,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        twos_complement=twos_complement,
        clamp_negative=clamp_negative,
        iterations=iterations,
        vector_mode=vector_mode,
        stable_sort=stable_sort,
        fused_sort=fused_sort,
        loop_factor=loop_factor,
        unpack_to_dest=unpack_to_dest,
        is_perf=is_perf,
        run_types=run_types,
        mm_throttle=mm_throttle,
        scan_chain=scan_chain,
        cumsum_compensated=cumsum_compensated,
        input_offset=input_offset,
    )

    if is_perf and not collect_result:
        configuration.run(perf_report)
        return None

    if is_perf and collect_result:
        configuration.run(perf_report)
        res_from_L1 = configuration.variant_stimuli.collect_results(
            TestConfig.TENSIX_LOCATION
        )
    else:
        res_from_L1 = configuration.run().result

    if not check_golden:
        return res_from_L1

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # Gate on the op's tolerance only: its step budgets were measured over the whole
    # format, so only callers whose stimuli they were measured on opt into them.
    contract = accuracy_contract(
        mathop,
        output_format=formats.output_format,
        input_format=formats.input_format,
        approx_mode=approx_mode,
        dest_acc=dest_acc,
        arch=TestConfig.CHIP_ARCH,
    )
    if custom_atol is not None or custom_rtol is not None:
        gate_kwargs = {"custom_atol": custom_atol, "custom_rtol": custom_rtol}
    elif gate_on_step_budget:
        gate_kwargs = contract.passed_test_kwargs(
            flush_subnormals=FLUSH_SUBNORMAL_OUTPUTS
        )
    else:
        gate_kwargs = contract.tolerance_kwargs()
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        **gate_kwargs,
    ), "Assert against golden failed"
    if return_golden:
        return res_tensor, golden_tensor
    return res_from_L1


# The ops whose WH/BH kernel has an INP_FLOAT32 arm. Every other op builds the same kernel with
# or without the define, so its Float32 perf rows stay comparable with older reports.
INP_FLOAT32_ARM_OPS = frozenset(
    {
        MathOperation.Celu,
        MathOperation.Digamma,
        MathOperation.Elu,
        MathOperation.Erf,
        MathOperation.Expm1Cw,
        MathOperation.I1,
        MathOperation.Selu,
        MathOperation.Softplus,
    }
)


def build_eltwise_unary_sfpu_config(
    formats,
    dest_acc,
    approx_mode,
    mathop,
    input_dimensions,
    src_A,
    src_B,
    tile_cnt_A,
    tile_cnt_B,
    *,
    test_name="sources/eltwise_unary_sfpu_test.cpp",
    fast_mode=FastMode.No,
    dest_sync=DestSync.Half,
    shift_amount=None,
    relu_min_int_threshold=None,
    relu_max_threshold=None,
    polygamma_order=None,
    softplus_beta=None,
    softplus_threshold=None,
    twos_complement=False,
    clamp_negative=True,
    iterations=32,
    vector_mode=VectorMode.None_,
    stable_sort=StableSort.No,
    fused_sort=FusedSort.No,
    loop_factor=1,
    unpack_to_dest=None,
    is_perf=False,
    run_types=None,
    mm_throttle=None,
    scan_chain=False,
    cumsum_compensated=False,
    input_offset=0,
):
    """The templates, runtimes and stimuli the shared unary kernel reads, as one config.

    For callers that need the configuration itself (build-only, or asserting on how it
    was built); everything else goes through eltwise_unary_sfpu. *src_A* / *src_B* may
    be None for a caller that only inspects the config and never runs it."""
    if run_types is None:
        run_types = ALL_PERF_RUN_TYPES if is_perf else [PerfRunType.L1_TO_L1]
    _, _, faces_to_generate = calculate_tile_and_face_counts(
        input_dimensions,
        input_dimensions,
        face_r_dim=MAX_FACE_R_DIM,
        num_faces=MAX_NUM_FACES,
    )
    if unpack_to_dest is None:
        unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    test_config_kwargs = {
        "test_name": test_name,
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            ITERATIONS(iterations),
            VECTOR_MODE(vector_mode),
            FAST_MODE(fast_mode),
            STABLE_SORT(stable_sort),
            FUSED_SORT(fused_sort),
            CLAMP_NEGATIVE(clamp_negative),
            DEST_SYNC(dest_sync),
            # ttnn defines INP_FLOAT32 for a float32 input; build the kernel arm it selects.
            *([INP_FLOAT32()] if formats.input_format == DataFormat.Float32 else []),
            INP_FLOAT32_ARM(
                formats.input_format == DataFormat.Float32
                and mathop in INP_FLOAT32_ARM_OPS
            ),
            *([] if shift_amount is None else [SFPU_SHIFT_AMOUNT(shift_amount)]),
            *(
                []
                if relu_min_int_threshold is None
                else [SFPU_RELU_MIN_INT_THRESHOLD(relu_min_int_threshold)]
            ),
            *(
                []
                if relu_max_threshold is None
                else [SFPU_RELU_MAX_THRESHOLD(relu_max_threshold)]
            ),
            *(
                []
                if polygamma_order is None
                else [SFPU_POLYGAMMA_ORDER(polygamma_order)]
            ),
            *(
                []
                if softplus_beta is None
                else [
                    SFPU_SOFTPLUS_PARAMS(
                        softplus_beta=softplus_beta,
                        softplus_threshold=softplus_threshold,
                    )
                ]
            ),
            *([] if mm_throttle is None else [MM_THROTTLE(mm_throttle)]),
            SFPU_SCAN_CHAIN(scan_chain),
            SFPU_CUMSUM_COMPENSATED(cumsum_compensated),
            *([] if input_offset == 0 else [SFPU_INPUT_OFFSET(input_offset)]),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces=faces_to_generate),
            UNPACK_TRANS_FACES(Transpose.No),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            twos_complement=twos_complement,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
    }

    return create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )


# An exact result this close (relative) above the smallest normal may be stored as 0 by the last multiply.
_QUICK_GELU_BOUNDARY_BAND = 2.0**-12


@skip_for_quasar
@skip_for_wormhole
@pytest.mark.parametrize("dest_acc", [DestAccumulation.No, DestAccumulation.Yes])
def test_eltwise_unary_sfpu_quick_gelu_every_bf16_input(dest_acc):
    # Every finite BF16 input, in the sweep's ascending order with its zero padding last.
    from helpers.ulp import ulp_distance
    from helpers.ulp_sweep import sweep_spec

    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    result, golden = eltwise_unary_sfpu(
        "sources/eltwise_unary_sfpu_test.cpp",
        formats,
        dest_acc,
        ApproximationMode.No,
        MathOperation.QuickGelu,
        FastMode.No,
        [256, 256],
        spec_A=sweep_spec(DataFormat.Float16_b),
        return_golden=True,
    )
    values = (torch.arange(65536, dtype=torch.int32) << 16).view(torch.float32)
    values = torch.sort(values[torch.isfinite(values)]).values
    golden, result = golden.flatten().to(torch.bfloat16), result.flatten().to(
        torch.bfloat16
    )
    tiny = torch.finfo(torch.float32).tiny
    magnitude = golden.float().abs()
    scored = (magnitude >= tiny * (1 + _QUICK_GELU_BOUNDARY_BAND)) & torch.isfinite(
        golden.float()
    )
    scored[values.numel() :] = False
    steps = ulp_distance(golden, result)[scored]
    over = int((steps > 1).sum())
    assert (
        over == 0
    ), f"{over} of {int(scored.sum())} scored lanes over 1 BF16 step; max {int(steps.max())}"


# Test exponential with APPROX_MODE=true, FAST_MODE=true, and CLAMP_NEGATIVE=true/false
@pytest.mark.parametrize("clamp_negative", [True, False])
def test_exponential_clamp_negative(clamp_negative: bool):
    torch.manual_seed(0)
    input_dimensions = [32, 32]
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    dest_acc = DestAccumulation.No

    # Generate custom stimuli with range [-5, 0.7]
    num_elements = input_dimensions[0] * input_dimensions[1]
    src_A = torch.rand(num_elements, dtype=torch.bfloat16) * 5.7 - 5.0
    # Set some values to be large and negative:
    src_A[0] = -10000
    src_A[1] = -1000
    src_A[2] = -200
    src_A[3] = -100
    src_A[4] = -88.5

    src_B = torch.zeros(num_elements, dtype=torch.bfloat16)

    generate_golden = get_golden_generator(UnarySFPUGolden)
    golden_tensor = generate_golden(
        MathOperation.Exp,
        src_A,
        formats.output_format,
        dest_acc,
        formats.input_format,
        input_dimensions,
    )

    res_from_L1 = eltwise_unary_sfpu(
        formats=formats,
        dest_acc=dest_acc,
        approx_mode=ApproximationMode.Yes,
        mathop=MathOperation.Exp,
        fast_mode=FastMode.Yes,
        input_dimensions=input_dimensions,
        src_A=src_A,
        src_B=src_B,
        clamp_negative=clamp_negative,
        check_golden=False,
    )

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # clamp_negative=False: require inputs < -88 to be negative (not necessarily
    # correct) and exclude them from the isclose check.
    if not clamp_negative:
        assert torch.all(
            res_tensor[:5] <= 0
        ), "Some of the first 5 elements are positive"
        res_tensor[:5] = golden_tensor[:5]

    # Use relaxed tolerance for this test
    atol, rtol = 0.02, 0.02
    is_close = torch.isclose(golden_tensor, res_tensor, rtol=rtol, atol=atol)
    is_nan = torch.isnan(golden_tensor) & torch.isnan(res_tensor)
    is_valid = is_close | is_nan

    assert torch.all(
        is_valid
    ), f"Test failed: {(~is_valid).sum()} elements outside tolerance (atol={atol}, rtol={rtol})"
