# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import functools
import itertools
import math
import struct
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Dict

import numpy as np
import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import skip_if_32bit_input_without_dest_acc
from helpers.data_format_inference import effective_dest_acc, unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    BinarySFPUGolden,
    BroadcastGolden,
    get_golden_generator,
    quantize_input_to_unpack_format,
)
from helpers.llk_params import (
    ApproximationMode,
)
from helpers.llk_params import BroadcastType as LlkBroadcastType
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    DstRoundingMode,
    MathOperation,
    PerfRunType,
    VectorMode,
    format_dict,
)
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_accuracy_budget import assert_against_contract
from helpers.sfpu_domains import (
    _OP_DOMAIN_REGISTRY,
    _SFPU_BINARY_OPS,
    BINARY_SPECIALS_READY_OPS,
    SHIFT_EDGE_AMOUNTS,
    edge_pair_values,
    exclude_undefined_pair,
    for_op,
    generated_nan_sign_is_asserted,
    integer_specials,
    ops_with_singularity,
    specials_safe,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import DistributionKind, StimuliSpec, generate_stimuli
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    APPROX_MODE,
    BROADCAST_TYPE,
    ITERATIONS,
    LOOP_FACTOR,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    OUT_ZERO_POINT,
    SFPU_BCAST_DIM,
    SFPU_DST_ROUNDING_MODE,
    SFPU_OUT_OF_PLACE,
    SIGN_MAGNITUDE_FORMAT,
    TILE_COUNT,
    VECTOR_MODE,
    ZERO_POINT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    MAX_FACE_ELEMENTS,
    MAX_TILE_ELEMENTS,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import (
    assert_bf16_separates_rne,
    assert_bit_exact,
    bf16_from_bits,
    fp32_bits_as_int32,
    int32_to_smag32,
    passed_test,
)

# =============================================================================
# Shared skip helpers
# =============================================================================


def _resolve_perf_args(is_perf, perf_report, run_types):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]
    return run_types


def _skip_sfpu_lcm_dest_acc_bh(mathop, dest_acc):
    """SfpuLcm dest_acc=Yes is codegen-sensitive on Blackhole and hangs. See tt-metal#52997."""
    if (
        TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
        and mathop == MathOperation.SfpuLcm
        and dest_acc == DestAccumulation.Yes
    ):
        pytest.skip(
            "SfpuLcm dest_acc=Yes is codegen-sensitive and hangs on Blackhole; see tt-metal#52997"
        )


# Shared crafted-stimuli helpers. Several predicate/paired ops (mask, isclose, eq/ne,
# lt/gt/le/ge) need their two operand tiles filled from different per-position data, which
# the default random sweep cannot express. These builders produce those StimuliSpecs.

# Number of faces per tile for the [64, 32] two-tile binary harness layout
# (a 32x32 tile is 4 faces of 16x16, and input_dimensions=[64, 32] is 8 faces).
_FACES_PER_TILE = 4

#: The approximation mode the contract-gated drivers below compile, and so the one their
#: contract names.
_APPROX_MODE = ApproximationMode.No
_ELEMENTS_PER_TILE = DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM


def _build_paired_tile_override(pairs, dtype):
    """Two-tile raw override from a list of (A, B) pairs: tile 0 holds every A, tile 1
    every B, paired by index (tilize pairs them that way).

    *pairs* is cycled to fill a whole tile rather than zero-padded, so every element is a
    pair the caller meant to drive.
    """
    if not pairs:
        raise ValueError("_build_paired_tile_override() needs at least one pair")
    a = [pairs[i % len(pairs)][0] for i in range(_ELEMENTS_PER_TILE)]
    b = [pairs[i % len(pairs)][1] for i in range(_ELEMENTS_PER_TILE)]
    return torch.tensor(a + b, dtype=dtype)


def _pair_operand_specs(spec_A, spec_B, input_dimensions):
    """Interleave two per-operand specs across every tile pair in the buffer.

    The kernel reads operand 0 from the even tile of each pair and operand 1 from the odd
    one, so the specs alternate every 4 faces across the whole buffer. `face_specs` is
    applied positionally and not cycled, so the list has to cover the real tile count.
    """
    tiles = (input_dimensions[0] * input_dimensions[1]) // _ELEMENTS_PER_TILE
    if tiles % 2:
        raise ValueError(
            f"SFPU binary needs a whole number of tile pairs, got {tiles} tiles "
            f"from input_dimensions={input_dimensions}"
        )
    face_specs = ([None] * _FACES_PER_TILE + [spec_B] * _FACES_PER_TILE) * (tiles // 2)
    return replace(spec_A, face_specs=face_specs)


def _face_spec(dist):
    """A per-face callable distribution as a StimuliSpec, with a fixed seed."""
    return StimuliSpec(distribution=dist, seed=0)


def _positions_and_ramp(size):
    """The (positions, 1..8 ramp) pair every paired builder below is built from.

    `size` is whatever the generator passes per face, so the builders never assume a face
    size. The ramp is non-zero everywhere and of order 1, so the offsets the other operand
    adds stay unambiguous against any rounding.
    """
    positions = torch.arange(size, dtype=torch.float32)
    return positions, 1.0 + (positions % 8)


# Which ops take their domain from _OP_DOMAIN_REGISTRY. Every op driven through sfpu_binary()
# belongs to exactly one of the three sets below, and _classify_stimuli_source() enforces that
# in the driver, so an unclassified op is a coverage question nobody asked rather than a
# default anybody chose:
#
#   _REGISTRY_DOMAIN_OPS            - rerouted onto the op's registered domain.
#   _UNREGISTERED_BINARY_OPS        - no registry entry exists; keeps the format default.
#   _REGISTERED_DEFAULT_STIMULI_OPS - a registry entry exists but is deliberately not used
#                                     here, with the reason recorded per op.
#
# The reroute is float-only on purpose: several of these ops also run on an integer format,
# where a float domain would collapse to a handful of values and gut the int coverage.

_REGISTRY_DOMAIN_OPS = frozenset(
    {
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwmul,
        MathOperation.SfpuElwrsub,
        MathOperation.SfpuElwdiv,
        MathOperation.SfpuElwpow,
        MathOperation.SfpuXlogy,
        MathOperation.SfpuLogaddexp,
        MathOperation.SfpuLogaddexp2,
    }
)

# Ops this suite drives that have no _OP_DOMAIN_REGISTRY entry at all, and so keep the
# format default. Not a TODO list — several are int-only or carry crafted stimuli — but it
# is checked below so that registering a domain for one of them shows up here as a diff
# rather than silently changing what that op is fed.
_UNREGISTERED_BINARY_OPS = frozenset(
    {
        MathOperation.SfpuAtan2,
        MathOperation.SfpuBinaryFmod,
        MathOperation.SfpuBinaryMax,
        MathOperation.SfpuBinaryMin,
        MathOperation.SfpuBinaryRemainder,
        MathOperation.SfpuBitwiseAnd,
        MathOperation.SfpuBitwiseOr,
        MathOperation.SfpuBitwiseXor,
        MathOperation.SfpuDivInt32,
        MathOperation.SfpuDivInt32Floor,
        MathOperation.SfpuElwEq,
        MathOperation.SfpuElwGe,
        MathOperation.SfpuElwGt,
        MathOperation.SfpuElwLe,
        MathOperation.SfpuElwLt,
        MathOperation.SfpuElwNe,
        MathOperation.SfpuEqInt,
        MathOperation.SfpuFmodInt32,
        MathOperation.SfpuGcd,
        MathOperation.SfpuGegluTanh,
        MathOperation.SfpuIsclose,
        MathOperation.SfpuIscloseEqualNan,
        MathOperation.SfpuLcm,
        MathOperation.SfpuLogsigmoid,
        MathOperation.SfpuMask,
        MathOperation.SfpuMaskPosinf,
        MathOperation.SfpuMaxInt32,
        MathOperation.SfpuMaxUint32,
        MathOperation.SfpuMinInt32,
        MathOperation.SfpuMinUint32,
        MathOperation.SfpuMulInt32,
        MathOperation.SfpuNeInt,
        MathOperation.SfpuRemainderInt32,
        MathOperation.SfpuRemainderUint32,
        MathOperation.SfpuRsubInt32,
        MathOperation.SfpuCopyDest,
        MathOperation.SfpuSiluGlu,
        MathOperation.SfpuClampedSiluGlu,
        MathOperation.SfpuSituGlu,
        MathOperation.SfpuMoeGateSqrtSoftplusAddBias,
        MathOperation.SfpuEluBw,
    }
)

# Ops with an _OP_DOMAIN_REGISTRY entry that this suite deliberately does not read, and why.
# Distinct from _UNREGISTERED_BINARY_OPS: there the registry has nothing to offer, here it
# has something we are choosing not to take.
_REGISTERED_DEFAULT_STIMULI_OPS: Dict[MathOperation, str] = {
    MathOperation.SfpuElwLeftShift: "driven as Int32 here; the registered float domain "
    "uniform(0, 255) is for the shift *amount* and the value operand needs the full "
    "int32 range, so crafted stimuli / the format default are what these want",
    MathOperation.SfpuElwRightShift: "as SfpuElwLeftShift",
    MathOperation.SfpuElwLogicalRightShift: "as SfpuElwLeftShift",
}

# Ops this file tests without going through sfpu_binary(), so no stimulus classification
# applies to them. Declared rather than merely absent, so that routing one of them onto
# the shared driver later forces a decision instead of silently picking the default.
_OPS_NOT_USING_SHARED_DRIVER: Dict[MathOperation, str] = {
    MathOperation.SfpuAddTopRow: "test_eltwise_binary_sfpu_add_top_row builds its own stimuli, "
    "golden and TestConfig (the top-row semantics need a [64, 32] single-pair layout)",
    MathOperation.SfpuQuant: "test_eltwise_binary_sfpu_quant stages fp32 bits in an Int32 tile "
    "and passes a zero-point the shared float driver does not have",
    MathOperation.SfpuRequant: "as SfpuQuant",
    MathOperation.SfpuDequant: "as SfpuQuant; the output tile is Float32",
    MathOperation.SfpuQuantUint8: "test_eltwise_binary_sfpu_quant_byte, as SfpuQuant",
    MathOperation.SfpuQuantInt8: "as SfpuQuantUint8",
    MathOperation.SfpuRequantUint8: "as SfpuQuantUint8",
    MathOperation.SfpuRequantInt8: "as SfpuQuantUint8",
    MathOperation.SfpuRequantInt8In: "as SfpuQuantUint8",
    MathOperation.SfpuRequantInt8InUint8Out: "as SfpuQuantUint8",
    MathOperation.SfpuRequantInt8InInt8Out: "as SfpuQuantUint8",
    MathOperation.SfpuDequantInt8: "as SfpuQuantUint8; the output tile is Float32",
    MathOperation.SfpuFloatToInt32Positive: "test_eltwise_binary_sfpu_float_to_int32_positive "
    "stages raw fp32 words in an Int32 tile and checks the int32 result bit for bit",
}


def _assert_domain_sets_consistent():
    """The three stimulus-source sets must be disjoint and consistent with the registry.

    Every way of getting this wrong fails quietly otherwise -- an op keeps the positive-only
    default while looking, to a reader, like it was considered. Totality over the ops this
    suite actually drives cannot be checked until pytest has collected, so
    _classify_stimuli_source() enforces that half in the driver; what is checked here is
    family totality against sfpu_domains._SFPU_BINARY_OPS.
    """
    missing = sorted(
        op.name
        for op in _REGISTRY_DOMAIN_OPS | _REGISTERED_DEFAULT_STIMULI_OPS.keys()
        if op not in _OP_DOMAIN_REGISTRY
    )
    assert not missing, (
        "these ops are declared as registered but have no entry in "
        f"sfpu_domains._OP_DOMAIN_REGISTRY: {missing}"
    )
    now_registered = sorted(
        op.name for op in _UNREGISTERED_BINARY_OPS if op in _OP_DOMAIN_REGISTRY
    )
    assert not now_registered, (
        "these ops now have a domain in _OP_DOMAIN_REGISTRY but are still on the "
        "positive-only fallback list; move them to _REGISTRY_DOMAIN_OPS (float ops) or "
        f"to _REGISTERED_DEFAULT_STIMULI_OPS with a reason: {now_registered}"
    )
    unregistered = sorted(
        op.name
        for op in _REGISTERED_DEFAULT_STIMULI_OPS
        if op not in _OP_DOMAIN_REGISTRY
    )
    assert not unregistered, (
        "these ops are listed as registered-but-not-read, yet have no entry in "
        f"_OP_DOMAIN_REGISTRY; move them to _UNREGISTERED_BINARY_OPS: {unregistered}"
    )
    sets = {
        "_REGISTRY_DOMAIN_OPS": set(_REGISTRY_DOMAIN_OPS),
        "_UNREGISTERED_BINARY_OPS": set(_UNREGISTERED_BINARY_OPS),
        "_REGISTERED_DEFAULT_STIMULI_OPS": set(_REGISTERED_DEFAULT_STIMULI_OPS),
    }
    for a, b in itertools.combinations(sorted(sets), 2):
        overlap = sorted(op.name for op in sets[a] & sets[b])
        assert not overlap, f"{a} and {b} both claim: {overlap}"
    undeclared = sorted(
        op.name
        for op in _SFPU_BINARY_OPS
        - set().union(*sets.values())
        - _OPS_NOT_USING_SHARED_DRIVER.keys()
    )
    assert not undeclared, (
        "these ops are in sfpu_domains._SFPU_BINARY_OPS but are in none of this suite's "
        "three stimulus-source sets, so nothing states what they are fed; classify them "
        f"or declare them in _OPS_NOT_USING_SHARED_DRIVER: {undeclared}"
    )


_assert_domain_sets_consistent()

_CLASSIFIED_STIMULI_OPS = (
    set(_REGISTRY_DOMAIN_OPS)
    | set(_UNREGISTERED_BINARY_OPS)
    | set(_REGISTERED_DEFAULT_STIMULI_OPS)
)


def _classify_stimuli_source(mathop):
    """True if *mathop* reads its domain from the registry; False if it keeps the default.

    Raises for an op in none of the three declared sets -- the case the collection-time
    assertion cannot see, since adding an op to a parametrize list is enough to drive it and
    an unclassified op would silently inherit the positive-only format default.
    """
    if mathop not in _CLASSIFIED_STIMULI_OPS:
        raise KeyError(
            f"MathOperation.{mathop.name} is driven through sfpu_binary() but is in none "
            "of _REGISTRY_DOMAIN_OPS / _UNREGISTERED_BINARY_OPS / "
            "_REGISTERED_DEFAULT_STIMULI_OPS. Add it to whichever describes what it "
            "should be fed; the last two want a recorded reason."
        )
    return mathop in _REGISTRY_DOMAIN_OPS


def _mask_stimuli_specs():
    # mask forces data (in0) to the op's fill value (0 for MASK, +inf for MASK_POSINF) where
    # mask (in1) is 0. Data and mask are separate tiles: keep data strictly non-zero (1..8) and
    # zero ~1/3 of the mask, so a passthrough kernel fails.
    def data_face(size, dtype, generator):
        _, ramp = _positions_and_ramp(size)
        return ramp.to(dtype)  # 1..8, always non-zero

    def mask_face(size, dtype, generator):
        j, _ = _positions_and_ramp(size)
        return torch.where(j % 3 == 0, 0.0, 1.0).to(dtype)  # ~1/3 exact zeros

    return _face_spec(data_face), _face_spec(mask_face)


def _isclose_stimuli_specs():
    # isclose is a predicate on paired operands (a = tile0, b = tile1). Fill the two tiles
    # from different data so even p -> identical (isclose 1), odd p -> differ by 2.0
    # (isclose 0); the 2.0 gap dwarfs the tolerance so the decision is unambiguous.
    def a_face(size, dtype, generator):
        _, ramp = _positions_and_ramp(size)
        return ramp.to(dtype)  # 1..8, strictly positive

    def b_face(size, dtype, generator):
        j, ramp = _positions_and_ramp(size)
        return (ramp + torch.where(j % 2 == 0, 0.0, 2.0)).to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


def _isclose_nan_stimuli_specs():
    # The NaN arm of isclose, which _isclose_stimuli_specs (finite ramps only) never reaches.
    # Eight lanes per period, so every pairing the EQUAL_NAN template flag changes -- and every
    # one it must not -- appears in every face:
    #   p%8: 0 (+NaN,+NaN) 1 (+NaN,x) 2 (x,+NaN) 3 (-NaN,+NaN) 4 (-NaN,-NaN)
    #        5 (x,x) 6 (x,x+2) 7 (+NaN,-NaN)
    # equal_nan=False answers 0 on lanes 0-4 and 7, equal_nan=True answers 1 on 0, 3, 4 and 7
    # (both NaN, whatever the signs) and 0 on the one-sided lanes 1 and 2; 5 and 6 are the
    # finite 1/0 controls. The goldens are torch.isclose(equal_nan=False/True). The NaNs are
    # built from explicit fp32 bit patterns (0x7FC00000 / 0xFFC00000); torch's bfloat16 cast
    # turns every NaN into one pattern, so the mixed-sign lanes are distinct at Float32 only.
    nan = torch.tensor([0x7FC00000], dtype=torch.int32).view(torch.float32)
    neg_nan = torch.tensor([0xFFC00000 - (1 << 32)], dtype=torch.int32).view(
        torch.float32
    )

    def a_face(size, dtype, generator):
        j, ramp = _positions_and_ramp(size)
        k = j % 8
        a = ramp.clone()
        a = torch.where((k == 0) | (k == 1) | (k == 7), nan, a)
        a = torch.where((k == 3) | (k == 4), neg_nan, a)
        return a.to(dtype)

    def b_face(size, dtype, generator):
        j, ramp = _positions_and_ramp(size)
        k = j % 8
        b = ramp + torch.where(k == 6, 2.0, 0.0)
        b = torch.where((k == 0) | (k == 2) | (k == 3), nan, b)
        b = torch.where((k == 4) | (k == 7), neg_nan, b)
        return b.to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


def _xlogy_denormal_stimuli_specs():
    # The log operand (in1) on the biased-exponent-0 lane, which the kernel maps to ln = -inf:
    # +0, the smallest and the largest positive denormal, then FLT_MIN and 1.0 as finite
    # controls, then the smallest and the largest negative denormal. in0 is the positive ramp,
    # so the golden is -inf on lanes 0-2, in0 * ln(FLT_MIN) on lane 3, 0 on lane 4 and NaN on
    # lanes 5-6. Lanes 1-2 pin the exexp(Biased) == 0 test of _calculate_log_body_on_reg_: an
    # `in1 == 0.0F` test would return a finite in0 * ~-88 there (see its docstring), and
    # _xlogy's golden flushes a positive denormal in1 to match the kernel. Lanes 5-6 pin the
    # NaN guard: `in1 < 0.0f` reads the sign bit of the unflushed register, so a negative
    # denormal is NaN, as log of a negative is, and the golden does not flush it. Only a
    # 32-bit input into a 32-bit Dest carries a denormal to the SFPU; on the datacopy path a
    # bf16 denormal is flushed before SFPLOAD.
    lanes = torch.tensor(
        [
            0x00000000,
            0x00000001,
            0x007FFFFF,
            0x00800000,
            0x3F800000,
            -0x7FFFFFFF,  # 0x80000001
            -0x7F800001,  # 0x807FFFFF
        ],
        dtype=torch.int32,
    ).view(torch.float32)

    def a_face(size, dtype, generator):
        _, ramp = _positions_and_ramp(size)
        return ramp.to(dtype)

    def b_face(size, dtype, generator):
        j, _ = _positions_and_ramp(size)
        return lanes[(j % len(lanes)).long()].to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


def _eq_ne_stimuli_specs():
    # Eq/Ne compare paired operands (a = tile0, b = tile1). Fill the two tiles so even p ->
    # identical (Eq 1), odd p -> differ by 1.0 (Eq 0), a clean ~50/50 mix.
    def a_face(size, dtype, generator):
        _, ramp = _positions_and_ramp(size)
        return ramp.to(dtype)  # 1..8

    def b_face(size, dtype, generator):
        j, ramp = _positions_and_ramp(size)
        return (ramp + torch.where(j % 2 == 0, 0.0, 1.0)).to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


def _comparison_stimuli_specs():
    """Three-way paired stimuli for lt/gt/le/ge: a < b, a == b, a > b in equal thirds.

    The exact-equality third is the point: it is the only input where lt/gt and le/ge
    disagree, and a random sweep essentially never produces it. The +/-1.0 gaps are far
    wider than any rounding, so every other element's verdict is unambiguous too.
    """

    def a_face(size, dtype, generator):
        _, ramp = _positions_and_ramp(size)
        return ramp.to(dtype)  # 1..8

    def b_face(size, dtype, generator):
        j, ramp = _positions_and_ramp(size)
        # j % 3 == 0 -> equal, 1 -> b greater (a < b), 2 -> b smaller (a > b)
        delta = torch.where(j % 3 == 0, 0.0, torch.where(j % 3 == 1, 1.0, -1.0))
        return (ramp + delta).to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


def _logsigmoid_stimuli_spec():
    # logsigmoid(x) = -softplus(-x). in1 is only read in the x > 4 branch, so x is restricted
    # to [-8, 3.9], which sweeps the passthrough and polynomial branches without it.
    def dist(size, dtype, generator):
        return torch.linspace(-8.0, 3.9, size).to(dtype)

    return StimuliSpec(distribution=dist, seed=0)


# =============================================================================
# Shared driver
#
# Every test below (except add_top_row, the quant family, and the separate
# broadcast kernel) runs through sfpu_binary(): it builds the two-tile stimuli,
# computes the golden per tile-pair, and drives sources/sfpu_binary_test.cpp.
# Perf counterparts call the same helper with is_perf=True.
# =============================================================================


# The faces of a tile each VectorMode makes the SFPU dispatch process.
_PROCESSED_FACES = {
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.RC: (0, 1, 2, 3),
    VectorMode.None_: (0,),
}


def _skipped_result_faces(vector_mode, num_elements):
    """Bool mask over the flat (in0, in1) tile-pair buffer: True on the faces of each
    in0/result tile the vector mode skips. Those faces pack the datacopied in0."""
    position = torch.arange(num_elements) % (2 * MAX_TILE_ELEMENTS)
    face = position // MAX_FACE_ELEMENTS
    processed = torch.isin(face, torch.tensor(_PROCESSED_FACES[vector_mode]))
    return (position < MAX_TILE_ELEMENTS) & ~processed


def _out_of_place_binary_golden(
    mathop,
    golden_src,
    out_of_place,
    num_tiles_in_block,
    vector_mode,
    golden_format,
    dest_acc,
    output_format,
    dtype,
):
    """The result of an out-of-place run: in each Dest block, the faces *vector_mode* selects
    of tile _OUT_OF_PLACE_TILE hold left <op> right, read from the tiles *out_of_place* away
    from it. Every other lane keeps its datacopied input."""
    for offset in out_of_place:
        if not 0 <= _OUT_OF_PLACE_TILE + offset < num_tiles_in_block:
            raise ValueError(
                f"tile offset {offset} is outside the Dest block of {num_tiles_in_block} tiles"
            )
    generate_golden = get_golden_generator(BinarySFPUGolden)
    tiles = golden_src.flatten().to(dtype).view(-1, _ELEMENTS_PER_TILE)
    result = tiles.clone()
    face = torch.arange(_ELEMENTS_PER_TILE) // MAX_FACE_ELEMENTS
    written = torch.isin(face, torch.tensor(_PROCESSED_FACES[vector_mode]))
    left, right = out_of_place
    for block in range(0, tiles.shape[0], num_tiles_in_block):
        out = block + _OUT_OF_PLACE_TILE
        value = generate_golden(
            mathop,
            torch.cat((tiles[out + left], tiles[out + right])),
            0,
            1,
            0,
            32,
            [64, 32],
            golden_format,
            dest_acc=dest_acc,
            output_format=output_format,
        ).flatten()[:_ELEMENTS_PER_TILE]
        result[out] = torch.where(written, value.to(dtype), tiles[out])
    return result.flatten()


def _override_src_A(src_A, src_A_override, *, repeat):
    """Replace the generated operand buffer with an explicit one, cast to its dtype.

    With ``repeat`` the override is tiled across the buffer (its length must evenly divide
    the buffer length); without it the override must be the whole buffer.
    """
    override = src_A_override.to(src_A.dtype).flatten()
    if repeat:
        if src_A.numel() % override.numel() != 0:
            raise ValueError(
                "SFPU binary override length must evenly divide the buffer length "
                f"({src_A.numel()} elements), got {override.numel()}"
            )
        return override.repeat(src_A.numel() // override.numel())
    if override.numel() != src_A.numel():
        raise ValueError(
            f"SFPU binary override must hold the whole buffer ({src_A.numel()} "
            f"elements), got {override.numel()}"
        )
    return override


def _moe_gate_pair_golden(
    generate_golden, pair, key_chunk, golden_format, dest_acc, output_format
):
    """The (x, bias) pair after moe_gate_sqrt_softplus_add_bias: the score over x, the key over bias.

    The kernel ignores the out index and writes both operand tiles, so the shared golden's
    (key in tile 0, bias untouched in tile 1) is rearranged. The score is the same golden with
    a zero bias, so it keeps the key's Dest and pack modelling.
    """
    tile = _ELEMENTS_PER_TILE
    zero_bias = pair.clone()
    zero_bias[tile:] = 0
    score = generate_golden(
        MathOperation.SfpuMoeGateSqrtSoftplusAddBias,
        zero_bias,
        0,
        1,
        0,
        32,
        [64, 32],
        golden_format,
        dest_acc=dest_acc,
        output_format=output_format,
    )
    key_chunk = key_chunk.flatten()
    return torch.cat((score.flatten()[:tile], key_chunk[:tile]))


def sfpu_binary(
    formats,
    dest_acc,
    mathop,
    broadcast_type=None,
    src_A_override=None,
    spec_A=None,
    spec_B=None,
    twos_complement=False,
    input_dimensions=None,
    unspecified_nonfinite_sign=False,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    iterations=32,
    approx_mode=ApproximationMode.No,
    dst_rounding_mode=DstRoundingMode.Default,
    check_contract=True,
    vector_mode=VectorMode.RC,
    out_of_place=None,
    raw_words=False,
):
    """*vector_mode* selects the faces of the even (result) tile the op runs on; the
    other faces keep the datacopied in0.

    *out_of_place*, a (left, right) pair of tile offsets, runs the op once per Dest block: it
    writes tile ``_OUT_OF_PLACE_TILE`` from the tiles that far from it (SFPU_OUT_OF_PLACE), and
    every other lane keeps its datacopied input. Only the llk::sfpu op classes support it.

    *raw_words* writes the operand words to L1 as they are: the host packer would rewrite
    every bfloat16 NaN payload to 0x7FC0 / 0xFFC0.

    *unspecified_nonfinite_sign* compares a non-finite result by magnitude only.

    For the one case where the sign genuinely is not specified: a NaN the kernel generated,
    packed as a signed infinity through a pipeline too narrow to hold it, on Wormhole. The
    magnitude, the finiteness and every finite lane stay checked. Scoped per lane, because one
    tensor can hold both a non-finite whose sign the ISA leaves open and one it specifies.
    """

    # Seed the draw so the stimuli are identical run to run; an unseeded redraw makes a
    # variant near its tolerance fail unreproducibly.
    torch.manual_seed(0)

    # Default tensor size. 32-bit formats use [128, 128]. 16-bit formats use
    # [256, 128]. dest_acc=No fills that tensor as four blocks of eight tiles.
    # dest_acc=Yes holds four tiles, so the same tensor is eight blocks of four.
    if input_dimensions is None:
        input_dimensions = (
            [128, 128] if formats.input_format.is_32_bit() else [256, 128]
        )

    # Different L1 formats cannot share buffer_A: Operand strides one tile size.
    # Each operand gets its own buffer, and the golden is interleaved afterwards.
    # Only Float16_b x Bfp8_b is modeled: a 32-bit operand would set unpack_to_dest
    # and hang on the dest handshake.
    mixed_formats = formats.input_format != formats.input_format_B
    if mixed_formats:
        if (formats.input_format, formats.input_format_B) != (
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ):
            raise ValueError("mixed input formats only support Float16_b x Bfp8_b")
        if broadcast_type not in (None, LlkBroadcastType.None_):
            raise ValueError("mixed input formats do not support broadcast")
        if src_A_override is not None or spec_A is not None or spec_B is not None:
            raise ValueError(
                "mixed input formats take neither an override nor a domain spec"
            )
        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format_B,
            input_dimensions_B=input_dimensions,
        )
        elements_per_tile = DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM
        golden_a = quantize_input_to_unpack_format(
            src_A.flatten(), formats.input_format
        )
        golden_b = quantize_input_to_unpack_format(
            src_B.flatten(), formats.input_format_B
        )
        golden_src = torch.stack(
            (
                golden_a.flatten().view(tile_cnt_A, elements_per_tile),
                golden_b.flatten().view(tile_cnt_B, elements_per_tile),
            ),
            dim=1,
        ).reshape(-1)
        stimuli_b_format = formats.input_format_B
        result_tile_cnt = tile_cnt_A + tile_cnt_B
        block_dimensions = [
            DEFAULT_TILE_R_DIM,
            DEFAULT_TILE_C_DIM * result_tile_cnt,
        ]
    else:
        # Per-operand domains. Both operands live in buffer_A (even tile = in0, odd tile = in1),
        # so there is no spec_B knob in generate_stimuli -- the two specs are interleaved into one
        # spec's face_specs here, where the tile count is known. Unlike the unary sweep, most ops
        # here are not registered, and a missing entry falls back to the format default.
        reads_registry = _classify_stimuli_source(mathop)
        if spec_A is None and reads_registry and not formats.input_format.is_integer():
            specs = exclude_undefined_pair(mathop, for_op(mathop, formats.input_format))
            spec_A, spec_B = specs.spec_A, specs.spec_B

        if spec_B is not None:
            if spec_A is None:
                raise ValueError(
                    "spec_B requires spec_A (it fills the odd tile of each pair)"
                )
            spec_A = _pair_operand_specs(spec_A, spec_B, input_dimensions)

        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
            spec_A=spec_A,
        )

        # The kernel only consumes buffer_A (operand 0 = tile 0, operand 1 = tile 1), so an
        # explicit src_A fully controls inputs for edge cases; src_B stays random but unused.
        if src_A_override is not None:
            src_A = _override_src_A(src_A, src_A_override, repeat=True)

        # generate_stimuli does not round-trip Bfp8_b stimuli through their pack/unpack
        # quantization, so a registry domain or an override would leave the device seeing
        # quantized operands while the golden sees the unrounded originals. Quantize the golden's
        # copy only: src_A keeps the unrounded values, since the packer rounds on the way to L1.
        golden_src = src_A
        if formats.input_format == DataFormat.Bfp8_b:
            golden_src = quantize_input_to_unpack_format(golden_src, DataFormat.Bfp8_b)
        stimuli_b_format = formats.input_format
        result_tile_cnt = tile_cnt_A
        block_dimensions = input_dimensions

    if broadcast_type is not None and broadcast_type != LlkBroadcastType.None_:
        generate_broadcast_golden = get_golden_generator(BroadcastGolden)
        golden_src = generate_broadcast_golden(
            broadcast_type,
            golden_src,
            (
                formats.input_format
                if formats.input_format != DataFormat.Bfp8_b
                else DataFormat.Float16_b
            ),
            tile_cnt=tile_cnt_A,
        )

    # The kernel runs with a 32-bit Dest where the hardware needs one -- an exponent-B
    # input packed to Float16 (`effective_dest_acc`, the rule TestConfig applies
    # silently), a Float16/Float32 input on Blackhole -- so dest_acc
    # is promoted here too. Hoisted above the golden, which models the Dest width from
    # it, and above the contract, whose `dest: "Yes"` rows describe the kernel that ran.
    # Left at No, both would describe a variant that never executed.
    dest_acc = effective_dest_acc(
        formats.input_format, formats.output_format, dest_acc, TestConfig.CHIP_ARCH
    )
    if (
        formats.input_format in [DataFormat.Float16, DataFormat.Float32]
        and TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
    ):
        dest_acc = DestAccumulation.Yes

    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_format = (
        DataFormat.Float16_b
        if formats.input_format == DataFormat.Bfp8_b
        or formats.input_format_B == DataFormat.Bfp8_b
        else formats.input_format
    )
    elements_per_pair = 2 * _ELEMENTS_PER_TILE
    golden_chunks = []
    generated_nan_chunks = []
    # WH/BH copy_dest_value copies src1 onto the even dest tile. The shared
    # _copy_dest golden still returns its first argument, which Quasar uses for
    # a src0 copy, so only this call swaps the pair.
    src1_idx, src2_idx = (1, 0) if mathop == MathOperation.SfpuCopyDest else (0, 1)
    for offset in range(0, golden_src.numel(), elements_per_pair):
        chunk = generate_golden(
            mathop,
            golden_src[offset : offset + elements_per_pair],
            src1_idx,
            src2_idx,
            0,
            32,
            [64, 32],
            golden_format,
            dest_acc=dest_acc,
            output_format=formats.output_format,
            collect_generated_nan=unspecified_nonfinite_sign,
        )
        # Asked of the return value rather than of the build mode, since the golden is stubbed
        # out during --compile-producer.
        if isinstance(chunk, tuple):
            chunk, generated_nan = chunk
            generated_nan_chunks.append(generated_nan)
        if mathop == MathOperation.SfpuMoeGateSqrtSoftplusAddBias:
            chunk = _moe_gate_pair_golden(
                generate_golden,
                golden_src[offset : offset + elements_per_pair],
                chunk,
                golden_format,
                dest_acc,
                formats.output_format,
            )
        golden_chunks.append(chunk.flatten())
    golden_tensor = torch.cat(golden_chunks)

    if vector_mode != VectorMode.RC or out_of_place is not None:
        if mixed_formats or broadcast_type not in (None, LlkBroadcastType.None_):
            raise ValueError(
                "a partial vector_mode or an out-of-place run is modelled only for "
                "unbroadcast, same-format operands"
            )
    if vector_mode != VectorMode.RC and out_of_place is None:
        skipped = _skipped_result_faces(vector_mode, golden_tensor.numel())
        golden_tensor[skipped] = golden_src.flatten().to(golden_tensor.dtype)[skipped]

    bcast = broadcast_type if broadcast_type else LlkBroadcastType.None_

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half, dest_acc, formats, block_dimensions, TILE_DIMENSIONS
    )

    if out_of_place is not None:
        golden_tensor = _out_of_place_binary_golden(
            mathop,
            golden_src,
            out_of_place,
            num_tiles_in_block,
            vector_mode,
            golden_format,
            dest_acc,
            formats.output_format,
            golden_tensor.dtype,
        )

    run_types = _resolve_perf_args(is_perf, perf_report, run_types)

    # Int32 ADD/SUB are sign-magnitude end to end. Other ops here ignore the flag.
    sign_magnitude = formats.input_format == DataFormat.Int32 and mathop in (
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
    )

    test_config_kwargs = {
        "test_name": "sources/sfpu_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(block_dimensions, block_dimensions),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            ITERATIONS(iterations),
            BROADCAST_TYPE(bcast),
            SFPU_BCAST_DIM(LlkBroadcastType.None_),
            # Unread by sfpu_binary_test.cpp. Present so the report columns match the bcast kernel.
            SFPU_BCAST_NORMALIZE(),
            SFPU_DST_ROUNDING_MODE(dst_rounding_mode),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            VECTOR_MODE(vector_mode),
        ]
        # The out-of-place run is functional only: its tile offsets add no perf report column.
        + (
            []
            if out_of_place is None
            else [compile_only(SFPU_OUT_OF_PLACE(*out_of_place))]
        ),
        "runtimes": [
            TILE_COUNT(result_tile_cnt),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_FACES(),
            ZERO_POINT(0),
            OUT_ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            (
                src_A.contiguous().view(torch.int16).numpy().tobytes()
                if raw_words
                else src_A
            ),
            formats.input_format,
            src_B,
            stimuli_b_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=result_tile_cnt,
            twos_complement=twos_complement,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": formats.input_format.is_32_bit(),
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

    torch_format = format_dict[formats.output_format]
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format).flatten()

    assert len(res_tensor) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    # The contract tolerance cannot tell truncation from round-to-nearest-even.
    # Callers that pass check_contract=False compare bit-exactly themselves.
    if not check_contract:
        return res_tensor, golden_tensor

    if unspecified_nonfinite_sign and generated_nan_chunks:
        # Clear the sign only on lanes that held a generated NaN and where both sides are
        # non-finite, so this excuses one bit on the lanes the ISA declines to pin and nothing
        # else: a golden +inf against a hardware 5.0, or against a NaN, still fails.
        unspecified = (
            torch.cat(generated_nan_chunks)
            & ~torch.isfinite(golden_tensor)
            & ~torch.isfinite(res_tensor)
        )
        golden_tensor = torch.where(unspecified, golden_tensor.abs(), golden_tensor)
        res_tensor = torch.where(unspecified, res_tensor.abs(), res_tensor)

    assert_against_contract(
        mathop,
        formats,
        dest_acc,
        golden_tensor,
        res_tensor,
        approx_mode=_APPROX_MODE,
    )


# =============================================================================
# Fused BF16 backward kernels (<op>_bw_tile): helpers their tests share. x and grad are raw bf16 words in tiles
# of a 16-bit Dest, run through sources/sfpu_binary_test.cpp. Each op's model of its kernel's arithmetic sits
# with that op's tests.
# =============================================================================

_BF16_SIGN = 0x8000
_BF16_MAGNITUDE = 0x7FFF
# +inf, and the exponent field of a bf16 word.
_BF16_INF = 0x7F80
_BF16_QNAN = 0x7FC0
_BF16_SMALLEST_NORMAL = 0x0080
_BF16_WORDS = 1 << 16


def _bf16_as_fp32(words):
    """bf16 words (uint16) as the fp32 values the SFPU loads them as."""
    return (np.asarray(words).astype(np.uint32) << 16).view(np.float32)


def _bf16_from_srca(words):
    """bf16 words as SrcA delivers them: a subnormal becomes a zero of its sign."""
    words = np.asarray(words, dtype=np.uint16)
    return np.where(
        (words & _BF16_MAGNITUDE) < _BF16_SMALLEST_NORMAL, words & _BF16_SIGN, words
    ).astype(np.uint16)


def _bf16_packed(words):
    """Dest words as they come back to L1: a NaN as the infinity of its sign, a zero of either sign as +0."""
    words = np.asarray(words, dtype=np.uint16)
    words = np.where(
        (words & _BF16_MAGNITUDE) > _BF16_INF, (words & _BF16_SIGN) | _BF16_INF, words
    )
    return np.where((words & _BF16_MAGNITUDE) == 0, 0, words).astype(np.uint16)


def _bf16_round_trip(words):
    """bf16 words as SrcA delivers them to Dest and the packer writes them back: a zero or subnormal as +0, a NaN as
    the infinity of its sign."""
    return _bf16_packed(_bf16_from_srca(words))


def _bf16_nearest_even(values):
    """fp32 values as bf16 words, nearest even."""
    return (
        torch.from_numpy(np.asarray(values, dtype=np.float32))
        .to(torch.bfloat16)
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
    )


def _bf16_cycled(words, count):
    """*count* words: *words* over and over."""
    return np.resize(np.array(words, dtype=np.uint16), count)


# The tile SFPU_OUT_OF_PLACE writes in each Dest block, as in sources/sfpu_binary_test.cpp.
_OUT_OF_PLACE_TILE = 2
# The faces of each tile a vector mode walks.
_BW_FACES = {
    VectorMode.RC: (0, 1, 2, 3),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.None_: (0,),
}
_BW_VECTOR_MODES = list(_BW_FACES)
# Rows a face walk covers: whole bands of four, so a face of 1 or 2 rows has its band computed.
_BW_DEST_VECTOR_ROWS = 4
_BW_VECTORS_PER_BAND = 2
_BW_PER_FACE_ITERATIONS = 8
_BW_WHOLE_TILE_ITERATIONS = 32


def _bw_walked_lanes(vector_mode, iterations, *, whole_tile_at_32):
    """The lanes of a tile the binary harness walks: the shape with_legacy_shape maps *vector_mode* and *iterations*
    to, 32 iterations as 8 per face. *whole_tile_at_32*: the op's harness branch makes 32 iterations one call over
    the whole tile, whatever *vector_mode* is."""
    if iterations == _BW_WHOLE_TILE_ITERATIONS:
        if whole_tile_at_32:
            return np.full(_ELEMENTS_PER_TILE, True)
        iterations = _BW_PER_FACE_ITERATIONS
    rows = _BW_DEST_VECTOR_ROWS * -(-iterations // _BW_VECTORS_PER_BAND)
    lane = np.arange(_ELEMENTS_PER_TILE)
    face = lane // MAX_FACE_ELEMENTS
    row = (lane % MAX_FACE_ELEMENTS) // FACE_C_DIM
    return np.isin(face, _BW_FACES[vector_mode]) & (row < rows)


def _bw_offsets_id(offsets):
    return "x{:+d}_grad{:+d}".format(*offsets)


def _bw_bf16_input_dimensions(tile_cnt):
    """The [rows, columns] of a buffer of *tile_cnt* tiles: four tiles wide when they divide by four."""
    tiles_wide = 4 if tile_cnt % 4 == 0 else 1
    return [
        DEFAULT_TILE_R_DIM * tile_cnt // tiles_wide,
        DEFAULT_TILE_C_DIM * tiles_wide,
    ]


def _bw_bf16_blocks(tile_cnt):
    """(Dest blocks, tiles per block) of a run over *tile_cnt* tiles."""
    return get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        DestAccumulation.No,
        _BF16_FORMATS,
        _bw_bf16_input_dimensions(tile_cnt),
        TILE_DIMENSIONS,
    )


def _run_bw_bf16_tiles(
    mathop,
    tiles,
    *,
    iterations=32,
    vector_mode=VectorMode.RC,
    out_of_place=None,
    **run_kwargs,
):
    """Run the backward kernel *mathop* on Dest tiles of raw bf16 words (one row of *tiles* per tile); return every
    tile's words as they come back to L1, or None for a perf run.

    In place, each even tile holds x and the next one grad, and the result replaces x. *out_of_place*, an (x, grad)
    pair of tile offsets, runs one call per Dest block instead (SFPU_OUT_OF_PLACE): it writes tile _OUT_OF_PLACE_TILE
    from the tiles that far from it. The words go to L1 as they are: the host's bf16 packer would rewrite every NaN
    payload.
    """
    tile_cnt = tiles.shape[0]
    input_dimensions = _bw_bf16_input_dimensions(tile_cnt)
    formats = _BF16_FORMATS
    dest_acc = DestAccumulation.No
    num_blocks, num_tiles_in_block = _bw_bf16_blocks(tile_cnt)
    is_perf = run_kwargs.get("is_perf", False)
    run_types = _resolve_perf_args(
        is_perf, run_kwargs.get("perf_report"), run_kwargs.get("run_types")
    )
    test_config_kwargs = {
        "test_name": "sources/sfpu_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(run_kwargs.get("loop_factor", 1)),
            generate_input_dim(input_dimensions, input_dimensions),
            MATH_OP(mathop=mathop),
            APPROX_MODE(run_kwargs.get("approx_mode", ApproximationMode.No)),
            ITERATIONS(iterations),
            BROADCAST_TYPE(LlkBroadcastType.None_),
            SFPU_BCAST_DIM(LlkBroadcastType.None_),
            # Unread by sfpu_binary_test.cpp. Present so the report columns match the bcast kernel.
            SFPU_BCAST_NORMALIZE(),
            SFPU_DST_ROUNDING_MODE(),
            SIGN_MAGNITUDE_FORMAT(False),
            VECTOR_MODE(vector_mode),
        ]
        # The out-of-place run is functional only: its tile offsets add no perf report column.
        + (
            []
            if out_of_place is None
            else [compile_only(SFPU_OUT_OF_PLACE(*out_of_place))]
        ),
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_FACES(),
            ZERO_POINT(0),
            OUT_ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            np.ascontiguousarray(tiles, dtype=np.uint16).tobytes(),
            formats.input_format,
            torch.zeros(_ELEMENTS_PER_TILE, dtype=torch.bfloat16),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=tile_cnt,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": False,
        "compile_time_formats": True,
    }
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(run_kwargs["perf_report"])
        return None

    configuration.run()
    raw = configuration.variant_stimuli.collect_raw_result_bytes(
        TestConfig.TENSIX_LOCATION
    )
    return np.frombuffer(raw, dtype=np.uint16).reshape(tile_cnt, _ELEMENTS_PER_TILE)


def _run_bw_bf16_pairs(mathop, x_words, grad_words, grad_after=None, **run_kwargs):
    """Run *mathop* in place on (x, grad) tile pairs of raw bf16 words; return the words of the x tiles, or None for
    a perf run.

    The grad tiles come back to L1 too. *grad_after*(grad_words), where given, is what the kernel leaves in them, and
    they are checked against it.
    """
    pairs = x_words.size // _ELEMENTS_PER_TILE
    assert pairs * _ELEMENTS_PER_TILE == x_words.size == grad_words.size
    tiles = np.empty((pairs, 2, _ELEMENTS_PER_TILE), dtype=np.uint16)
    tiles[:, 0, :] = x_words.reshape(pairs, _ELEMENTS_PER_TILE)
    tiles[:, 1, :] = grad_words.reshape(pairs, _ELEMENTS_PER_TILE)
    words = _run_bw_bf16_tiles(
        mathop, tiles.reshape(-1, _ELEMENTS_PER_TILE), **run_kwargs
    )
    if words is None:
        return None
    words = words.reshape(pairs, 2, _ELEMENTS_PER_TILE)
    if grad_after is not None:
        assert np.array_equal(
            words[:, 1, :].reshape(-1), grad_after(grad_words)
        ), f"{mathop.name}: the grad tiles did not come back as the kernel leaves them"
    return words[:, 0, :].reshape(-1).copy()


def _bw_pair_words(pairs):
    """The x and grad words of (x, grad) *pairs*, cycled over one tile pair more than they fill and one lane further
    on each tile pair, so a kernel reading the wrong tile can't pass."""
    tile_pairs = -(-len(pairs) // _ELEMENTS_PER_TILE) + 1
    lanes = np.arange(tile_pairs * _ELEMENTS_PER_TILE)
    index = (lanes + lanes // _ELEMENTS_PER_TILE) % len(pairs)
    chosen = np.array(pairs, dtype=np.uint16)[index]
    return chosen[:, 0].copy(), chosen[:, 1].copy()


def _bw_expected_tiles(tiles, calls, walked, expected, grad_after=None):
    """Every tile's words after the kernel ran *calls*, (output, x, grad) tile indices in order, over the *walked*
    lanes of each tile, as they come back to L1. *expected*(x_words, grad_words) gives the words the op writes;
    *grad_after*(grad_words), where given, what it leaves in the grad tile."""
    result = _bf16_from_srca(tiles)
    for output, x, grad in calls:
        value = expected(result[x], result[grad])
        if grad_after is not None:
            result[grad] = np.where(walked, grad_after(result[grad]), result[grad])
        result[output] = np.where(walked, value, result[output])
    return _bf16_packed(result)


def _assert_bw_words(name, x_words, grad_words, got, want, other=None):
    """Every lane of *got* holds its word of *want*, or of *other* where the op allows a second word."""
    wrong = got != want
    if other is not None:
        wrong &= got != other
    wrong = np.flatnonzero(wrong)
    assert (
        wrong.size == 0
    ), f"{name}: {wrong.size} of {got.size} lanes differ; first " + ", ".join(
        f"(x {x_words[i]:#06x}, grad {grad_words[i]:#06x}) -> {got[i]:#06x}, want {want[i]:#06x}"
        for i in wrong[:8]
    )


def _assert_bw_tiles(name, tiles, got, want, other=None):
    """Every word of *got*, a (tiles, 1024) array, is its word of *want*, or of *other* where the op allows a second
    word."""
    wrong = got != want
    if other is not None:
        wrong &= got != other
    wrong = np.argwhere(wrong)
    assert (
        wrong.size == 0
    ), f"{name}: {len(wrong)} of {got.size} words differ; first " + ", ".join(
        f"tile {t} lane {lane}: {tiles[t, lane]:#06x} -> {got[t, lane]:#06x}, "
        f"want {want[t, lane]:#06x}"
        for t, lane in wrong[:8]
    )


# =============================================================================
# Float ops
# =============================================================================

# The bf16/fp32 matrix most of the sweeps below share.
_BF16_FP32_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

# Shared with perf_eltwise_binary_sfpu.py so the two sweeps stay aligned.
FLOAT_SWEEP = dict(
    formats=input_output_formats(
        [
            DataFormat.Float32,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ]
    ),
    broadcast_type=[
        LlkBroadcastType.None_,
        LlkBroadcastType.Row,
        LlkBroadcastType.Column,
        LlkBroadcastType.Scalar,
    ],
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwmul,
        MathOperation.SfpuElwrsub,
        MathOperation.SfpuElwpow,
        MathOperation.SfpuXlogy,
        MathOperation.SfpuLogaddexp,
        MathOperation.SfpuLogaddexp2,
        MathOperation.SfpuCopyDest,
        # Eq/Ne and Lt/Gt/Le/Ge are excluded from this *random* sweep: independent draws
        # are never equal (the Eq/Ne golden collapses to a constant) and near-ties that
        # the kernel and the total-order golden round differently read as failures. They
        # are covered with crafted paired stimuli by test_eltwise_binary_sfpu_eq_ne and
        # test_eltwise_binary_sfpu_float_comparison below.
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
DIV_SWEEP = dict(
    formats=input_output_formats(
        [
            DataFormat.Float32,
            DataFormat.Float16_b,
        ]
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
# The SDPA running max calls binary_max_tile with VectorMode.C. R and C run on
# the same-format bf16/fp32 rows only; the other format pairs stay on RC.
_PARTIAL_VECTOR_MODE_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32], same=True
)


def _max_min_vector_modes(mathop, formats):
    if (
        mathop in (MathOperation.SfpuBinaryMax, MathOperation.SfpuBinaryMin)
        and formats in _PARTIAL_VECTOR_MODE_FORMATS
    ):
        return [VectorMode.RC, VectorMode.R, VectorMode.C]
    return [VectorMode.RC]


FLOAT_EXTENDED_SWEEP = dict(
    formats=input_output_formats(
        [
            DataFormat.Float32,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ]
    ),
    mathop=[
        MathOperation.SfpuBinaryMax,
        MathOperation.SfpuBinaryMin,
        MathOperation.SfpuBinaryFmod,
        MathOperation.SfpuBinaryRemainder,
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    vector_mode=_max_min_vector_modes,
)
MASK_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[MathOperation.SfpuMask, MathOperation.SfpuMaskPosinf],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
ATAN2_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[MathOperation.SfpuAtan2],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
EQ_NE_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[MathOperation.SfpuElwEq, MathOperation.SfpuElwNe],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
FLOAT_COMPARISON_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[
        MathOperation.SfpuElwLt,
        MathOperation.SfpuElwGt,
        MathOperation.SfpuElwLe,
        MathOperation.SfpuElwGe,
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
ISCLOSE_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[MathOperation.SfpuIsclose, MathOperation.SfpuIscloseEqualNan],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
LOGSIGMOID_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[MathOperation.SfpuLogsigmoid],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


@parametrize(**FLOAT_SWEEP)
def test_eltwise_binary_sfpu_float(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    **run_kwargs,
):
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    # copy_dest_value copies src1 onto src0 and does not broadcast. A broadcast
    # row would compare against the broadcast golden, which this kernel does not
    # compute.
    if (
        mathop == MathOperation.SfpuCopyDest
        and broadcast_type != LlkBroadcastType.None_
    ):
        pytest.skip("COPY_DEST does not broadcast; the None_ row covers the kernel")

    # Bfp8_b quantization can map small positive operands to zero, making xlogy's
    # logarithm -inf. LOGADDEXP and LOGADDEXP2 are skipped here too: their +/-200
    # domain under Bfp8_b's shared-exponent quantization collapses most of the
    # |a - b| < 20 correction band this sweep exists to exercise. Perf compares
    # no golden, so those rows still run.
    if (
        not run_kwargs.get("is_perf")
        and formats.input_format == DataFormat.Bfp8_b
        and mathop
        in (
            MathOperation.SfpuXlogy,
            MathOperation.SfpuLogaddexp,
            MathOperation.SfpuLogaddexp2,
        )
    ):
        pytest.skip(
            "Bfp8_b input is not supported for XLOGY/LOGADDEXP/LOGADDEXP2 coverage"
        )

    if (
        broadcast_type == LlkBroadcastType.Row
        and effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
        == DestAccumulation.Yes
    ):
        pytest.skip(
            "Row broadcast with FP32 dest: B2D datacopy uses MOVB2D which can't handle FP32 dest format conversion"
        )

    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        broadcast_type=broadcast_type,
        **run_kwargs,
    )


# One directed point: Float16_b x Bfp8_b -> Float16_b. Quasar has no block-float.
# Shared with perf_eltwise_binary_sfpu.py so the two sweeps stay aligned.
MIXED_FORMAT_SWEEP = dict(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp8_b)
    ],
    mathop=[MathOperation.SfpuElwadd],
    dest_acc=[DestAccumulation.No],
)


@parametrize(**MIXED_FORMAT_SWEEP)
def test_eltwise_binary_sfpu_mixed_format(formats, mathop, dest_acc, **run_kwargs):
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        input_dimensions=[32, 32],
        **run_kwargs,
    )


def _tile_from_pairs(pairs):
    """Row-major operand tiles from cycled (a, b) pairs. One tile each."""
    src = _build_paired_tile_override(pairs, torch.float32)
    a = src[:_ELEMENTS_PER_TILE].to(torch.bfloat16)
    b = src[_ELEMENTS_PER_TILE:].to(torch.bfloat16)
    return src, a, b


# One in0/in1 pair. The golden's first tile is the result in row-major order.
_EXACT_DIMS = [64, 32]
_BF16_FORMATS = InputOutputFormat(
    input_format=DataFormat.Float16_b, output_format=DataFormat.Float16_b
)
# Sums whose low 16 bits are a tie and whose kept mantissa bit is odd, so
# round-to-nearest-even steps up and truncation does not.
_RNE_ADD_PAIRS = (
    (0x3F00, 0x3F03),
    (0x3F00, 0x3F0F),
    (0x3F00, 0x3F1B),
    (0x3F00, 0x3F27),
)
# Finite products that separate RNE from truncation, then 0 * +inf, stored as +0.
_PRODUCTION_MUL_PAIRS = (
    (0x0000, 0x7F80),
    (0x3F01, 0x3F42),
    (0x3F01, 0x3F45),
    (0x3F01, 0x3F48),
)


def test_eltwise_binary_sfpu_bf16_rne_exact():
    """NearestEven ADD on Float16_b with a 16-bit Dest, bit-exact against RNE.

    The contract tolerance also passes a truncated store, so this compares
    the device result to the golden with torch.equal.
    """
    src, a, b = _tile_from_pairs(
        [(bf16_from_bits(x), bf16_from_bits(y)) for x, y in _RNE_ADD_PAIRS]
    )
    assert_bf16_separates_rne(a.float() + b.float())
    res, golden = sfpu_binary(
        _BF16_FORMATS,
        DestAccumulation.No,
        MathOperation.SfpuElwadd,
        src_A_override=src,
        input_dimensions=_EXACT_DIMS,
        dst_rounding_mode=DstRoundingMode.NearestEven,
        check_contract=False,
    )
    assert_bit_exact(res, golden, "NearestEven ADD")


def test_eltwise_binary_sfpu_mul_production_exact():
    """Production mul is RNE, and 0 * inf stores 0 rather than a NaN."""
    src, a, b = _tile_from_pairs(
        [(bf16_from_bits(x), bf16_from_bits(y)) for x, y in _PRODUCTION_MUL_PAIRS]
    )
    finite = torch.isfinite(a.float() * b.float())
    assert_bf16_separates_rne((a.float() * b.float())[finite])
    res, golden = sfpu_binary(
        _BF16_FORMATS,
        DestAccumulation.No,
        MathOperation.SfpuElwmul,
        src_A_override=src,
        input_dimensions=_EXACT_DIMS,
        check_contract=False,
    )
    zero = (a == 0) | (b == 0)
    if not bool(zero.any()):
        raise AssertionError("production mul stimulus has no zero input")
    # IEEE 0 * inf is not +0, so a golden that keeps it does not check the store.
    got_zero = golden[:_ELEMENTS_PER_TILE][zero]
    if not torch.equal(got_zero, torch.zeros_like(got_zero)):
        raise AssertionError("golden did not model production 0 * x = +0")
    assert_bit_exact(res, golden, "production mul")


@parametrize(**DIV_SWEEP)
def test_eltwise_binary_sfpu_div(formats, dest_acc, **run_kwargs):
    # DIV routes through the dedicated production kernel (calculate_sfpu_binary_div);
    # split out from the float sweep since the reciprocal path is precision-sensitive.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    sfpu_binary(
        formats,
        dest_acc,
        MathOperation.SfpuElwdiv,
        broadcast_type=LlkBroadcastType.None_,
        **run_kwargs,
    )


# Every dividend class over both signed zeros; the random and nightly edge sweeps never
# divide by -0. The golden flushes a subnormal dividend, so it gives NaN like 0 / 0.
_DIV_BY_SIGNED_ZERO_PAIRS = [
    (a, b)
    for a in (0.0, -0.0, 1.5, -1.5, 1e-40, -1e-40, math.inf, -math.inf, math.nan)
    for b in (0.0, -0.0)
]


# Float32 with a 32-bit Dest delivers -0.0 and subnormal operands to the SFPU intact.
@parametrize(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_div_by_signed_zero(formats, dest_acc):
    sfpu_binary(
        formats,
        dest_acc,
        MathOperation.SfpuElwdiv,
        src_A_override=_build_paired_tile_override(
            _DIV_BY_SIGNED_ZERO_PAIRS, torch.float32
        ),
    )


@parametrize(**FLOAT_EXTENDED_SWEEP)
def test_eltwise_binary_sfpu_float_extended(
    formats, dest_acc, mathop, vector_mode, **run_kwargs
):
    # max/min (SFPSWAP) and fmod/remainder (fp32 reciprocal) binary kernels with no
    # dedicated production BinaryOp; driven through the same in-DST harness as add/sub.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    # fmod/remainder divide by b via a reciprocal, and Bfp8_b's coarse quantization blows up
    # the quotient for small divisors. It only shows when the output is Bfp8_b as well: a
    # Bfp8_b input into any of the float outputs passes, so the guard is scoped to
    # Bfp8_b -> Bfp8_b rather than to every Bfp8_b input.
    if (
        formats.input_format == DataFormat.Bfp8_b
        and formats.output_format == DataFormat.Bfp8_b
        and mathop
        in (
            MathOperation.SfpuBinaryFmod,
            MathOperation.SfpuBinaryRemainder,
        )
    ):
        pytest.skip("Bfp8_b -> Bfp8_b is not supported for fmod/remainder coverage")

    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        broadcast_type=LlkBroadcastType.None_,
        vector_mode=vector_mode,
        **run_kwargs,
    )


# -0.0 dividends, the extended sweep only feeds remainder positive values
_REMAINDER_SIGNED_ZERO_PAIRS = [
    (a, b) for a in (-0.0, 0.0) for b in (2.0, 3.0, 0.5, 7.25, -2.0, -3.0, -0.5)
] + [(a, b) for a in (5.5, -5.5) for b in (2.0, -2.0)]


# Float32 with a 32-bit Dest is the pipeline that delivers -0.0 to the SFPU intact.
@parametrize(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_remainder_signed_zero(formats, dest_acc):
    sfpu_binary(
        formats,
        dest_acc,
        MathOperation.SfpuBinaryRemainder,
        src_A_override=_build_paired_tile_override(
            _REMAINDER_SIGNED_ZERO_PAIRS, torch.float32
        ),
    )


# Mixed and same signs, exact multiples (zero result) and non-multiples, all exact in fp32.
_REMAINDER_SIGN_EDGE_PAIRS = [
    (a, b)
    for a in (-7.0, -6.0, -5.5, -4.0, -1.0, 1.0, 4.0, 5.5, 6.0, 7.0)
    for b in (2.0, -2.0, 3.0, -3.0, 0.5, -0.5)
]


def test_eltwise_binary_sfpu_remainder_sign_edges():
    """Float32 remainder sign edges; zero lanes by value, since WH flushes -0 to +0."""
    res, golden = sfpu_binary(
        input_output_formats([DataFormat.Float32])[0],
        DestAccumulation.Yes,
        MathOperation.SfpuBinaryRemainder,
        src_A_override=_build_paired_tile_override(
            _REMAINDER_SIGN_EDGE_PAIRS, torch.float32
        ),
        input_dimensions=_EXACT_DIMS,
        check_contract=False,
    )
    zero = golden == 0
    if not bool(zero.any()) or bool(zero.all()):
        raise AssertionError("stimulus needs both zero and nonzero remainders")
    if not torch.equal(res[zero], torch.zeros_like(res[zero])):
        raise AssertionError(
            f"{int((res[zero] != 0).sum())} zero-remainder lanes are nonzero"
        )
    differ = fp32_bits_as_int32(res[~zero]) != fp32_bits_as_int32(golden[~zero])
    if bool(differ.any()):
        raise AssertionError(
            f"{int(differ.sum())} of {int((~zero).sum())} nonzero lanes differ in bits"
        )


@parametrize(**MASK_SWEEP)
def test_eltwise_binary_sfpu_mask(formats, dest_acc, mathop, **run_kwargs):
    # float mask: data at tile0, mask at tile1. Output is data where mask != 0, else 0
    # (MASK) or +inf (MASK_POSINF).
    # Crafted stimuli so the mask carries real zeros.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    # One tile pair only, unlike every other op here: calculate_mask hard-codes its operands
    # and ignores the forwarded dst indices, so only the first placement computes anything.
    # [64, 32] is one pair, which is the only one the adapter supports.
    spec_A, spec_B = _mask_stimuli_specs()
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        broadcast_type=LlkBroadcastType.None_,
        spec_A=spec_A,
        spec_B=spec_B,
        input_dimensions=[64, 32],
        **run_kwargs,
    )


@parametrize(**ATAN2_SWEEP)
def test_eltwise_binary_sfpu_atan2(formats, dest_acc, mathop, **run_kwargs):
    # atan2(y, x): y = tile0, x = tile1. Signed [-5, 5] gives mixed signs so all quadrants
    # (and the |y|>=|x| / x<0 branches) are exercised. A minimax approximation: gated by
    # its step budget on Wormhole and Blackhole, and by tolerance + PCC on Quasar.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-5.0, high=5.0),
        **run_kwargs,
    )


@parametrize(**EQ_NE_SWEEP)
def test_eltwise_binary_sfpu_eq_ne(formats, dest_acc, mathop, **run_kwargs):
    # Eq/Ne(a, b) with a = tile0, b = tile1. Crafted paired stimuli give a non-constant 0/1
    # golden so the equal branch is exercised (the default random sweep never is).
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    spec_A, spec_B = _eq_ne_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B, **run_kwargs)


@parametrize(**FLOAT_COMPARISON_SWEEP)
def test_eltwise_binary_sfpu_float_comparison(formats, dest_acc, mathop, **run_kwargs):
    # lt/gt/le/ge(a, b) with a = tile0, b = tile1. Crafted so a third of the elements are
    # exactly equal and the rest differ by +/-1.0: the tie is what distinguishes the strict
    # comparisons from the non-strict ones, and the wide gaps keep every other element's
    # verdict independent of rounding. See _comparison_stimuli_specs.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    spec_A, spec_B = _comparison_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B, **run_kwargs)


# Float32 bit patterns paired all-against-all: signed zeros, the smallest, a middle and the
# largest subnormal, the extreme normals, infinities, and NaNs of both signs with distinct
# payloads (quiet, all-ones mantissa, signalling).
_FP32_COMPARE_SPECIAL_BITS = (
    0x00000000,
    0x80000000,
    0x00000001,
    0x80000001,
    0x00400000,
    0x80400000,
    0x007FFFFF,
    0x807FFFFF,
    0x00800000,
    0x80800000,
    0x3F800000,
    0xBF800000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0xFFC00000,
    0x7FFFFFFF,
    0xFFFFFFFF,
    0x7F800001,
)
_FP32_COMPARE_REFERENCE = {
    MathOperation.SfpuElwEq: torch.eq,
    MathOperation.SfpuElwNe: torch.ne,
    MathOperation.SfpuElwLt: torch.lt,
    MathOperation.SfpuElwGt: torch.gt,
    MathOperation.SfpuElwLe: torch.le,
    MathOperation.SfpuElwGe: torch.ge,
}


def _fp32_from_bits(words):
    return torch.tensor(
        [w - (1 << 32) if w >= 1 << 31 else w for w in words], dtype=torch.int32
    ).view(torch.float32)


# The expected verdicts model the Wormhole and Blackhole SFPU, which read a subnormal as zero.
@skip_for_quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float32]),
    mathop=list(_FP32_COMPARE_REFERENCE),
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_float_comparison_specials(formats, mathop, dest_acc):
    # Float32 into a 32-bit Dest delivers subnormals and NaN payloads to the SFPU. Expected:
    # operands flushed to zero when subnormal, then IEEE comparison (any NaN is unordered).
    pairs = [
        (float(a), float(b))
        for a, b in itertools.product(
            _fp32_from_bits(_FP32_COMPARE_SPECIAL_BITS), repeat=2
        )
    ]
    src = _build_paired_tile_override(pairs, torch.float32)
    res, _ = sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=src,
        input_dimensions=_EXACT_DIMS,
        check_contract=False,
    )
    a, b = src[:_ELEMENTS_PER_TILE], src[_ELEMENTS_PER_TILE:]
    tiny = torch.finfo(torch.float32).tiny
    a, b = (torch.where(x.abs() < tiny, torch.zeros_like(x), x) for x in (a, b))
    expected = _FP32_COMPARE_REFERENCE[mathop](a, b).to(torch.float32)
    got = res[:_ELEMENTS_PER_TILE].to(torch.float32)
    bad = (got != expected).nonzero().flatten().tolist()
    bits = fp32_bits_as_int32(src)
    assert not bad, f"{mathop.name}: {len(bad)} lanes differ, first " + ", ".join(
        f"(0x{int(bits[i]) & 0xFFFFFFFF:08x}, "
        f"0x{int(bits[_ELEMENTS_PER_TILE + i]) & 0xFFFFFFFF:08x}) -> {float(got[i])}"
        for i in bad[:8]
    )


@parametrize(**ISCLOSE_SWEEP)
def test_eltwise_binary_sfpu_isclose(formats, dest_acc, mathop, **run_kwargs):
    # isclose(a, b) = |a - b| <= atol + rtol*|b|, a = tile0, b = tile1. torch default
    # tolerances (fixed in the C++ dispatch); crafted stimuli give a non-constant 0/1 mix.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    spec_A, spec_B = _isclose_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B, **run_kwargs)


@parametrize(**ISCLOSE_SWEEP)
def test_eltwise_binary_sfpu_isclose_nan(formats, dest_acc, mathop):
    # Both-NaN, one-sided-NaN and mixed-sign-NaN pairs, which is where EQUAL_NAN changes the
    # answer; see _isclose_nan_stimuli_specs for the lane table. Only on pipelines that deliver
    # a NaN operand to the SFPU intact.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)
    if not specials_safe(formats.input_format, formats.output_format, dest_acc):
        pytest.skip("this pipeline does not deliver a NaN operand to the SFPU intact")

    spec_A, spec_B = _isclose_nan_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B)


SILU_GLU_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.SfpuSiluGlu],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


@skip_for_quasar
@skip_for_wormhole
@parametrize(**SILU_GLU_SWEEP)
def test_eltwise_binary_sfpu_silu_glu(formats, dest_acc, mathop, **run_kwargs):
    # silu_glu(gate, up) with gate = tile0 and up = tile1; Blackhole has the only kernel.
    # Both signs, past each clamp and below where the logistic factor underflows.
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=StimuliSpec(
            distribution=DistributionKind.UNIFORM, low=-110.0, high=16.0
        ),
        spec_B=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-16.0, high=16.0),
        **run_kwargs,
    )


# The fused GLU kernels of the routed-expert SwiGLU (clamped_silu_glu_tile, situ_glu_tile) and
# the MoE router's gate key (moe_gate_sqrt_softplus_add_bias_tile). Blackhole has the only
# kernels. The GLUs round to bf16 in-kernel on a 16-bit Dest; the MoE gate needs a 32-bit Dest,
# as does a Float32 input.
FUSED_GLU_SWEEP = dict(
    formats=_BF16_FP32_FORMATS,
    mathop=[
        MathOperation.SfpuClampedSiluGlu,
        MathOperation.SfpuSituGlu,
        MathOperation.SfpuMoeGateSqrtSoftplusAddBias,
    ],
    dest_acc=lambda formats, mathop: (
        [DestAccumulation.Yes]
        if formats.input_format.is_32_bit()
        or mathop == MathOperation.SfpuMoeGateSqrtSoftplusAddBias
        else [DestAccumulation.No, DestAccumulation.Yes]
    ),
)

# (tile0, tile1) uniform domains, the configs production compiles. GLUs, (gate, up): both signs,
# past each clamp / softcap, and below where the logistic factor underflows; clamped_silu_glu
# clamps gate above 10 and up to [-10, 10], situ_glu softcaps gate at beta 4 and up at beta 25.
# MoE gate, (x, bias): x spans the softplus threshold at 20 and the router-logit range, bias is
# the router's; both the score over x and the key over bias are checked.
_FUSED_GLU_SPECS = {
    MathOperation.SfpuClampedSiluGlu: ((-110.0, 20.0), (-20.0, 20.0)),
    MathOperation.SfpuSituGlu: ((-110.0, 20.0), (-60.0, 60.0)),
    MathOperation.SfpuMoeGateSqrtSoftplusAddBias: ((-30.0, 40.0), (-2.0, 2.0)),
}


@skip_for_quasar
@skip_for_wormhole
@parametrize(**FUSED_GLU_SWEEP)
def test_eltwise_binary_sfpu_fused_glu(formats, dest_acc, mathop, **run_kwargs):
    spec_A, spec_B = (
        StimuliSpec(distribution=DistributionKind.UNIFORM, low=low, high=high)
        for low, high in _FUSED_GLU_SPECS[mathop]
    )
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B, **run_kwargs)


# dest_acc stays an axis: a single-axis `parametrize` hands pytest 1-tuples, which `--op` cannot
# read, so this is the same shape as test_eltwise_binary_sfpu_int_uniform.
@parametrize(mathop=[MathOperation.SfpuXlogy], dest_acc=[DestAccumulation.Yes])
def test_eltwise_binary_sfpu_xlogy_denormal(mathop, dest_acc):
    # xlogy(x, denormal) = x * ln(denormal) = -inf, because the kernel flushes its log operand
    # (see _xlogy_denormal_stimuli_specs). Float32 into a 32-bit Dest is the only pipeline in
    # this harness that delivers a denormal to the SFPU. Quasar has no xlogy kernel.
    if TestConfig.CHIP_ARCH not in (
        ChipArchitecture.WORMHOLE,
        ChipArchitecture.BLACKHOLE,
    ):
        pytest.skip("xlogy has a kernel on Wormhole and Blackhole only")

    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    spec_A, spec_B = _xlogy_denormal_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B)


@parametrize(**LOGSIGMOID_SWEEP)
def test_eltwise_binary_sfpu_logsigmoid(formats, dest_acc, mathop, **run_kwargs):
    # logsigmoid(x) with x = tile0. Piecewise poly/passthrough approximation, gated by its
    # step budget on Wormhole and Blackhole and by tolerance + PCC on Quasar; x swept
    # over [-8, 3.9].
    # The x > 4 (-exp(-x)) branch needs a device-computed
    # exp(-x) operand the shared harness can't provide, left to a future driver.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=_logsigmoid_stimuli_spec(),
        **run_kwargs,
    )


# =============================================================================
# EluBw: elu_bw_tile, grad * d/dx elu(x) at alpha 1 on a 16-bit Dest. Tile 2k of each
# pair holds x and tile 2k + 1 grad; the result replaces x.
# =============================================================================

# The one combination elu_bw_tile runs: bfloat16 tiles on a 16-bit Dest. Shared with
# perf_eltwise_binary_sfpu.py.
ELU_BW_SWEEP = dict(
    formats=[_BF16_FORMATS],
    dest_acc=[DestAccumulation.No],
    mathop=[MathOperation.SfpuEluBw],
)
# 32 operand pairs: 32,768 lanes of x.
_ELU_BW_DIMS = [512, 128]
_ELU_BW_LANES = _ELU_BW_DIMS[0] * _ELU_BW_DIMS[1] // 2

# The kernel's exp(x): t = x * log2(e) clamped to [_ELU_BW_T_MIN, _ELU_BW_T_MAX], n = t
# rounded to an integer by adding and subtracting 1.5 * 2^23, a cubic p in r = t - n, the
# exponent of p raised by n + _ELU_BW_EXPONENT_OFFSET, and that times 2^-64.
_ELU_BW_LOG2E = np.float32(1.4426950216293335)
_ELU_BW_T_MIN = np.float32(-191.0)
_ELU_BW_T_MAX = np.float32(127.0)
_ELU_BW_ROUNDING_BIAS = np.float32(1.5 * 2**23)
# Highest degree first.
_ELU_BW_CUBIC = tuple(
    np.float32(c)
    for c in (0.05500870198011398, 0.24221089482307434, 0.693282961845398, 1.0)
)
_ELU_BW_EXPONENT_OFFSET = 64
_ELU_BW_UNSCALE = np.float32(2.0**-64)
# Below this t, grad * p is rounded to bfloat16 before the 2^-64 scale.
_ELU_BW_SCALED_BELOW = np.float32(-100.0)

_FP32_SIGN = 0x80000000
_FP32_EXPONENT = 0x7F800000
_FP32_MANTISSA = 0x007FFFFF
_FP32_EXPONENT_SHIFT = 23
_FP32_EXPONENT_FIELD = 0xFF
_FP32_QUIET_NAN = 0x7FC00000
_FP32_SMALLEST_NORMAL = 2.0**-126
_BF16_SHIFT = 16
_BF16_HALF_ULP = 0x8000  # half a bfloat16 ulp, in fp32 bits
_BF16_DROPPED = 0xFFFF


def _elu_bw_flush(values):
    """Denormals to zero of their sign: what the SFPU reads and writes for them."""
    words = values.view(np.uint32)
    denormal = ((words & _FP32_EXPONENT) == 0) & ((words & _FP32_MANTISSA) != 0)
    return np.where(denormal, (words & _FP32_SIGN).view(np.float32), values)


def _elu_bw_fma(a, b, c, flush_before_rounding):
    """fp32 a * b + c as the SFPU computes it: rounded once, to nearest even, with denormal
    operands read as zero and a denormal result flushed to zero. *flush_before_rounding*
    flushes by the exponent before rounding, so a result that only rounds up to the smallest
    normal is flushed too."""
    shape = np.broadcast_shapes(np.shape(a), np.shape(b), np.shape(c))
    a, b, c = (
        _elu_bw_flush(np.broadcast_to(np.float32(v), shape).astype(np.float32))
        for v in (a, b, c)
    )
    with np.errstate(all="ignore"):
        product = a.astype(np.float64) * b.astype(np.float64)  # exact
        total = product + c.astype(np.float64)
        # The float64 sum's rounding error (two-sum). Rounding that sum to odd makes the cast
        # to fp32 below round once.
        back = total - product
        error = (product - (total - back)) + (c.astype(np.float64) - back)
        even = (total.view(np.uint64) & 1) == 0
        total = np.where(
            np.isfinite(total) & (error != 0) & even,
            np.nextafter(total, total + error),
            total,
        )
        if flush_before_rounding:
            total = np.where(
                np.abs(total) < _FP32_SMALLEST_NORMAL, np.copysign(0.0, total), total
            )
        return _elu_bw_flush(total.astype(np.float32))


def _elu_bw_round_to_bf16(values):
    """fp32 rounded to bfloat16 as the SFPU's RoundMode::Nearest does, to nearest with ties
    away from zero, kept as fp32; a NaN is left as it is."""
    words = values.view(np.uint32).astype(np.uint64)
    rounded = (words + _BF16_HALF_ULP) & ~np.uint64(_BF16_DROPPED)
    return np.where(
        np.isnan(values), values, rounded.astype(np.uint32).view(np.float32)
    )


def _elu_bw_product(x_words, grad_words, flush_before_rounding):
    """x and grad as the kernel reads them, t, the kernel's exp(x) scaled by 2^64, and
    the fp32 grad * exp(x) it rounds to bfloat16."""
    fma = functools.partial(_elu_bw_fma, flush_before_rounding=flush_before_rounding)
    x = _elu_bw_flush(_bits_f32(np.asarray(x_words, np.int64) << _BF16_SHIFT))
    grad = _elu_bw_flush(_bits_f32(np.asarray(grad_words, np.int64) << _BF16_SHIFT))
    grad = np.where(np.isnan(grad), _bits_f32(_FP32_QUIET_NAN), grad)
    t = np.clip(fma(x, _ELU_BW_LOG2E, 0.0), _ELU_BW_T_MIN, _ELU_BW_T_MAX)
    shifted = fma(t, 1.0, _ELU_BW_ROUNDING_BIAS)
    n = fma(shifted, 1.0, -_ELU_BW_ROUNDING_BIAS)
    k = _f32_bits(shifted).astype(np.int64) - int(_f32_bits(_ELU_BW_ROUNDING_BIAS))
    r = fma(t, 1.0, -n)
    p = np.broadcast_to(_ELU_BW_CUBIC[0], r.shape)
    for coefficient in _ELU_BW_CUBIC[1:]:
        p = fma(p, r, coefficient)
    p_words = _f32_bits(p).astype(np.int64)
    exponent = (
        ((p_words >> _FP32_EXPONENT_SHIFT) & _FP32_EXPONENT_FIELD)
        + k
        + _ELU_BW_EXPONENT_OFFSET
    )
    raised = (p_words & ~_FP32_EXPONENT) | (
        (exponent & _FP32_EXPONENT_FIELD) << _FP32_EXPONENT_SHIFT
    )
    p = np.where(exponent <= 0, np.float32(0.0), _bits_f32(raised))
    product = fma(grad, fma(p, _ELU_BW_UNSCALE, 0.0), 0.0)
    scaled = fma(_elu_bw_round_to_bf16(fma(grad, p, 0.0)), _ELU_BW_UNSCALE, 0.0)
    product = np.where(t < _ELU_BW_SCALED_BELOW, scaled, product)
    product = np.where(p == 0.0, np.float32(0.0), product)
    return x, grad, t, p, product


def _elu_bw_golden(x_words, grad_words, flush_before_rounding):
    """The bfloat16 words elu_bw_tile leaves in L1, bit for bit: grad where x > 0,
    grad * exp(x) rounded to bfloat16 where x <= 0, NaN where x is NaN. The store
    turns a NaN into an infinity of its sign, and a zero reaches L1 as +0."""
    x, grad, _, _, product = _elu_bw_product(x_words, grad_words, flush_before_rounding)
    result = np.where(x <= 0.0, _elu_bw_round_to_bf16(product), grad)
    result = np.where(np.isnan(x), _bits_f32(_FP32_QUIET_NAN), result)
    words = (result.view(np.uint32) >> _BF16_SHIFT).astype(np.int64)
    nan = ((words & _BF16_INF) == _BF16_INF) & ((words & _BF16_MAGNITUDE) != _BF16_INF)
    words = np.where(nan, (words & _BF16_SIGN) | _BF16_INF, words)
    return np.where((words & _BF16_MAGNITUDE) == 0, 0, words)


def _elu_bw_goldens(x_words, grad_words):
    """The goldens this architecture may give. Wormhole flushes a denormal SFPU result by its
    exponent before rounding; Blackhole ttsim flushes after rounding, and silicon is not pinned
    here, so on Blackhole either rule passes on the few lanes where they differ."""
    before = _elu_bw_golden(x_words, grad_words, flush_before_rounding=True)
    if TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE:
        return before, before
    return before, _elu_bw_golden(x_words, grad_words, flush_before_rounding=False)


def _bf16_words(*values):
    """bfloat16 words of float values, rounded to nearest even."""
    return [
        int(w) & _BF16_DROPPED
        for w in torch.tensor(values, dtype=torch.bfloat16).view(torch.int16)
    ]


# grad words for the every-x sweep: zeros, denormals, the smallest and largest normals, a few
# ordinary values, infinities, and NaNs of either sign, quiet and signaling, with the smallest
# and largest payloads.
_ELU_BW_GRAD_EDGES = (
    *(0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x8080, 0x7F7F, 0xFF7F),
    *_bf16_words(1.0, -1.0, 0.5, 3.0, -2.5, 0.1, 1e30, -1e-30),
    *(0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF),
)
# x words for the every-grad sweep: both zeros and denormals, ordinary values, the bfloat16
# neighbours of the two boundaries in t = x * log2(e) (the scaled path below t = -100, at
# x = -69.3, and the clamp at t = -191, at x = -132.4), the largest finite, infinities, NaNs.
_ELU_BW_X_EDGES = (
    *(0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x8080),
    *_bf16_words(1.0, 3.0, -0.5, -1.0, -2.0, -10.0, -69.0, -69.5, -87.0),
    *_bf16_words(-126.0, -131.0, -132.0, -133.0),
    *(0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFFFF),
)


def _elu_bw_rounding_ties():
    """(x, grad) pairs whose fp32 grad * exp(x) lies halfway between two bfloat16 values, by
    the model above: the normal x with x * log2(e) above the scaled path, against every grad
    mantissa. The scaled path has no such pair."""
    x = np.arange(0x8080, _bf16_words(-69.0)[0] + 1, dtype=np.int64)
    grad = np.arange(*_bf16_words(1.0, 2.0), dtype=np.int64)
    x, grad = (w.ravel() for w in np.meshgrid(x, grad, indexing="ij"))
    _, _, t, p, product = _elu_bw_product(x, grad, flush_before_rounding=True)
    tie = (
        (t >= _ELU_BW_SCALED_BELOW)
        & (p != 0.0)
        & ((product.view(np.uint32) & _BF16_DROPPED) == _BF16_HALF_ULP)
    )
    return x[tie], grad[tie]


def _elu_bw_stimulus(name):
    """x and grad words for each lane of one run, as int64 arrays."""
    lanes = np.arange(_ELU_BW_LANES)
    if name.startswith("every_x"):
        x = lanes + int(name.removeprefix("every_x_")) * _ELU_BW_LANES
        return x, np.asarray(_ELU_BW_GRAD_EDGES)[lanes % len(_ELU_BW_GRAD_EDGES)]
    if name.startswith("every_grad"):
        grad = lanes + int(name.removeprefix("every_grad_")) * _ELU_BW_LANES
        return np.asarray(_ELU_BW_X_EDGES)[lanes % len(_ELU_BW_X_EDGES)], grad
    x, grad = _elu_bw_rounding_ties()
    # Ties above an even bfloat16 tell ties-away from ties-to-even; above an odd one, from
    # truncation.
    odd_below = (
        (_elu_bw_product(x, grad, True)[4].view(np.uint32) >> _BF16_SHIFT) & 1
    ) == 1
    assert odd_below.any() and not odd_below.all(), "the ties must sit above both"
    return np.resize(x, _ELU_BW_LANES), np.resize(grad, _ELU_BW_LANES)


def _elu_bw_pairs(x, grad):
    """The operand buffer: per pair of tiles, x then grad."""
    tile_pairs = np.stack(
        (x.reshape(-1, _ELEMENTS_PER_TILE), grad.reshape(-1, _ELEMENTS_PER_TILE)),
        axis=1,
    )
    return torch.from_numpy(tile_pairs.astype(np.int16).reshape(-1)).view(
        torch.bfloat16
    )


def _assert_elu_bw_words(result, x, grad, goldens):
    """The result tile of each pair against the golden words, by bits."""
    got = (
        result.contiguous()
        .view(torch.int16)
        .numpy()
        .astype(np.int64)
        .reshape(-1, 2, _ELEMENTS_PER_TILE)[:, 0]
        .reshape(-1)
        & _BF16_DROPPED
    )
    wrong = np.flatnonzero((got != goldens[0]) & (got != goldens[1]))
    assert (
        wrong.size == 0
    ), f"{wrong.size} of {got.size} lanes differ; first: " + ", ".join(
        f"x={x[i]:#06x} grad={grad[i]:#06x} got {got[i]:#06x} want {goldens[0][i]:#06x}"
        for i in wrong[:8]
    )


@skip_for_quasar
@pytest.mark.parametrize(
    "stimulus",
    ["every_x_0", "every_x_1", "every_grad_0", "every_grad_1", "rounding_ties"],
)
def test_eltwise_binary_sfpu_elu_bw(stimulus):
    """elu_bw_tile exactly against a bit-level model of its kernel: every bfloat16 word as x
    against the grad edge words, every word as grad against the x edge words (both sides of
    each piecewise boundary), and the pairs whose product is a bfloat16 tie. Words go to L1
    raw, so NaN payloads reach the kernel."""
    x, grad = _elu_bw_stimulus(stimulus)
    result, _ = sfpu_binary(
        _BF16_FORMATS,
        DestAccumulation.No,
        MathOperation.SfpuEluBw,
        src_A_override=_elu_bw_pairs(x, grad),
        input_dimensions=_ELU_BW_DIMS,
        check_contract=False,
        raw_words=True,
    )
    _assert_elu_bw_words(result, x, grad, _elu_bw_goldens(x, grad))


# x's and grad's tiles relative to the result's, in a Dest block of operand tiles: elu_bw_tile's
# own layout, both before the result, one on each side, the result on grad's tile, and x and
# grad on one tile.
_ELU_BW_OUT_OF_PLACE = [(0, 1), (-2, -1), (-2, 1), (1, 0), (-1, -1)]
# Seeded uniform operands, so every tile differs: finite normal values on both sides of x = 0
# and below the clamp, which the datacopy passes through unchanged.
_ELU_BW_OUT_OF_PLACE_RANGE = (-140.0, 10.0)
_ELU_BW_SHAPES = [
    (VectorMode.RC, _BW_WHOLE_TILE_ITERATIONS),
    (VectorMode.R, _BW_PER_FACE_ITERATIONS),
    (VectorMode.C, _BW_PER_FACE_ITERATIONS),
    (VectorMode.None_, _BW_PER_FACE_ITERATIONS),
    (VectorMode.R, 4),
    (VectorMode.R, 2),
]


def _elu_bw_out_of_place_goldens(words, out_of_place, vector_mode, iterations):
    """The goldens of an out-of-place run (see _elu_bw_goldens) for every lane: in each Dest
    block, the lanes the shape walks of tile _OUT_OF_PLACE_TILE hold the op on the tiles
    *out_of_place* away from it, and every other lane keeps its input."""
    _, block_tiles = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        DestAccumulation.No,
        _BF16_FORMATS,
        _ELU_BW_DIMS,
        TILE_DIMENSIONS,
    )
    tiles = words.reshape(-1, _ELEMENTS_PER_TILE)
    goldens = (tiles.copy(), tiles.copy())
    written = _bw_walked_lanes(vector_mode, iterations, whole_tile_at_32=False)
    left, right = out_of_place
    for block in range(0, tiles.shape[0], block_tiles):
        out = block + _OUT_OF_PLACE_TILE
        for golden, value in zip(
            goldens, _elu_bw_goldens(tiles[out + left], tiles[out + right])
        ):
            golden[out] = np.where(written, value, tiles[out])
    return tuple(golden.reshape(-1) for golden in goldens)


@skip_for_quasar
@pytest.mark.parametrize(
    "out_of_place",
    _ELU_BW_OUT_OF_PLACE,
    ids=_bw_offsets_id,
)
@pytest.mark.parametrize("vector_mode,iterations", _ELU_BW_SHAPES)
def test_eltwise_binary_sfpu_elu_bw_out_of_place(out_of_place, vector_mode, iterations):
    """llk::sfpu::EluBw writing one Dest tile from x and grad on others, over the legacy shape
    of the vector mode and iterations, against the model of test_eltwise_binary_sfpu_elu_bw.
    In place, a lane the op fails to store can still hold the right value; out of place it
    holds the output tile's own input."""
    generator = torch.Generator().manual_seed(0)
    low, high = _ELU_BW_OUT_OF_PLACE_RANGE
    lanes = _ELU_BW_DIMS[0] * _ELU_BW_DIMS[1]
    operands = (torch.rand(lanes, generator=generator) * (high - low) + low).to(
        torch.bfloat16
    )
    result, _ = sfpu_binary(
        _BF16_FORMATS,
        DestAccumulation.No,
        MathOperation.SfpuEluBw,
        src_A_override=operands,
        input_dimensions=_ELU_BW_DIMS,
        check_contract=False,
        vector_mode=vector_mode,
        iterations=iterations,
        out_of_place=out_of_place,
    )
    words = operands.view(torch.int16).numpy().astype(np.int64) & _BF16_DROPPED
    goldens = _elu_bw_out_of_place_goldens(words, out_of_place, vector_mode, iterations)
    got = result.contiguous().view(torch.int16).numpy().astype(np.int64) & _BF16_DROPPED
    wrong = np.flatnonzero((got != goldens[0]) & (got != goldens[1]))
    assert (
        wrong.size == 0
    ), f"{wrong.size} of {got.size} lanes differ; first: " + ", ".join(
        f"[{i}] got {got[i]:#06x} want {goldens[0][i]:#06x}" for i in wrong[:8]
    )


# =============================================================================
# Quant family. One tile pair: operand A in tile 0, the fp32 scale in tile 1.
# Quant and requant run in 2's complement only; dequant also runs sign-magnitude.
# =============================================================================

_QUANT_INT8_MIN = -128
_QUANT_INT8_MAX = 127
_QUANT_UINT8_MAX = 255
_QUANT_INT8_BIAS = 0x80  # the offset-128 pack's bias; also the int8 byte of -128
_QUANT_OPS = [
    MathOperation.SfpuQuant,
    MathOperation.SfpuRequant,
    MathOperation.SfpuDequant,
]
QUANT_SWEEP = dict(
    mathop=_QUANT_OPS,
    sign_magnitude=lambda mathop: (
        [False, True] if mathop == MathOperation.SfpuDequant else [False]
    ),
)


def _run_sfpu_binary_word_pairs(
    mathop,
    in0_words,
    in1_words,
    zero_point_bits,
    output_format,
    *,
    sign_magnitude=False,
    out_zero_point_bits=0,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    iterations=32,
    approx_mode=ApproximationMode.No,
):
    """Run *mathop* on (in0, in1) tile pairs of raw 32-bit words; return the in0-tile result words.

    The result overwrites the in0 tile; the in1 tiles are packed back untouched and checked to round-trip.
    """
    pairs = in0_words.size // _ELEMENTS_PER_TILE
    assert pairs * _ELEMENTS_PER_TILE == in0_words.size == in1_words.size
    tile_cnt_A = 2 * pairs
    input_dimensions = (
        [32 * tile_cnt_A // 4, 128] if tile_cnt_A % 4 == 0 else [32 * tile_cnt_A, 32]
    )
    staged = np.empty((pairs, 2, _ELEMENTS_PER_TILE), dtype=np.int32)
    staged[:, 0, :] = in0_words.reshape(pairs, _ELEMENTS_PER_TILE)
    staged[:, 1, :] = in1_words.reshape(pairs, _ELEMENTS_PER_TILE)
    src_A = torch.from_numpy(staged.reshape(-1).copy())

    formats = InputOutputFormat(DataFormat.Int32, output_format)
    dest_acc = DestAccumulation.Yes
    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half, dest_acc, formats, input_dimensions, TILE_DIMENSIONS
    )
    run_types = _resolve_perf_args(is_perf, perf_report, run_types)
    test_config_kwargs = {
        "test_name": "sources/sfpu_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            ITERATIONS(iterations),
            BROADCAST_TYPE(LlkBroadcastType.None_),
            SFPU_BCAST_DIM(LlkBroadcastType.None_),
            # Unread by sfpu_binary_test.cpp. Present so the report columns match the bcast kernel.
            SFPU_BCAST_NORMALIZE(),
            # The shared math driver reads this for every op. These ops do not use it.
            SFPU_DST_ROUNDING_MODE(),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            VECTOR_MODE(),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_FACES(),
            ZERO_POINT(zero_point_bits),
            OUT_ZERO_POINT(out_zero_point_bits),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            DataFormat.Int32,
            src_A[:_ELEMENTS_PER_TILE],
            DataFormat.Int32,
            output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=1,
            tile_count_res=tile_cnt_A,
            twos_complement=True,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": True,
        "disable_format_inference": True,
        "compile_time_formats": True,
    }
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    fc = configuration.formats_config[0]
    fc.pack_src = output_format
    fc.pack_dst = output_format
    fc.pack_S_src = output_format
    fc.pack_S_dst = output_format
    if is_perf:
        configuration.run(perf_report)
        return None

    res = configuration.run().result
    if output_format == DataFormat.Float32:
        words = fp32_bits_as_int32(torch.tensor(res, dtype=torch.float32).flatten())
    else:
        words = torch.tensor(res, dtype=torch.int32).flatten()
    words = words.numpy().reshape(pairs, 2, _ELEMENTS_PER_TILE)
    assert np.array_equal(
        words[:, 1, :].reshape(-1), in1_words
    ), f"{mathop.name}: the untouched in1 tiles did not round-trip bit-exactly"
    return words[:, 0, :].reshape(-1).copy()


def _run_quant(mathop, sign_magnitude, **run_kwargs):
    """Stage the Quasar quant stimuli on the shared WH/BH binary kernel."""
    n = _ELEMENTS_PER_TILE
    is_dequant = mathop == MathOperation.SfpuDequant
    a_is_int = mathop != MathOperation.SfpuQuant
    output_format = DataFormat.Float32 if is_dequant else DataFormat.Int32
    # Wide enough that |a| near 2000 saturates the int8 clamp on both signs.
    scale = torch.rand(n, dtype=torch.float32) * 0.2 + 0.01
    zero_point = 3.0
    out_zero_point = 1.0 if mathop == MathOperation.SfpuRequant else 0.0

    if a_is_int:
        a_float = torch.randint(-2000, 2000, (n,), dtype=torch.int32).to(torch.float32)
    else:
        a_float = (torch.rand(n, dtype=torch.float32) - 0.5) * 4000.0

    # Dyadic edges, so they do not depend on the random draw. 0.25 and 0.5 are
    # exact in fp32. Lane 2 is an exact half for requant (4.5 = 3 * 0.5 + zp);
    # 5.5 would round to 6 under both tie rules. Lane 4 is an exact half for quant (2.5 = 5 * 0.5).
    a_float[0], scale[0] = 4000.0, 0.25
    a_float[1], scale[1] = -4000.0, 0.25
    a_float[2], scale[2] = 3.0, 0.5
    a_float[3], scale[3] = -13.0, 0.25
    a_float[4], scale[4] = 5.0, 0.5

    if a_is_int:
        a_vals = a_float.to(torch.int32)
        a_staged = int32_to_smag32(a_vals) if sign_magnitude else a_vals
    else:
        a_staged = fp32_bits_as_int32(a_float)

    if is_dequant:
        golden_active = ((a_float - zero_point) * scale).to(torch.float32)
    else:
        assert not sign_magnitude, f"{mathop.name} runs only in 2's complement"
        exact = a_float.double() * scale.double()  # exact in float64
        if mathop == MathOperation.SfpuQuant:
            rounded = torch.round(exact) + zero_point
        else:
            # requant_init adds zero_point before rounding and out_zero_point after.
            rounded = (
                torch.round((exact + zero_point).float().double()) + out_zero_point
            )
        clamped = torch.clamp(rounded, _QUANT_INT8_MIN, _QUANT_INT8_MAX).to(torch.int32)
        golden_active = clamped.clone()
        assert (clamped == _QUANT_INT8_MIN).any() and (
            clamped == _QUANT_INT8_MAX
        ).any(), f"{mathop.name} stimuli never reach the int8 clamp"
        # Ties round to even: quant 2.5 -> 2 (+3), requant 4.5 -> 4 (+1).
        tie_lane, tie_value = (4, 5) if mathop == MathOperation.SfpuQuant else (2, 5)
        assert (
            clamped[tie_lane] == tie_value
        ), f"{mathop.name} exact half must round to even"

    zp_for_kernel = -zero_point if is_dequant else zero_point
    zp_bits = struct.unpack("<I", struct.pack("<f", zp_for_kernel))[0]
    out_zp_bits = struct.unpack("<I", struct.pack("<f", out_zero_point))[0]
    words = _run_sfpu_binary_word_pairs(
        mathop,
        a_staged.numpy().astype(np.int32),
        fp32_bits_as_int32(scale).numpy(),
        zp_bits,
        output_format,
        sign_magnitude=sign_magnitude,
        out_zero_point_bits=out_zp_bits,
        **run_kwargs,
    )
    if words is None:
        return
    res_tensor = torch.from_numpy(words)
    if is_dequant:
        res_tensor = res_tensor.view(torch.float32)
    assert passed_test(
        golden_active, res_tensor, output_format
    ), f"{mathop.name} sign_magnitude={sign_magnitude} mismatch"


@parametrize(**QUANT_SWEEP)
def test_eltwise_binary_sfpu_quant(mathop, sign_magnitude, **run_kwargs):
    _run_quant(mathop, sign_magnitude, **run_kwargs)


# =============================================================================
# Quant family, 8-bit entry points: the quantization.h wrappers with uint8 / int8 output or int8
# input, on raw Int32 words against an exact emulation. Production runs them without sign-magnitude.
# =============================================================================

_QUANT_BYTE_OPS = [
    MathOperation.SfpuQuantUint8,
    MathOperation.SfpuQuantInt8,
    MathOperation.SfpuRequantUint8,
    MathOperation.SfpuRequantInt8,
    MathOperation.SfpuRequantInt8In,
    MathOperation.SfpuRequantInt8InUint8Out,
    MathOperation.SfpuRequantInt8InInt8Out,
    MathOperation.SfpuDequantInt8,
]
QUANT_BYTE_SWEEP = dict(mathop=_QUANT_BYTE_OPS)

# Operand-0 width and result width of each entry point.
_QUANT_FP32_IN = frozenset({MathOperation.SfpuQuantUint8, MathOperation.SfpuQuantInt8})
_QUANT_INT8_IN = frozenset(
    {
        MathOperation.SfpuRequantInt8In,
        MathOperation.SfpuRequantInt8InUint8Out,
        MathOperation.SfpuRequantInt8InInt8Out,
        MathOperation.SfpuDequantInt8,
    }
)
_QUANT_INT8_OUT = frozenset(
    {
        MathOperation.SfpuQuantInt8,
        MathOperation.SfpuRequantInt8,
        MathOperation.SfpuRequantInt8InInt8Out,
    }
)
_QUANT_UINT8_OUT = frozenset(
    {
        MathOperation.SfpuQuantUint8,
        MathOperation.SfpuRequantUint8,
        MathOperation.SfpuRequantInt8InUint8Out,
    }
)
_QUANT_FP32_OUT = frozenset({MathOperation.SfpuDequantInt8})

_F32_MAX = Fraction(float(np.finfo(np.float32).max))


def _f32_bits(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).view(np.int32)


def _bits_f32(words) -> np.ndarray:
    """fp32 values from 32-bit patterns given as int32 or as unsigned Python ints."""
    return (
        (np.asarray(words, dtype=np.int64) & 0xFFFFFFFF)
        .astype(np.uint32)
        .view(np.float32)
    )


def _exact_f32(fr: Fraction):
    """The fp32 equal to *fr*; +-inf past FLT_MAX; None when finite but not representable."""
    if abs(fr) > _F32_MAX:
        return np.float32(np.inf) if fr > 0 else np.float32(-np.inf)
    f = np.float32(float(fr))
    return f if Fraction(float(f)) == fr else None


def _round_half_even(fr: Fraction) -> tuple[int, bool]:
    """(round-half-to-even of *fr*, whether *fr* was an exact tie)."""
    return round(fr), fr.denominator == 2


def _quant_byte_golden(mathop, in0_words, scale_words, zero_point_bits):
    """Bit-exact emulation of one 8-bit quant entry point on raw Int32 words.

    Returns (expected words, defined mask, tie mask). A lane is undefined when the result needs an
    unspecified hardware choice: a non-finite operand or an inexact fp32 multiply-add. Ties are
    returned so the caller asserts the tie rule.
    """
    in0_words = np.asarray(in0_words, dtype=np.int32)
    scales = _bits_f32(scale_words)
    n = in0_words.size
    expected = np.zeros(n, dtype=np.int32)
    defined = np.ones(n, dtype=bool)
    tie = np.zeros(n, dtype=bool)
    zp = float(_bits_f32([zero_point_bits])[0])
    # Quant adds its zero point after rounding. The kernel adds it exactly only when it is an integer.
    if not math.isfinite(zp) or (mathop in _QUANT_FP32_IN and not zp.is_integer()):
        defined[:] = False
        return expected, defined, tie
    zp_fr = Fraction(zp)
    in0_f32 = _bits_f32(in0_words) if mathop in _QUANT_FP32_IN else None
    if mathop in _QUANT_UINT8_OUT:
        lo, hi = 0, _QUANT_UINT8_MAX
    else:
        lo, hi = _QUANT_INT8_MIN, _QUANT_INT8_MAX

    def store(i, q):
        """Saturate q to the output range. Int8 output keeps the 2's complement byte."""
        q = min(max(q, lo), hi)
        expected[i] = q & 0xFF if mathop in _QUANT_INT8_OUT else q

    def saturate(i, v_inf):
        """An infinite value saturates each int path by its sign; the fp32 path keeps it."""
        if mathop in _QUANT_FP32_OUT:
            expected[i] = _f32_bits([v_inf])[0]
        else:
            store(i, hi if v_inf > 0 else lo)

    for i in range(n):
        s = float(scales[i])
        if not math.isfinite(s):
            defined[i] = False
            continue
        s_fr = Fraction(s)
        if mathop in _QUANT_FP32_IN:
            a = float(in0_f32[i])
            if not math.isfinite(a):
                if math.isnan(a) or s == 0.0:
                    defined[i] = False  # NaN in, or inf * 0
                else:
                    saturate(i, a * s)
                continue
            # One SFPMAD rounds the exact A * B to nearest even. The zero point is added after.
            r, tie[i] = _round_half_even(Fraction(a) * s_fr)
            store(i, r + int(zp))
            continue
        elif mathop in _QUANT_INT8_IN:
            # The byte as the UInt8 unpacker delivers it, after the kernel's `^ 0x80` unbias.
            a_fr = Fraction((int(in0_words[i]) & 0xFF) ^ _QUANT_INT8_BIAS)
        else:
            a_fr = Fraction(int(in0_words[i]))
            if a_fr == -(2**31):
                # No sign-magnitude encoding: the input SFPCAST + SFPSETSGN turns it into -0.
                defined[i] = False
                continue

        if mathop in _QUANT_FP32_OUT:
            # dequant: (A + LREG2) * B, LREG2 holding the bits the caller passed.
            summ = _exact_f32(a_fr + zp_fr)
            if summ is None or (np.isinf(summ) and s == 0.0):
                defined[i] = False
                continue
            if np.isinf(summ):
                saturate(i, float(summ) * (1.0 if s > 0 else -1.0))
                continue
            prod = _exact_f32(Fraction(float(summ)) * s_fr)
            if prod is None:
                defined[i] = False
                continue
            expected[i] = _f32_bits([prod])[0]
            continue

        # Requant: SFPMAD gives v = A * B + zp in fp32, and v is rounded to nearest even.
        # The output zero point is 0 here.
        v = _exact_f32(a_fr * s_fr + zp_fr)
        if v is None:
            defined[i] = False
            continue
        if np.isinf(v):
            saturate(i, float(v))
            continue
        r, tie[i] = _round_half_even(Fraction(float(v)))
        store(i, r)
    return expected, defined, tie


# Power-of-two scales and odd-sixteenth (fp32) or 1/16-offset zero-point (integer) operands keep
# every multiply-add exact in fp32 and never land on a .5 tie.
_QUANT_BYTE_SCALES = np.array([0.125, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float32)


def _quant_byte_sweep_stimuli(mathop, n, generator):
    """(in0 words, scale words, zero-point bits) reaching the saturation sides."""
    scales = generator.choice(_QUANT_BYTE_SCALES, size=n).astype(np.float32)
    if mathop in _QUANT_FP32_IN:
        # Odd sixteenths in [-512, 512): every output saturates on both sides.
        k = generator.integers(-4096, 4096, size=n)
        in0 = ((2 * k + 1) / 16.0).astype(np.float32)
        in0_words = _f32_bits(in0)
        zp = 5.0
    elif mathop in _QUANT_INT8_IN:
        # Every byte value; the unbiased byte is in [0, 255], so a negative zero-point reaches the low side.
        in0_words = generator.integers(0, 256, size=n).astype(np.int32)
        zp = -300.0625
        if mathop in _QUANT_FP32_OUT:
            zp = -128.0625  # dequant: the bits of -zero_point
    else:
        # Int32 two's complement in [-2048, 2048): exact in fp32, saturates for scale >= 1/8.
        in0_words = generator.integers(-2048, 2048, size=n).astype(np.int32)
        zp = 5.0625
    return in0_words, _f32_bits(scales), int(np.uint32(_f32_bits([zp])[0]))


# Special lanes, against zero-point 0: the edges each kernel's clamp / saturation /
# conversion path is built around.
_QUANT_BYTE_F32_SPECIALS = [
    0.0, -0.0, float("inf"), float("-inf"),
    1.0e-45, -1.0e-45,  # smallest denormal
    1.17549435e-38, -1.17549435e-38,  # FLT_MIN
    3.4028235e38, -3.4028235e38,  # FLT_MAX
    1.0e6, -1.0e6, 300.0, -300.0, 256.0, 255.5, 255.0, 254.5,
    129.0, 128.5, 128.0, 127.5, 127.25, 127.0, 126.75, 126.5,
    -126.5, -126.75, -127.0, -127.25, -127.5, -127.75,
    -128.0, -128.25, -128.5, -128.75, -129.0, -200.0, 200.0,
    0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 1.0, -1.0,
]  # fmt: skip
_QUANT_BYTE_F32_SPECIAL_WORDS = [
    0x7FC00000, 0xFFC00000,  # canonical quiet NaN, both signs
    0x7F800001, 0xFF800001,  # signalling NaN payloads, both signs
    0x7FFFFFFF, 0xFFFFFFFF,  # all-ones payload NaN, both signs
]  # fmt: skip
_QUANT_BYTE_INT32_SPECIALS = [
    0, 1, -1, 127, 128, -127, -128, -129, 255, 256, -255, -256, 1000, -1000,
    2**23, -(2**23), 2**24, -(2**24), 2**31 - 1, -(2**31), -(2**31) + 1,
]  # fmt: skip
_QUANT_BYTE_INT8_SPECIALS = [0x00, 0x01, 0x7F, 0x80, 0x81, 0xFF, 0xFE, 0x40, 0xC0]


_QUANT_BYTE_PAIRS = 8  # sweep size, in (in0, scale) tile pairs


def _quant_byte_special_stimuli(mathop):
    """(in0 words, scale words, number of real lanes); the rest of the tile is padding."""
    if mathop in _QUANT_FP32_IN:
        words = list(_f32_bits(_QUANT_BYTE_F32_SPECIALS)) + [
            int(np.int32(np.uint32(w))) for w in _QUANT_BYTE_F32_SPECIAL_WORDS
        ]
        scales = [1.0, 0.5, 2.0]
    elif mathop in _QUANT_INT8_IN:
        words, scales = _QUANT_BYTE_INT8_SPECIALS, [1.0]
    else:
        words, scales = _QUANT_BYTE_INT32_SPECIALS, [1.0]
    words = np.array(words, dtype=np.int32)
    in0 = np.concatenate([words for _ in scales])
    sc = np.concatenate([np.full(words.size, s, dtype=np.float32) for s in scales])
    pad = (-in0.size) % _ELEMENTS_PER_TILE
    in0 = np.concatenate([in0, np.zeros(pad, dtype=np.int32)])
    sc = np.concatenate([sc, np.ones(pad, dtype=np.float32)])
    return in0, _f32_bits(sc), in0.size - pad


def _hex_words(words) -> str:
    return ", ".join(f"0x{int(np.uint32(np.int32(w))):08x}" for w in words)


def _assert_quant_byte_lanes(
    mathop, in0_words, scale_words, result, expected, defined, tie, label, n_real=None
):
    """Assert the defined lanes, assert one tie rule for the variant, log the rest."""
    n_real = result.size if n_real is None else n_real
    live = np.zeros(result.size, dtype=bool)
    live[:n_real] = True

    def lanes(mask, limit=16):
        idx = np.flatnonzero(mask)[:limit]
        return "\n".join(
            f"  lane {i}: in0={_hex_words([in0_words[i]])} "
            f"scale={float(_bits_f32([scale_words[i]])[0]):g} "
            f"got={_hex_words([result[i]])} expected={_hex_words([expected[i]])}"
            for i in idx
        )

    # Quant and requant round ties to nearest even.
    ties = tie & live
    if ties.any():
        assert np.array_equal(
            result[ties], expected[ties]
        ), f"{mathop.name} {label}: ties do not round to even\n" + lanes(
            ties & (result != expected)
        )
    undefined = ~defined & live
    if undefined.any():
        print(
            f"{mathop.name} {label}: implementation-defined lanes ->\n"
            + lanes(undefined, limit=64)
        )
    check = defined & ~tie & live
    mismatch = check & (result != expected)
    assert not mismatch.any(), (
        f"{mathop.name} {label}: {int(mismatch.sum())} of {int(check.sum())} defined lanes "
        "differ\n" + lanes(mismatch)
    )


def _run_quant_byte(mathop, in0_words, scale_words, zero_point_bits, **run_kwargs):
    """Run one 8-bit quant entry point on (in0, scale) tile pairs; returns the result words."""
    output_format = (
        DataFormat.Float32 if mathop in _QUANT_FP32_OUT else DataFormat.Int32
    )
    return _run_sfpu_binary_word_pairs(
        mathop, in0_words, scale_words, zero_point_bits, output_format, **run_kwargs
    )


# A lone axis goes through plain pytest.mark.parametrize: the harness @parametrize hands it over as a
# 1-tuple that --op does not see. The perf twin adds its own axes and uses QUANT_BYTE_SWEEP.
@pytest.mark.parametrize("mathop", _QUANT_BYTE_OPS)
def test_eltwise_binary_sfpu_quant_byte(mathop, **run_kwargs):
    """Sweep: eight pairs of exact, tie-free stimuli that reach the saturation sides."""
    generator = np.random.default_rng(0)
    if run_kwargs.get("is_perf"):
        # One pair, like the quant rows above; the instruction stream is data-independent.
        in0, sc, zp = _quant_byte_sweep_stimuli(mathop, _ELEMENTS_PER_TILE, generator)
        _run_quant_byte(mathop, in0, sc, zp, **run_kwargs)
        return

    in0, sc, zp = _quant_byte_sweep_stimuli(
        mathop, _QUANT_BYTE_PAIRS * _ELEMENTS_PER_TILE, generator
    )
    expected, defined, tie = _quant_byte_golden(mathop, in0, sc, zp)
    assert defined.all() and not tie.any(), "sweep stimuli must be exact and tie-free"
    if mathop in _QUANT_INT8_OUT:
        ends = {_QUANT_INT8_BIAS, _QUANT_INT8_MAX}
    elif mathop in _QUANT_UINT8_OUT:
        ends = {0, _QUANT_UINT8_MAX}
    elif mathop in _QUANT_FP32_OUT:
        ends = set()
    else:
        ends = {_QUANT_INT8_MIN, _QUANT_INT8_MAX}
    assert ends <= set(expected.tolist()), f"{mathop.name} stimuli never saturate"
    result = _run_quant_byte(mathop, in0, sc, zp)
    _assert_quant_byte_lanes(mathop, in0, sc, result, expected, defined, tie, "sweep")


@pytest.mark.parametrize("mathop", _QUANT_BYTE_OPS)
def test_eltwise_binary_sfpu_quant_byte_special(mathop):
    """Special lanes against zero-point 0: +-0, +-inf, NaN payloads, denormals, FLT_MIN/MAX,
    the -128 / 127 / 255 edges and exact .5 ties. A test of its own so --speed-of-light compiles its zero-point.
    """
    zp = 0
    in0, sc, n_real = _quant_byte_special_stimuli(mathop)
    expected, defined, tie = _quant_byte_golden(mathop, in0, sc, zero_point_bits=zp)
    result = _run_quant_byte(mathop, in0, sc, zero_point_bits=zp)
    _assert_quant_byte_lanes(
        mathop, in0, sc, result, expected, defined, tie, "special lanes", n_real
    )
    if (
        TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
        and mathop == MathOperation.SfpuQuantInt8
    ):
        # Pinned on Blackhole: every NaN payload and sign reaches the clamp sign-clear, so it packs to 127.
        nan_lanes = np.isnan(_bits_f32(in0))
        nan_lanes[n_real:] = False
        assert nan_lanes.any()
        assert (result[nan_lanes] == _QUANT_INT8_MAX).all(), (
            "Blackhole QUANT_INT8 NaN lanes must keep the baseline result 127\n"
            + "\n".join(
                f"  lane {i}: in0={_hex_words([in0[i]])} got={_hex_words([result[i]])}"
                for i in np.flatnonzero(nan_lanes & (result != _QUANT_INT8_MAX))[:16]
            )
        )


# =============================================================================
# _float_to_int32_positive_, the float -> int32 step of the pow kernels, on raw fp32 words.
# =============================================================================

_FP32_EXP_BIAS = 127
_FP32_MANTISSA_BITS = 23
_FP32_EXP_MASK = 0xFF  # also the inf / NaN exponent code
_FP32_MANTISSA_MASK = (1 << _FP32_MANTISSA_BITS) - 1
_FP32_IMPLICIT_ONE = 1 << _FP32_MANTISSA_BITS
_INT32_MAX = 2**31 - 1
_INT32_SATURATE_EXP = 31  # the helper saturates from 2**31 up
# Largest in-range left shift of the mantissa: an exponent of 30 is 2**30 <= x < 2**31.
_F2I_MAX_LEFT_SHIFT = _INT32_SATURATE_EXP - 1 - _FP32_MANTISSA_BITS


def _float_to_int32_positive_golden(words: np.ndarray) -> np.ndarray:
    """0 below 1.0, INT32_MAX from 2**31 (incl. inf / NaN), the truncated value between."""
    wide = words.astype(np.int64)
    exp = ((wide >> _FP32_MANTISSA_BITS) & _FP32_EXP_MASK) - _FP32_EXP_BIAS
    man = (wide & _FP32_MANTISSA_MASK) | _FP32_IMPLICIT_ONE
    shift = exp - _FP32_MANTISSA_BITS
    in_range = np.where(
        shift >= 0,
        man << np.clip(shift, 0, _F2I_MAX_LEFT_SHIFT),
        man >> np.clip(-shift, 0, _FP32_MANTISSA_BITS),
    )
    saturated = np.where(exp >= _INT32_SATURATE_EXP, _INT32_MAX, in_range)
    return np.where(exp < 0, 0, saturated).astype(np.int32)


@pytest.mark.parametrize("mathop", [MathOperation.SfpuFloatToInt32Positive])
def test_eltwise_binary_sfpu_float_to_int32_positive(mathop):
    """Every biased exponent (sign clear) with eight mantissas, bit-exact."""
    generator = np.random.default_rng(0)
    mantissas = np.concatenate(
        [
            [0, 1, 1 << (_FP32_MANTISSA_BITS - 1), _FP32_MANTISSA_MASK],
            generator.integers(0, _FP32_IMPLICIT_ONE, size=4),
        ]
    )
    biased_exps = np.arange(_FP32_EXP_MASK + 1)
    words = (biased_exps[:, None] << _FP32_MANTISSA_BITS) | mantissas[None, :]
    words = words.reshape(-1)
    words = words.astype(np.int32)
    expected = _float_to_int32_positive_golden(words)
    result = _run_sfpu_binary_word_pairs(
        mathop, words, np.zeros_like(words), 0, DataFormat.Int32
    )
    mismatch = np.flatnonzero(result != expected)
    assert (
        mismatch.size == 0
    ), f"{mismatch.size} of {words.size} lanes differ\n" + "\n".join(
        f"  in={_hex_words([words[i]])} got={_hex_words([result[i]])} "
        f"expected={_hex_words([expected[i]])}"
        for i in mismatch[:16]
    )


# =============================================================================
# Integer ops
# =============================================================================


INT_SWEEP = dict(
    formats=input_output_formats(
        [
            DataFormat.Int32,
        ]
    ),
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwRightShift,
        MathOperation.SfpuElwLeftShift,
        MathOperation.SfpuElwLogicalRightShift,
        MathOperation.SfpuElwLt,
        MathOperation.SfpuElwGt,
        MathOperation.SfpuElwLe,
        MathOperation.SfpuElwGe,
        # The ops the Quasar int sweep also runs. MulInt32, Gcd and Lcm take their operand range
        # from _INT_BINARY_STIMULI (and leave INT_UNIFORM_SWEEP); CopyDest uses the format default.
        MathOperation.SfpuMulInt32,
        MathOperation.SfpuGcd,
        MathOperation.SfpuLcm,
        MathOperation.SfpuCopyDest,
    ],
    dest_acc=[DestAccumulation.Yes],
)


GEGLU_TANH_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.SfpuGegluTanh],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


@skip_for_quasar
@skip_for_wormhole
@parametrize(**GEGLU_TANH_SWEEP)
def test_eltwise_binary_sfpu_geglu_tanh(formats, dest_acc, mathop, **run_kwargs):
    # geglu_tanh(gate, up) with gate = tile0 and up = tile1; Blackhole has the only kernel.
    # Both signs, past each clamp and below where the logistic factor underflows.
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-13.0, high=16.0),
        spec_B=StimuliSpec(distribution=DistributionKind.UNIFORM, low=-16.0, high=16.0),
        **run_kwargs,
    )


@parametrize(**INT_SWEEP)
def test_eltwise_binary_sfpu_int(
    formats,
    dest_acc,
    mathop,
    **run_kwargs,
):
    # The random half of the Int32 coverage. Ops without a _INT_BINARY_STIMULI range use the
    # positive-only tie-free integer default, which cannot tell SfpuElwLe from SfpuElwLt;
    # the two tests below cover the rest.
    _skip_sfpu_lcm_dest_acc_bh(mathop, dest_acc)
    if mathop in _INT_BINARY_STIMULI:
        low, high = _INT_BINARY_STIMULI[mathop]
        run_kwargs["spec_A"] = StimuliSpec(
            distribution=DistributionKind.UNIFORM, low=low, high=high
        )
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        **run_kwargs,
    )


# The four ordered Int32 comparisons. Same MathOperation members as the float comparison
# sweep, routed to the integer kernel. test_sfpu_domains asserts this list stays these four.
_INT_COMPARISON_OPS = [
    MathOperation.SfpuElwLt,
    MathOperation.SfpuElwGt,
    MathOperation.SfpuElwLe,
    MathOperation.SfpuElwGe,
]


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=_INT_COMPARISON_OPS,
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_comparison_ties(formats, dest_acc, mathop):
    """The exact-equality input, which the random Int32 sweep never produces.

    `a == b` is the only input on which lt/gt disagree with le/ge, so without it a comparator
    with its tie inverted passes the whole integer sweep. Reuses the float sweep's three-way
    builder, whose +/-1 gaps are exact on an integer axis.
    """
    spec_A, spec_B = _comparison_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B)


def _int_comparison_negative_spec():
    """Paired Int32 stimuli that straddle zero, including a tie at zero.

    Operands of opposite sign are the case the kernel's sign fold exists for, and the random
    draw never produces one. Values stay small so `a - b` cannot overflow, which
    test_eltwise_binary_sfpu_int_extremes drives separately. twos_complement=True is required:
    a sign-magnitude L1 encoding cannot round-trip a negative through Dst.
    """

    def a_face(size, dtype, generator):
        positions = torch.arange(size, dtype=torch.float32)
        # -4..3, so both signs and zero appear.
        return ((positions % 8) - 4.0).to(dtype)

    def b_face(size, dtype, generator):
        positions = torch.arange(size, dtype=torch.float32)
        # Mirror of a_face: pairs run (-4, 4), (-3, 3), ... including (0, 0) as an exact tie
        # at zero, where a sign-magnitude comparator is most likely to disagree.
        return (4.0 - (positions % 8)).to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=_INT_COMPARISON_OPS,
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_comparison_across_zero(formats, dest_acc, mathop):
    """Negative and mixed-sign Int32 operands, which the positive-only default never reaches.

    Without these a comparator that mishandled operand sign entirely would pass every other
    Int32 test in this file.
    """
    spec_A, spec_B = _int_comparison_negative_spec()
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=spec_A,
        spec_B=spec_B,
        twos_complement=True,
    )


def _int_arith_negative_spec():
    """Paired Int32 stimuli where both operands independently take either sign.

    The Int32 add/sub kernels convert each operand out of sign-magnitude before the integer
    add and the result back into it, so three sign folds run per element. The positive-only
    default never sets an operand's sign bit, which leaves the two input-side folds unreached
    by every other Int32 test here -- only the output-side one is exercised, and then only
    because `a - b` on non-negative operands still goes negative.

    The two operands vary at different rates so the face walks the full 8x8 product of
    operand values rather than a single diagonal. A mirrored pair would collapse `a + b` to a
    constant zero and test nothing. Values stay small so neither sum nor difference can
    overflow; test_eltwise_binary_sfpu_int_extremes drives the range ends separately.
    """

    def a_face(size, dtype, generator):
        positions = torch.arange(size, dtype=torch.float32)
        # -4..3, cycling every 8 elements.
        return ((positions % 8) - 4.0).to(dtype)

    def b_face(size, dtype, generator):
        positions = torch.arange(size, dtype=torch.float32)
        # -4..3, cycling every 64, so each a value meets every b value, including (0, 0).
        return (((positions // 8) % 8) - 4.0).to(dtype)

    return _face_spec(a_face), _face_spec(b_face)


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuElwadd, MathOperation.SfpuElwsub],
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_arith_across_zero(formats, dest_acc, mathop):
    """Negative and mixed-sign operands for the Int32 add/sub kernels.

    Covers the input-side sign folds in _add_int_ / _sub_int_, which no other Int32 test in
    this file reaches.

    Unlike test_eltwise_binary_sfpu_int_comparison_across_zero above, this one keeps the
    sign-magnitude default rather than passing twos_complement=True. These kernels are
    sign-magnitude end to end -- operands in, result out -- so two's-complement stimuli are
    read back with the sign bit as a magnitude bit and every negative lane diverges. The
    comparison ops can take either encoding on the way out only because they emit 0 or 1.
    """
    spec_A, spec_B = _int_arith_negative_spec()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B)


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuElwadd, MathOperation.SfpuElwsub],
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_arith_wide_signed(formats, dest_acc, mathop):
    """Large-magnitude operands of both signs for the Int32 add/sub kernels.

    across_zero above walks every combination of operand sign but only at magnitude <= 4, and
    the positive-only default reaches wide magnitudes but never sets an operand's sign bit.
    Between them a sign fold that only misbehaves on a wide bit pattern -- the shape a cast
    defect usually takes -- goes unseen.

    Bounds are +-2**29 so neither the sum nor the difference can leave the +-(2**31 - 1) that
    sign-magnitude Dst represents. A and B draw distinct values because the paired face walk
    advances one shared RNG stream across faces, not because of the per-spec seed, which
    generate_face ignores whenever an external generator is supplied.
    """
    bound = float(2**29)
    spec_A = StimuliSpec(
        distribution=DistributionKind.UNIFORM, low=-bound, high=bound, seed=0
    )
    spec_B = StimuliSpec(
        distribution=DistributionKind.UNIFORM, low=-bound, high=bound, seed=1
    )
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B)


BITWISE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[
        MathOperation.SfpuBitwiseAnd,
        MathOperation.SfpuBitwiseOr,
        MathOperation.SfpuBitwiseXor,
    ],
    dest_acc=[DestAccumulation.Yes],
)


@parametrize(**BITWISE_SWEEP)
def test_eltwise_binary_sfpu_bitwise(formats, dest_acc, mathop, **run_kwargs):
    # int32 bitwise AND/OR/XOR: exact on the full default int range.
    sfpu_binary(formats, dest_acc, mathop, **run_kwargs)


# Ops whose kernel interprets DST as unsigned; run them under UInt32 (the rest are Int32).
_UINT32_BINARY_OPS = {
    MathOperation.SfpuMaxUint32,
    MathOperation.SfpuMinUint32,
    MathOperation.SfpuRemainderUint32,
}

# int/uint binary ops sharing the same driver: dest_acc=Yes, single-format, and a per-op
# uniform positive stimuli range. Ranges keep operands (and results) non-negative and small
# enough to round-trip the sign-magnitude Dst packer plus any int->fp32 reciprocal the
# kernel uses. mathop -> (low, high).
_INT_BINARY_STIMULI = {
    # trunc/floor division < 2**24: exact int->fp32 reciprocal, trunc == floor, and the
    # sign-magnitude pack path can't round-trip the negatives these kernels would emit.
    MathOperation.SfpuDivInt32: (1.0, 8_000_000.0),
    MathOperation.SfpuDivInt32Floor: (1.0, 8_000_000.0),
    # binary-GCD on raw int32 bits (exact): strictly positive within the 31-bit budget.
    MathOperation.SfpuGcd: (1.0, 100_000.0),
    # lcm abs()es both operands and assumes |a|, |b| < 2**15.
    MathOperation.SfpuLcm: (1.0, 20_000.0),
    # int32 multiply low-32: operands < ~46340 so the product stays < 2**31 (non-negative).
    MathOperation.SfpuMulInt32: (1.0, 40_000.0),
    # int32/uint32 max/min via SFPSWAP: non-negative so signed/unsigned agree and round-trip.
    MathOperation.SfpuMaxInt32: (0.0, 1_000_000.0),
    MathOperation.SfpuMinInt32: (0.0, 1_000_000.0),
    MathOperation.SfpuMaxUint32: (0.0, 1_000_000.0),
    MathOperation.SfpuMinUint32: (0.0, 1_000_000.0),
    # remainder/fmod: non-negative operands, divisor >= 1 so every convention agrees;
    # kept < 2**24 for the exact int->fp32 reciprocal the quotient uses.
    MathOperation.SfpuRemainderInt32: (1.0, 10_000.0),
    MathOperation.SfpuFmodInt32: (1.0, 10_000.0),
    MathOperation.SfpuRemainderUint32: (1.0, 10_000.0),
}


# Ops already in INT_SWEEP run there, so the two sweeps never repeat a perf row key.
INT_UNIFORM_SWEEP = dict(
    mathop=[m for m in _INT_BINARY_STIMULI if m not in INT_SWEEP["mathop"]],
    dest_acc=[DestAccumulation.Yes],
)


@parametrize(**INT_UNIFORM_SWEEP)
def test_eltwise_binary_sfpu_int_uniform(mathop, dest_acc, **run_kwargs):
    _skip_sfpu_lcm_dest_acc_bh(mathop, dest_acc)
    int_format = DataFormat.UInt32 if mathop in _UINT32_BINARY_OPS else DataFormat.Int32
    formats = InputOutputFormat(int_format, int_format)
    low, high = _INT_BINARY_STIMULI[mathop]
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        spec_A=StimuliSpec(distribution=DistributionKind.UNIFORM, low=low, high=high),
        **run_kwargs,
    )


_MUL_INT32_EDGE_VALUES = [
    0,
    1,
    -1,
    2047,
    2048,
    -2048,
    2**22 - 1,
    2**22,
    2**22 + 1,
    -(2**22),
    2**31 - 1,
    -(2**31),
    -(2**31) + 1,
    0x55555555,
    -0x55555555,
    46341,
    -46341,
    0x7FF007FF,
    -0x0F0F0F0F,
]


def test_eltwise_binary_sfpu_mul_int32_full_range():
    """Bit-exact Int32 multiply mod 2**32 on chunk-boundary edge pairs and random full-range pairs."""
    edges = [(a, b) for a in _MUL_INT32_EDGE_VALUES for b in _MUL_INT32_EDGE_VALUES]
    gen = np.random.default_rng(0x3238)
    n = 2 * _ELEMENTS_PER_TILE
    rand = gen.integers(-(2**31), 2**31, size=(n - len(edges), 2), dtype=np.int64)
    pairs = np.concatenate([np.array(edges, dtype=np.int64), rand])
    in0 = pairs[:, 0].astype(np.int32)
    in1 = pairs[:, 1].astype(np.int32)
    got = _run_sfpu_binary_word_pairs(
        MathOperation.SfpuMulInt32, in0, in1, 0, DataFormat.Int32
    )
    want = ((pairs[:, 0] * pairs[:, 1]) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, f"{bad.size}/{n} lanes differ, first: " + ", ".join(
        f"{in0[i]}*{in1[i]}: got {got[i]} want {want[i]}" for i in bad[:8]
    )


_DIV_INT32_SIGNED_DIVIDENDS = [
    *integer_specials(DataFormat.Int32),
    -7,
    7,
    -100,
    100,
    -(2**24 + 1),
    2**24 + 1,
    -0x55555555,
    0x55555555,
]
_DIV_INT32_SIGNED_DIVISORS = [
    v for v in integer_specials(DataFormat.Int32) if v != 0
] + [-2, 2, -3, 3, -7, 7, -(2**16 + 1), 2**16 + 1]
_DIV_INT32_BOUNDARY_DIVISORS = [-3, 3, -7, 7, -12345, 12345, -(2**16 + 1), 2**16 + 1]
_DIV_INT32_BOUNDARY_QUOTIENTS = [-1000, -1, 1, 1000]


def _build_div_int32_signed_src():
    """Two-tile Int32 signed (dividend, divisor) pairs, including mixed signs the positive sweep misses.

    Also places q*b-1, q*b, and q*b+1 so floor and trunc disagree on one side of each exact quotient.
    """
    pairs = list(
        itertools.product(_DIV_INT32_SIGNED_DIVIDENDS, _DIV_INT32_SIGNED_DIVISORS)
    )
    pairs += [
        (q * b + off, b)
        for b in _DIV_INT32_BOUNDARY_DIVISORS
        for q in _DIV_INT32_BOUNDARY_QUOTIENTS
        for off in (-1, 0, 1)
    ]
    return _build_paired_tile_override(pairs, torch.int32)


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuDivInt32, MathOperation.SfpuDivInt32Floor],
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_div_int32_signed(formats, dest_acc, mathop):
    # twos_complement=True for the same reason as test_eltwise_binary_sfpu_int_extremes: the
    # kernel reads two's-complement Dst, and sign-magnitude stimuli cannot carry INT32_MIN.
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=_build_div_int32_signed_src(),
        twos_complement=True,
    )


RSUB_INT32_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuRsubInt32],
    dest_acc=[DestAccumulation.Yes],
)


@parametrize(**RSUB_INT32_SWEEP)
def test_eltwise_binary_sfpu_rsub_int32(formats, dest_acc, mathop, **run_kwargs):
    sfpu_binary(formats, dest_acc, mathop, twos_complement=True, **run_kwargs)


EQ_NE_INT_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuEqInt, MathOperation.SfpuNeInt],
    dest_acc=[DestAccumulation.Yes],
)


@parametrize(**EQ_NE_INT_SWEEP)
def test_eltwise_binary_sfpu_eq_ne_int(formats, dest_acc, mathop, **run_kwargs):
    # int32 eq/ne via calculate_binary_eq_int (exact 0/1 over the raw INT32 dest bits).
    # Reuse the paired eq/ne stimuli so ~50% of positions compare equal — the equal branch
    # a plain random int sweep would essentially never hit.
    spec_A, spec_B = _eq_ne_stimuli_specs()
    sfpu_binary(formats, dest_acc, mathop, spec_A=spec_A, spec_B=spec_B, **run_kwargs)


# Integer shift edge cases: shift amounts outside [0, 31], arithmetic sign extension, and
# negative operands, INT32_MIN included. These tests pack two's complement, which is the encoding
# native Int32 tiles carry in Dst, so the whole int32 range round-trips -- including 0x80000000,
# which sign-magnitude packing would turn into "negative zero".

_INT32_MIN = -(2**31)

_SHIFT_EDGE_OPS = [
    MathOperation.SfpuElwRightShift,
    MathOperation.SfpuElwLeftShift,
    MathOperation.SfpuElwLogicalRightShift,
]

# Representative Int32 values: zero, small magnitudes of both signs, byte / halfword
# boundaries, the sign bit, an alternating bit pattern and the int32 extremes.
_SHIFT_EDGE_VALUES = [
    0,
    1,
    -1,
    2,
    -2,
    7,
    -8,
    255,
    -256,
    0x0000FFFF,
    -0x00010000,
    0x40000000,
    -0x40000000,
    0x55555555,
    -0x55555555,
    0x7FFFFFFF,  # INT32_MAX
    -0x80000000,  # INT32_MIN
]

# Shift amounts now live in sfpu_domains.SHIFT_EDGE_AMOUNTS, because the unary shift sweep
# drives the same list through a compile-time immediate and a second copy would let
# "interesting shift" mean two different things.
_SHIFT_EDGE_AMOUNTS = list(SHIFT_EDGE_AMOUNTS)


def _shift_reference(mathop, value, shift):
    """Bit-exact reference for one (value, shift) pair: shifts outside [0, 31] -> 0, right
    shift arithmetic, logical right shift unsigned, left shift plain. Mirrors BinarySFPUGolden.
    """
    shift = int(shift)
    if shift < 0 or shift >= 32:
        return 0
    v = torch.tensor(int(value), dtype=torch.int32)
    if mathop == MathOperation.SfpuElwRightShift:
        return int(torch.bitwise_right_shift(v, shift))
    if mathop == MathOperation.SfpuElwLeftShift:
        return int(torch.bitwise_left_shift(v, shift))
    if mathop == MathOperation.SfpuElwLogicalRightShift:
        r = (int(value) & 0xFFFFFFFF) >> shift
        return r - 0x100000000 if r >= 0x80000000 else r
    raise ValueError(f"Unsupported shift op: {mathop}")


def _build_shift_edge_case_src(mathop):
    """Build a deterministic [64, 32] Int32 operand: tile 0 holds values, tile 1 holds
    per-element shift amounts (tilize pairs them by index). Walks the full cartesian product of
    interesting (value, shift) pairs, INT32_MIN included."""
    pairs = list(itertools.product(_SHIFT_EDGE_VALUES, _SHIFT_EDGE_AMOUNTS))
    return _build_paired_tile_override(pairs, torch.int32)


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Int32,
        ]
    ),
    mathop=_SHIFT_EDGE_OPS,
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_shift_edge_cases(
    formats,
    dest_acc,
    mathop,
):
    # twos_complement=True is required, not decorative, and for the same reason as in
    # test_eltwise_binary_sfpu_int_extremes: the shift kernels operate on Dst bits directly, so
    # sign-magnitude stimuli would hand them 0x80000001 for -1 and every negative lane would
    # diverge from the two's-complement golden. Native Int32 tiles are 2's complement in Dst
    # (see binary_shift.h), so this is also the encoding the kernels see in production.
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=_build_shift_edge_case_src(mathop),
        twos_complement=True,
    )


@parametrize(**EQ_NE_INT_SWEEP)
def test_eltwise_binary_sfpu_eq_ne_int_edge_cases(formats, dest_acc, mathop):
    # Every pair of the shift edge values plus INT32_MIN + 1, so a ^ b covers zero, the sign
    # bit alone (0 / INT32_MIN, 1 / INT32_MIN + 1, -1 / INT32_MAX) and the int32 extremes.
    values = _SHIFT_EDGE_VALUES + [_INT32_MIN + 1]
    pairs = list(itertools.product(values, repeat=2))
    src = _build_paired_tile_override(pairs, torch.int32)
    res, _ = sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=src,
        input_dimensions=_EXACT_DIMS,
        twos_complement=True,
        check_contract=False,
    )
    a, b = src[:_ELEMENTS_PER_TILE], src[_ELEMENTS_PER_TILE:]
    equal = a == b
    expected = (equal if mathop == MathOperation.SfpuEqInt else ~equal).to(torch.int32)
    got = res[:_ELEMENTS_PER_TILE].to(torch.int32)
    bad = (got != expected).nonzero().flatten().tolist()
    assert not bad, f"{mathop.name}: {len(bad)} lanes differ, first " + ", ".join(
        f"({int(a[i])}, {int(b[i])}) -> {int(got[i])}" for i in bad[:8]
    )


# Deliberate edge values, generalizing _build_shift_edge_case_src above: walk the cartesian
# product of both operands' interesting values into a two-tile override tensor, which tilize
# pairs by index. The product is the point -- a divisor of 0 against a positive, a negative and
# a zero numerator are three different cases. Values come from sfpu_domains.edge_pair_values(),
# so ops enrol by having a registered singularity rather than by being listed here.


# The edge-pair probe is partitioned before it is driven, and the partition is what makes the
# xfails below mean anything: one tensor holding every pole of an op mixes unrelated failure
# classes, so a single xfail covers all of them and a new mismatch stays invisible for as long
# as any known one survives. Classified by what the golden answers rather than by a predicate
# on the operands, since no reading of the operand signs gets the classes right.
_EDGE_CLASS_BOTH_ZERO = "both_zero"
_EDGE_CLASS_NAN = "nan_golden"
_EDGE_CLASS_NEGATIVE_ZERO = "negative_zero_golden"
_EDGE_CLASS_ORDINARY = "ordinary"

# Cat B: a non-finite operand, as opposed to a non-finite answer. Its own class because the
# other four classify by what the golden answers, which would file IEEE propagation and the
# kernel's own composition in the same bucket.
_EDGE_CLASS_SPECIALS_IN = "specials_in"

# Order matters only for the compile-producer pass: whichever class comes first builds the ELF
# all of them share, and the test body guards against an empty representative starving the
# others of a binary.
_EDGE_CLASSES = (
    _EDGE_CLASS_ORDINARY,
    _EDGE_CLASS_BOTH_ZERO,
    _EDGE_CLASS_NAN,
    _EDGE_CLASS_NEGATIVE_ZERO,
    _EDGE_CLASS_SPECIALS_IN,
)


def _classify_edge_pair(mathop, a, b):
    """Which failure class the pair (*a*, *b*) belongs to for *mathop*."""
    # Tested first because it is a property of the input and the other classes are properties
    # of the output, so otherwise every cat-B pair would be filed as nan_golden.
    if not (math.isfinite(a) and math.isfinite(b)):
        return _EDGE_CLASS_SPECIALS_IN
    if a == 0.0 and b == 0.0:
        return _EDGE_CLASS_BOTH_ZERO

    # Instantiated directly rather than through get_golden_generator: this runs at
    # stimulus-build time, which happens in both build phases, and the --compile-producer stub
    # has no `ops` mapping.
    result = float(BinarySFPUGolden().ops[mathop](torch.tensor(a), torch.tensor(b)))
    if math.isnan(result):
        return _EDGE_CLASS_NAN
    if result == 0.0 and math.copysign(1.0, result) < 0.0:
        return _EDGE_CLASS_NEGATIVE_ZERO
    return _EDGE_CLASS_ORDINARY


def _edge_pairs_for_class(mathop, formats, edge_class, dest_acc, specials=False):
    """The operand pairs of *edge_class* for this op and pipeline.

    Extracted so the override builder and the generated-NaN predicate select from the same
    list. *dest_acc* sizes the ULP steps around each pole, since at dest_acc=No a probe stepped
    by an fp32 ULP would land back on the pole it was straddling.
    """
    return [
        pair
        for pair in edge_pair_values(
            mathop,
            formats.input_format,
            formats.output_format,
            specials=specials,
            dest_acc=dest_acc,
        )
        if _classify_edge_pair(mathop, *pair) == edge_class
    ]


# The ops this suite drives on an integer format. This sweep is float, so an integer op that
# gains a singularity belongs in test_eltwise_binary_sfpu_int_extremes or the shift edge tests
# instead. Assembled from the lists that already drive them, so the two cannot disagree.
_INT_DRIVEN_BINARY_OPS = frozenset(
    set(_INT_BINARY_STIMULI)
    | set(_UINT32_BINARY_OPS)
    | set(_SHIFT_EDGE_OPS)
    | {
        MathOperation.SfpuBitwiseAnd,
        MathOperation.SfpuBitwiseOr,
        MathOperation.SfpuBitwiseXor,
        MathOperation.SfpuEqInt,
        MathOperation.SfpuNeInt,
        MathOperation.SfpuRsubInt32,
    }
)

# Derived rather than listed: an op joins this sweep by gaining either a registered
# singularity or a cat-B entry in sfpu_domains. The cat-B half matters for the float ops with
# no pole -- add, sub, mul, max, min and the comparisons are smooth everywhere, so
# ops_with_singularity() alone could never collect them.
_BINARY_EDGE_OPS = sorted(
    (
        (ops_with_singularity() | set(BINARY_SPECIALS_READY_OPS))
        & _CLASSIFIED_STIMULI_OPS
    )
    - _INT_DRIVEN_BINARY_OPS,
    key=lambda op: op.name,
)

assert _BINARY_EDGE_OPS, (
    "no float binary op reaching sfpu_binary() has an entry in "
    "sfpu_domains._OP_SINGULARITIES or in BINARY_SPECIALS_READY_OPS, so "
    "test_eltwise_binary_sfpu_edges would collect nothing"
)


# Driving the poles found nothing left to tolerate on Wormhole. The negative-zero class used
# to carry a non-strict xfail for div, xlogy, fmod and remainder on the grounds that SFPMAD
# flushes a zero result to positive zero; all 16 cells XPASS, and neither arm of
# passed_test can see the sign of a zero: torch.isclose compares them equal, and the ULP
# arm's value-order index ranks both zeros the same. The indeterminate forms
# are asserted too, now that the golden models the packer substituting an infinity for a NaN
# the pipeline was too narrow to hold; what remains of them on Wormhole is that infinity's
# sign, handled per lane by generated_nan_sign_is_asserted() rather than by an xfail.


@pytest.mark.nightly
@parametrize(
    formats=_BF16_FP32_FORMATS,
    mathop=_BINARY_EDGE_OPS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    # runtime(): the class selects which values go in the override tensor and nothing
    # else, so all four share one ELF instead of compiling the same kernel four times.
    edge_class=runtime(list(_EDGE_CLASSES)),
)
def test_eltwise_binary_sfpu_edges(formats, dest_acc, mathop, edge_class):
    """Drive one class of each binary op's registered pole against its counterparts.

    One variant per (op, class) rather than per op: see the comment above _EDGE_CLASSES for
    why a single tensor holding every pole cannot report which behaviour changed.
    """
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    # Cat B. Two independent gates, both must pass: BINARY_SPECIALS_READY_OPS says the golden
    # defines an answer for a non-finite operand, specials_safe() says the pipeline delivers one
    # intact. dest_acc as passed, which is conservative on Blackhole, where it is promoted later.
    specials = mathop in BINARY_SPECIALS_READY_OPS and specials_safe(
        formats.input_format, formats.output_format, dest_acc
    )

    pairs = _edge_pairs_for_class(
        mathop, formats, edge_class, dest_acc, specials=specials
    )

    if not pairs and TestConfig.BUILD_MODE == BuildMode.PRODUCE:
        # The compile-producer pass must not skip on a runtime-only axis: one item per compile
        # key builds the ELF all classes share, and skipping it leaves the others running against
        # a binary that was never built. The ELF does not depend on which values go in the
        # tensor, so the unfiltered list compiles the right kernel; the consumer still skips.
        pairs = edge_pair_values(
            mathop,
            formats.input_format,
            formats.output_format,
            specials=specials,
            dest_acc=dest_acc,
        )

    if not pairs:
        pytest.skip(
            reason=f"{mathop.name} has no {edge_class} pair among its registered "
            "per-operand edges"
            + ("" if specials else " (cat B is off for this op or this pipeline)")
        )

    # Where the golden's answer is a NaN the op invented, a narrowing pipeline turns its sign
    # into the observable result and Wormhole leaves that sign unspecified, so assert the
    # magnitude there rather than withdrawing the variant. This decides pipeline and arch only;
    # which lanes carry an invented NaN is the golden's own mask, applied by sfpu_binary().
    unspecified_sign = generated_nan_sign_is_asserted(
        formats.input_format,
        formats.output_format,
        dest_acc,
        on_wormhole=TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE,
    )

    dtype = torch.int32 if formats.input_format.is_integer() else torch.float32
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=_build_paired_tile_override(pairs, dtype),
        unspecified_nonfinite_sign=unspecified_sign,
    )


# Integer extremes (cat C). Delivered as a raw override rather than a StimuliSpec, because a
# spec asking for INT32_MIN is silently clamped to INT32_MIN + 1 -- the worst failure mode for
# an edge test. Scope is deliberately narrow: most int binary kernels document a sub-range they
# are valid on (see _INT_BINARY_STIMULI), so feeding them the extremes would produce documented
# limitations rather than findings. The bitwise ops and the exact comparisons document no such
# range, so they are what cat C can honestly cover. INT32_MIN itself is excluded because
# sign-magnitude Dst cannot round-trip it; it has its own xfail below.
_INT_EXTREME_OPS = [
    MathOperation.SfpuBitwiseAnd,
    MathOperation.SfpuBitwiseOr,
    MathOperation.SfpuBitwiseXor,
    MathOperation.SfpuEqInt,
    MathOperation.SfpuNeInt,
    *_INT_COMPARISON_OPS,
]


def _build_int_extremes_src():
    """Two-tile Int32 override walking the product of the int32 extremes, minus INT32_MIN."""
    vals = [v for v in integer_specials(DataFormat.Int32) if v != _INT32_MIN]
    pairs = [(a, b) for a in vals for b in vals]
    return _build_paired_tile_override(pairs, torch.int32)


@pytest.mark.nightly
@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=_INT_EXTREME_OPS,
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_extremes(formats, dest_acc, mathop):
    # twos_complement=True is required, not decorative: without it the buffer is packed
    # sign-magnitude and the bitwise kernels operate on the wrong bits for negative operands.
    # test_eltwise_binary_sfpu_bitwise cannot catch that -- its stimuli are positive-only.
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=_build_int_extremes_src(),
        twos_complement=True,
    )


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Int32,
        ]
    ),
    mathop=_SHIFT_EDGE_OPS,
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_int_shift_int32_min(
    formats,
    dest_acc,
    mathop,
):
    # Every value lane is INT32_MIN shifted by 0, so the golden expects INT32_MIN back. Worth its
    # own test because 0x80000000 is the one value whose round-trip depends entirely on the Dst
    # encoding: two's complement carries it, sign-magnitude reads it as "negative zero".
    num_elements = 32 * 32
    value_grid = [_INT32_MIN] * num_elements
    shift_grid = [0] * num_elements
    src = torch.tensor(value_grid + shift_grid, dtype=torch.int32)
    sfpu_binary(
        formats,
        dest_acc,
        mathop,
        src_A_override=src,
        twos_complement=True,
    )


# =============================================================================
# add_top_row
#
# Own inline driver: uses sources/sfpu_binary_test.cpp with a single [64, 32]
# tile pair, disabled format inference, and a golden reshaped to the top-row
# layout — different enough from sfpu_binary() to keep separate.
# =============================================================================

ADD_TOP_ROW_SWEEP = dict(
    formats=input_output_formats(
        [
            DataFormat.Float32,
            DataFormat.Int32,
            DataFormat.UInt32,
        ],
        same=True,
    ),
    mathop=[MathOperation.SfpuAddTopRow],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


def _run_sfpu_add_top_row(
    formats,
    dest_acc,
    mathop,
    *,
    src_A_override=None,
    twos_complement=False,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    iterations=32,
    approx_mode=ApproximationMode.No,
):
    input_dimensions = [64, 32]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    # The kernel only consumes buffer_A (tile 0 = operand 0, tile 1 = operand 1); the
    # override must be exactly the one [64, 32] tile pair the driver runs.
    if src_A_override is not None:
        src_A = _override_src_A(src_A, src_A_override, repeat=False)

    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_tensor = generate_golden(
        mathop,
        src_A,
        0,
        1,
        0,
        1,
        input_dimensions,
        formats.output_format,
    )

    golden_tensor = (
        golden_tensor.view([32, 32])
        if golden_tensor.shape == torch.Size([1024])
        else golden_tensor.view(input_dimensions)
    )

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half, dest_acc, formats, input_dimensions, TILE_DIMENSIONS
    )

    run_types = _resolve_perf_args(is_perf, perf_report, run_types)

    test_config_kwargs = {
        "test_name": "sources/sfpu_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            ITERATIONS(iterations),
            BROADCAST_TYPE(LlkBroadcastType.None_),
            SFPU_BCAST_DIM(LlkBroadcastType.None_),
            # Unread by sfpu_binary_test.cpp. Present so the report columns match the bcast kernel.
            SFPU_BCAST_NORMALIZE(),
            SFPU_DST_ROUNDING_MODE(),
            SIGN_MAGNITUDE_FORMAT(False),
            VECTOR_MODE(),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_FACES(),
            ZERO_POINT(0),
            OUT_ZERO_POINT(0),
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
        "unpack_to_dest": formats.input_format.is_32_bit(),
        "disable_format_inference": True,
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

    torch_format = format_dict[formats.output_format]
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format).view(input_dimensions)

    assert len(res_tensor) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    # Without this a row for SfpuAddTopRow would be inert.
    assert_against_contract(
        mathop,
        formats,
        dest_acc,
        golden_tensor,
        res_tensor,
        approx_mode=_APPROX_MODE,
    )


@parametrize(**ADD_TOP_ROW_SWEEP)
def test_eltwise_binary_sfpu_add_top_row(formats, dest_acc, mathop, **run_kwargs):
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    _run_sfpu_add_top_row(formats, dest_acc, mathop, **run_kwargs)


# Both operands of the across-zero pair cycle through the same small signed range.
_ACROSS_ZERO_SPAN = 16  # distinct values per operand
_ACROSS_ZERO_OFFSET = _ACROSS_ZERO_SPAN // 2  # shifts 0..15 to -8..7
# Tile 1 advances once per four lanes, so the 64 written lanes of each face hold distinct pairs.
_ACROSS_ZERO_STRIDE = 4


def _build_add_top_row_int32_across_zero_src():
    """One Int32 tile pair of small values of either sign: tile 0 cycles -8..7 per lane,
    tile 1 cycles the same range once per four lanes, so each face's 64 written lanes hold
    distinct (a, b) pairs. The default sweep draws Int32 from [0, 2**30), where
    sign-magnitude and two's complement are the same bits.
    """
    period = _ACROSS_ZERO_SPAN * _ACROSS_ZERO_STRIDE
    pairs = [
        (
            (i % _ACROSS_ZERO_SPAN) - _ACROSS_ZERO_OFFSET,
            ((i // _ACROSS_ZERO_STRIDE) % _ACROSS_ZERO_SPAN) - _ACROSS_ZERO_OFFSET,
        )
        for i in range(period)
    ]
    return _build_paired_tile_override(pairs, torch.int32)


# mathop and dest_acc stay parametrize axes with one value each: --op selection reads the
# MathOperation from the variant's parameters, and the variant id names the Dest width.
@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[MathOperation.SfpuAddTopRow],
    dest_acc=[DestAccumulation.Yes],
)
def test_eltwise_binary_sfpu_add_top_row_int32_across_zero(formats, dest_acc, mathop):
    """Negative and mixed-sign Int32 operands, which the positive-only sweep never reaches.

    A native Int32 tile reaches Dst as raw two's complement, so a kernel that applied the
    sign-magnitude conversion on load/store fails here on 84 of the 128 written lanes.
    """
    _run_sfpu_add_top_row(
        formats,
        dest_acc,
        mathop,
        src_A_override=_build_add_top_row_int32_across_zero_src(),
        twos_complement=True,
    )


# =============================================================================
# Broadcast kernel
#
# SFPU binary with row/column broadcast (BCAST_COL / BCAST_ROW), and the normalize
# forms. Uses its own kernel source (sources/sfpu_binary_bcast_test.cpp) with a custom init
# and full-tile driver; InstrModLoadStore::DEFAULT works for any float dest
# format (compute is FP32). Unpack is always BroadcastType::NONE; the dim lives
# in dest as SFPU_BCAST_DIM, not unpack BROADCAST_TYPE.
# =============================================================================

_BCAST_BINARY_OPS = {
    MathOperation.SfpuElwadd: torch.add,
    MathOperation.SfpuElwsub: torch.sub,
    MathOperation.SfpuElwmul: torch.mul,
}

BCAST_SWEEP = dict(
    # Only same-format in/out combinations are supported by the broadcast kernel,
    # so `same=True` (a full Cartesian product would also blow past the 100-combo
    # Python test guideline).
    formats=input_output_formats(
        [
            DataFormat.Float32,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ],
        same=True,
    ),
    sfpu_bcast_dim=[LlkBroadcastType.Row, LlkBroadcastType.Column],
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwmul,
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


# The layernorm / groupnorm (Welford) forms of the same kernel file, (x - mean) * inv_std with the
# statistics broadcast from column 0 (or element [0, 0] for Scalar), in place on the data tile:
# sfpu_normalize_bcast_col, _col_two_tiles (two data tiles), sfpu_residual_normalize_bcast_col
# ((x + residual - mean) * inv_std) and sfpu_normalize_bcast_scalar. "None" is the plain bcast.
# Each value is the kernel's constant of that form (NORMALIZE_NONE .. NORMALIZE_SCALAR in
# sources/sfpu_binary_bcast_test.cpp): change both sides together.
_BCAST_NORMALIZE_VALUES = {
    "None": 0,  # NORMALIZE_NONE
    "Col": 1,  # NORMALIZE_COL
    "ColTwoTiles": 2,  # NORMALIZE_COL_TWO_TILES
    "ResidualCol": 3,  # RESIDUAL_NORMALIZE_COL
    "Scalar": 4,  # NORMALIZE_SCALAR
}


@dataclass
class SFPU_BCAST_NORMALIZE(TemplateParameter):
    """Selects the form sources/sfpu_binary_bcast_test.cpp runs (BCAST_NORMALIZE)."""

    sfpu_bcast_normalize: str = "None"

    def convert_to_cpp(self) -> str:
        value = _BCAST_NORMALIZE_VALUES[self.sfpu_bcast_normalize]
        return f"constexpr std::uint32_t BCAST_NORMALIZE = {value};"


# The compute API requires a 32-bit Dest. Float16_b inputs reach it through SrcA, Float32
# unpacks to Dest. Statistics are drawn as Welford leaves them: any mean, inv_std > 0.
NORMALIZE_BCAST_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float32, DataFormat.Float16_b], same=True),
    sfpu_bcast_normalize=["Col", "ColTwoTiles", "ResidualCol", "Scalar"],
    # The kernel reads no mathop. A subtract-then-scale: SfpuElwsub labels the report row and
    # lets the SFPU report's mathop selection pick these ids.
    mathop=[MathOperation.SfpuElwsub],
    dest_acc=[DestAccumulation.Yes],
)


def _normalize_bcast_stimuli(formats, variant):
    """_sfpu_binary_bcast_stimuli's tuple for a normalize form: data tiles (buffer_A) and
    [mean, inv_std] tiles (buffer_B)."""
    gen = torch.Generator().manual_seed(0)
    dtype = format_dict[formats.input_format]
    data_tiles = 2 if variant in ("ColTwoTiles", "ResidualCol") else 1
    data = torch.empty(data_tiles, 32, 32).uniform_(-4.0, 4.0, generator=gen).to(dtype)
    mean = torch.empty(32, 32).uniform_(-1.0, 1.0, generator=gen).to(dtype)
    inv_std = torch.empty(32, 32).uniform_(0.25, 2.0, generator=gen).to(dtype)
    stats = torch.stack((mean, inv_std))

    # The SFPU's float32 sequence: x + residual, then + (-mean), then * inv_std.
    x = data.to(torch.float32)
    if variant == "Scalar":
        m, s = mean[0, 0].float(), inv_std[0, 0].float()
    else:
        m, s = mean[:, :1].float(), inv_std[:, :1].float()
    inputs = [x[0] + x[1]] if variant == "ResidualCol" else list(x)
    golden = torch.stack([(t - m) * s for t in inputs])

    def tilize(tiles, fmt):
        return tilize_block(tiles.flatten(), [32 * len(tiles), 32], fmt).flatten()

    return (
        tilize(data, formats.input_format),
        tilize(stats, formats.input_format),
        tilize(golden, formats.output_format),
        len(data),
        len(stats),
        len(golden),
    )


def _golden_sfpu_binary_bcast(
    src_A: torch.Tensor,
    src_B: torch.Tensor,
    broadcast_type: LlkBroadcastType,
    op,
    stimuli_format: DataFormat,
) -> torch.Tensor:
    """Golden for the SFPU bcast kernel (single 32x32 tile): broadcast in row-major space,
    then tilize to the packer's layout. `stimuli_format` drives tilize precision (Float16_b
    for Bfp8_b inputs, since the unpacker converts Bfp8_b -> Float16_b in dest)."""
    a = src_A.flatten()[:1024].reshape(32, 32)
    b = src_B.flatten()[:1024].reshape(32, 32)

    if broadcast_type == LlkBroadcastType.Row:
        b_bcast = b[0].unsqueeze(0).expand_as(b)
    else:
        b_bcast = b[:, 0].unsqueeze(1).expand_as(b)

    golden_rm = op(a, b_bcast.contiguous()).flatten()
    return tilize_block(
        golden_rm, TILE_DIMENSIONS, stimuli_format=stimuli_format
    ).flatten()


def _run_sfpu_binary_bcast(
    formats,
    broadcast_type,
    mathop,
    dest_acc,
    *,
    src_B_override=None,
    normalize="None",
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    iterations=32,
    approx_mode=ApproximationMode.No,
):
    input_dimensions = [32, 32]

    stimuli_A, stimuli_B, golden_tensor, tile_cnt_A, tile_cnt_B, tile_cnt_res = (
        _normalize_bcast_stimuli(formats, normalize)
        if normalize != "None"
        else _sfpu_binary_bcast_stimuli(
            formats, broadcast_type, mathop, input_dimensions, src_B_override
        )
    )

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half, dest_acc, formats, input_dimensions, TILE_DIMENSIONS
    )

    run_types = _resolve_perf_args(is_perf, perf_report, run_types)

    # Only FP32 inputs with dest_acc=Yes take the unpack-to-dest path; all
    # other float formats go through srcA + MATH datacopy into dest.
    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    test_config_kwargs = {
        "test_name": "sources/sfpu_binary_bcast_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            ITERATIONS(iterations),
            BROADCAST_TYPE(LlkBroadcastType.None_),
            SFPU_BCAST_DIM(broadcast_type),
            SFPU_BCAST_NORMALIZE(normalize),
            # Unread by this kernel. Present so the report columns match sfpu_binary.
            SFPU_DST_ROUNDING_MODE(),
            SIGN_MAGNITUDE_FORMAT(False),
            VECTOR_MODE(),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A + tile_cnt_B),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_FACES(),
            ZERO_POINT(0),
            # Unread by this kernel. Present so the report columns match sfpu_binary.
            OUT_ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_res,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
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

    assert len(res_from_L1) == len(
        golden_tensor
    ), f"Result ({len(res_from_L1)}) and golden ({len(golden_tensor)}) size mismatch"

    torch_format = format_dict[formats.output_format]
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format).flatten()

    # approx_mode unset: this kernel compiles no APPROX_MODE.
    assert_against_contract(mathop, formats, dest_acc, golden_tensor, res_tensor)


def _sfpu_binary_bcast_stimuli(
    formats, broadcast_type, mathop, input_dimensions, src_B_override
):
    """Tilized buffer_A / buffer_B stimuli, the golden and the A / B / result tile counts of the plain bcast."""
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    # The broadcast operand is the one tile in buffer_B; an explicit src_B controls it fully.
    if src_B_override is not None:
        if src_B_override.numel() != src_B.numel():
            raise ValueError("SFPU bcast override must be exactly one tile")
        src_B = src_B_override.to(src_B.dtype).flatten()

    # Bfp8_b stimuli are effectively Float16_b in dest after unpack; golden
    # computes and tilizes at that precision to match.
    golden_format = (
        DataFormat.Float16_b
        if formats.input_format == DataFormat.Bfp8_b
        else formats.input_format
    )
    golden_tensor = _golden_sfpu_binary_bcast(
        src_A, src_B, broadcast_type, _BCAST_BINARY_OPS[mathop], golden_format
    )
    return (
        tilize_block(src_A, input_dimensions, formats.input_format).flatten(),
        tilize_block(src_B, input_dimensions, formats.input_format).flatten(),
        golden_tensor,
        tile_cnt_A,
        tile_cnt_B,
        1,
    )


@parametrize(**BCAST_SWEEP)
def test_eltwise_binary_sfpu_bcast(
    formats,
    sfpu_bcast_dim,
    mathop,
    dest_acc,
    **run_kwargs,
):
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    # Mirror sfpu_binary(): on Blackhole, Float16/Float32 inputs require
    # dest_acc=Yes (32-bit dest), so silently upgrade the parametrized value.
    if (
        formats.input_format in [DataFormat.Float16, DataFormat.Float32]
        and TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
    ):
        dest_acc = DestAccumulation.Yes

    _run_sfpu_binary_bcast(formats, sfpu_bcast_dim, mathop, dest_acc, **run_kwargs)


@parametrize(**NORMALIZE_BCAST_SWEEP)
def test_eltwise_binary_sfpu_normalize_bcast(
    formats, sfpu_bcast_normalize, mathop, dest_acc, **run_kwargs
):
    # The kernel reads neither the mathop nor (beyond its init) the bcast dim; they label the
    # report row: a subtract-then-scale, broadcast from a column or a scalar.
    _run_sfpu_binary_bcast(
        formats,
        (
            LlkBroadcastType.Scalar
            if sfpu_bcast_normalize == "Scalar"
            else LlkBroadcastType.Column
        ),
        mathop,
        dest_acc,
        normalize=sfpu_bcast_normalize,
        **run_kwargs,
    )


# BCAST_COL loads the even columns, so SFPU lanes 1..7 hold the discarded tile columns 2, 4, ..., 14;
# Inf / NaN there must not reach the output. Bfp8_b cannot hold them, so it is not swept.
_BCAST_COL_IGNORED_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float32, DataFormat.Float16_b],
        same=True,
    ),
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwmul,
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


def _column_vector_with_nonfinite_ignored_columns() -> torch.Tensor:
    """One 32x32 tile: finite column 0, +Inf / NaN / -Inf in discarded columns 2, 10 and 14."""
    gen = torch.Generator().manual_seed(0)
    tile = torch.empty(32, 32, dtype=torch.float32).uniform_(-2.0, 2.0, generator=gen)
    tile[0::3, 2] = float("inf")  # SFPU lane 1
    tile[1::3, 10] = float("nan")  # SFPU lane 5
    tile[2::3, 14] = -float("inf")  # SFPU lane 7
    return tile.flatten()


@parametrize(**_BCAST_COL_IGNORED_SWEEP)
def test_eltwise_binary_sfpu_bcast_col_nonfinite_ignored_columns(
    formats, mathop, dest_acc, **run_kwargs
):
    """Inf / NaN in the ignored columns leaves the output finite; a kernel that zeroes the discarded
    lanes with a multiply turns the whole row NaN (Inf * 0) through the rotate-add broadcast.
    """
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    _run_sfpu_binary_bcast(
        formats,
        LlkBroadcastType.Column,
        mathop,
        dest_acc,
        src_B_override=_column_vector_with_nonfinite_ignored_columns(),
        **run_kwargs,
    )


# =============================================================================
# Shallow depth
# =============================================================================
# The family sweeps above fill Dest. [64, 32] is one in0/in1 pair: one result tile, production
# depth 1, and two operand tiles, the tile_cnt of the Quasar twins. [128, 32] is two pairs:
# sharded depth 2. Shared with perf_eltwise_binary_sfpu.py.
SHALLOW_DIMENSIONS = [[64, 32], [128, 32]]
_SHALLOW_FLOAT_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32], same=True
)

FLOAT_SHALLOW_SWEEP = dict(
    formats=_SHALLOW_FLOAT_FORMATS,
    broadcast_type=[LlkBroadcastType.None_],
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwmul,
        MathOperation.SfpuCopyDest,
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=SHALLOW_DIMENSIONS,
)
DIV_SHALLOW_SWEEP = dict(
    formats=_SHALLOW_FLOAT_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=SHALLOW_DIMENSIONS,
)
ATAN2_SHALLOW_SWEEP = dict(
    formats=_SHALLOW_FLOAT_FORMATS,
    mathop=[MathOperation.SfpuAtan2],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=SHALLOW_DIMENSIONS,
)
MAX_MIN_SHALLOW_SWEEP = dict(
    formats=_SHALLOW_FLOAT_FORMATS,
    mathop=[MathOperation.SfpuBinaryMax, MathOperation.SfpuBinaryMin],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=SHALLOW_DIMENSIONS,
)
# The Int32 ops of the Quasar int sweep, without Gcd and Lcm.
INT_SHALLOW_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32]),
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuMulInt32,
        MathOperation.SfpuElwLt,
        MathOperation.SfpuElwGt,
        MathOperation.SfpuElwLe,
        MathOperation.SfpuElwGe,
        MathOperation.SfpuCopyDest,
    ],
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=SHALLOW_DIMENSIONS,
)


@parametrize(**FLOAT_SHALLOW_SWEEP)
def test_eltwise_binary_sfpu_float_shallow(
    formats, dest_acc, mathop, broadcast_type, input_dimensions, **run_kwargs
):
    test_eltwise_binary_sfpu_float(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        input_dimensions=input_dimensions,
        **run_kwargs,
    )


@parametrize(**DIV_SHALLOW_SWEEP)
def test_eltwise_binary_sfpu_div_shallow(
    formats, dest_acc, input_dimensions, **run_kwargs
):
    test_eltwise_binary_sfpu_div(
        formats, dest_acc, input_dimensions=input_dimensions, **run_kwargs
    )


@parametrize(**ATAN2_SHALLOW_SWEEP)
def test_eltwise_binary_sfpu_atan2_shallow(
    formats, dest_acc, mathop, input_dimensions, **run_kwargs
):
    test_eltwise_binary_sfpu_atan2(
        formats, dest_acc, mathop, input_dimensions=input_dimensions, **run_kwargs
    )


@parametrize(**MAX_MIN_SHALLOW_SWEEP)
def test_eltwise_binary_sfpu_max_min_shallow(
    formats, dest_acc, mathop, input_dimensions, **run_kwargs
):
    # Skip here as well as in the wrapped driver: the accuracy-budget gate reads each
    # driver's own source for its skip predicates.
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)
    test_eltwise_binary_sfpu_float_extended(
        formats,
        dest_acc,
        mathop,
        VectorMode.RC,
        input_dimensions=input_dimensions,
        **run_kwargs,
    )


@parametrize(**INT_SHALLOW_SWEEP)
def test_eltwise_binary_sfpu_int_shallow(
    formats, dest_acc, mathop, input_dimensions, **run_kwargs
):
    test_eltwise_binary_sfpu_int(
        formats, dest_acc, mathop, input_dimensions=input_dimensions, **run_kwargs
    )


# fmod edges, Float32 into a 32-bit Dest (the pipeline that delivers -0.0, subnormals, inf and NaN to the SFPU intact).
_FMOD_TINY = torch.finfo(torch.float32).tiny
_FMOD_IEEE_CASES = {
    # sign combinations, exact multiples (zero result) and non-multiples
    "signs": [
        (a, b)
        for a in (-7.0, -6.0, -5.5, -4.0, -1.0, 1.0, 4.0, 5.5, 6.0, 7.0)
        for b in (2.0, -2.0, 3.0, -3.0, 0.5, -0.5)
    ],
    # a == +-b, a == -b, a below / above b
    "equal_opposite_smaller": [
        (3.0, 3.0),
        (-3.0, -3.0),
        (3.0, -3.0),
        (-3.0, 3.0),
        (1.0, 3.0),
        (-1.0, 3.0),
        (3.0, 1.0),
        (-3.0, 1.0),
    ],
    # -0.0 and +0.0 dividends; zero results keep the sign of a
    "zero_dividend": [
        (a, b) for a in (0.0, -0.0) for b in (2.0, -2.0, 0.5, 7.25, 1e30, -1e30)
    ],
    # quotient around the reciprocal-error scale: just below and above integer multiples
    "near_multiple": [
        (2.9999998, 1.0),
        (3.0000002, 1.0),
        (-2.9999998, 1.0),
        (-3.0000002, 1.0),
        (0.99999994, 1.0),
        (1.0000001, 1.0),
        (0.99999994, 0.33333334),
        (6.0, 2.0000002),
        (6.0, 1.9999999),
    ],
}

# Characterization, not a spec: these pin the current non-IEEE results as a regression tripwire, and the listed
# behaviors are accepted, not endorsed. a == b gives a zero with the sign of a for inf/inf, NaN/NaN and -0/-0 (0/0 is NaN), a NaN operand or
# a zero divisor with a != b gives NaN, a finite a over an infinite b gives NaN (torch gives a), and quotients above
# about 2^22 lose the remainder. Each entry is (a bits, b bits, result bits); NaN matches any NaN, zero sign is
# compared. The result takes the sign of a (copysgn), also for the wrong magnitudes of large quotients and for a == b.
_FMOD_PINNED_CASES = {
    "zero_divisor": [
        (0x3F800000, 0x00000000, 0x7FC00000),
        (0x3F800000, 0x80000000, 0x7FC00000),
        (0xBF800000, 0x00000000, 0x7FC00000),
        (0xBF800000, 0x80000000, 0x7FC00000),
        (0x40B00000, 0x00000000, 0x7FC00000),
        (0x40B00000, 0x80000000, 0x7FC00000),
        (0x00000000, 0x00000000, 0x7FC00000),
        (0x00000000, 0x80000000, 0x7FC00000),
        (0x80000000, 0x00000000, 0x7FC00000),
        (0x80000000, 0x80000000, 0x80000000),
    ],
    "inf_dividend": [
        (0x7F800000, 0x40000000, 0x7FC00000),
        (0x7F800000, 0xC0000000, 0x7FC00000),
        (0x7F800000, 0x3F000000, 0x7FC00000),
        (0x7F800000, 0x7F800000, 0x00000000),
        (0x7F800000, 0xFF800000, 0x7FC00000),
        (0xFF800000, 0x40000000, 0x7FC00000),
        (0xFF800000, 0xC0000000, 0x7FC00000),
        (0xFF800000, 0x3F000000, 0x7FC00000),
        (0xFF800000, 0x7F800000, 0x7FC00000),
        (0xFF800000, 0xFF800000, 0x80000000),
    ],
    "inf_divisor": [
        (0x40B00000, 0x7F800000, 0x7FC00000),
        (0x40B00000, 0xFF800000, 0x7FC00000),
        (0xC0B00000, 0x7F800000, 0x7FC00000),
        (0xC0B00000, 0xFF800000, 0x7FC00000),
        (0x0DA24260, 0x7F800000, 0x7FC00000),
        (0x0DA24260, 0xFF800000, 0x7FC00000),
        (0x00000000, 0x7F800000, 0x7FC00000),
        (0x00000000, 0xFF800000, 0x7FC00000),
        (0x7F61B1E6, 0x7F800000, 0x7FC00000),
        (0x7F61B1E6, 0xFF800000, 0x7FC00000),
    ],
    "nan_operand": [
        (0x7FC00000, 0x40000000, 0x7FC00000),
        (0x40000000, 0x7FC00000, 0x7FC00000),
        (0x7FC00000, 0x7FC00000, 0x00000000),
        (0x7FC00000, 0x00000000, 0x7FC00000),
        (0x00000000, 0x7FC00000, 0x7FC00000),
        (0x7F800000, 0x7FC00000, 0x7FC00000),
    ],
    "subnormal": [
        (0x000116C2, 0x40000000, 0x00000000),
        (0x800116C2, 0x40000000, 0x80000000),
        (0x40000000, 0x000116C2, 0x7FC00000),
        (0xC0000000, 0x800116C2, 0x7FC00000),
        (0x000116C2, 0x000116C2, 0x00000000),
        (0x00800000, 0x40000000, 0x00800000),
        (0x40000000, 0x00800000, 0x00000000),
        (0x01000000, 0x00800000, 0x00000000),
    ],
    "large_quotient": [
        (0x4A800002, 0x3F800000, 0x00000000),
        (0x4B000001, 0x3F800000, 0x00000000),
        (0x4B800001, 0x3F800000, 0x00000000),
        (0xCA800002, 0x3F800000, 0x80000000),
        (0x501502F9, 0x40400000, 0x43FD0000),
        (0xD01502F9, 0x40400000, 0xC3FD0000),
        (0x60AD78EC, 0x40E00000, 0x54000000),
        (0x7F61B1E6, 0x3F8CCCCD, 0x73200000),
        (0x7F61B1E6, 0x012355E6, 0x7F800000),
        (0x4B400001, 0x40400000, 0x3F800000),
    ],
    "extreme_normals": [
        (0x7F7FFFFF, 0x7F7FFFFF, 0x00000000),
        (0x7F7FFFFF, 0x3F800000, 0x00000000),
        (0xFF7FFFFF, 0x7149F2CA, 0xF2A6C1A7),
        (0x00800000, 0x00800000, 0x00000000),
        (0x00800000, 0x01000000, 0x00800000),
        (0x01400000, 0x01000000, 0x00800000),
        (0x3F800000, 0x7F7FFFFF, 0x3F800000),
        (0xBF800000, 0x7F7FFFFF, 0xBF800000),
    ],
}


def _fmod_edge_run(pairs):
    src = _build_paired_tile_override(pairs, torch.float32)
    res, _ = sfpu_binary(
        input_output_formats([DataFormat.Float32])[0],
        DestAccumulation.Yes,
        MathOperation.SfpuBinaryFmod,
        src_A_override=src,
        input_dimensions=_EXACT_DIMS,
        check_contract=False,
    )
    return (
        src[:_ELEMENTS_PER_TILE],
        src[_ELEMENTS_PER_TILE:],
        res[:_ELEMENTS_PER_TILE].to(torch.float32),
    )


def _fmod_same_bits_or_nan(got, want):
    # Bit-exact, zero sign included; NaNs match any NaN (the payload is unspecified).
    both_nan = torch.isnan(got) & torch.isnan(want)
    return (fp32_bits_as_int32(got) == fp32_bits_as_int32(want)) | both_nan


def _fmod_report(name, a, b, got, want, same):
    bad = (~same).nonzero().flatten().tolist()
    assert not bad, f"fmod {name}: {len(bad)} lanes differ, first " + ", ".join(
        f"fmod({float(a[i])!r}, {float(b[i])!r}) got {float(got[i])!r} want {float(want[i])!r}"
        for i in bad[:8]
    )


@skip_for_quasar
@skip_for_wormhole
@pytest.mark.parametrize("case", list(_FMOD_IEEE_CASES))
def test_eltwise_binary_sfpu_fmod_edges(case):
    # Against torch.fmod, subnormal operands read as zero, zero sign compared, NaNs by value.
    a, b, got = _fmod_edge_run(_FMOD_IEEE_CASES[case])
    a, b = (
        torch.where(x.abs() < _FMOD_TINY, torch.copysign(torch.zeros_like(x), x), x)
        for x in (a, b)
    )
    want = torch.fmod(a, b)
    _fmod_report(case, a, b, got, want, _fmod_same_bits_or_nan(got, want))


@skip_for_quasar
@skip_for_wormhole
@pytest.mark.parametrize("case", list(_FMOD_PINNED_CASES))
def test_eltwise_binary_sfpu_fmod_edges_pinned(case):
    table = _FMOD_PINNED_CASES[case]
    pairs = [tuple(_fp32_from_bits([w]).item() for w in row[:2]) for row in table]
    a, b, got = _fmod_edge_run(pairs)
    expected = {(row[0], row[1]): row[2] for row in table}
    a_bits, b_bits = (
        fp32_bits_as_int32(x).to(torch.int64) & 0xFFFFFFFF for x in (a, b)
    )
    want = _fp32_from_bits([expected[(int(x), int(y))] for x, y in zip(a_bits, b_bits)])
    _fmod_report(case, a, b, got, want, _fmod_same_bits_or_nan(got, want))
