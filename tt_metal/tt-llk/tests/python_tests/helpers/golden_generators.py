# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
import math
import os
import struct
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Optional

import mpmath
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import FOUR_BIT_INTEGER_RANGE, DataFormat
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    GatedReduceScale,
    MathFidelity,
    MathOperation,
    PackerReluType,
    ReduceDimension,
    ReducePool,
    SdpaOp,
    TopKSortDirection,
    format_dict,
    pack_relu_config,
)
from helpers.pack import (
    pack_mxfp4,
    pack_mxfp8p,
    pack_mxfp8r,
    pack_mxint2,
    pack_mxint4,
    pack_mxint8,
)
from helpers.sfpu_dispatch_constants import (
    ADD_RSQRT_INPUT_SCALE,
    CLAMP_MAX,
    CLAMP_MIN,
    CLAMPED_SILU_GLU_LIMIT,
    CSA_INDEX_REMAP_ROW_OFFSET,
    DROPOUT_PROBABILITY_MAX,
    DROPOUT_SCALE,
    EMA_ALPHA,
    EMA_BETA,
    EXP_WITH_BASE_SCALE,
    HARDSHRINK_LAMBDA,
    INT_MAXMIN_SCALAR,
    LRELU_NEGATIVE_SLOPE,
    PRELU_SLOPE,
    RAND_FROM,
    RAND_SCALE,
    RELU_MAX_THRESHOLD,
    RELU_MIN_THRESHOLD,
    REMAINDER_UINT32_SCALAR,
    RSUB_INT32_SCALAR,
    SITU_GLU_BETA_GATE,
    SITU_GLU_BETA_UP,
    SOFTCAP_BETA,
    SOFTPLUS_BETA,
    SOFTPLUS_THRESHOLD,
    SOFTSHRINK_LAMBDA,
    THRESHOLD_T,
    THRESHOLD_V,
    UNARY_BITWISE_SCALAR,
    UNARY_COMP_THRESHOLD,
    UNARY_MAX_MIN_VALUE,
)
from helpers.sfpu_domains import dest_truncation_mask, nan_survives_to_l1
from helpers.tile_constants import FACE_C_DIM, MAX_NUM_FACES_C_DIM, MAX_NUM_FACES_R_DIM
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.unpack import (
    unpack_mxfp4,
    unpack_mxfp8p,
    unpack_mxfp8r,
    unpack_mxint2,
    unpack_mxint4,
    unpack_mxint8,
)

from .bfp_format_utils import bfp2b_to_float16b as _bfp2b_to_float16b
from .bfp_format_utils import bfp4b_to_float16b as _bfp4b_to_float16b
from .bfp_format_utils import bfp8b_to_float16b as _bfp8b_to_float16b
from .logger import logger
from .tile_shape import construct_tile_shape

# Tile and face dimension constants
FACE_DIM = 16
ELEMENTS_PER_FACE = 256  # 16x16 = 256 elements per face
FACES_PER_TILE = 4
ELEMENTS_PER_TILE = 1024  # 4 faces × 256 elements
TILE_SIZE = 32
TILE_DIM = 32

# Fixed row ranges [begin, end) of the fuser's fill_rows / fill_rows_ct ops.
# Keep in sync with FILL_ROWS_FUSER_* / FILL_ROWS_CT_FUSER_* in sfpu_operations_quasar.h.
FILL_ROWS_FUSER_RANGE = (3, 21)
FILL_ROWS_CT_FUSER_RANGE = (9, 31)
TILE_DIMENSIONS = (32, 32)  # Tile dimensions as tuple
# Columns the Quasar SFPU reduce folds at once: REDUCE_SFPU_COLUMNS in ckernel_sfpu_reduce.h.
QUASAR_REDUCE_SFPU_COLUMNS = 8

# Destination register capacity (in tiles)
MAX_TILES_16_BIT_DEST = 8
MAX_TILES_32_BIT_DEST = 4

golden_registry = {}


# Flush-to-zero (FTZ): values below a threshold get snapped to 0, matching what
# the hardware keeps as nonzero. bf16/fp32 flush subnormals, so they flush below
# their smallest normal; fp16 keeps subnormals, so it flushes below its smallest
# subnormal (i.e. effectively nothing). Other formats (BFP/MX) use 1e-37.
_FTZ_THRESHOLD = {
    DataFormat.Float32: float(torch.finfo(torch.float32).tiny),  # 2^-126 ~ 1.18e-38
    DataFormat.Float16_b: float(torch.finfo(torch.bfloat16).tiny),  # 2^-126 ~ 1.18e-38
    DataFormat.Float16: 2.0**-24,  # smallest fp16 subnormal ~ 5.96e-8
}


def _apply_ftz(result: torch.Tensor, data_format: DataFormat) -> torch.Tensor:
    """Flush subnormal-magnitude values in *result* to zero, matching hardware FTZ.

    The threshold is format-specific (see _FTZ_THRESHOLD above). Integer formats
    have no subnormals, so they are returned unchanged.
    """
    if data_format.is_integer():
        return result
    threshold = _FTZ_THRESHOLD.get(data_format, 1e-37)
    result_f32 = result.float()
    return torch.where(
        result_f32.abs() < threshold,
        torch.zeros_like(result_f32),
        result_f32,
    ).to(result.dtype)


def _flush_product_underflow(t1, t2, result, exponent_bias):
    """Zero the products the FPU lane drops before it renormalises them.

    The lane adds the two Src exponents and rebiases into Dest's range; a term
    whose exponent is at or below zero there is flushed whole. That decision is
    taken before the mantissa product can carry into the next binade, so it is
    one binade coarser than "the result is subnormal in Dest".
    """
    a = t1.to(torch.float32).abs()
    b = t2.to(torch.float32).abs()
    live = (a > 0) & (b > 0)
    ones = torch.ones_like(a)
    exp_sum = torch.floor(torch.log2(torch.where(live, a, ones))) + torch.floor(
        torch.log2(torch.where(live, b, ones))
    )
    return torch.where(
        live & (exp_sum + exponent_bias <= 0), torch.zeros_like(result), result
    )


def _flush_subnormals_of_dtype(result: torch.Tensor) -> torch.Tensor:
    """Flush values that are subnormal in *result*'s own floating-point dtype to zero.

    Used where the value being modelled still lives in Dest, whose precision the
    dtype stands in for, rather than in an L1 format.
    """
    if not result.dtype.is_floating_point:
        return result
    tiny = torch.finfo(result.dtype).tiny
    return torch.where(result.abs() < tiny, torch.zeros_like(result), result)


def wrap_int32(value: int) -> int:
    """Wrap an exact integer to int32 two's complement, as a 32-bit SFPU lane does."""
    return (int(value) + 2**31) % 2**32 - 2**31


def saturate_integer(result: torch.Tensor, data_format: DataFormat) -> torch.Tensor:
    """Apply integer saturation during format conversion.

    Hardware saturates (clamps) values instead of wrapping on overflow.
    This handles downsizing (Int32->Int8), signed/unsigned conversions (UInt8->Int8),
    and any case where source values might exceed destination range.

    For a UInt8 destination, the packer drops the sign and keeps the magnitude.
    """
    torch_format = format_dict[data_format]
    iinfo = torch.iinfo(torch_format)
    is_unsigned = str(data_format).startswith("U")
    if is_unsigned:
        min_val, max_val = iinfo.min, iinfo.max
    else:
        # +1 because hardware uses sign-magnitude representation
        min_val, max_val = iinfo.min + 1, iinfo.max

    # Convert to intermediate type (int64 or int32) to avoid overflow during clamping
    # Use int64 when source can hold values outside int32 range (e.g. UInt32 is torch.int64)
    intermediate_type = (
        torch.int64 if result.dtype in (torch.uint32, torch.int64) else torch.int32
    )
    result = result.to(intermediate_type)
    if data_format == DataFormat.UInt8:
        result = torch.abs(result)
    result = torch.clamp(result, min_val, max_val)
    return result.to(torch_format)


def apply_l1_accumulation(
    partials: list[torch.Tensor],
    data_format: DataFormat,
) -> torch.Tensor:
    """
    Simulate L1 accumulation by summing partial results.

    With L1 acc enabled, the packer accumulates into the same output tile
    slots across multiple passes. For integer formats the hardware
    saturates at every step instead of wrapping, so the golden must
    clamp the running sum to the output range after each addition.

    Args:
        partials: List of tensors, one per accumulation pass, all of the
                  same shape. Each tensor represents the contribution
                  packed into the output tiles during that pass.
        data_format: DataFormat of the pack output.  When the format is integer,
               each accumulation step is saturated to the format's representable range.
    Returns:
        Element-wise sum of all partials (saturated per-step for integers).
    """
    needs_saturation = data_format.is_integer()

    accumulated = partials[0].clone()
    for partial in partials[1:]:
        if needs_saturation:
            wide = accumulated.to(torch.int64) + partial.to(torch.int64)
            accumulated = saturate_integer(wide, data_format)
        else:
            accumulated += partial
    return accumulated


BFP_BLOCK_ELEMENTS = 16


def truncate_to_dest_width(
    tensor: torch.Tensor, dst_format: DataFormat
) -> torch.Tensor:
    """*tensor*'s low mantissa bits dropped, as a 16-bit Dest drops them on the unpack.

    One helper for both goldens, so a Dest-width change cannot update one call site and miss the
    other. test_sfpu_domains pins the masks against sfpu_domains' mantissa-width table.
    """
    masked = tensor.contiguous().view(torch.int32) & dest_truncation_mask(dst_format)
    return masked.view(torch.float32)


def _bfp_zero_nonfinite_blocks(operand):
    """Zero every finite element sharing a block with a non-finite one, in place.

    A block-float block shares one exponent across BFP_BLOCK_ELEMENTS elements, so a
    non-finite anywhere in the block takes that exponent -- and every finite neighbour --
    with it. Shared by Bfp8_b/Bfp4_b/Bfp2_b: the mantissa width differs, the destroyed
    shared exponent does not. Non-finite lanes keep their values.

    Mutates *operand* and returns it; callers use the in-place half.
    """
    if isinstance(operand, torch.Tensor):
        values = operand
    else:
        values = torch.as_tensor(operand, dtype=torch.float32)

    # reshape() on the boolean temporary, never on `values` itself -- a copy here is
    # harmless, whereas reshaping `values` could silently detach the in-place write.
    non_finite = ~torch.isfinite(values)
    blocks = non_finite.reshape(-1, BFP_BLOCK_ELEMENTS)
    block_is_tainted = (
        blocks.any(dim=1, keepdim=True).expand_as(blocks).reshape(non_finite.shape)
    )

    to_zero = block_is_tainted & ~non_finite
    if isinstance(operand, torch.Tensor):
        operand[to_zero] = 0.0
    else:
        for index in to_zero.flatten().nonzero().flatten().tolist():
            operand[index] = 0.0
    return operand


def convert_nan_to_inf(operand):
    """Replace every NaN with an infinity *of the same sign*, keeping the input's type.

    A Tensor in gives a Tensor back (a list, a list), so a downstream `result.to(...)` works.

    The sign models the pack path, which rewrites exponent/mantissa but leaves the sign bit
    alone, so a signed NaN packs to -inf -- measured on Neg(NaN) -> -inf. Sound only because
    cast_to_dest_dtype keeps that sign across the Dest write and UnarySFPUGolden canonicalises
    a *generated* NaN's sign (IEEE leaves it unspecified); without both, the sign read here is
    the cast's or the host libm's, not the datum's.
    """
    if isinstance(operand, torch.Tensor):
        return torch.where(
            torch.isnan(operand),
            torch.copysign(torch.full_like(operand, float("inf")), operand),
            operand,
        )
    return [math.copysign(math.inf, x) if math.isnan(x) else x for x in operand]


def sfpu_total_order_key(value: float) -> int:
    """Rank *value* under the total order the SFPU compares FP32 with.

    The SFPU's compares route through a sign-magnitude bit-pattern order rather than IEEE's,
    documented on both arches as -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN. So +NaN
    outranks every finite value, and the two zeros are distinguished. Wormhole is measured
    rather than read off the ISA, since sfpi expands the compare in the backend.
    """
    bits = struct.unpack("<i", struct.pack("<f", value))[0]
    return bits ^ 0x7FFFFFFF if bits < 0 else bits


_order = sfpu_total_order_key


def sfpu_min(a: float, b: float) -> float:
    """min(a, b) under the SFPU's total order -- see sfpu_total_order_key."""
    return a if sfpu_total_order_key(a) <= sfpu_total_order_key(b) else b


def sfpu_max(a: float, b: float) -> float:
    """max(a, b) under the SFPU's total order -- see sfpu_total_order_key."""
    return a if sfpu_total_order_key(a) >= sfpu_total_order_key(b) else b


def sfpu_order_key_elementwise(tensor: torch.Tensor) -> torch.Tensor:
    """sfpu_total_order_key over a float tensor, elementwise.

    The vectorised twin of the scalar version, for the binary and reduce goldens: they hold
    whole tensors, where a Python loop per element is measurable across a sweep this size.
    """
    bits = tensor.to(torch.float32).contiguous().view(torch.int32)
    return torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


def sfpu_min_elementwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """min(a, b) under the SFPU's total order, elementwise -- see sfpu_order_key_elementwise."""
    return torch.where(
        sfpu_order_key_elementwise(a) <= sfpu_order_key_elementwise(b), a, b
    )


def sfpu_max_elementwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """max(a, b) under the SFPU's total order, elementwise -- see sfpu_order_key_elementwise."""
    return torch.where(
        sfpu_order_key_elementwise(a) >= sfpu_order_key_elementwise(b), a, b
    )


def sfpu_relu_max(value: float, threshold: float) -> float:
    """The golden twin of `_relu_max_body_`, which several kernels share verbatim.

        v_if (result > threshold) result = threshold;
        v_if (result < 0.0f)      result = 0.0f;

    The first compare is against a vector, so it uses the total order: a NaN outranks the
    threshold and is replaced, leaving the relu clamp a finite value. Not interchangeable --
    relu first would leave the NaN in place.

    The relu clamp reads the order key's sign, so it fires for -0.0 too and returns +0.0 there.
    Unspecified on hardware either way: that branch is SFPSETCC, whose contract holds only
    "provided that VC is neither negative zero nor any kind of NaN".
    """
    clamped = sfpu_min(value, threshold)
    return 0.0 if sfpu_total_order_key(clamped) < 0 else clamped


def sfpu_softcap(value: float, beta: float) -> float:
    """beta * tanh(value / beta) as _sfpu_softcap_ computes it (softcap, situ_glu).

    Its polynomial tanh clamps with min(., 1) and restores the input's sign, so +-inf give
    +-beta and a NaN gives beta with the NaN's sign (the SFPU min ranks a NaN above 1.0).
    """
    if math.isnan(value):
        return math.copysign(beta, value)
    return beta * math.tanh(value / beta)


def sfpu_clamp(value: float, low: float, high: float) -> float:
    """clamp under the SFPU's total order, in the kernel's order of operations.

    Metal `calculate_clamp` and `calculate_hardtanh` (`sfpi::clamp`) are both this same
    max-then-min composition of SFPSWAP min/max, so one golden models both. A +NaN
    outranks every value: the max leaves it in place and the min lands it on *high*,
    where torch.clamp would keep IEEE semantics and return NaN.
    """
    return sfpu_min(sfpu_max(value, low), high)


def cast_to_dest_dtype(values: torch.Tensor, dtype) -> torch.Tensor:
    """Cast fp32 *values* to a Dest *dtype*, keeping the sign of any NaN.

    torch's fp32 -> bfloat16 cast canonicalises every NaN to 0xFFFF, sign set, turning a
    positive NaN negative. Hardware does not: a 16-bit Dest holds the top half of the fp32
    pattern, so the sign survives and the pack path's NaN -> inf substitution reads it
    (convert_nan_to_inf). Unrepaired, the golden gives -inf for *every* NaN reaching a
    Float16_b Dest -- right for Neg(NaN), wrong for the tranche's other four, one accident.

    Only bfloat16 is affected; torch's fp16 cast carries the sign through. It must be fixed
    here, not in convert_nan_to_inf, because untilize_block reorders lanes in between,
    leaving no lane-aligned fp32 sign source.
    """
    out = values.to(dtype)
    if dtype is not torch.bfloat16:
        return out
    nan = torch.isnan(values)
    if not bool(nan.any()):
        return out
    # Repair the NaN lanes by the bit pattern rather than by value: torch has no way to build
    # a negative bfloat16 NaN from a float. Taking the top 16 bits of the fp32 pattern is what
    # a 16-bit Dest does anyway, and it carries the sign and the NaN-ness across together.
    top_half = (values.view(torch.int32) >> 16).to(torch.int16)
    return torch.where(nan, top_half, out.view(torch.int16)).view(torch.bfloat16)


def widen_to_float32(values: torch.Tensor) -> torch.Tensor:
    """*values* as float32, keeping the sign of any NaN: torch's fp16 -> fp32 cast drops it
    (0xFE00 -> 0x7FFFFFFF), its bf16 -> fp32 cast keeps it."""
    out = values.to(torch.float32)
    if values.dtype is not torch.float16:
        return out
    nan = torch.isnan(values)
    if not bool(nan.any()):
        return out
    negative = (values.view(torch.int16) < 0) & nan
    return torch.where(negative, torch.full_like(out, -math.nan), out)


def convert_inf_to_value(operand, inf_value: float):
    """Replace every infinity with *inf_value* of its sign, preserving the input type.

    An fp16 Dest has no infinity: its top exponent is a normal one, so an overflow of
    either sign packs out as that magnitude (Sinh's -inf at x=-65504 reads -130560).
    Accepts a torch.Tensor or a plain list of floats and returns the same type.
    """
    if isinstance(operand, torch.Tensor):
        return torch.where(
            torch.isinf(operand),
            torch.copysign(torch.full_like(operand, inf_value), operand),
            operand,
        )

    return [math.copysign(inf_value, x) if math.isinf(x) else x for x in operand]


def calculate_fractional_part(mantissa_value):
    fraction_value = 0.0
    divisor = 1.0  # Start with 2^0 = 1
    for bit in mantissa_value:
        if bit == "1":
            fraction_value += 1 / divisor
        divisor *= 2
    return fraction_value


def reassemble_float_after_fidelity(data_format, sgn1, sgn2, exp1, exp2, mant1, mant2):

    exponent1 = exp1.to(torch.int16)
    exponent2 = exp2.to(torch.int16)

    if data_format in [
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
        DataFormat.Bfp4_b,
        DataFormat.Bfp2_b,
        DataFormat.Float32,
    ]:
        exponent1 = exponent1 - 127
        exponent2 = exponent2 - 127
    elif data_format == DataFormat.Float16:
        exponent1 = exponent1 - 15
        exponent2 = exponent2 - 15
    else:
        raise ValueError(f"Unsupported data format: {data_format}")

    mantissa1 = []
    mantissa2 = []

    # Convert mantissa tensor values to binary strings before passing to calculate_fractional_part
    for m1 in mant1:
        mantissa1.append(calculate_fractional_part(format(int(m1.item()), "011b")))
    for m2 in mant2:
        mantissa2.append(calculate_fractional_part(format(int(m2.item()), "011b")))

    reconstructed1 = ((-1.0) ** sgn1) * (2.0**exponent1) * torch.tensor(mantissa1)
    reconstructed2 = ((-1.0) ** sgn2) * (2.0**exponent2) * torch.tensor(mantissa2)

    torch_format = format_dict.get(data_format, format_dict[DataFormat.Float16_b])

    return reconstructed1.to(torch_format), reconstructed2.to(torch_format)


def register_golden(cls):
    """Register a golden class by its type."""
    golden_registry[cls] = cls()
    return cls


def get_golden_generator(cls):
    """Retrieve the registered golden class instance."""
    if cls not in golden_registry:
        raise KeyError(f"Golden class {cls.__name__} is not registered.")
    return golden_registry[cls]


def _dummy_zeros(*operands, **kwargs):
    # Size the dummy tensor from the caller's tile-shape kwargs when they are
    # all present (num_faces * face_r_dim * FACE_DIM per tile, times tile_cnt),
    # so callers that strictly size-check the result (e.g. untilize_block on a
    # 16x32 tiny tile) get a correctly-sized tensor.
    num_faces = kwargs.get("num_faces")
    face_r_dim = kwargs.get("face_r_dim")
    tile_cnt = kwargs.get("tile_cnt")
    # MatmulGolden callers pass operand shapes instead of a tile geometry; its
    # result is rows(A) x cols(B).
    dims_a = kwargs.get("input_A_dimensions")
    dims_b = kwargs.get("input_B_dimensions")
    if num_faces is not None and face_r_dim is not None and tile_cnt is not None:
        size = tile_cnt * num_faces * face_r_dim * FACE_DIM
    elif dims_a is not None and dims_b is not None:
        size = dims_a[0] * dims_b[1]
    else:
        # Nothing named the geometry: fall back to the first tensor operand, since
        # an elementwise golden's result is exactly as long as its inputs. That is
        # the historical ELEMENTS_PER_TILE (1024) for a whole tile, and it is what
        # keeps a caller that size-checks a PARTIAL-tile result (an 8x32 SDPA tile,
        # say) working -- a fixed 1024 would blow up there.
        operand = next((arg for arg in operands if isinstance(arg, torch.Tensor)), None)
        size = ELEMENTS_PER_TILE if operand is None else operand.numel()
    return torch.zeros(size, dtype=torch.bfloat16)


class DummyGoldenGenerator:
    def __call__(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)

    def transpose_faces(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)

    def transpose_within_faces(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)

    def transpose_faces_multi_tile(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)

    def transpose_within_faces_multi_tile(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)

    def accumulate_l1(self, *args, **kwargs):
        return _dummy_zeros(*args, **kwargs)


def dummy_golden_generator(cls):
    return DummyGoldenGenerator()


class ProxyMode(Enum):
    LOAD_GOLDEN = 1
    CACHE_GOLDEN = 2


# Proxy is used to allow test infra to only generate stimuli
class GeneratorProxy:
    TEMP_RESULT: ClassVar
    MODE: ClassVar[ProxyMode]

    STIMULI_CACHE_ROOT: ClassVar[Path]

    def __init__(self, wrapped_generator):
        self.wrapped_generator = wrapped_generator

    def __call__(self, *args, **kwds):
        logger.debug(f"Generator object call with mode {GeneratorProxy.MODE}")

        if os.environ.get("PYTEST_CURRENT_TEST", "").startswith(
            "test_fused"
        ) or os.environ.get("PYTEST_CURRENT_TEST", "").startswith("test_zzz_pack"):
            return self.wrapped_generator(*args, **kwds)

        if GeneratorProxy.MODE == ProxyMode.LOAD_GOLDEN:
            stimuli_id = sha256(
                os.environ.get("PYTEST_CURRENT_TEST", "").encode()
            ).hexdigest()
            golden_path = GeneratorProxy.STIMULI_CACHE_ROOT / stimuli_id / "golden.pt"
            result = torch.load(golden_path)
        elif GeneratorProxy.MODE == ProxyMode.CACHE_GOLDEN:
            result = self.wrapped_generator(*args, **kwds)
            # We cache tensor value in TEMP_RESULT when we call Stimuli_Config.save_to_caches
            GeneratorProxy.TEMP_RESULT = result
        else:
            raise ValueError("GeneratorProxy mode not set to a valid value!")

        return result

    def __getattr__(self, name):
        attr = getattr(self.wrapped_generator, name)

        if callable(attr):

            def wrapper(*args, **kwargs):
                logger.debug(f"Wrapper call with mode {GeneratorProxy.MODE}")
                if os.environ.get("PYTEST_CURRENT_TEST", "").startswith(
                    "test_fused"
                ) or os.environ.get("PYTEST_CURRENT_TEST", "").startswith(
                    "test_zzz_pack"
                ):
                    return attr(*args, **kwargs)

                if GeneratorProxy.MODE == ProxyMode.LOAD_GOLDEN:
                    stimuli_id = sha256(
                        os.environ.get("PYTEST_CURRENT_TEST", "").encode()
                    ).hexdigest()
                    golden_path = (
                        GeneratorProxy.STIMULI_CACHE_ROOT / stimuli_id / "golden.pt"
                    )
                    result = torch.load(golden_path)

                elif GeneratorProxy.MODE == ProxyMode.CACHE_GOLDEN:
                    result = attr(*args, **kwargs)
                    # We cache tensor value in TEMP_RESULT when we call Stimuli_Config.save_to_caches
                    GeneratorProxy.TEMP_RESULT = result

                return result

            return wrapper

        return attr

    def __str__(self):
        return str(self.wrapped_generator)

    def __repr__(self):
        return repr(self.wrapped_generator)


def get_golden_proxied(cls):
    """Retrieve the registered golden class instance."""
    if cls not in golden_registry:
        raise KeyError(f"Golden class {cls.__name__} is not registered.")
    return GeneratorProxy(golden_registry[cls])


def quantize_mx_stimuli(
    tensor: torch.Tensor, data_format: DataFormat, num_faces: int = 4
) -> torch.Tensor:
    """
    Quantize MX format stimuli by performing pack→unpack roundtrip.

    This simulates the quantization that occurs when data is stored in MX format
    in L1 memory and then unpacked by hardware. The golden model should use
    quantized values to match what hardware actually sees.

    The L1 layout (flat vs SrcS) does not affect quantization — the same
    scales and FP8 elements are produced regardless of byte arrangement.

    Args:
        tensor: Input tensor (bfloat16 values)
        data_format: MX format (MxFp8R, MxFp8P, or MxFp4)
        num_faces: Number of faces (1, 2, or 4)

    Returns:
        Quantized tensor (bfloat16 values after pack→unpack roundtrip)

    Raises:
        ValueError: If data_format is not an MX format, num_faces is invalid, or tensor size is incorrect
    """
    # Validate data format
    if not data_format.is_mx_format():
        raise ValueError(
            f"quantize_mx_stimuli only supports MX formats, got {data_format}"
        )

    # Validate num_faces
    if num_faces not in [1, 2, 4]:
        raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")

    # Validate tensor size matches expected for num_faces
    elements_per_face = 256
    expected_elements = elements_per_face * num_faces
    actual_elements = tensor.numel()

    if actual_elements < expected_elements:
        raise ValueError(
            f"Tensor has {actual_elements} elements, but need at least {expected_elements} "
            f"for {num_faces} face(s)"
        )

    # Quantize based on format
    match data_format:
        case DataFormat.MxFp8R:
            packed = pack_mxfp8r(tensor, num_faces=num_faces)
            return unpack_mxfp8r(packed, num_faces=num_faces)
        case DataFormat.MxFp8P:
            packed = pack_mxfp8p(tensor, num_faces=num_faces)
            return unpack_mxfp8p(packed, num_faces=num_faces)
        case DataFormat.MxFp4:
            packed = pack_mxfp4(tensor, num_faces=num_faces)
            return unpack_mxfp4(packed, num_faces=num_faces)
        case DataFormat.MxInt8:
            packed = pack_mxint8(tensor, num_faces=num_faces)
            return unpack_mxint8(packed, num_faces=num_faces)
        case DataFormat.MxInt4:
            packed = pack_mxint4(tensor, num_faces=num_faces)
            return unpack_mxint4(packed, num_faces=num_faces)
        case DataFormat.MxInt2:
            packed = pack_mxint2(tensor, num_faces=num_faces)
            return unpack_mxint2(packed, num_faces=num_faces)
        case _:
            # This should never happen due to validation above, but kept for safety
            raise ValueError(f"Unsupported MX format: {data_format}")


def quantize_mx_tensor_chunked(
    tensor: torch.Tensor, data_format: DataFormat
) -> torch.Tensor:
    """
    Quantize MX format tensor by processing in chunks.

    Args:
        tensor: Input tensor (bfloat16 values)
        data_format: MX format (MxFp8R, MxFp8P, or MxFp4)

    Returns:
        Quantized tensor (bfloat16 values)
    """
    tensor = tensor if isinstance(tensor, torch.Tensor) else torch.tensor(tensor)
    tensor_size = tensor.numel()

    if tensor_size == 0:
        return tensor

    # Pre-allocate output tensor for better performance
    quantized = torch.zeros_like(tensor)
    idx = 0
    # FACE_R_DIM support is not implemented yet, so we only support 4 faces for now.
    # Chunk size lookup: (min_size, chunk_size, num_faces)
    chunk_configs = [(1024, 1024, 4), (512, 512, 2), (256, 256, 1)]

    while idx < tensor_size:
        remaining = tensor_size - idx

        # Select chunk configuration based on remaining elements
        for min_size, chunk_size, num_faces in chunk_configs:
            if remaining >= min_size:
                break
        else:
            # Handle case where remaining < 256
            chunk_size, num_faces = 256, 1

        actual_chunk_size = min(chunk_size, remaining)
        chunk = tensor[idx : idx + actual_chunk_size]

        # Pad only if necessary
        if actual_chunk_size < chunk_size:
            padding = torch.zeros(
                chunk_size - actual_chunk_size, dtype=chunk.dtype, device=chunk.device
            )
            chunk = torch.cat([chunk, padding])

        # Quantize chunk
        quantized_chunk = quantize_mx_stimuli(chunk, data_format, num_faces=num_faces)

        # Write directly to output tensor (avoid list append + concat)
        quantized[idx : idx + actual_chunk_size] = quantized_chunk[:actual_chunk_size]
        idx += actual_chunk_size

    return quantized


def quantize_input_to_unpack_format(
    operand: torch.Tensor,
    input_format: Optional[DataFormat],
) -> torch.Tensor:
    """
    Quantize input stimuli to match the values visible after hardware unpack.

    Model Bfp2_b, Bfp4_b, Bfp8_b, Int8, Int4, UInt4, and all MX input formats; pass other formats through.
    """
    if input_format == DataFormat.Int8:
        # Sign-magnitude Int8 cannot represent -128; pack_int8 writes it to L1 as -127.
        return torch.clamp(torch.as_tensor(operand), min=-127)
    if input_format is not None and input_format.is_4bit_integer():
        return torch.clamp(
            torch.as_tensor(operand), *FOUR_BIT_INTEGER_RANGE[input_format]
        )
    if input_format == DataFormat.Bfp2_b:
        return _bfp2b_to_float16b(operand)
    if input_format == DataFormat.Bfp4_b:
        return _bfp4b_to_float16b(operand)
    if input_format == DataFormat.Bfp8_b:
        return _bfp8b_to_float16b(operand)
    if input_format is not None and input_format.is_mx_format():
        return quantize_mx_tensor_chunked(operand, input_format)
    return operand


class SrcFormatModel:
    """
    Source register holds data in TF32 format.

    This class is supposed to model how input data is converted to the source register format.
    """

    @staticmethod
    def to_src_format(format_from: DataFormat, tensor: torch.Tensor) -> torch.Tensor:
        """Returns tuple (matrix_sign, matrix_exponent, matrix_mantissa)"""
        CONVERSION_MAP = {
            DataFormat.Bfp8_b: SrcFormatModel._bfp8b_to_tf32,
            DataFormat.Bfp4_b: SrcFormatModel._bfp8b_to_tf32,
            DataFormat.Bfp2_b: SrcFormatModel._bfp8b_to_tf32,
            DataFormat.Float16_b: SrcFormatModel._fp16b_to_tf32,
            DataFormat.Float16: SrcFormatModel._fp16_to_tf32,
            DataFormat.Tf32: SrcFormatModel._fp32_to_tf32,
            DataFormat.Float32: SrcFormatModel._fp32_to_tf32,
            DataFormat.MxFp8R: SrcFormatModel._mxfp8r_to_tf32,
            DataFormat.MxFp8P: SrcFormatModel._mxfp8p_to_tf32,
            DataFormat.MxFp4: SrcFormatModel._mxfp4_to_tf32,
            DataFormat.MxInt8: SrcFormatModel._mxint8_to_tf32,
            DataFormat.MxInt4: SrcFormatModel._mxint4_to_tf32,
            DataFormat.MxInt2: SrcFormatModel._mxint2_to_tf32,
            DataFormat.Fp8_e4m3: SrcFormatModel._fp8_e4m3_to_tf32,
        }

        # todo: value error

        return CONVERSION_MAP[format_from](tensor)

    @staticmethod
    def _exponent_bias(exponent_width: int) -> int:
        return (1 << (exponent_width - 1)) - 1

    @staticmethod
    def _bfp8b_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PyTorch doesn't natively support bfp8, so it's implemented as bfloat16 in test infra"""

        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _fp16b_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Handles Float16_b (and Bfp8_b)"""

        tensor_raw = tensor.to(torch.bfloat16).view(torch.uint16).to(torch.int64)

        BFP16_MANT_WIDTH = 7
        BFP16_EXP_WIDTH = 8
        BFP16_SIGN_WIDTH = 1

        BFP16_MANT_SHAMT = 0
        BFP16_EXP_SHAMT = BFP16_MANT_WIDTH
        BFP16_SIGN_SHAMT = BFP16_MANT_WIDTH + BFP16_EXP_WIDTH

        BFP16_MANT_MASK = ((1 << BFP16_MANT_WIDTH) - 1) << BFP16_MANT_SHAMT
        BFP16_EXP_MASK = ((1 << BFP16_EXP_WIDTH) - 1) << BFP16_EXP_SHAMT
        BFP16_SIGN_MASK = ((1 << BFP16_SIGN_WIDTH) - 1) << BFP16_SIGN_SHAMT

        sign = (tensor_raw & BFP16_SIGN_MASK) >> BFP16_SIGN_SHAMT
        exp = (tensor_raw & BFP16_EXP_MASK) >> BFP16_EXP_SHAMT
        mant = (tensor_raw & BFP16_MANT_MASK) >> BFP16_MANT_SHAMT

        # apply exponent bias
        exp = exp - SrcFormatModel._exponent_bias(BFP16_EXP_WIDTH)

        # when converting BFPx -> TF32, 3 LSBs are implied 0
        BFP16_TF32_MANT_RIGHT_PAD = 3
        mant = mant << BFP16_TF32_MANT_RIGHT_PAD

        # handle MSB is implied 1
        mant = mant | (1 << (BFP16_MANT_WIDTH + BFP16_TF32_MANT_RIGHT_PAD))

        return (sign, exp, mant)

    @staticmethod
    def _fp16_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Handles Float16"""

        tensor_raw = tensor.to(torch.float16).view(torch.uint16).to(torch.int64)

        FP16_MANT_WIDTH = 10
        FP16_EXP_WIDTH = 5
        FP16_SIGN_WIDTH = 1

        FP16_MANT_SHAMT = 0
        FP16_EXP_SHAMT = FP16_MANT_WIDTH
        FP16_SIGN_SHAMT = FP16_MANT_WIDTH + FP16_EXP_WIDTH

        FP16_MANT_MASK = ((1 << FP16_MANT_WIDTH) - 1) << FP16_MANT_SHAMT
        FP16_EXP_MASK = ((1 << FP16_EXP_WIDTH) - 1) << FP16_EXP_SHAMT
        FP16_SIGN_MASK = ((1 << FP16_SIGN_WIDTH) - 1) << FP16_SIGN_SHAMT

        sign = (tensor_raw & FP16_SIGN_MASK) >> FP16_SIGN_SHAMT
        exp = (tensor_raw & FP16_EXP_MASK) >> FP16_EXP_SHAMT
        mant = (tensor_raw & FP16_MANT_MASK) >> FP16_MANT_SHAMT

        # apply exponent bias
        exp = exp - SrcFormatModel._exponent_bias(FP16_EXP_WIDTH)

        # handle MSB is implied 1
        mant = mant | (1 << FP16_MANT_WIDTH)

        return (sign, exp, mant)

    @staticmethod
    def _fp32_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Handles Float32"""

        tensor_raw = tensor.to(torch.float32).view(torch.uint32).to(torch.int64)

        FP32_MANT_WIDTH = 23
        FP32_EXP_WIDTH = 8
        FP32_SIGN_WIDTH = 1

        FP32_MANT_SHAMT = 0
        FP32_EXP_SHAMT = FP32_MANT_WIDTH
        FP32_SIGN_SHAMT = FP32_MANT_WIDTH + FP32_EXP_WIDTH

        FP32_MANT_MASK = ((1 << FP32_MANT_WIDTH) - 1) << FP32_MANT_SHAMT
        FP32_EXP_MASK = ((1 << FP32_EXP_WIDTH) - 1) << FP32_EXP_SHAMT
        FP32_SIGN_MASK = ((1 << FP32_SIGN_WIDTH) - 1) << FP32_SIGN_SHAMT

        sign = (tensor_raw & FP32_SIGN_MASK) >> FP32_SIGN_SHAMT
        exp = (tensor_raw & FP32_EXP_MASK) >> FP32_EXP_SHAMT
        mant = (tensor_raw & FP32_MANT_MASK) >> FP32_MANT_SHAMT

        FP32_TF32_MANT_RIGHT_TRUNC = 13

        # apply exponent bias
        exp = exp - SrcFormatModel._exponent_bias(FP32_EXP_WIDTH)

        # when converting FP32 -> TF32, 13 LSBs are truncated
        mant = mant >> FP32_TF32_MANT_RIGHT_TRUNC

        # handle MSB is implied 1
        mant = mant | (1 << (FP32_MANT_WIDTH - FP32_TF32_MANT_RIGHT_TRUNC))

        return (sign, exp, mant)

    @staticmethod
    def _mxfp8r_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MXFP8R format (MXFP8 E5M2 variant).

        Golden generators work on the original stimuli data (before compression).
        MXFP8R stimuli are generated as torch.bfloat16, so we delegate to Float16_b conversion.
        The pack/unpack functions handle the MXFP8 compression/decompression separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _mxfp8p_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MXFP8P format (MXFP8 E4M3 variant).

        Golden generators work on the original stimuli data (before compression).
        MXFP8P stimuli are generated as torch.bfloat16, so we delegate to Float16_b conversion.
        The pack/unpack functions handle the MXFP8 compression/decompression separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _mxfp4_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MxFp4 format (MX E2M1 variant).

        Golden generators work on the original stimuli data (before compression).
        MxFp4 stimuli are generated as torch.bfloat16, so we delegate to Float16_b conversion.
        The pack/unpack functions handle the MxFp4 compression/decompression separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _mxint8_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MxInt8 format (signed S1.6 elements with E8M0 block exponent).

        MxInt8 is an L1-only storage format; hardware unpacks it into Float16/Float16_b/TF32
        in the source registers. Golden generators work on the original stimuli stored as
        torch.bfloat16, so we delegate to Float16_b conversion. The pack/unpack functions
        handle the MxInt8 integer-quantization roundtrip separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _mxint4_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MxInt4 format (signed S1.2 elements with E8M0 block exponent).

        L1-only storage format like MxInt8; hardware unpacks to Float16/Float16_b/TF32 in
        the source registers. Stimuli are stored as torch.bfloat16, so we delegate to
        Float16_b conversion. The pack/unpack functions handle the MxInt4 quantization
        roundtrip (2 nibbles per byte) separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _mxint2_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles MxInt2 format (signed S1.0 elements with E8M0 block exponent).

        L1-only storage format like MxInt8/MxInt4; hardware unpacks to
        Float16/Float16_b/TF32 in the source registers. Stimuli are stored as
        torch.bfloat16, so we delegate to Float16_b conversion. The
        pack/unpack functions handle the MxInt2 quantization roundtrip (4
        crumbs per byte) separately.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def _fp8_e4m3_to_tf32(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Handles Fp8_e4m3 format.

        Fp8_e4m3 is an L1-only encoding; hardware converts it to Float16 in source registers.
        Golden generators work on stimuli stored as torch.bfloat16, so we delegate to
        Float16_b conversion for fidelity masking.
        """
        return SrcFormatModel._fp16b_to_tf32(tensor)

    @staticmethod
    def from_src_format(
        data_format: DataFormat,
        tensor: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # int64, int64, int64 tensors
        sign, exp, mant = tensor

        # Convert mantissa with non-implied 1 to fractional value
        TF32_MANT_WIDTH = 10
        frac = mant.to(torch.float32) / (1 << TF32_MANT_WIDTH)

        reassembled = ((-1.0) ** sign) * (2.0**exp) * frac

        torch_format = format_dict.get(data_format, format_dict[DataFormat.Float16_b])
        return reassembled.to(torch_format)


class FidelityMasking:

    def _apply_fidelity_masking(
        self,
        data_format: DataFormat,
        operand_a: torch.Tensor,
        operand_b: torch.Tensor,
        fidelity_iteration: int,
        data_format_b: DataFormat | None = None,
    ):
        """Mask each operand's source-register mantissa down to one fidelity phase's bits.

        *data_format* is SrcA's format and *data_format_b* SrcB's (default: the same). Each
        operand is converted and rebuilt in its own format, so a Float32 SrcB next to a
        Float16_b SrcA keeps its (truncated) TF32 bits instead of being rounded to bf16.
        """
        if data_format_b is None:
            data_format_b = data_format
        if (fidelity_iteration < 0) or (fidelity_iteration > 3):
            raise ValueError(f"Invalid fidelity iteration: {fidelity_iteration}")

        if get_chip_architecture() == ChipArchitecture.QUASAR:
            FP_FIDELITY_ITER_MASK = [
                (0b11111111000, 0b11111111000),
                (0b00000000111, 0b11111111000),
                (0b11111111000, 0b00000000111),
                (0b00000000111, 0b00000000111),
            ]
        else:
            FP_FIDELITY_ITER_MASK = [
                (0b11111000000, 0b11111110000),
                (0b00000111110, 0b11111110000),
                (0b11111000000, 0b00000001111),
                (0b00000111110, 0b00000001111),
            ]

        sign_a, exp_a, mant_a = SrcFormatModel.to_src_format(data_format, operand_a)
        sign_b, exp_b, mant_b = SrcFormatModel.to_src_format(data_format_b, operand_b)

        fidelity_mask_a, fidelity_mask_b = FP_FIDELITY_ITER_MASK[fidelity_iteration]

        mant_a = mant_a & fidelity_mask_a
        mant_b = mant_b & fidelity_mask_b

        repack_a = SrcFormatModel.from_src_format(data_format, (sign_a, exp_a, mant_a))
        repack_b = SrcFormatModel.from_src_format(
            data_format_b, (sign_b, exp_b, mant_b)
        )

        return repack_a, repack_b


def to_tensor(operand, data_format):
    torch_format = format_dict.get(data_format)
    return operand.clone().detach().to(torch_format)


def transpose_tensor(tensor):
    """Transpose a PyTorch tensor.
    Args:
        tensor: Input PyTorch tensor to transpose
    Returns:
        torch.Tensor: Transposed tensor
    """
    return tensor.T


@register_golden
class TransposeGolden:
    def _to_format(self, operand, data_format):
        """Convert to data_format, saturating integers like the packer does instead of wrapping."""
        if operand.dtype == torch.int8:
            operand = torch.clamp(operand, min=-127)
        if data_format.is_integer() and operand.dtype != format_dict[data_format]:
            return saturate_integer(operand, data_format)
        return to_tensor(operand, data_format)

    def _quantize_transpose_input(self, operand, data_format):
        """Quantize input before transposing to match hardware unpack behavior.

        Hardware unpacks BFP data using the original (pre-transpose) block structure,
        then transposes. So quantization must happen before the transpose.
        """
        if data_format == DataFormat.Bfp4_b:
            return _bfp4b_to_float16b(operand)
        elif data_format == DataFormat.Bfp8_b:
            return _bfp8b_to_float16b(operand)
        return operand

    def transpose_within_faces(
        self,
        operand,
        data_format: DataFormat,
        input_dimensions: list[int] = [32, 32],
        num_faces: int = 4,
    ):
        """Transpose a tile tensor by transposing within each face.
        A tile tensor consists of faces, each face is always 16x16 = 256 elements.
        For num_faces < 4, we process only the first num_faces faces from the tensor.
        Args:
            operand: Input tensor to transpose
            data_format: Data format for the result
            input_dimensions: Input tensor dimensions (for compatibility)
            num_faces: Number of faces in the tile (1, 2, or 4)
        Returns:
            torch.Tensor: Tensor with each face transposed, result size = num_faces * 256
        """
        if num_faces not in [1, 2, 4]:
            raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")

        tensor = self._to_format(operand, data_format)
        tensor = self._quantize_transpose_input(tensor, data_format)
        torch_format = format_dict[data_format]

        # Each face is always 16x16 = 256 elements
        face_size = ELEMENTS_PER_FACE
        face_dim = FACE_DIM
        elements_per_tile_needed = face_size * num_faces

        # Select first N faces
        tensor_to_process = tensor[:elements_per_tile_needed]

        # Split into faces and transpose each face individually
        faces = tensor_to_process.view(num_faces, face_dim, face_dim)
        transposed_faces = faces.transpose(-2, -1)
        result = transposed_faces.flatten().to(torch_format)

        return result

    def transpose_faces(
        self,
        operand,
        data_format: DataFormat,
        input_dimensions: list[int] = [32, 32],
        num_faces: int = 4,
    ):
        """Transpose the arrangement of faces in a tile tensor.
        Treats each face as a single element and transposes their arrangement.

        For 4 faces arranged as:
        f0 f1
        f2 f3
        After transposition:
        f0 f2
        f1 f3

        For 2 faces: f0, f1 -> f0, f1 (no change in linear arrangement)
        For 1 face: f0 -> f0 (identity operation)

        Args:
            operand: Input tensor to transpose
            data_format: Data format for the result
            input_dimensions: Input tensor dimensions (for compatibility)
            num_faces: Number of faces in the tile (1, 2, or 4)
        Returns:
            torch.Tensor: Tensor with faces rearranged in transposed order
        """
        if num_faces not in [1, 2, 4]:
            raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")

        torch_format = format_dict[data_format]
        tensor = self._to_format(operand, data_format)
        tensor = self._quantize_transpose_input(tensor, data_format)

        total_elements = ELEMENTS_PER_FACE * num_faces
        tensor = tensor[:total_elements]

        if num_faces == 4:
            # Reorder faces: f0, f1, f2, f3 -> f0, f2, f1, f3
            faces = torch.tensor_split(tensor, 4)
            tensor = torch.cat([faces[0], faces[2], faces[1], faces[3]])

        return tensor.to(torch_format)

    def _transpose_multi_tile(
        self,
        operand: torch.Tensor,
        data_format: DataFormat,
        num_tiles: int,
        within_faces: bool,
        tilize: bool = False,
        untilize: bool = False,
        input_dimensions: tuple[int, int] = (32, 32),
    ) -> torch.Tensor:
        # Input validation
        if num_tiles <= 0:
            raise ValueError(f"num_tiles must be positive, got {num_tiles}")

        # Convert and prepare tensor
        tensor = self._to_format(operand, data_format)

        # Apply tilization if requested
        if tilize:
            tilize_fn = get_golden_generator(TilizeGolden)
            tensor = tilize_fn(tensor, input_dimensions, data_format).flatten()

        # Validate tensor dimensions
        total_elements = tensor.numel()
        expected_elements = num_tiles * ELEMENTS_PER_TILE
        if total_elements != expected_elements:
            raise ValueError(
                f"Tensor size mismatch: got {total_elements} elements for {num_tiles} tiles. "
                f"Expected {expected_elements} elements "
                f"({num_tiles} tiles × {ELEMENTS_PER_TILE} elements/tile)"
            )

        tensor = self._quantize_transpose_input(tensor, data_format)
        faces = tensor.reshape(
            num_tiles, MAX_NUM_FACES_R_DIM, MAX_NUM_FACES_C_DIM, FACE_DIM, FACE_DIM
        )
        axes = (0, 1, 2, 4, 3) if within_faces else (0, 2, 1, 3, 4)
        result = faces.permute(axes).reshape(-1)

        # Apply untilization if requested
        if untilize:
            untilize_fn = get_golden_generator(UntilizeGolden)
            result = untilize_fn(result, data_format, input_dimensions).flatten()

        return result.to(format_dict[data_format])

    def transpose_faces_multi_tile(
        self,
        operand: torch.Tensor,
        data_format: DataFormat,
        num_tiles: int,
        tilize: bool = False,
        untilize: bool = False,
        input_dimensions: tuple[int, int] = (32, 32),
    ) -> torch.Tensor:
        """
        Transpose face arrangements across multiple tiles in a tensor.

        This function applies face transposition to each 32×32 tile in a multi-tile tensor.
        Each tile contains 1024 elements arranged as 4 faces of 256 elements each.
        The operation rearranges the faces within each tile.

        Args:
            operand: Input tensor containing concatenated tiles to transpose
            data_format: Target data format for the result tensor
            num_tiles: Number of 32×32 tiles in the input tensor (must be positive)
            tilize: If True, applies tilization preprocessing to the input
            untilize: If True, applies untilization postprocessing to the result
            input_dimensions: Overall input matrix dimensions as (rows, cols)

        Returns:
            Tensor with face arrangements transposed for all tiles

        Raises:
            ValueError: If tensor size doesn't match expected size for num_tiles
            ValueError: If num_tiles is not positive

        Example:
            >>> # Process 4 tiles with face transposition
            >>> result = obj.transpose_faces_multi_tile(
            ...     tensor, "bfloat16", num_tiles=4, tilize=True
            ... )
        """
        return self._transpose_multi_tile(
            operand=operand,
            data_format=data_format,
            num_tiles=num_tiles,
            within_faces=False,
            tilize=tilize,
            untilize=untilize,
            input_dimensions=input_dimensions,
        )

    def transpose_within_faces_multi_tile(
        self,
        operand: torch.Tensor,
        data_format: DataFormat,
        num_tiles: int,
        tilize: bool = False,
        untilize: bool = False,
        input_dimensions: tuple[int, int] = (32, 32),
    ) -> torch.Tensor:
        """Transpose elements within each face, independently, across *num_tiles* tiles.

        Each 32x32 tile holds 4 faces of 256 elements; the transposition reorders elements
        inside a face and never crosses a face boundary. *tilize* / *untilize* pre- and
        post-process the input and result. Raises ValueError if *num_tiles* is not positive
        or the tensor size does not match it.
        """
        return self._transpose_multi_tile(
            operand=operand,
            data_format=data_format,
            num_tiles=num_tiles,
            within_faces=True,
            tilize=tilize,
            untilize=untilize,
            input_dimensions=input_dimensions,
        )


@register_golden
class MatmulGolden(FidelityMasking):

    MATH_FIDELITY_TO_ITER_COUNT = {
        MathFidelity.LoFi: 0,
        MathFidelity.HiFi2: 1,
        MathFidelity.HiFi3: 2,
        MathFidelity.HiFi4: 3,
    }

    @staticmethod
    def _convert_block_float_inputs(
        operand1,
        operand2,
        input_A_format: DataFormat,
        input_B_format: DataFormat,
        input_A_dimensions,
        input_B_dimensions,
        tilize: bool,
    ):
        if input_A_format == DataFormat.Bfp8_b:
            dims = input_A_dimensions if tilize else None
            operand1 = _bfp8b_to_float16b(operand1, dims)
        if input_B_format == DataFormat.Bfp8_b:
            dims = input_B_dimensions if tilize else None
            operand2 = _bfp8b_to_float16b(operand2, dims)
        if input_A_format == DataFormat.Bfp4_b:
            dims = input_A_dimensions if tilize else None
            operand1 = _bfp4b_to_float16b(operand1, dims)
        if input_B_format == DataFormat.Bfp4_b:
            dims = input_B_dimensions if tilize else None
            operand2 = _bfp4b_to_float16b(operand2, dims)
        if input_A_format == DataFormat.Bfp2_b:
            dims = input_A_dimensions if tilize else None
            operand1 = _bfp2b_to_float16b(operand1, dims)
        if input_B_format == DataFormat.Bfp2_b:
            dims = input_B_dimensions if tilize else None
            operand2 = _bfp2b_to_float16b(operand2, dims)

        return operand1, operand2

    @staticmethod
    def _resolve_matmul_dimensions(input_A_dimensions, input_B_dimensions):
        M, K1 = input_A_dimensions[0], input_A_dimensions[1]
        K2, N = input_B_dimensions[0], input_B_dimensions[1]

        if K1 != K2:
            raise AssertionError(
                f"Matrix dimensions incompatible: A[{M},{K1}] × B[{K2},{N}]"
            )

        return M, K1, K2, N, [M, N]

    def _get_fidelity_iters(self, math_fidelity):
        fidelity_iter_count = self.MATH_FIDELITY_TO_ITER_COUNT[math_fidelity]
        if fidelity_iter_count == 3:
            return [None]
        return list(range(fidelity_iter_count + 1))

    @staticmethod
    def _src_register_format(
        input_format: Optional[DataFormat], data_format: DataFormat
    ) -> DataFormat:
        """The format an operand holds in its source register, for the default float path.

        Float16 and Float16_b unpack to source registers unchanged, whatever the output format.
        Other inputs keep *data_format*: block floats are already bf16 values here, and a
        Float32 input's source format depends on dest_acc, which this golden is not given.
        """
        if input_format in (DataFormat.Float16, DataFormat.Float16_b):
            return input_format
        return data_format

    def _prepare_fidelity_operands(
        self,
        operand1,
        operand2,
        fidelity_format: DataFormat,
        fidelity_iter: Optional[int],
        fidelity_format_2: Optional[DataFormat] = None,
    ):
        """*fidelity_format* is operand1's source format, *fidelity_format_2* operand2's (default: the same)."""
        if fidelity_format_2 is None:
            fidelity_format_2 = fidelity_format
        t1 = to_tensor(operand1, fidelity_format)
        t2 = to_tensor(operand2, fidelity_format_2)
        if fidelity_iter is not None:
            # The Tensix matmul swaps its operands through the source registers (lhs into
            # SrcB, rhs into SrcA) and the fidelity masks are per-source and asymmetric, so
            # feed (rhs, lhs) into the masking and unswap the result -- each operand is then
            # masked as the source register it actually lands in.
            t2, t1 = self._apply_fidelity_masking(
                fidelity_format_2,
                t2,
                t1,
                fidelity_iter,
                data_format_b=fidelity_format,
            )
        return t1, t2

    def __call__(
        self,
        operand1,
        operand2,
        data_format,
        math_fidelity,
        input_A_dimensions=None,
        input_B_dimensions=None,
        tilize: bool = False,
        input_A_format: DataFormat = None,
        input_B_format: DataFormat = None,
        math_format: Optional[DataFormat] = None,
        dest_acc: Optional[DestAccumulation] = None,
    ):
        # Route MX outputs through the KT-chunked path that honors math_format
        # and dest_acc. The default path does a single fp32-internal torch.matmul
        # which can disagree with HW's apparent per-KT-tile rounding once results land
        # near MxInt2/MxInt4 quantization bin boundaries.
        if data_format.is_mx_format():
            return self._matmul_mx(
                operand1,
                operand2,
                data_format,
                math_fidelity,
                input_A_dimensions,
                input_B_dimensions,
                tilize,
                input_A_format,
                input_B_format,
                math_format,
                dest_acc,
            )

        if data_format.is_integer():
            return self._matmul_integer(
                operand1,
                operand2,
                data_format,
                input_A_dimensions,
                input_B_dimensions,
                tilize,
                input_A_format,
                input_B_format,
            )

        return self._matmul_default(
            operand1,
            operand2,
            data_format,
            math_fidelity,
            input_A_dimensions,
            input_B_dimensions,
            tilize,
            input_A_format,
            input_B_format,
            math_format,
            dest_acc,
        )

    # Integer matmul is LoFi-only on Quasar.
    def _matmul_integer(
        self,
        operand1,
        operand2,
        data_format,
        input_A_dimensions,
        input_B_dimensions,
        tilize: bool,
        input_A_format: DataFormat = None,
        input_B_format: DataFormat = None,
    ):
        M, K1, K2, N, _ = self._resolve_matmul_dimensions(
            input_A_dimensions, input_B_dimensions
        )

        t1 = to_tensor(operand1, input_A_format).view(M, K1)
        t2 = to_tensor(operand2, input_B_format).view(K2, N)

        res = saturate_integer(
            torch.matmul(t1.to(torch.int64), t2.to(torch.int64)).view(M * N),
            data_format,
        )

        if tilize:
            res = tilize_block(
                res,
                dimensions=(input_A_dimensions[0], input_B_dimensions[1]),
                stimuli_format=data_format,
            ).flatten()
        return res

    def _matmul_default(
        self,
        operand1,
        operand2,
        data_format,
        math_fidelity,
        input_A_dimensions,
        input_B_dimensions,
        tilize: bool,
        input_A_format: DataFormat,
        input_B_format: DataFormat,
        math_format: Optional[DataFormat],
        dest_acc: Optional[DestAccumulation],
    ):
        torch_format = format_dict[data_format]
        math_format = math_format or data_format
        math_torch_format = format_dict[math_format]

        operand1, operand2 = self._convert_block_float_inputs(
            operand1,
            operand2,
            input_A_format,
            input_B_format,
            input_A_dimensions,
            input_B_dimensions,
            tilize,
        )

        # Handle multi-tile matmul with different operand dimensions
        if input_A_dimensions is not None and input_B_dimensions is not None:
            # Multi-tile matmul: A[M,K] × B[K,N] = C[M,N]
            M, K1, K2, N, output_dimensions = self._resolve_matmul_dimensions(
                input_A_dimensions, input_B_dimensions
            )

        fidelity_iters = self._get_fidelity_iters(math_fidelity)
        res: Optional[torch.Tensor] = None
        # Operands keep their source-register formats; only the result takes data_format.
        src_format_1 = self._src_register_format(input_A_format, data_format)
        src_format_2 = self._src_register_format(input_B_format, data_format)

        for fidelity_iter in fidelity_iters:
            t1, t2 = self._prepare_fidelity_operands(
                operand1, operand2, src_format_1, fidelity_iter, src_format_2
            )
            if t1.dtype != torch_format or t2.dtype != torch_format:
                # Multiply wide, so the product is not first rounded to either source format.
                t1, t2 = t1.to(torch.float32), t2.to(torch.float32)
            t1, t2 = t1.view(M, K1), t2.view(K2, N)
            if dest_acc == DestAccumulation.No and math_format in (
                DataFormat.Float16,
                DataFormat.Float16_b,
            ):
                # Quasar stores the accumulator at Dest width between K tiles.
                # Model that boundary explicitly; one fp32 torch.matmul over a
                # deep K otherwise hides the rounding exercised by the kernel.
                # The product and the add stay wide and round once, as the
                # heavyweight Dest model does.
                partial = torch.zeros((M, N), dtype=math_torch_format)
                for k0 in range(0, K1, TILE_DIM):
                    product = torch.matmul(
                        t1[:, k0 : k0 + TILE_DIM].to(torch.float64),
                        t2[k0 : k0 + TILE_DIM, :].to(torch.float64),
                    )
                    partial = (partial.to(torch.float64) + product).to(
                        math_torch_format
                    )
                partial = partial.flatten().to(torch_format)
            else:
                partial = (
                    torch.matmul(t1, t2)
                    .view(output_dimensions[0] * output_dimensions[1])
                    .to(torch_format)
                )
            if res is None:
                res = partial
            else:
                res += partial

        if tilize:
            res = tilize_block(
                res,
                dimensions=(input_A_dimensions[0], input_B_dimensions[1]),
                stimuli_format=data_format,
            ).flatten()
        return res

    def _matmul_mx(
        self,
        operand1,
        operand2,
        data_format,
        math_fidelity,
        input_A_dimensions,
        input_B_dimensions,
        tilize: bool,
        input_A_format: DataFormat,
        input_B_format: DataFormat,
        math_format: Optional[DataFormat],
        dest_acc: Optional[DestAccumulation],
    ):
        math_format = math_format or data_format
        result_format = math_format if data_format.is_mx_format() else data_format
        result_torch_format = format_dict[result_format]

        operand1, operand2 = self._convert_block_float_inputs(
            operand1,
            operand2,
            input_A_format,
            input_B_format,
            input_A_dimensions,
            input_B_dimensions,
            tilize,
        )

        # Handle multi-tile matmul with different operand dimensions
        if input_A_dimensions is not None and input_B_dimensions is not None:
            # Multi-tile matmul: A[M,K] × B[K,N] = C[M,N]
            M, K1, K2, N, output_dimensions = self._resolve_matmul_dimensions(
                input_A_dimensions, input_B_dimensions
            )

        fidelity_iters = self._get_fidelity_iters(math_fidelity)

        math_torch_format = format_dict[math_format]
        use_fp16_acc = dest_acc == DestAccumulation.No and math_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        )

        def _matmul_blocked(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            if not use_fp16_acc:
                return torch.matmul(a, b).to(result_torch_format)

            # Quasar matmul probably accumulates per KT tile (32 elements), so match KT_DIM chunking
            # to avoid extra rounding compared to HW.
            k_tile = TILE_DIM if K1 >= TILE_DIM else K1

            acc = torch.zeros((M, N), dtype=math_torch_format)
            for k0 in range(0, K1, k_tile):
                a_block = a[:, k0 : k0 + k_tile].to(math_torch_format)
                b_block = b[k0 : k0 + k_tile, :].to(math_torch_format)
                acc += torch.matmul(a_block, b_block)
            return acc.to(result_torch_format)

        def _accumulate(
            acc: Optional[torch.Tensor], value: torch.Tensor
        ) -> torch.Tensor:
            if acc is None:
                return value
            if use_fp16_acc:
                return (acc + value).to(result_torch_format)
            return acc + value

        res: Optional[torch.Tensor] = None

        for fidelity_iter in fidelity_iters:
            t1, t2 = self._prepare_fidelity_operands(
                operand1, operand2, math_format, fidelity_iter
            )
            t1, t2 = t1.view(M, K1), t2.view(K2, N)
            res = _accumulate(
                res,
                _matmul_blocked(t1, t2).view(
                    output_dimensions[0] * output_dimensions[1]
                ),
            )

        if tilize:
            tilize_format = result_format if data_format.is_mx_format() else data_format
            res = tilize_block(
                res,
                dimensions=(input_A_dimensions[0], input_B_dimensions[1]),
                stimuli_format=tilize_format,
            ).flatten()
        return res


@register_golden
class BroadcastGolden:
    """
    Golden generator for broadcast operations (Scalar, Column, Row).

    Broadcasts operand values according to the specified broadcast type:
    - Scalar: Takes first element of each tile and broadcasts it across entire output tile
    - Column: Broadcasts column values across rows (every face in a face row uses the column of
      the left face of that row; for 32x32, faces 0-1 use face 0 and faces 2-3 use face 2)
    - Row: Broadcasts row values down columns (every face in a face column uses row 0 of the top
      face of that column; for 32x32, faces 0/2 use face 0 and faces 1/3 use face 1)

    The face grid comes from num_faces_r_dim / num_faces_c_dim. When they are not given, it is
    derived from num_faces the legacy way (2 faces = 1x2), so 32x16 tiles must pass the grid.

    Output size = tile_cnt * num_faces * (face_r_dim * 16) elements.
    """

    def __call__(
        self,
        broadcast_type,
        operand,
        data_format,
        num_faces: int = 4,
        tile_cnt: int = 1,
        face_r_dim: int = 16,
        input_format: DataFormat = None,
        num_faces_r_dim: int = None,
        num_faces_c_dim: int = None,
    ):
        if broadcast_type not in (
            BroadcastType.Scalar,
            BroadcastType.Column,
            BroadcastType.Row,
        ):
            raise ValueError(f"Unsupported broadcast type: {broadcast_type}")
        if num_faces not in (1, 2, 4):
            raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")
        if tile_cnt <= 0 or face_r_dim <= 0:
            raise ValueError("tile_cnt and face_r_dim must be positive")

        if (num_faces_r_dim is None) != (num_faces_c_dim is None):
            raise ValueError(
                "Pass both num_faces_r_dim and num_faces_c_dim, or neither "
                f"(got num_faces_r_dim={num_faces_r_dim}, num_faces_c_dim={num_faces_c_dim})"
            )
        if num_faces_r_dim is None:
            num_faces_r_dim = 2 if num_faces == 4 else 1
            num_faces_c_dim = 1 if num_faces == 1 else 2
        if num_faces_r_dim * num_faces_c_dim != num_faces:
            raise ValueError(
                f"Face grid {num_faces_r_dim}x{num_faces_c_dim} does not match num_faces={num_faces}"
            )

        # Hold the operand in its own format, not the output's. The hardware unpacks src_B from
        # its L1 encoding and broadcasts that, so quantizing to the output format here rounds the
        # value before any of it is picked: a Float16 operand into a bfloat16-backed output --
        # every MX format among them -- loses three mantissa bits it never loses on the device.
        torch_format = format_dict[input_format or data_format]

        # Convert input to tensor
        if isinstance(operand, torch.Tensor):
            input_flat = operand.flatten().to(torch_format)
        else:
            input_flat = torch.tensor(operand, dtype=torch_format).flatten()

        # Quantize input tile-by-tile BEFORE extracting broadcast values.
        # The hardware unpacks src_B from its L1 encoding before applying the broadcast,
        # so quantization must be based on the original (non-broadcast) tile rows.
        format_for_quant = input_format or data_format
        if format_for_quant == DataFormat.Bfp2_b:
            input_flat = _bfp2b_to_float16b(input_flat)
        elif format_for_quant == DataFormat.Bfp4_b:
            input_flat = _bfp4b_to_float16b(input_flat)
        elif format_for_quant == DataFormat.Bfp8_b:
            input_flat = _bfp8b_to_float16b(input_flat)
        elif format_for_quant.is_mx_format():
            input_flat = quantize_mx_tensor_chunked(input_flat, format_for_quant)

        # Calculate output size based on variable face dimensions
        elements_per_tile = face_r_dim * FACE_DIM * num_faces

        tiles = input_flat[: tile_cnt * elements_per_tile].reshape(
            tile_cnt, num_faces_r_dim, num_faces_c_dim, face_r_dim, FACE_DIM
        )
        if broadcast_type == BroadcastType.Scalar:
            source = tiles[:, :1, :1, :1, :1]
        elif broadcast_type == BroadcastType.Column:
            source = tiles[:, :, :1, :, :1]
        else:
            source = tiles[:, :1, :, :1, :]
        return (
            source.expand_as(tiles)
            .clone(memory_format=torch.contiguous_format)
            .view(-1)
        )


@register_golden
class DataCopyGolden:
    def __call__(
        self,
        operand1,
        data_format,
        num_faces: int = 4,
        input_dimensions: list[int] = [32, 32],
        face_r_dim: int = 16,  # Default to 16 for backward compatibility
        input_format=None,
        tile_shape=None,
    ):
        torch_format = format_dict[data_format]

        # Quantize input to match what hardware actually sees after unpack from L1.
        operand1 = quantize_input_to_unpack_format(operand1, input_format)

        height, width = input_dimensions[0], input_dimensions[1]

        # Tile count: tile_shape gives the real geometry, required for full-width tiny
        # tiles (e.g. 16x32, num_faces=2), where face_r_dim is still 16 but the tensor
        # packs into more, smaller tiles than the 32x32 assumption below would compute.
        # face_r_dim < 16 is the legacy partial-face path (one tile); otherwise assume
        # standard 32x32 tiles (backward compatible).
        if tile_shape is not None:
            tile_rows = tile_shape.total_row_dim()
            tile_cols = tile_shape.total_col_dim()
            tile_cnt = (height // tile_rows) * (width // tile_cols)
        elif face_r_dim < 16:
            tile_cnt = 1
        else:
            tile_cnt = (height // 32) * (width // 32)

        # Calculate elements based on variable face dimensions
        # Each face is face_r_dim × 16, and we have num_faces
        elements_per_tile_needed = face_r_dim * FACE_DIM * num_faces

        # Convert input to tensor if needed
        if not isinstance(operand1, torch.Tensor):
            operand1 = torch.tensor(operand1, dtype=torch_format)

        # Determine actual tile size from input:
        # If input is sized for partial faces (num_faces < 4), use elements_per_tile_needed
        # Otherwise use full tile size
        total_elements = operand1.numel()
        expected_partial_size = tile_cnt * elements_per_tile_needed

        if total_elements == expected_partial_size:
            # Input is already sized for num_faces, just pass through
            tile_size = elements_per_tile_needed
        else:
            # Input has full tiles, need to select elements
            tile_size = height * width // tile_cnt if tile_cnt > 0 else height * width

        reshaped = operand1.view(tile_cnt, tile_size)
        selected = reshaped[:, :elements_per_tile_needed]
        result = selected.flatten()

        # Ensure result is in correct format if not already
        if result.dtype != torch_format:
            if data_format.is_integer():
                result = saturate_integer(result, data_format)
            else:
                result = result.to(torch_format)

        # Apply BFP output quantization round-trip to match hardware behaviour
        if data_format in (DataFormat.Bfp4_b, DataFormat.Bfp8_b, DataFormat.Bfp2_b):
            result_t = (
                result.float()
                if isinstance(result, torch.Tensor)
                else torch.tensor(result, dtype=torch.float32)
            )
            flat = result_t.ravel()
            if num_faces == 4:
                data = tilize_block(
                    flat, input_dimensions, DataFormat.Float16_b
                ).ravel()
                dims = input_dimensions
            else:
                data = flat
                dims = None
            if data_format == DataFormat.Bfp4_b:
                result = _bfp4b_to_float16b(data, dims)
            elif data_format == DataFormat.Bfp2_b:
                result = _bfp2b_to_float16b(data, dims)
            else:
                result = _bfp8b_to_float16b(data, dims)

        # Final FTZ pass: hardware always flushes subnormals to zero. The BFP
        # helpers no longer FTZ internally, so funnel every output (BFP, MX,
        # plain FP) through the centralised FTZ to match silicon behaviour.
        return _apply_ftz(result, data_format)


@register_golden
class TypecastGolden:
    """Golden generator for the SFPU typecast operation.

    Models the production flow (copy_tile -> typecast_tile -> pack) over the same
    unpack->Dest->pack path as DataCopyGolden: elementwise, read back row-major, so the
    conversion applies no tilization. Covers the full ttnn matrix over float, integer and
    block-float (Bfp8_b / Bfp4_b) source/destination dtypes:
      * block-float input round-trips through ``quantize_input_to_unpack_format``, matching
        what the SFPU sees;
      * float/int -> integer: truncate toward zero for every integer destination; UInt8 keeps
        the low byte, others clamp to the dest range;
      * -> plain float: value-preserving cast;
      * -> block-float: tilized into 16-element BFP blocks, through the packer's
        shared-exponent quantization, untilized back to row-major (as DataCopyGolden).
    """

    _BLOCK_FLOAT_FORMATS = (
        DataFormat.Bfp8_b,
        DataFormat.Bfp4_b,
        DataFormat.Bfp2_b,
    )

    def __call__(
        self,
        operand,
        input_format: DataFormat,
        output_format: DataFormat,
        input_dimensions: list[int] = [32, 32],
    ):
        operand = quantize_input_to_unpack_format(operand, input_format)
        if not isinstance(operand, torch.Tensor):
            operand = torch.tensor(operand)

        operand = operand.flatten()

        if output_format.is_integer():
            if input_format.is_integer():
                values = operand.to(torch.int64)
            else:
                # Every integer destination truncates toward zero.
                values = torch.trunc(operand.float()).to(torch.int64)
            result = self._to_integer(values, output_format)
        elif output_format in self._BLOCK_FLOAT_FORMATS:
            result = self._to_block_float(
                operand.float(), output_format, input_dimensions
            )
        else:
            result = self._to_float(operand.float(), output_format)

        return _apply_ftz(result, output_format).flatten()

    @staticmethod
    def _to_integer(values: torch.Tensor, output_format: DataFormat) -> torch.Tensor:
        out_torch = format_dict[output_format]
        if output_format == DataFormat.UInt8:
            # Hardware keeps the low 8 bits (two's complement wrap).
            return (values % 256).to(out_torch)
        if output_format == DataFormat.UInt16:
            return torch.clamp(values, 0, 65535).to(out_torch)
        if output_format == DataFormat.UInt32:
            return torch.clamp(values, 0, 2**32 - 1).to(out_torch)
        if output_format == DataFormat.Int32:
            # +1 on the min: hardware uses sign-magnitude representation.
            return torch.clamp(values, -(2**31 - 1), 2**31 - 1).to(out_torch)
        return saturate_integer(values, output_format)

    @staticmethod
    def _to_float(values: torch.Tensor, output_format: DataFormat) -> torch.Tensor:
        return values.to(format_dict[output_format])

    @staticmethod
    def _to_block_float(
        values: torch.Tensor,
        output_format: DataFormat,
        input_dimensions: list[int],
    ) -> torch.Tensor:
        """Quantize fp values to a block-float output, matching the packer.

        The packer computes one shared exponent per 16 contiguous datums in
        Dest (i.e. per face row), so the values are first tilized into that
        layout, quantized to the target BFP width, then untilized back to the
        row-major order the device result is read back in.
        """
        data = tilize_block(
            values.ravel(), input_dimensions, DataFormat.Float16_b
        ).ravel()
        if output_format == DataFormat.Bfp4_b:
            return _bfp4b_to_float16b(data, input_dimensions)
        if output_format == DataFormat.Bfp2_b:
            return _bfp2b_to_float16b(data, input_dimensions)
        return _bfp8b_to_float16b(data, input_dimensions)


@register_golden
class PackGolden:
    """
    Golden generator for pack operations with optional ReLU activation.
    This is similar to DataCopyGolden but includes support for ReLU configuration.
    It's implemented as a separate class to allow future pack testing extensions
    without affecting DataCopyGolden.
    """

    def __call__(
        self,
        operand1,
        data_format,
        num_faces: int = 4,
        input_dimensions: list[int] = [32, 32],
        face_r_dim: int = 16,
    ):
        if num_faces not in [1, 2, 4]:
            raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")

        torch_format = format_dict[data_format]

        height, width = input_dimensions[0], input_dimensions[1]

        tile_cnt = (height // 32) * (width // 32)
        tile_size = height * width // tile_cnt

        # Calculate elements based on variable face dimensions
        # Each face is face_r_dim × 16, and we have num_faces
        elements_per_tile_needed = face_r_dim * FACE_DIM * num_faces

        if not isinstance(operand1, torch.Tensor):
            operand1 = torch.tensor(operand1, dtype=torch_format)

        result = operand1.view(tile_cnt, tile_size)[
            :, :elements_per_tile_needed
        ].reshape(-1)

        if result.dtype != torch_format:
            if data_format.is_integer():
                result = saturate_integer(result, data_format)
            else:
                result = result.to(torch_format)

        return result

    @staticmethod
    def get_relu_mode_and_threshold_bits(
        relu_type: PackerReluType,
        relu_threshold: float,
        intermediate_format: DataFormat,
    ) -> tuple[PackerReluType, int]:
        """
        Return (mode, threshold_bits) for use with RELU_CONFIG and golden.
        threshold_bits is 0 for NO_RELU and ZERO_RELU.
        """
        if relu_type in [
            PackerReluType.MinThresholdRelu,
            PackerReluType.MaxThresholdRelu,
        ]:
            threshold_bits = PackGolden._encode_threshold_to_bits(
                relu_threshold, intermediate_format
            )
            return (relu_type, threshold_bits)
        return (relu_type, 0)

    @staticmethod
    def generate_relu_config(
        relu_type: PackerReluType,
        relu_threshold: float,
        intermediate_format: DataFormat,
    ) -> int:
        """
        Generate a 32-bit ReLU configuration value.
        Args:
            relu_type: The ReLU type (NO_RELU, ZERO_RELU, MIN_THRESHOLD_RELU, MAX_THRESHOLD_RELU)
            relu_threshold: The threshold value (default 0.0, ignored for NO_RELU and ZERO_RELU)
            intermediate_format: The intermediate data format (determines FP16 vs BF16 encoding)
        Returns:
            int: 32-bit ReLU configuration value with type in lower 2 bits and threshold in upper 16 bits
        """
        mode, threshold_bits = PackGolden.get_relu_mode_and_threshold_bits(
            relu_type, relu_threshold, intermediate_format
        )
        return pack_relu_config(mode, threshold_bits)

    @staticmethod
    def _encode_threshold_to_bits(
        threshold: float, intermediate_format: DataFormat
    ) -> int:
        # FP16, FP8, BFP8a (Bfp8), BFP4a, BFP2a use FP16 interpretation
        # TODO: Add more formats once available
        fp16_formats = [DataFormat.Float16, DataFormat.Bfp8]

        if intermediate_format in fp16_formats:
            return (
                torch.tensor(threshold, dtype=torch.float16).view(torch.uint16).item()
            )
        else:
            # For Float32, Float16_b, and other BF16-compatible formats:
            # Encode as BF16 (upper 16 bits of FP32)
            # HW requires BF16/FP16 threshold in 16-bit field for both FP16 and FP32 pack_src
            # For FP32 dest (EN_32BIT_DEST), C++ shifts this left by 16 to reconstruct full FP32 value
            fp32_bits = struct.unpack(">I", struct.pack(">f", threshold))[0]
            return (fp32_bits >> 16) & 0xFFFF

    @staticmethod
    def _decode_threshold_from_bits(
        threshold_bits: int, intermediate_format: DataFormat
    ) -> float:
        # FP16, FP8, BFP8a (Bfp8), BFP4a, BFP2a use FP16 interpretation
        # TODO: Add more formats once supported
        fp16_formats = [DataFormat.Float16, DataFormat.Bfp8]

        if intermediate_format in fp16_formats:
            return (
                torch.tensor(threshold_bits, dtype=torch.uint16)
                .view(torch.float16)
                .item()
            )
        else:
            fp32_bits = threshold_bits << 16
            return struct.unpack(">f", struct.pack(">I", fp32_bits))[0]

    @staticmethod
    def _extract_threshold_from_config(
        relu_config: int, intermediate_format: DataFormat
    ) -> float:
        threshold_bits = (relu_config >> 16) & 0xFFFF
        return PackGolden._decode_threshold_from_bits(
            threshold_bits, intermediate_format
        )

    @staticmethod
    def get_relu_type(relu_config):
        """
        Get the ReLU type from the configuration.
        """
        relu_type = PackerReluType.from_bits(relu_config & 0x3)
        return relu_type

    @staticmethod
    def get_relu_threshold(relu_config, intermediate_format):
        """
        Get the ReLU threshold value based on configuration.
        The relu_config is a 32-bit value where:
        - Lowest 2 bits: ReLU type
        - Upper 16 bits: ReLU threshold value (as FP16 or BF16)
        - Remaining bits: unknown/reserved
        Args:
            relu_config: 32-bit ReLU configuration value
            intermediate_format: The intermediate data format that acts as an input format for Packer engine.
        Returns:
            float: The threshold value, or None if ReLU is disabled
        """
        relu_type = PackerReluType.from_bits(relu_config & 0x3)

        match relu_type:
            case PackerReluType.NoRelu:
                return None

            case PackerReluType.ZeroRelu:
                return 0.0

            case PackerReluType.MinThresholdRelu | PackerReluType.MaxThresholdRelu:
                threshold_bits = (relu_config >> 16) & 0xFFFF

                # Parse threshold based on intermediate format.
                # FP16, FP8, BFP8a (Bfp8), BFP4a, BFP2a use FP16 interpretation.
                # TODO: add other formats once supported.
                parse_fp16_formats = [DataFormat.Float16, DataFormat.Bfp8]

                if intermediate_format in parse_fp16_formats:
                    threshold_tensor = torch.tensor(
                        [threshold_bits], dtype=torch.uint16
                    ).view(torch.float16)
                    threshold = float(threshold_tensor.item())
                else:
                    # BF16 interpretation (FP32 and other formats).
                    # BF16 is essentially just the upper 16 bits of FP32, so shift left by 16.
                    threshold_as_fp32_bits = threshold_bits << 16
                    threshold_tensor = torch.tensor(
                        [threshold_as_fp32_bits], dtype=torch.uint32
                    ).view(torch.float32)
                    threshold = float(threshold_tensor.item())

                return threshold

    @staticmethod
    def apply_relu(result, relu_config, intermediate_format):
        """
        Apply ReLU operation based on configuration.
        Args:
            result: Input tensor
        relu_config: 32-bit ReLU configuration (lowest 2 bits = type, bits 16–31 = threshold, bits 2–15 reserved)
        intermediate_format: The intermediate data format (DataFormat enum)
        Returns:
            Tensor with ReLU applied
        """

        relu_type = PackGolden.get_relu_type(relu_config)

        match relu_type:
            case PackerReluType.NoRelu:
                return result

            case PackerReluType.ZeroRelu:
                return torch.relu(result)

            case PackerReluType.MinThresholdRelu:
                threshold = PackGolden._extract_threshold_from_config(
                    relu_config, intermediate_format
                )
                # Return 0 if x <= threshold, else x
                return torch.where(
                    result <= threshold, torch.tensor(0.0, dtype=result.dtype), result
                )

            case PackerReluType.MaxThresholdRelu:
                threshold = PackGolden._extract_threshold_from_config(
                    relu_config, intermediate_format
                )
                # Clamp between 0 and threshold
                return torch.clamp(result, min=0.0, max=threshold)

    @staticmethod
    def accumulate_l1(
        partials: list[torch.Tensor],
        data_format: DataFormat,
    ) -> torch.Tensor:
        return apply_l1_accumulation(partials, data_format)

    @staticmethod
    def is_relu_threshold_tolerance_issue(
        golden_tensor,
        result_tensor,
        relu_config,
        intermediate_format,
        rtol=0.01,
        atol=0.01,
    ) -> bool:
        """Are all golden/result mismatches explained by ReLU near-threshold rounding?

        Near the threshold, golden (Python) and hardware (Tensix) can clamp differently -- one
        to zero, the other to a small non-zero -- via FP16/BF16 precision, format-conversion
        rounding, or threshold encode/decode loss.

        Args:
            golden_tensor: Expected output tensor
            result_tensor: Actual hardware output tensor
            relu_config: The ReLU configuration value
            rtol: Relative tolerance for threshold proximity checks (default 0.01)
            atol: Absolute tolerance for threshold proximity checks (default 0.01)
        Returns:
            bool: True if every mismatch is a near-threshold rounding issue, else False
        """
        relu_type = PackGolden.get_relu_type(relu_config)
        threshold = PackGolden.get_relu_threshold(relu_config, intermediate_format)

        # Only applicable for threshold-based ReLU modes
        # Zero relu is exact because of the sign bit, so no tolerance issues there.
        if relu_type not in [
            PackerReluType.MinThresholdRelu,
            PackerReluType.MaxThresholdRelu,
        ]:
            return False

        is_close = torch.isclose(golden_tensor, result_tensor, rtol=rtol, atol=atol)
        mismatches = ~is_close

        if is_close.all():
            return False

        # Check if values are within tolerance of the threshold
        golden_near_threshold = torch.isclose(
            golden_tensor[mismatches],
            torch.full_like(golden_tensor[mismatches], threshold),
            rtol=rtol,
            atol=atol,
        )
        result_near_threshold = torch.isclose(
            result_tensor[mismatches],
            torch.full_like(result_tensor[mismatches], threshold),
            rtol=rtol,
            atol=atol,
        )

        acceptable = False
        if relu_type == PackerReluType.MinThresholdRelu:
            # One side should be 0, other should be near threshold
            golden_is_zero = golden_tensor[mismatches] == 0.0
            result_is_zero = result_tensor[mismatches] == 0.0
            acceptable = (golden_is_zero & result_near_threshold) | (
                result_is_zero & golden_near_threshold
            )
        else:  # For MAX_THRESHOLD_RELU: Check if both values are near the threshold
            acceptable = golden_near_threshold & result_near_threshold

        return acceptable.all().item()


def ema_down_columns(x: torch.Tensor, chain_rows: int = None) -> torch.Tensor:
    """EMA down each column of a row-major [rows, cols] tensor, carry reset every ``chain_rows`` rows.

    Float32 throughout, like the kernel's LREG carry; the caller applies the output rounding.
    """
    x = x.to(torch.float32)
    chain_rows = chain_rows or x.shape[0]
    out = torch.empty_like(x)
    prev = torch.zeros_like(x[0])
    for row in range(x.shape[0]):
        if row % chain_rows == 0:
            prev = torch.zeros_like(x[0])
        prev = EMA_ALPHA * prev + EMA_BETA * x[row]
        out[row] = prev
    return out


@register_golden
class UnarySFPUGolden:
    _TENSOR_WORK_OPS = frozenset(
        {
            MathOperation.Silu,
            MathOperation.Softsign,
            MathOperation.Gelu,
            MathOperation.GeluAppx,
            MathOperation.GeluTanh,
            MathOperation.Celu,
            MathOperation.Elu,
            MathOperation.Exp,
            MathOperation.Exp2,
            MathOperation.ExpWithBase,
            MathOperation.Sigmoid,
        }
    )
    _TENSOR_DEST_OPS = frozenset(
        {
            MathOperation.Softshrink,
            MathOperation.Threshold,
            MathOperation.Lrelu,
            MathOperation.Fill,
        }
    )
    _TENSOR_OPS = frozenset(
        {
            *_TENSOR_WORK_OPS,
            *_TENSOR_DEST_OPS,
            MathOperation.Atanh,
            MathOperation.Acosh,
            MathOperation.Cos,
            MathOperation.Log,
            MathOperation.Log1p,
            MathOperation.LogWithBase,
            MathOperation.Log10,
            MathOperation.Reciprocal,
            MathOperation.Rsqrt,
            MathOperation.Sin,
            MathOperation.Sqrt,
            MathOperation.SqrtCustom,
            MathOperation.Tan,
            MathOperation.Asin,
            MathOperation.Acos,
            MathOperation.Erfinv,
            MathOperation.Mish,
            MathOperation.Selu,
            MathOperation.Rdiv,
            MathOperation.Erf,
            MathOperation.Erfc,
            MathOperation.Expm1,
            MathOperation.Expm1Cw,
            MathOperation.Cbrt,
            MathOperation.Hardmish,
            MathOperation.Lgamma,
            MathOperation.Digamma,
            MathOperation.Rpow,
            MathOperation.UnaryPower,
            MathOperation.UnaryPowerIterative,
            MathOperation.Remainder,
            MathOperation.Softplus,
            MathOperation.SigmoidAppx,
            MathOperation.Sinh,
            MathOperation.Cosh,
            MathOperation.Fmod,
            MathOperation.Sign,
        }
    )

    # Ops whose NaN result carries a real sign, because the kernel moves the sign bit rather
    # than generating a NaN: Neg flips it, Abs clears it, Identity passes it through, and
    # Fmod copies the dividend's sign onto the remainder, including a NaN. For every
    # other op the sign of a NaN result is unspecified and torch picks it inconsistently, so
    # the golden canonicalises it and asserts the sign only where it means something.
    _NAN_SIGN_TRANSPARENT_OPS = frozenset(
        {
            MathOperation.Neg,
            MathOperation.Abs,
            MathOperation.Identity,
            MathOperation.Fmod,
        }
    )

    def __init__(self):
        self.ops = {
            MathOperation.Abs: self._abs,
            MathOperation.AbsInt32: self._abs,
            MathOperation.EqualZero: self._equal_zero,
            MathOperation.NotEqualZero: self._not_equal_zero,
            MathOperation.LessThanZero: self._less_than_zero,
            MathOperation.GreaterThanZero: self._greater_than_zero,
            MathOperation.LessThanEqualZero: self._less_than_equal_zero,
            MathOperation.GreaterThanEqualZero: self._greater_than_equal_zero,
            MathOperation.Atanh: self._atanh,
            MathOperation.Asinh: self._asinh,
            MathOperation.Acosh: self._acosh,
            MathOperation.Cos: self._cos,
            MathOperation.Log: self._log,
            MathOperation.Log1p: self._log1p,
            MathOperation.Reciprocal: self._reciprocal,
            MathOperation.Relu: self._relu,
            MathOperation.Rsqrt: self._rsqrt,
            MathOperation.AddRsqrt: self._add_rsqrt,
            MathOperation.AddRsqrtScaled: self._add_rsqrt_scaled,
            MathOperation.CsaIndexRemap: self._csa_index_remap,
            MathOperation.CsaIndexRemapOffset: self._csa_index_remap_offset,
            MathOperation.Sin: self._sin,
            MathOperation.Signbit: self._signbit,
            MathOperation.Sqrt: self._sqrt,
            MathOperation.Square: self._square,
            MathOperation.Tanh: self._tanh,
            MathOperation.Celu: self._celu,
            MathOperation.Silu: self._silu,
            MathOperation.Erfinv: self._erfinv,
            MathOperation.Heaviside: self._heaviside,
            MathOperation.Softshrink: self._softshrink,
            MathOperation.Softsign: self._softsign,
            MathOperation.Mish: self._mish,
            MathOperation.Selu: self._selu,
            MathOperation.I0: self._i0,
            MathOperation.Rdiv: self._rdiv,
            MathOperation.Clamp: self._clamp,
            MathOperation.Hardtanh: self._hardtanh,
            MathOperation.Tanhshrink: self._tanhshrink,
            MathOperation.Floor: self._floor,
            MathOperation.Ceil: self._ceil,
            MathOperation.Trunc: self._trunc,
            MathOperation.Frac: self._frac,
            MathOperation.Round: self._round,
            MathOperation.Tan: self._tan,
            MathOperation.Atan: self._atan,
            MathOperation.Asin: self._asin,
            MathOperation.Acos: self._acos,
            MathOperation.Sinh: self._sinh,
            MathOperation.Cosh: self._cosh,
            MathOperation.Gelu: self._gelu,
            MathOperation.GeluAppx: self._gelu,
            MathOperation.GeluTanh: self._gelu_tanh,
            MathOperation.GeluDerivative: self._gelu_derivative,
            MathOperation.LogWithBase: self._log_with_base,
            MathOperation.Log10: self._log10,
            MathOperation.ExpWithBase: self._exp_with_base,
            MathOperation.Neg: self._neg,
            MathOperation.Tanh: self._tanh,
            MathOperation.Fill: self._fill,
            MathOperation.Rand: self._rand,
            MathOperation.Elu: self._elu,
            MathOperation.Exp: self._exp,
            MathOperation.Exp2: self._exp2,
            MathOperation.Hardsigmoid: self._hardsigmoid,
            MathOperation.Sigmoid: self._sigmoid,
            MathOperation.Threshold: self._threshold,
            MathOperation.ReluMax: self._relu_max,
            MathOperation.ReluMin: self._relu_min,
            MathOperation.Lrelu: self._lrelu,
            MathOperation.Erf: self._erf,
            MathOperation.Erfc: self._erfc,
            MathOperation.Expm1: self._expm1,
            MathOperation.Cbrt: self._cbrt,
            MathOperation.I1: self._i1_bessel,
            MathOperation.Sign: self._sign,
            MathOperation.TanhDerivative: self._tanh_derivative,
            MathOperation.TanhDerivativeLut: self._tanh_derivative_lut,
            MathOperation.Expm1Cw: self._expm1,
            MathOperation.Hardmish: self._hardmish,
            MathOperation.Lgamma: self._lgamma,
            MathOperation.Digamma: self._digamma,
            MathOperation.Identity: self._identity,
            MathOperation.Prelu: self._prelu,
            MathOperation.Rpow: self._rpow,
            MathOperation.UnaryPower: self._unary_power,
            MathOperation.UnaryPowerIterative: self._unary_power_iterative,
            MathOperation.Fmod: self._fmod,
            MathOperation.Remainder: self._remainder,
            MathOperation.UnaryGt: self._unary_gt,
            MathOperation.UnaryLt: self._unary_lt,
            MathOperation.UnaryGe: self._unary_ge,
            MathOperation.UnaryLe: self._unary_le,
            MathOperation.UnaryNe: self._unary_ne,
            MathOperation.UnaryEq: self._unary_eq,
            MathOperation.UnaryMax: self._unary_max,
            MathOperation.UnaryMin: self._unary_min,
            MathOperation.Polygamma: self._polygamma,
            MathOperation.Xielu: self._xielu,
            MathOperation.Hardshrink: self._hardshrink,
            MathOperation.Softplus: self._softplus,
            MathOperation.SigmoidAppx: self._sigmoid_appx,
            MathOperation.SqrtCustom: self._sqrt,
            MathOperation.Add1: self._add1,
            MathOperation.CastFp32ToFp16a: self._cast_fp32_to_fp16a,
            MathOperation.Isinf: self._isinf,
            MathOperation.Isposinf: self._isposinf,
            MathOperation.Isneginf: self._isneginf,
            MathOperation.Isnan: self._isnan,
            MathOperation.Isfinite: self._isfinite,
            MathOperation.LogicalNotUnary: self._logical_not,
            MathOperation.ReduceColumn: self._reduce_columns,
            MathOperation.ReduceRow: self._reduce_rows,
            MathOperation.Cumsum: self._cumsum,
            MathOperation.Cumprod: self._cumprod,
            MathOperation.Ema: self._ema,
            MathOperation.FillRows: self._fill_rows,
            MathOperation.FillRowsCt: self._fill_rows_ct,
            MathOperation.Dropout: self._dropout,
            MathOperation.Typecast: self._typecast,
            # Integer unary ops (routed through the integer path in __call__).
            MathOperation.LeftShift: self._left_shift,
            MathOperation.RightShift: self._right_shift,
            MathOperation.UnaryMaxInt32: self._unary_max_int32,
            MathOperation.UnaryMinInt32: self._unary_min_int32,
            MathOperation.UnaryMaxUint32: self._unary_max_int32,
            MathOperation.UnaryMinUint32: self._unary_min_int32,
            MathOperation.BitwiseNot: self._bitwise_not,
            MathOperation.UnaryBitwiseAnd: self._unary_bitwise_and,
            MathOperation.UnaryBitwiseOr: self._unary_bitwise_or,
            MathOperation.UnaryBitwiseXor: self._unary_bitwise_xor,
            MathOperation.RsubScalarInt32: self._rsub_scalar_int32,
            MathOperation.QuickGelu: self._quick_gelu,
            MathOperation.RemainderUint32: self._remainder_uint32,
            MathOperation.SumIntCol: self._sum_int_col,
            MathOperation.SumIntRow: self._sum_int_row,
            MathOperation.TiledProd: self._tiled_prod,
            MathOperation.AltComplexRotate90: self._alt_complex_rotate90,
            MathOperation.Softcap: self._softcap,
        }
        # Ops whose result mixes the elements of a tile (see _call_tile_structural). Each maps a
        # 32x32 row-major tile to a new one.
        self._tile_structural_ops = {
            MathOperation.SumIntCol,
            MathOperation.SumIntRow,
            MathOperation.TiledProd,
            MathOperation.AltComplexRotate90,
        }
        # Elementwise integer unary ops that use the dedicated exact-int path in
        # __call__. Only these ops are routed there; other integer-capable ops
        # (e.g. ReduceColumn/ReduceRow, Typecast) keep their own layout handling.
        self._integer_unary_ops = {
            MathOperation.LeftShift,
            MathOperation.RightShift,
            MathOperation.UnaryMaxInt32,
            MathOperation.UnaryMinInt32,
            MathOperation.UnaryMaxUint32,
            MathOperation.UnaryMinUint32,
            MathOperation.BitwiseNot,
            MathOperation.UnaryBitwiseAnd,
            MathOperation.UnaryBitwiseOr,
            MathOperation.UnaryBitwiseXor,
            MathOperation.RsubScalarInt32,
            MathOperation.RemainderUint32,
            MathOperation.AbsInt32,
            # identity also runs on floats; an integer input takes the bit-exact vUInt copy.
            MathOperation.Identity,
            # relu_min is the one op here that is not integer-*only*: sfpu_operations.h
            # picks the vInt branch of _relu_min_ at runtime on math_format == Int32 and
            # the vFloat branch otherwise, so the same MathOperation needs an exact
            # integer golden as well as the float one. See _relu_min.
            MathOperation.ReluMin,
            # signbit on Int32 runs calculate_signbit_int32, which writes bit 31 as the integer
            # 0 or 1 rather than the float 0.0 or 1.0. See _signbit.
            MathOperation.Signbit,
            MathOperation.CsaIndexRemap,
            MathOperation.CsaIndexRemapOffset,
        }
        # Fixed dispatch constants shared with sfpu_operations.h: unary shift by 3
        # bits, integer unary max/min against the scalar 1000.
        self._int_shift_amount = 3
        self._int_maxmin_scalar = INT_MAXMIN_SCALAR
        # relu_min's integer threshold, matching the kernel's RELU_MIN_INT_THRESHOLD default.
        # Signed: the kernel carries it as a two's-complement uint32 and static_casts to int.
        self._relu_min_int_threshold = int(RELU_MIN_THRESHOLD)
        # polygamma's order, matching the kernel's default when SFPU_POLYGAMMA_ORDER is unset.
        self._polygamma_order = 1
        self.data_format = None
        # Precision the SFPU actually evaluates at, which is Dest's and not the output
        # format's. The per-element ops below read this rather than data_format: no
        # output format can restore precision the value has already lost, and none can
        # take away precision Dest still holds.
        self.dst_format = None
        self.dest_acc = DestAccumulation.No

    def _round_once_to_dest(self, value) -> float:
        """The mpmath *value* rounded once, to nearest even, onto Dest's grid (its subnormals included).

        A float64 or float32 intermediate would round twice. A magnitude past the format's largest
        finite value is an infinity; a nonzero value that rounds to zero keeps its sign.
        """
        if mpmath.isnan(value):
            return math.nan
        if mpmath.isinf(value) or value == 0:
            return float(value)
        info = torch.finfo(format_dict[self.dst_format])
        significand_bits = 1 - round(math.log2(info.eps))
        _, exponent = mpmath.frexp(value)
        exponent = max(exponent, round(math.log2(info.smallest_normal)) + 1)
        quantum = mpmath.ldexp(1, exponent - significand_bits)
        rounded = mpmath.nint(value / quantum) * quantum
        if abs(rounded) > info.max:
            return math.copysign(math.inf, value)
        return float(rounded) if rounded != 0 else math.copysign(0.0, value)

    def _round_fast(self, value, margin):
        """*value* (a float64 within ``margin * |value|`` of the exact result) rounded to nearest even onto
        Dest's grid (an infinity past its overflow threshold), or None where that error could reach a rounding
        boundary or the overflow threshold, or the value is NaN or below 2^-1000 in magnitude.
        """
        if value is None or math.isnan(value) or value == 0 or abs(value) < 2.0**-1000:
            return None
        if math.isinf(value):
            return value  # float64 overflowed: the exact value is past every Dest grid's largest
        info = torch.finfo(format_dict[self.dst_format])
        significand_bits = 1 - round(math.log2(info.eps))
        # Past the largest finite value plus half its spacing, the result rounds to an infinity.
        overflow = info.max + math.ldexp(
            1.0, math.frexp(info.max)[1] - significand_bits - 1
        )
        if abs(value) * (1 - margin) > overflow:
            return math.copysign(math.inf, value)
        if abs(value) * (1 + margin) >= overflow:
            return None
        _, exponent = math.frexp(value)
        exponent = max(exponent, round(math.log2(info.smallest_normal)) + 1)
        quantum = math.ldexp(1.0, exponent - significand_bits)
        scaled = value / quantum
        if abs(abs(scaled - math.floor(scaled)) - 0.5) * quantum <= margin * abs(value):
            return None
        rounded = round(scaled) * quantum
        return rounded if rounded != 0 else math.copysign(0.0, value)

    def _bf16_table(self, source):
        """*source*, torch float64 over a tensor ``x``, at every BF16 encoding: computed once, then kept."""
        tables = UnarySFPUGolden.__dict__.get("_fast_tables")
        if tables is None:
            tables = {}
            UnarySFPUGolden._fast_tables = tables
        if source not in tables:
            x = (
                torch.arange(65536, dtype=torch.int32)
                .to(torch.int16)
                .view(torch.bfloat16)
                .to(torch.float64)
            )
            with torch.no_grad():
                tables[source] = eval(
                    source, {"math": math, "torch": torch, "x": x}
                ).tolist()
        return tables[source]

    def _infinite(self, value: float) -> float:
        """An infinite result as Dest's format returns it (see handle_infinite_numbers)."""
        return (
            math.copysign(self.handle_infinite_numbers(math.inf), value)
            if math.isinf(value)
            else value
        )

    def __call__(
        self,
        operation,
        operand1,
        data_format,
        dest_acc,
        input_format,
        dimensions: tuple[int, int],
        iterations: int = None,
        dest_idx: int = 0,
        fill_const_value: float = 5,
        reduce_pool: Optional[ReducePool] = None,
        skip_tilize: bool = False,
        unpack_to_srcs: bool = False,
        shift_amount: int = 3,
        relu_min_int_threshold: int = int(RELU_MIN_THRESHOLD),
        relu_max_threshold: float = RELU_MAX_THRESHOLD,
        max_min_scalar=None,
        tile_dimensions: tuple[int, int] = TILE_DIMENSIONS,
        polygamma_order: int = 1,
        dropout_probability: int = 0,
        dropout_scale: float = DROPOUT_SCALE,
        softplus_beta: float = SOFTPLUS_BETA,
        softplus_threshold: float = SOFTPLUS_THRESHOLD,
    ):
        self.data_format = data_format
        self.dst_format = data_format
        self.dest_acc = dest_acc
        # Mirrors the SFPU_SHIFT_AMOUNT template parameter; only the unary shift ops read it.
        self._int_shift_amount = shift_amount
        # Mirrors the SFPU_POLYGAMMA_ORDER template parameter; only polygamma reads it.
        self._polygamma_order = polygamma_order
        # Mirrors SFPU_SOFTPLUS_PARAMS; only softplus reads them.
        self._SOFTPLUS_BETA = softplus_beta
        self._SOFTPLUS_THRESHOLD = softplus_threshold
        # Mirrors the SFPU_RELU_MIN_INT_THRESHOLD template parameter; only relu_min on an
        # integer format reads it. Signed here, two's-complement uint32 on the kernel side.
        self._relu_min_int_threshold = relu_min_int_threshold
        # Mirrors the SFPU_RELU_MAX_THRESHOLD template parameter; only relu_max reads it.
        self._relu_max_threshold = relu_max_threshold
        # Mirrors SFPU_UNARY_MAX_MIN_SCALAR; None restores the dispatcher defaults.
        self._UNARY_MAX_MIN_VALUE = (
            UNARY_MAX_MIN_VALUE if max_min_scalar is None else float(max_min_scalar)
        )
        self._int_maxmin_scalar = (
            INT_MAXMIN_SCALAR if max_min_scalar is None else int(max_min_scalar)
        )
        # Mirror the dropout probability (p * INT_MAX) and scale operands; only dropout reads them.
        self._dropout_probability = dropout_probability
        self._dropout_scale = dropout_scale

        if operation not in self.ops:
            raise ValueError(f"Unsupported operation: {operation}")

        if operation in self._tile_structural_ops:
            return self._call_tile_structural(
                operation,
                operand1,
                input_format,
                dimensions,
                dest_idx,
                skip_tilize,
                tile_dimensions,
            )

        # Elementwise integer unary ops run on a dedicated exact-int path: tilize ->
        # per-element op -> untilize, staying in the integer dtype (no float dst
        # coercion / FTZ). Gated on the op set so integer-capable non-elementwise ops
        # (ReduceColumn/ReduceRow, Typecast) keep their own layout handling below.
        if (
            operation in self._integer_unary_ops
            and input_format is not None
            and input_format.is_integer()
        ):
            return self._call_integer(operation, operand1, input_format, dimensions)

        # Quantize input to match what hardware actually sees after unpack from L1.
        # Matters most for discontinuous ops (floor/ceil/trunc/frac), where a sub-ULP
        # quantization step across an integer becomes a full 1.0 error.
        operand1 = quantize_input_to_unpack_format(operand1, input_format)

        # Column and Row reduction process the entire tensor, so they return before the
        # element-wise path below and apply their own Dest write and pack steps -- see
        # _model_reduce_dest_and_pack.
        if operation in [MathOperation.ReduceColumn, MathOperation.ReduceRow]:
            reduced = self.ops[operation](operand1, reduce_pool)
            return self._model_reduce_dest_and_pack(
                reduced, input_format, data_format, self.dest_acc, reduce_pool
            )

        # determine the data format for dst
        if input_format.is_mx_format():
            # MX in L1 always unpacks to Float16_b even if dest_acc=Yes.
            dst_format = DataFormat.Float16_b
        elif unpack_to_srcs and input_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        ):
            # SrcS: fp16 stays 16-bit; dest_acc does not widen.
            dst_format = input_format
        elif self.dest_acc == DestAccumulation.Yes:
            dst_format = DataFormat.Float32
        elif DataFormat.Float16 in (input_format, data_format):
            dst_format = DataFormat.Float16
        else:
            dst_format = DataFormat.Float16_b

        self.dst_format = dst_format

        if self.dest_acc == DestAccumulation.No and input_format == DataFormat.Float32:
            # dst in 16-bit mode and 32-bit input: truncation may occur when unpacked to dst
            operand1 = truncate_to_dest_width(
                operand1,
                (
                    DataFormat.Float16
                    if dst_format == DataFormat.Float16
                    else DataFormat.Float16_b
                ),
            )

        # Not to_tensor(): its plain .to() canonicalises every NaN's sign, which would hand the
        # op a sign the input never had. See cast_to_dest_dtype.
        tensor = (
            cast_to_dest_dtype(operand1, format_dict[dst_format])
            if operand1.dtype == torch.float32
            else to_tensor(operand1, dst_format)
        )

        if iterations is None or iterations * TILE_SIZE > tensor.numel():
            iterations = tensor.numel() // TILE_SIZE

        if iterations <= 0:
            raise ValueError(f"Invalid iterations: {iterations}")

        result = tensor.clone().flatten()

        # Cumsum, cumprod and EMA accumulate down each tile's columns, and fill_rows writes
        # whole tile rows, so they cannot go through the per-element map below and are
        # evaluated here on the untilized (row-major) view. The tilize that follows puts them
        # in the layout the element-wise path produces, so every later stage (dest rounding,
        # untilize, output conversion) stays shared.
        def whole_tensor_op(row_major):
            if operation in self._FILL_ROWS_OPS:
                return self.ops[operation](row_major, dimensions, fill_const_value)
            return self.ops[operation](row_major, dimensions)

        if operation not in self._WHOLE_TENSOR_OPS:
            whole_tensor_res = None
        elif skip_tilize:
            # The fuser passes Dest already tilized; permute in Float32 so neither direction rounds.
            row_major = untilize_block(
                result.to(torch.float32), DataFormat.Float32, dimensions
            ).flatten()
            whole_tensor_res = tilize_block(
                whole_tensor_op(row_major),
                dimensions,
                DataFormat.Float32,
                tile_dimensions=tile_dimensions,
            ).flatten()
        else:
            whole_tensor_res = whole_tensor_op(result)

        if not skip_tilize:
            # Permute in Float32 so only the output cast rounds.
            result = tilize_block(
                widen_to_float32(result),
                dimensions,
                DataFormat.Float32,
                tile_dimensions=tile_dimensions,
            ).flatten()
            if whole_tensor_res is not None:
                # Tilized as Float32 so this permutation does not round the accumulated
                # values; the single Dest-format rounding is applied below, together with
                # the element-wise path's.
                whole_tensor_res = tilize_block(
                    whole_tensor_res,
                    dimensions,
                    DataFormat.Float32,
                    tile_dimensions=tile_dimensions,
                ).flatten()

        elements_per_tile = tile_dimensions[0] * tile_dimensions[1]
        start = elements_per_tile * dest_idx
        elements_to_process = TILE_SIZE * iterations

        if start + elements_to_process > tensor.numel():
            raise ValueError(
                f"Processing {iterations} iterations from dest_idx={dest_idx} "
                f"would exceed tensor bounds (trying to access element {start + elements_to_process}, "
                f"but tensor has only {tensor.numel()} elements)"
            )

        window = slice(start, start + elements_to_process)
        # 16-bit GELU must use scalar erf: SIMD changes its cancellation-tail staircase.
        scalar_gelu = operation in (
            MathOperation.Gelu,
            MathOperation.GeluAppx,
        ) and self._work_dtype() in (
            torch.bfloat16,
            torch.float16,
        )
        if whole_tensor_res is not None:
            op_res = whole_tensor_res.tolist()[window]
        elif operation in self._TENSOR_OPS and not scalar_gelu:
            work_dtype = torch.float64
            if operation in self._TENSOR_WORK_OPS:
                work_dtype = self._work_dtype()
            elif operation in self._TENSOR_DEST_OPS:
                work_dtype = format_dict[dst_format]
            values = result[window].to(work_dtype)
            op_res = (
                self._fill(values, fill_const_value)
                if operation == MathOperation.Fill
                else self.ops[operation](values)
            )
        else:
            op_res = [
                (
                    self.ops[operation](x, fill_const_value)
                    if operation in (MathOperation.Fill, *self._ADD_RSQRT_OPS)
                    else self.ops[operation](x)
                )
                for x in result.tolist()[window]
            ]

        op_dtype = (
            torch.float32
            if data_format in (DataFormat.Bfp4_b, DataFormat.Bfp2_b)
            else format_dict[dst_format]
        )
        op_tensor = torch.as_tensor(op_res, dtype=torch.float32)
        if operation not in self._NAN_SIGN_TRANSPARENT_OPS:
            # abs() clears the sign bit without disturbing the NaN payload, which is exactly
            # the canonicalisation wanted here. See _NAN_SIGN_TRANSPARENT_OPS.
            op_tensor = torch.where(torch.isnan(op_tensor), op_tensor.abs(), op_tensor)
        if dst_format == DataFormat.Float16:
            # SFPU arithmetic flushes A-exponent results below the FP16 minimum
            # normal before storing them to Dest/SrcS. Apply this before the
            # FP16 cast so a subnormal does not round up to the minimum normal.
            op_tensor = torch.where(
                op_tensor.abs() < torch.finfo(torch.float16).tiny,
                torch.zeros_like(op_tensor),
                op_tensor,
            )
        # The Dest write's own rounding; the store rounds again only on the skip_tilize
        # path, where `result` keeps the caller's dtype. Both keep a NaN's sign.
        op_rounded = cast_to_dest_dtype(op_tensor, op_dtype).float()
        result[window] = cast_to_dest_dtype(op_rounded, result.dtype)

        if not skip_tilize:
            # Permute in Float32 so only the output cast rounds.
            result = untilize_block(
                result,
                DataFormat.Float32,
                dimensions,
                tile_dimensions=tile_dimensions,
            ).flatten()

        if self.data_format in (
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
        ):
            _bfp_zero_nonfinite_blocks(result)

        match (dst_format, data_format):
            # in the following cases, nans are preserved
            case (DataFormat.Float16, DataFormat.Float16):
                pass
            case (DataFormat.Float32, DataFormat.Float16):
                pass
            case (DataFormat.Float32, DataFormat.Float32):
                pass
            # otherwise, nans are converted to `inf` or a special value
            case _:
                result = convert_nan_to_inf(result)

        if data_format in (DataFormat.Bfp4_b, DataFormat.Bfp2_b):
            result_t = (
                torch.tensor(result, dtype=torch.float32)
                if not isinstance(result, torch.Tensor)
                else result.float()
            )
            tilized = tilize_block(
                result_t.flatten(),
                dimensions,
                DataFormat.Float16_b,
                tile_dimensions=tile_dimensions,
            ).flatten()
            converter = (
                _bfp4b_to_float16b
                if data_format == DataFormat.Bfp4_b
                else _bfp2b_to_float16b
            )
            result = converter(tilized, dimensions)

        if data_format.is_mx_format():
            # Quantize from the actual Dest/packer source precision. Casting to
            # BF16 here incorrectly models Float16 and FP32 Dest values as
            # Float16 -> BF16 -> MX or Float32 -> BF16 -> MX.
            result = quantize_mx_tensor_chunked(result, data_format)

        # depending on `data_format`, `inf` values may get converted when unpacked to L1.
        # Cast to the target data_format dtype before replacing inf so that
        # replacement values larger than float16-max (65504) don't overflow for torch tensors.
        if dst_format == DataFormat.Float16:
            target_dtype = format_dict[data_format]
            if isinstance(result, torch.Tensor) and result.dtype != target_dtype:
                result = result.to(target_dtype)
            match data_format:
                case DataFormat.Float16_b:
                    result = convert_inf_to_value(result, 130560.0)
                case DataFormat.Float32:
                    result = convert_inf_to_value(result, 131008.0)
                case DataFormat.Bfp8_b:
                    result = convert_inf_to_value(result, 130048.0)
                case DataFormat.Bfp4_b:
                    result = convert_inf_to_value(result, 130048.0)
                case DataFormat.Bfp2_b:
                    result = convert_inf_to_value(result, 130048.0)

        # Final FTZ pass — see _apply_ftz for rationale. Centralised here
        # because the BFP helpers above no longer FTZ internally.
        return _apply_ftz(
            torch.tensor(result, dtype=format_dict[data_format]), data_format
        )

    # Helper functions
    def handle_infinite_numbers(self, expected: float) -> float:
        """Handle infinite numbers based on the data format.
        Tensix will return inf, -inf for B_exponent formats, and NaN for Float16.
        Returns:
            float: Infinite number
            Depending on our format we either return NaN or +/- inf.
        """
        if (
            self.data_format.is_exponent_B()
            or get_chip_architecture() == ChipArchitecture.QUASAR
        ):
            # Quasar keeps a Float16 infinity (measured on the emulator: rdiv(0) is +inf).
            return expected
        else:  # self.data_format == DataFormat.Float16:
            return math.nan

    def _work_dtype(self) -> torch.dtype:
        """The dtype a torch-built golden computes in: the Dest dtype, except fp64 in
        place of fp32. At a 32-bit Dest the fp32 dtype judged a Float32 output against
        torch's own fp32 error. A 16-bit Dest keeps its dtype on purpose: computing in
        it rounds to the Dest lattice before the golden flushes that format's
        subnormals, as the hardware does -- in fp64, elu(-6.1e-5) would land below
        fp16's smallest normal and be flushed to 0 instead of rounding up to it.
        """
        dtype = format_dict[self.dst_format]
        return torch.float64 if dtype == torch.float32 else dtype

    def _work_tensor(self, x) -> torch.Tensor:
        """*x* as a tensor in the work dtype (:meth:`_work_dtype`); a tensor as given."""
        if isinstance(x, torch.Tensor):
            return x
        return torch.tensor(x, dtype=self._work_dtype())

    @staticmethod
    def _elementwise_result(result, x):
        return result if isinstance(x, torch.Tensor) else result.item()

    def _in_fp64(self, x, fn) -> float | torch.Tensor:
        """*fn* of *x* in fp64, rounded once to the dtype *x* arrives in: the work dtype
        (:meth:`_work_dtype`) for a scalar. What torch does for a 16-bit tensor anyway,
        which computes in fp32 and rounds once; at a 32-bit Dest it is the fp64 golden
        the Float32 cells are measured against, where torch on an fp32 tensor would be
        judging them against its own fp32 error.
        """
        tensor = self._work_tensor(x)
        result = fn(tensor.to(torch.float64)).to(tensor.dtype)
        return self._elementwise_result(result, x)

    def _torch_unary(self, x, torch_fn) -> float | torch.Tensor:
        """Apply torch_fn to scalar or tensor x in fp64, preserving the input kind.

        Enforce the format-aware NaN rule:
        convert +/-inf to NaN when the dest is A-exponent (Float16). fp64 so that a
        Float32-output cell is measured against a correctly rounded reference rather
        than one carrying torch's own fp32 error.

        Not for an op that overflows a finite input: the NaN it makes of the overflow is
        excused outright by the sweep (``isnan(golden)``), so any answer would pass there
        -- see :meth:`_sinh`.
        """
        result = torch_fn(torch.as_tensor(x, dtype=torch.float64))
        if not isinstance(x, torch.Tensor):
            result = result.item()
            if (
                math.isinf(result)
                and not self.data_format.is_exponent_B()
                and get_chip_architecture() != ChipArchitecture.QUASAR
            ):
                return math.nan
            return result
        if (
            not self.data_format.is_exponent_B()
            and get_chip_architecture() != ChipArchitecture.QUASAR
        ):
            # Wormhole / Blackhole return NaN for a Float16 infinity; Quasar keeps the infinity
            # (measured on the emulator: rdiv(0) is +inf).
            result = torch.where(torch.isinf(result), math.nan, result)
        return result

    # Operation methods
    def _abs(self, x):
        return abs(x)

    def _add1(self, x):
        # add1(x) = x + 1
        return x + 1.0

    # Predicate ops: return 1.0 where the test holds, else 0.0. Each x is a
    # python float, so math.isinf/isnan give the same verdict the SFPU does on
    # the corresponding inf/nan dest bits.
    def _isinf(self, x):
        return 1.0 if math.isinf(x) else 0.0

    def _isposinf(self, x):
        return 1.0 if (math.isinf(x) and x > 0) else 0.0

    def _isneginf(self, x):
        return 1.0 if (math.isinf(x) and x < 0) else 0.0

    def _isnan(self, x):
        return 1.0 if math.isnan(x) else 0.0

    def _isfinite(self, x):
        return 1.0 if math.isfinite(x) else 0.0

    def _logical_not(self, x):
        # logical_not(x) = (x == 0) ? 1 : 0. NaN != 0, so logical_not(nan) = 0.
        return 1.0 if x == 0 else 0.0

    def _cast_fp32_to_fp16a(self, x):
        # Rounds each lane to the fp16a mantissa (10 fraction bits, round-to-nearest-even)
        # while the value stays in the fp32-range SFPU LREG: mantissa precision only, with no
        # exponent clamping, so magnitudes above the fp16 max are rounded rather than
        # overflowed. Modelled by rounding the fp32 pattern's mantissa from 23 bits to 10.
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        exponent = (bits >> 23) & 0xFF
        if exponent == 0xFF:
            # Non-finite input (inf/nan): pass the bit pattern through unchanged.
            return struct.unpack("<f", struct.pack("<I", bits))[0]
        drop = 13
        lower_mask = (1 << drop) - 1
        halfway = 1 << (drop - 1)
        remainder = bits & lower_mask
        truncated = bits & ~lower_mask
        # Round-half-to-even: up on >halfway, or ==halfway with an odd kept LSB.
        if remainder > halfway or (remainder == halfway and (truncated >> drop) & 1):
            truncated += 1 << drop  # carry may ripple into the exponent (correct)
        return struct.unpack("<f", struct.pack("<I", truncated & 0xFFFFFFFF))[0]

    # Comparison-to-zero ops. The kernels build these from sign and magnitude tests that
    # exclude both zeros from the strict comparisons, so the semantics reduce to plain IEEE
    # with +0.0 and -0.0 both counting as zero.
    def _equal_zero(self, x):
        return 1.0 if x == 0.0 else 0.0

    def _not_equal_zero(self, x):
        return 1.0 if x != 0.0 else 0.0

    def _signbit(self, x):
        if isinstance(x, int):
            # Integer dst: bit 31 of the two's-complement word, as the integer 0 or 1.
            return 1 if x < 0 else 0
        # Mirrors the kernel: logical-shift the fp32 bit pattern right by 31,
        # i.e. return 1.0 iff the sign bit is set (negative, incl. -0.0).
        return 1.0 if math.copysign(1.0, x) < 0.0 else 0.0

    def _less_than_zero(self, x):
        return 1.0 if x < 0.0 else 0.0

    def _greater_than_zero(self, x):
        return 1.0 if x > 0.0 else 0.0

    def _less_than_equal_zero(self, x):
        return 1.0 if x <= 0.0 else 0.0

    def _greater_than_equal_zero(self, x):
        return 1.0 if x >= 0.0 else 0.0

    def _atanh(self, x):
        return self._torch_unary(x, torch.atanh)

    def _asinh(self, x):
        return math.asinh(x)

    def _acosh(self, x):
        return self._torch_unary(x, torch.acosh)

    def _cos(self, x):
        # torch rather than math: math.cos raises on a non-finite input instead of returning
        # the IEEE NaN, so a cat-B special would arrive here as an exception.
        return self._torch_unary(x, torch.cos)

    def _log(self, x):
        return self._torch_unary(x, torch.log)

    # The dispatch is metal calculate_log with IS_BASE_TWO=true and base_scale = fp32
    # 1/ln(2), i.e. log2 with an exact exponent term, so torch.log2 is the golden.
    def _log_with_base(self, x):
        return self._torch_unary(x, torch.log2)

    def _log10(self, x):
        return self._torch_unary(x, torch.log10)

    def _log1p(self, x):
        return self._torch_unary(x, torch.log1p)

    def _reciprocal(self, x):
        return self._torch_unary(x, torch.reciprocal)

    def _sin(self, x):
        # torch rather than math, same reason as _cos.
        return self._torch_unary(x, torch.sin)

    def _relu(self, x):
        return max(0.0, x)

    def _rsqrt(self, x):
        return self._torch_unary(x, torch.rsqrt)

    # add_rsqrt takes its addend from the fuser's fill_const_value.
    _ADD_RSQRT_OPS = (MathOperation.AddRsqrt, MathOperation.AddRsqrtScaled)

    def _add_rsqrt_with_scale(self, x, addend, scale):
        # calculate_add_rsqrt forms x * scale + addend in fp32 (one SFPMAD, so one rounding; one SFPADD
        # when the scale is 1.0) and takes rsqrt of that: 0 gives +inf, a negative NaN. The fp64
        # product of two fp32 values is exact, so rounding the fp64 sum to fp32 is the kernel's one
        # rounding (up to a double-rounding tie).
        # struct.pack raises where the value rounds past the fp32 range; the kernel gets inf there.
        def to_fp32(value):
            try:
                return struct.unpack("<f", struct.pack("<f", value))[0]
            except OverflowError:
                return math.copysign(math.inf, value)

        argument = to_fp32(float(x) * to_fp32(scale) + to_fp32(addend))
        return self._torch_unary(argument, torch.rsqrt)

    def _add_rsqrt(self, x, addend):
        return self._add_rsqrt_with_scale(x, addend, 1.0)

    def _add_rsqrt_scaled(self, x, addend):
        return self._add_rsqrt_with_scale(x, addend, ADD_RSQRT_INPUT_SCALE)

    @staticmethod
    def _csa_index_remap_with_offset(x, row_offset):
        # Blackhole test_csa_index_remap.py's arithmetic golden, independent of the kernel's masks: the
        # input packs [device:3 | bank:3 | bank-local row:14]; the 256-row chunks are interleaved
        # device-major into a global position, offset, then re-encoded as bank << 14 | row-in-bank.
        # Exact for inputs below 2**20 (stimuli stay there).
        packed = int(x)
        device, bank, local_row = (
            (packed >> 17) & 7,
            (packed >> 14) & 7,
            packed & 0x3FFF,
        )
        chunk, within_chunk = divmod(local_row, 32)
        position = ((chunk * 8 + device) * 8 + bank) * 32 + within_chunk + row_offset
        output_row, output_bank = divmod(position, 8)
        return output_bank * 16384 | output_row

    def _csa_index_remap(self, x):
        return self._csa_index_remap_with_offset(x, 0)

    def _csa_index_remap_offset(self, x):
        return self._csa_index_remap_with_offset(x, CSA_INDEX_REMAP_ROW_OFFSET)

    def _sqrt(self, x):
        return self._torch_unary(x, torch.sqrt)

    def _tanh(self, x):
        return math.tanh(x)

    def _tanhshrink(self, x):
        # Torch's result at its special inputs, else x - tanh(x), rounded once onto Dest's grid.
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return math.inf if x > 0 else -math.inf
        if x == 0.0:
            return 0.0 if math.copysign(1.0, x) > 0 else 0.0
        with mpmath.workprec(320):
            x = mpmath.mpf(x)
            return self._round_once_to_dest(x - mpmath.tanh(x))

    def _floor(self, x):
        return math.floor(x) if math.isfinite(x) else x

    def _ceil(self, x):
        return math.ceil(x) if math.isfinite(x) else x

    def _trunc(self, x):
        return math.trunc(x) if math.isfinite(x) else x

    def _frac(self, x):
        # Fractional part with sign of x: frac(x) = x - trunc(x)
        return (x - math.trunc(x)) if math.isfinite(x) else x

    def _round(self, x):
        # decimals=0, round-half-to-even (matches the kernel's _round_even_ and
        # torch.round / Python's banker's rounding).
        return float(round(x)) if math.isfinite(x) else x

    def _tan(self, x):
        # torch rather than math, same reason as _cos.
        return self._torch_unary(x, torch.tan)

    def _atan(self, x):
        return math.atan(x)

    def _asin(self, x):
        # Domain restricted to [-1, 1] by the stimuli spec; torch rather than math so that
        # out-of-domain specials return NaN instead of raising. See _cos.
        return self._torch_unary(x, torch.asin)

    def _acos(self, x):
        # Domain restricted to [-1, 1] by the stimuli spec -- same caveat as _asin.
        return self._torch_unary(x, torch.acos)

    # Through torch in fp64, not `math`: `math.cosh(3.4e38)` raises OverflowError, which
    # made the full-range ULP sweep skip every Cosh/Sinh cell and never re-verify their
    # enrolled budgets. torch returns inf. And not through `_torch_unary`, whose Float16
    # inf -> NaN rule turned the fp64 overflow past |x| ~ 710 into a NaN golden, which
    # the sweep excuses outright: `sinh(-1000)` -> +65504 passed there while the same
    # answer at |x| = 700 failed. Kept an infinity, as `_exp` keeps it, the overflow is
    # judged everywhere: the WH store's NaN or same-sign inf is excused against it as
    # saturation, a finite or wrong-signed answer is not.
    def _sinh(self, x):
        return self._elementwise_result(
            torch.sinh(torch.as_tensor(x, dtype=torch.float64)), x
        )

    def _cosh(self, x):
        return self._elementwise_result(
            torch.cosh(torch.as_tensor(x, dtype=torch.float64)), x
        )

    def _square(self, x):
        # A finite input that overflows saturates, and handle_infinite_numbers picks inf or NaN
        # per format; a non-finite input is not an overflow and must propagate instead.
        if math.isnan(x):
            return x
        if not math.isfinite(x * x):
            return self.handle_infinite_numbers(math.inf)
        return x * x

    def _celu(self, x):
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(
            torch.nn.functional.celu(input_tensor, alpha=1.0), x
        )

    def _silu(self, x):
        return self._in_fp64(x, torch.nn.functional.silu)

    def _erfinv(self, x):
        # domain (-1, 1); |x| >= 1 is excluded by the stimuli domain registry.
        return self._torch_unary(x, torch.erfinv)

    def _heaviside(self, x):
        # Matches calculate_heaviside: 0 for x<0, 1 for x>0, and the
        # dispatch-supplied value (0.5) at exactly x==0.
        if x < 0.0:
            return 0.0
        if x > 0.0:
            return 1.0
        return 0.5

    def _softshrink(self, x, lambd=SOFTSHRINK_LAMBDA):
        # Matches calculate_softshrink with lambda fixed to the dispatch constant.
        input_tensor = (
            x
            if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=format_dict[self.dst_format])
        )
        return self._elementwise_result(
            torch.nn.functional.softshrink(input_tensor, lambd=lambd), x
        )

    def _softsign(self, x):
        # softsign(x) = x / (1 + |x|).
        return self._in_fp64(x, torch.nn.functional.softsign)

    def _mish(self, x):
        # mish(x) = x * tanh(softplus(x)).
        return self._torch_unary(x, torch.nn.functional.mish)

    def _selu(self, x):
        # selu with default scale/alpha; matches the dispatch constants.
        return self._torch_unary(x, torch.nn.functional.selu)

    def _i0(self, x):
        # Modified Bessel I0; the kernel uses a poly approx valid on |x| <= 3.75.
        # torch.special.i0 returns NaN at +/-inf, which is a torch limitation rather than the
        # mathematics: I0 is even and unbounded, so I0(+/-inf) = +inf, as the kernel returns.
        if math.isnan(x):
            return x
        if math.isinf(x):
            return self.handle_infinite_numbers(math.inf)
        return self._torch_unary(x, torch.special.i0)

    def _rdiv(self, x, value=2.0):
        # rdiv(x) = value / x; value fixed to the dispatch constant (2.0).
        return self._torch_unary(x, lambda t: value / t)

    def _clamp(self, x, min_val=CLAMP_MIN, max_val=CLAMP_MAX):
        # Metal calculate_clamp is the composition sfpu_clamp models -- see its docstring.
        return sfpu_clamp(x, min_val, max_val)

    def _hardtanh(self, x, min_val=CLAMP_MIN, max_val=CLAMP_MAX):
        # Metal calculate_hardtanh is sfpi::clamp, the same composition sfpu_clamp models,
        # so Hardtanh's golden IS Clamp's. The identity is pinned in test_sfpu_domains
        # (test_hardtanh_golden_matches_the_clamp_golden).
        return sfpu_clamp(x, min_val, max_val)

    def _elu(self, x):
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(
            torch.nn.functional.elu(input_tensor, alpha=1.0), x
        )

    def _exp(self, x):
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(torch.exp(input_tensor), x)

    def _exp2(self, x):
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(torch.exp2(input_tensor), x)

    def _exp_with_base(self, x):
        # Matches the dispatch: calculate_exponential with SCALE_EN and a bf16
        # scale of EXP_WITH_BASE_SCALE (0.5), i.e. exp(0.5 * x). 0.5 is exact in bf16, so
        # the only error versus this golden is the shared exp approximation itself.
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(
            torch.exp(EXP_WITH_BASE_SCALE * input_tensor), x
        )

    def _call_tile_structural(
        self,
        operation,
        operand1,
        input_format,
        dimensions,
        dest_idx,
        skip_tilize,
        tile_dimensions,
    ):
        """Golden for a kernel whose result mixes a tile's elements.

        Applies the op to the whole 32x32 tile at *dest_idx* and leaves every other tile as it
        was. The tile is handed to the op row-major, so the op reads the SFPU lane layout in
        tile coordinates: one SFPLOAD covers 4 consecutive rows of a face and its even or odd
        columns (Blackhole and Quasar alike).
        """
        if tuple(tile_dimensions) != TILE_DIMENSIONS:
            raise ValueError(
                f"{operation.name} is modelled on 32x32 tiles only, got {tile_dimensions}"
            )
        tensor = (
            operand1 if isinstance(operand1, torch.Tensor) else torch.tensor(operand1)
        )
        dtype = format_dict[input_format]
        tensor = tensor.flatten()
        if tensor.dtype != dtype:
            tensor = (
                cast_to_dest_dtype(tensor.to(torch.float32), dtype)
                if dtype.is_floating_point
                else tensor.to(dtype)
            )
        # A 32-bit Dest holds the op's result in fp32: keep the tile there so only the
        # output cast rounds, as in the elementwise path.
        layout_format = input_format
        if dtype.is_floating_point and self.dest_acc == DestAccumulation.Yes:
            tensor, dtype, layout_format = (
                widen_to_float32(tensor),
                torch.float32,
                DataFormat.Float32,
            )
        if not skip_tilize:
            tensor = tilize_block(tensor, dimensions, layout_format).flatten()
        result = tensor.clone()
        start = dest_idx * ELEMENTS_PER_TILE
        # Tilized order is face-major (faces 0 | 1 over 2 | 3), each face row-major.
        tile = (
            result[start : start + ELEMENTS_PER_TILE]
            .reshape(2, 2, 16, 16)
            .permute(0, 2, 1, 3)
            .reshape(32, 32)
        )
        tile = self.ops[operation](tile)
        if tile.is_floating_point() and not nan_survives_to_l1(
            input_format, input_format, self.dest_acc
        ):
            # A narrowing store turns a NaN into an infinity of its sign, as in the
            # elementwise path.
            tile = convert_nan_to_inf(tile)
        result[start : start + ELEMENTS_PER_TILE] = (
            tile.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(-1).to(dtype)
        )
        if not skip_tilize:
            result = untilize_block(result, layout_format, dimensions).flatten()
        return result

    @staticmethod
    def _wrap_int32_tensor(values: torch.Tensor) -> torch.Tensor:
        return ((values.to(torch.int64) + 2**31) % 2**32 - 2**31).to(torch.int32)

    def _sum_int_col(self, tile):
        # calculate_sum_int_col under VectorMode R: row r = 0..3 of every column becomes the sum
        # of rows r, r+4, ..., r+28 (one SFPLOAD's 4-row group, down both faces of the column),
        # added with 32-bit wrap-around; rows 4-31 are left as they were.
        out = tile.clone()
        wide = tile.to(torch.int64)
        for row in range(4):
            out[row, :] = self._wrap_int32_tensor(wide[row::4, :].sum(dim=0))
        return out

    def _sum_int_row(self, tile):
        # calculate_sum_int_row under VectorMode C: the even column 2c < 16 of every row becomes
        # x[2c] + x[2c+1] + x[2c+16] + x[2c+17] (both column parities of the face and of the face
        # beside), wrapping at 32 bits; odd columns and columns 16-31 are left as they were.
        out = tile.clone()
        wide = tile.to(torch.int64)
        for col in range(0, 16, 2):
            total = (
                wide[:, col] + wide[:, col + 1] + wide[:, col + 16] + wide[:, col + 17]
            )
            out[:, col] = self._wrap_int32_tensor(total)
        return out

    def _alt_complex_rotate90(self, tile):
        # calculate_alt_complex_rotate90: each SFPU load's even-column half is a real part and
        # its odd-column half the imaginary part beside it; the pair becomes (-im, re). Negation
        # is a sign flip, so it applies to zeros, infinities and NaNs alike.
        values = tile.to(torch.float32)
        out = values.clone()
        out[:, 0::2] = -values[:, 1::2]
        out[:, 1::2] = values[:, 0::2]
        return cast_to_dest_dtype(out, tile.dtype)

    def _tiled_prod(self, tile):
        # calculate_tiled_prod under VectorMode RC_custom: one call per tile. Every SFPU lane
        # (row r of each 4-row group, column 2c + parity) keeps one running fp32 product over
        # its 8 values per face through faces 0-3, storing each partial product; the product is
        # carried in a register across faces, so nothing is stored outside the tile.
        # The SFPU flushes denormals, and a NaN product carries no sign (the canonical NaN, see
        # BinarySFPUGolden._canonicalise_emitted_nan); stores round to the Dest format.
        dest_dtype = format_dict[self.dst_format]

        def ftz(value: float) -> float:
            return math.copysign(0.0, value) if 0.0 < abs(value) < 2.0**-126 else value

        def fp32(value: float) -> float:
            if math.isnan(value):
                return math.nan
            return ftz(struct.unpack("<f", struct.pack("<f", value))[0])

        def store(value: float) -> float:
            stored = cast_to_dest_dtype(torch.tensor([value]), dest_dtype)
            return ftz(float(stored.to(torch.float32)[0]))

        values = tile.to(torch.float32)
        out = values.clone()

        def position(face, step, lane_row, lane_col):
            row = 16 * (face // 2) + 4 * (step // 2) + lane_row
            col = 16 * (face % 2) + 2 * lane_col + (step & 1)
            return row, col

        for lane_row in range(4):
            for lane_col in range(8):
                product = 1.0
                for face in range(4):
                    for step in range(8):
                        row, col = position(face, step, lane_row, lane_col)
                        product = fp32(product * ftz(float(out[row, col])))
                        out[row, col] = store(product)
        return cast_to_dest_dtype(out, tile.dtype)

    def _call_integer(self, operation, operand1, input_format, dimensions):
        """Exact integer golden: tilize -> elementwise op -> untilize, in int dtype.

        tilize/untilize is a pure permutation and cancels for elementwise ops, but is
        kept to mirror the float/binary golden layout handling exactly.
        """
        torch_dtype = format_dict[input_format]
        tensor = (
            operand1 if isinstance(operand1, torch.Tensor) else torch.tensor(operand1)
        )
        tensor = tensor.to(torch_dtype).flatten()
        tilized = tilize_block(tensor, dimensions, input_format).flatten()
        op = self.ops[operation]
        op_res = [int(op(int(x))) for x in tilized.tolist()]
        result = torch.tensor(op_res, dtype=torch_dtype)
        result = untilize_block(result, input_format, dimensions).flatten()
        return result

    # The two unary shifts do NOT share an out-of-range rule: left shift zeroes the result,
    # right shift clamps the amount to 31 and shifts anyway. They agree for a positive operand
    # and part company for a negative one, where the clamped arithmetic shift gives -1. Both
    # take the amount as an unsigned, so a negative amount arrives as a large unsigned and is
    # out of range that way.
    def _shift_amount(self) -> int:
        return int(self._int_shift_amount)

    def _left_shift(self, x):
        # calculate_left_shift: `out_of_range ? vInt(0) : (v << amt)`. The lane is 32 bits
        # wide, so bits shifted past bit 31 are lost and the result wraps.
        n = self._shift_amount()
        if n < 0 or n >= 32:
            return 0
        return wrap_int32(int(x) << n)

    def _right_shift(self, x):
        # An arithmetic shift at an amount clamped to 31. Python's >> is already
        # sign-propagating, so it reproduces the kernel, including the -1 that an out-of-range
        # amount gives for a negative operand.
        n = self._shift_amount()
        eff = 31 if (n < 0 or n >= 32) else n
        return int(x) >> eff

    def _unary_max_int32(self, x):
        return max(int(x), self._int_maxmin_scalar)

    def _softcap(self, x):
        return sfpu_softcap(x, SOFTCAP_BETA)

    def _bitwise_not(self, x):
        # calculate_bitwise_not: ~x on the 32-bit pattern; Python's ~ is exact on int32.
        return ~int(x)

    # calculate_sfpu_unary_bitwise combines the 32-bit pattern with the harness' scalar.
    def _unary_bitwise_and(self, x):
        return wrap_int32(int(x) & UNARY_BITWISE_SCALAR)

    def _unary_bitwise_or(self, x):
        return wrap_int32(int(x) | UNARY_BITWISE_SCALAR)

    def _unary_bitwise_xor(self, x):
        return wrap_int32(int(x) ^ UNARY_BITWISE_SCALAR)

    def _rsub_scalar_int32(self, x):
        # calculate_rsub_scalar_int32: scalar - x, a two's-complement add that wraps.
        return wrap_int32(RSUB_INT32_SCALAR - int(x))

    def _remainder_uint32(self, x):
        # calculate_remainder_uint32_scalar: the 32-bit pattern read as unsigned, mod the scalar.
        return wrap_int32((int(x) & 0xFFFFFFFF) % REMAINDER_UINT32_SCALAR)

    def _unary_min_int32(self, x):
        return min(int(x), self._int_maxmin_scalar)

    def _neg(self, x):
        return -x

    def _dropout(self, x):
        # Only the endpoints are deterministic: p = 1 drops every datum, p = 0 keeps x * scale.
        if self._dropout_probability == DROPOUT_PROBABILITY_MAX:
            return 0.0
        if self._dropout_probability != 0:
            raise ValueError(
                f"dropout golden needs p = 0 or p = 1, got operand {self._dropout_probability:#x}"
            )
        return x * self._dropout_scale

    def _typecast(self, x):
        # Typecast is an elementwise identity at the value level; the src->dst format
        # conversion is applied by the golden framework's dst_format / output-format
        # casting (and, for class-1 MXFP8 pairs, by the unpack/pack gasket on hardware).
        return x

    def _gelu(self, x):
        # At a 16-bit Dest the kernel's contract is torch's own bf16 gelu, staircase and
        # all: ckernel_sfpu_gelu.h answers 0 for x <= -5.54 because torch's fp32
        # 1 + erf(...) cancels there ("matches torch.gelu BF16 saturation"). Judged
        # against the exact tail, that designed 0 read 13,088 bf16 steps.
        if self._work_dtype() != torch.float64:
            result = torch.nn.functional.gelu(self._work_tensor(x))
            return self._elementwise_result(result, x)
        # At a 32-bit Dest, x * Phi(x) as 0.5 * x * erfc(-x / sqrt(2)): torch's
        # 0.5 * x * (1 + erf(...)) cancels to 0 below x ~ -8.4 even in fp64, where the
        # answer is still -1.9e-16.
        return self._in_fp64(
            x, lambda v: 0.5 * v * torch.special.erfc(-v / math.sqrt(2.0))
        )

    def _gelu_tanh(self, x):
        # Matches calculate_gelu_tanh: the tanh approximation of GELU,
        # 0.5 * x * (1 + tanh(u)), u = sqrt(2/pi) * (x + 0.044715 * x^3). Evaluated as
        # x * sigmoid(2u), the same function: 1 + tanh(u) cancels -- in fp32 at x = -6,
        # where the answer is -8.4e-11 and torch reads -0.0, and in fp64 below x ~ -7.25
        # -- and sigmoid never forms the difference.
        def gelu_tanh(v):
            u = math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3)
            return v * torch.sigmoid(2.0 * u)

        return self._in_fp64(x, gelu_tanh)

    def _gelu_derivative(self, x):
        # d/dx [x * Phi(x)] = Phi(x) + x * phi(x), with the erf-based standard
        # normal CDF/PDF (matches the kernel's exact-gelu derivative, not the
        # tanh approximation): Phi(x) = 0.5*(1+erf(x/sqrt2)), phi(x) = N(0,1) pdf.
        phi = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        return cdf + x * phi

    def _quick_gelu(self, x):
        # The exact value of the leaf in float64,
        # at the input as the SFPU reads it (a subnormal as 0).
        x = 0.0 if abs(float(x)) < 2.0**-126 else x
        return self._in_fp64(x, lambda a: (a / (1 + torch.exp(-1.702 * a))))

    def _rand(self, x):
        # No element-wise golden exists: the midpoint is only valid ahead of a downstream op whose
        # result is the same for every draw. test_rand_quasar checks rand statistically.
        return RAND_FROM + RAND_SCALE / 2

    def _fill(self, x, const_value=5):
        input_tensor = (
            x
            if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=format_dict[self.dst_format])
        )
        return self._elementwise_result(input_tensor.fill_(const_value), x)

    # Slope and offset exactly as hardsigmoid_init programs them into vConstFloatPrgm0/1.
    # 0.1666666716337204 is the fp32 value of 1/6, not a rounding of the literal.
    _HARDSIGMOID_SLOPE = 0.1666666716337204
    _HARDSIGMOID_OFFSET = 0.5

    def _hardsigmoid(self, x):
        # The kernel is `_relu_max_body_(x * slope + offset, 1.0)` -- the same helper relu_max
        # uses, which is why both diverged from their goldens at NaN in the same way. Not
        # torch.nn.functional.hardsigmoid: that clamps under IEEE and returns NaN.
        return sfpu_relu_max(
            float(x) * self._HARDSIGMOID_SLOPE + self._HARDSIGMOID_OFFSET, 1.0
        )

    def _sigmoid(self, x):
        input_tensor = self._work_tensor(x)
        return self._elementwise_result(torch.nn.functional.sigmoid(input_tensor), x)

    def _threshold(self, x, t=THRESHOLD_T, v=THRESHOLD_V):
        input_tensor = (
            x
            if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=format_dict[self.dst_format])
        )
        return self._elementwise_result(
            torch.nn.functional.threshold(input_tensor, t, v), x
        )

    def _relu_max(self, x):
        # Threshold first, then the relu clamp: that order turns a NaN into the threshold,
        # where relu-then-threshold would keep it. The threshold comes from
        # _relu_max_threshold because the threshold sweep drives relu6's 6.0, a zero and a
        # negative one besides the fixed default.
        return sfpu_relu_max(float(x), float(self._relu_max_threshold))

    def _relu_min(self, x, threshold=RELU_MIN_THRESHOLD):
        if isinstance(x, int):
            # Integer dst: an exact integer max, independent of both dst_format and of how
            # each arch performs the compare, since none of those can change the result.
            # The threshold comes from _relu_min_int_threshold because the int32 sweep drives
            # negative values, which the float default cannot express.
            return max(x, int(self._relu_min_int_threshold))
        # Float dst: a max under the SFPU's total order rather than IEEE's -- see
        # sfpu_total_order_key. It diverges from torch.max only on -NaN, which the device
        # discards in favour of the threshold exactly as it does -inf. No sweep injects -NaN
        # today, so the choice changes no current result.
        return sfpu_max(float(x), float(threshold))

    def _lrelu(self, x, negative_slope=LRELU_NEGATIVE_SLOPE):
        input_tensor = (
            x
            if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=format_dict[self.dst_format])
        )
        return self._elementwise_result(
            torch.nn.functional.leaky_relu(input_tensor, negative_slope=negative_slope),
            x,
        )

    def _erf(self, x):
        return self._torch_unary(x, torch.erf)

    def _erfc(self, x):
        return self._torch_unary(x, torch.erfc)

    def _expm1(self, x):
        return self._torch_unary(x, torch.expm1)

    def _cbrt(self, x):
        # Cube root preserves sign: cbrt(x) = sign(x) * |x|^(1/3).
        return self._torch_unary(
            x, lambda t: torch.sign(t) * torch.abs(t).pow(1.0 / 3.0)
        )

    def _i1_bessel(self, x):
        if isinstance(x, (int, float)):
            return self._i1_bessel_scalar(x)
        values = [self._i1_bessel_scalar(value) for value in x.flatten().tolist()]
        return torch.tensor(values, dtype=x.dtype).reshape(x.shape)

    def _i1_bessel_scalar(self, x):
        # Torch's result at its special inputs, else i1(x), rounded once onto Dest's grid.
        if math.isnan(x):
            return self._infinite(math.nan)
        if math.isinf(x):
            return self._infinite(math.nan) if x > 0 else self._infinite(math.nan)
        if x == 0.0:
            return (
                self._infinite(0.0)
                if math.copysign(1.0, x) > 0
                else self._infinite(0.0)
            )
        fast = None
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        if bits & 0xFFFF == 0 and struct.unpack("<f", struct.pack("<f", x))[0] == x:
            try:
                fast = self._bf16_table("torch.special.i1(x)")[bits >> 16]
            except (ArithmeticError, ValueError):
                fast = None
        rounded = self._round_fast(fast, 1.9571240437549286e-14)
        if rounded is not None:
            return self._infinite(rounded)
        with mpmath.workprec(320):
            x = mpmath.mpf(x)
            return self._infinite(self._round_once_to_dest(mpmath.besseli(1, x)))

    def _sign(self, x):
        # Matches calculate_sign: -1 for x<0, 0 for x==0, +1 otherwise.
        return self._elementwise_result(
            torch.sign(torch.as_tensor(x, dtype=torch.float32)), x
        )

    def _tanh_derivative(self, x):
        # tanh'(x) = 1 - tanh(x)^2 = sech^2(x).
        t = math.tanh(x)
        return 1.0 - t * t

    def _tanh_derivative_lut(self, x):
        # The legacy kernel computes 1 - tanh(x)^2 from the raw SFPLUT rather than from an
        # accurate tanh, so the golden models that same piecewise-linear LUT. Validating it
        # against an accurate tanh would fail by design.
        # These six segments must match tanh_derivative_init's 6-entry SFPLUTFP32 table
        # exactly (TABLE1 breakpoints). It is fitted for sech^2 and is not tanh_init's table.
        a = abs(x)
        if a < 0.5:
            t = 0.93701171875 * a
        elif a < 1.0:
            t = 0.5869140625 * a + 0.183837890625
        elif a < 1.5:
            t = 0.277099609375 * a + 0.49365234375
        elif a < 2.0:
            t = 0.11181640625 * a + 0.74169921875
        elif a < 3.0:
            t = 0.03070068359375 * a + 0.90625
        else:
            t = 1.0
        return 1.0 - t * t

    def _hardmish(self, x):
        # hardmish(x) = x * clamp(0.5*x + 1, 0, 1).
        return self._torch_unary(x, lambda t: t * torch.clamp(0.5 * t + 1.0, 0.0, 1.0))

    def _lgamma(self, x):
        # Single-tile Stirling kernel is accurate for x >= ~0.5 (domain-restricted).
        return self._torch_unary(x, torch.lgamma)

    def _digamma(self, x):
        # digamma = d/dx ln(gamma(x)); kernel LUT is fit on [0.01, 102].
        return self._torch_unary(x, torch.digamma)

    def _identity(self, x):
        return x

    # Fixed scalar dispatch constants mirrored from sfpu_operations.h. The ones an edge
    # probe has to land on exactly come from sfpu_dispatch_constants, which both this
    # golden and sfpu_domains._OP_EDGES read — see that module for why they are not
    # written twice. The rest are local because nothing probes at them.
    _PRELU_SLOPE = PRELU_SLOPE
    _RPOW_BASE = 2.0
    _UNARY_POWER_EXP = 2.0
    _FMOD_DIVISOR = 2.0
    _REMAINDER_DIVISOR = 2.0
    _UNARY_COMP_THRESHOLD = UNARY_COMP_THRESHOLD
    _UNARY_MAX_MIN_VALUE = UNARY_MAX_MIN_VALUE
    _XIELU_ALPHA_P = 1.0
    _XIELU_ALPHA_N = 1.0
    _XIELU_BETA = 0.5
    _HARDSHRINK_LAMBDA = HARDSHRINK_LAMBDA
    _SOFTPLUS_BETA = SOFTPLUS_BETA
    _SOFTPLUS_THRESHOLD = SOFTPLUS_THRESHOLD

    def _prelu(self, x):
        return x if x >= 0.0 else self._PRELU_SLOPE * x

    def _rpow(self, x):
        return self._torch_unary(
            x, lambda t: torch.pow(torch.tensor(self._RPOW_BASE), t)
        )

    def _unary_power_iterative(self, x):
        # calculate_unary_power_iterative with the harness exponent 3: repeated fp32 products
        # (result = x * (x * x)), not torch.pow, so the last-ulp rounding matches the kernel.
        def cube(t):
            t32 = t.to(torch.float32)
            return t32 * t32 * t32

        return self._torch_unary(x, cube)

    def _unary_power(self, x):
        return self._torch_unary(x, lambda t: torch.pow(t, self._UNARY_POWER_EXP))

    def _fmod(self, x):
        result = self._torch_unary(
            x, lambda t: torch.fmod(t, torch.tensor(self._FMOD_DIVISOR))
        )
        # calculate_fmod applies copysgn even to inf - inf. Keep that sign when
        # the Dest/pack path subsequently converts the NaN to a signed infinity.
        if isinstance(x, torch.Tensor):
            return torch.copysign(result, x)
        return math.copysign(result, x)

    def _remainder(self, x):
        return self._torch_unary(
            x, lambda t: torch.remainder(t, torch.tensor(self._REMAINDER_DIVISOR))
        )

    # The four ordered comparisons rank by the SFPU's total order rather than by IEEE, so a
    # NaN operand compares as larger than every finite value instead of making the result
    # false. See sfpu_total_order_key. Python's own operators are IEEE, so they cannot be
    # used here even though they agree on every finite input.
    def _unary_gt(self, x):
        return 1.0 if _order(x) > _order(self._UNARY_COMP_THRESHOLD) else 0.0

    def _unary_lt(self, x):
        return 1.0 if _order(x) < _order(self._UNARY_COMP_THRESHOLD) else 0.0

    def _unary_ge(self, x):
        return 1.0 if _order(x) >= _order(self._UNARY_COMP_THRESHOLD) else 0.0

    def _unary_le(self, x):
        return 1.0 if _order(x) <= _order(self._UNARY_COMP_THRESHOLD) else 0.0

    def _unary_ne(self, x):
        return 1.0 if x != self._UNARY_COMP_THRESHOLD else 0.0

    def _unary_eq(self, x):
        return 1.0 if x == self._UNARY_COMP_THRESHOLD else 0.0

    def _unary_max(self, x):
        return sfpu_max(x, self._UNARY_MAX_MIN_VALUE)

    def _unary_min(self, x):
        # Under the total order a +NaN is the maximum, so min() returns the *other* operand
        # -- which is why this diverged from a Python min() and _unary_max did not.
        return sfpu_min(x, self._UNARY_MAX_MIN_VALUE)

    def _polygamma(self, x):
        # At a pole (an integer <= 0) torch answers a large finite number -- 1.8e31 at
        # x = -6 in fp64, 4.3e15 in fp32 -- where the function is +inf for an odd order
        # (every term of sum 1 / (x + k)**(n + 1) is positive) and has no limit for an
        # even one. A block-quantized input lands on these, and the kernel's correct inf
        # read as a failure against the finite golden. Not through `_torch_unary`: its
        # Float16 rule would make the pole's inf a NaN, which the sweep never judges, so
        # any answer there would pass (see `_sinh`).
        if x <= 0 and float(x).is_integer():
            return math.inf if self._polygamma_order % 2 else math.nan
        return self._torch_unary(x, lambda t: torch.polygamma(self._polygamma_order, t))

    def _xielu(self, x):
        # Mirrors calculate_xielu: beta = 0.5, alpha_p/alpha_n learnable params.
        beta_mul_x = self._XIELU_BETA * x
        if x > 0.0:
            return self._XIELU_ALPHA_P * x * x + beta_mul_x
        return self._XIELU_ALPHA_N * (math.expm1(x) - x) + beta_mul_x

    def _hardshrink(self, x):
        # hardshrink(x) = x when |x| > lambda, else 0. NaN propagates rather than falling into
        # the shrink band, matching both torch and the kernel.
        if math.isnan(x):
            return x
        return x if abs(x) > self._HARDSHRINK_LAMBDA else 0.0

    def _softplus(self, x):
        # softplus(x) = (1/beta) * ln(1 + exp(beta*x)); linear above threshold.
        return self._torch_unary(
            x,
            lambda t: torch.nn.functional.softplus(
                t, beta=self._SOFTPLUS_BETA, threshold=self._SOFTPLUS_THRESHOLD
            ),
        )

    def _sigmoid_appx(self, x):
        # Golden is the exact sigmoid; the kernel is a LUT approximation of it.
        return self._torch_unary(x, torch.sigmoid)

    _FILL_ROWS_OPS = (MathOperation.FillRows, MathOperation.FillRowsCt)
    _WHOLE_TENSOR_OPS = (
        MathOperation.Cumsum,
        MathOperation.Cumprod,
        MathOperation.Ema,
        *_FILL_ROWS_OPS,
    )

    def _cumprod(self, x, dimensions: tuple[int, int]):
        """Column-wise (top-to-bottom) cumulative product inside each 32x32 tile.

        Same contract as :meth:`_cumsum`: tiles are independent (carry seeded 1.0 per tile),
        the product is accumulated in float32 and the caller applies the Dest-format rounding.
        """
        rows, cols = dimensions[0], dimensions[1]
        tiles = x.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
        return torch.cumprod(tiles.to(torch.float32), dim=1).flatten()

    @staticmethod
    def _fill_tile_rows(x, dimensions, value, row_range):
        """Rows [begin, end) of every 32x32 tile <- value, every other datum unchanged."""
        begin, end = row_range
        rows, cols = dimensions[0], dimensions[1]
        tiles = (
            x.to(torch.float32)
            .reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
            .clone()
        )
        tiles[:, begin:end, :, :] = float(value)
        return tiles.flatten()

    def _fill_rows(self, x, dimensions: tuple[int, int], value):
        return self._fill_tile_rows(x, dimensions, value, FILL_ROWS_FUSER_RANGE)

    def _fill_rows_ct(self, x, dimensions: tuple[int, int], value):
        return self._fill_tile_rows(x, dimensions, value, FILL_ROWS_CT_FUSER_RANGE)

    def _cumsum(self, x, dimensions: tuple[int, int]):
        """Column-wise (top-to-bottom) cumulative sum inside each 32x32 tile.

        Reached through the whole-tensor branch of __call__, so ``x`` is the untilized view of
        the [H, W] tensor already in the Dest format. Tiles are independent, and the sum is
        accumulated in float32; the caller applies the single Dest-format rounding.
        """
        rows, cols = dimensions[0], dimensions[1]
        tiles = x.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
        return torch.cumsum(tiles.to(torch.float32), dim=1).flatten()

    def _ema(self, x, dimensions: tuple[int, int]):
        """Column-wise EMA inside each 32x32 tile, on the untilized view (see ema_down_columns)."""
        rows, cols = dimensions[0], dimensions[1]
        return ema_down_columns(x.reshape(rows, cols), chain_rows=TILE_DIM).flatten()

    # Pools whose NaN result is emitted by the datapath rather than selected from a lane, so
    # its sign is the ISA's to choose and the golden canonicalises it. Max and Min instead
    # return the lane they picked, sign included -- see _reduce_extremum.
    _SFPMAD_REDUCE_POOLS = (ReducePool.Sum, ReducePool.Average)

    @classmethod
    def _model_reduce_dest_and_pack(
        cls,
        reduced,
        input_format: DataFormat,
        output_format: DataFormat,
        dest_acc,
        reduce_pool: ReducePool = None,
    ):
        """The Dest write and the pack, for the reduce path that returns before both.

        Same two steps and the same order as the element-wise path above: canonicalise the sign
        of a NaN the fold emitted, round to the width Dest holds while keeping that sign across
        the cast, then substitute a signed infinity wherever the packer cannot write a NaN
        through this pipeline. Only the float axis is modelled; integer reduce operands never
        reach here.

        The Quasar packer has no NaN-to-infinity substitution, so the last step is
        Wormhole/Blackhole only. That was measured on the Quasar simulator for the Float16_b and
        Float32 same-format reduce specials only: there a NaN reaches L1 as a quiet NaN of its
        sign. Other formats are assumed to behave the same until measured, and the element-wise
        and binary pack models in this file still apply the Wormhole/Blackhole substitution on
        Quasar. Silicon confirmation is pending (#69552).
        """
        if input_format.is_integer() or output_format.is_integer():
            return reduced

        if reduce_pool in cls._SFPMAD_REDUCE_POOLS:
            reduced = torch.where(torch.isnan(reduced), reduced.abs(), reduced)

        dst_format = (
            DataFormat.Float32
            if dest_acc == DestAccumulation.Yes
            else (
                DataFormat.Float16
                if DataFormat.Float16 in (input_format, output_format)
                else DataFormat.Float16_b
            )
        )
        result = cast_to_dest_dtype(
            reduced.to(torch.float32), format_dict[dst_format]
        ).float()
        if (
            get_chip_architecture() != ChipArchitecture.QUASAR
            and not nan_survives_to_l1(input_format, output_format, dest_acc)
        ):
            result = convert_nan_to_inf(result)
        return result.reshape(reduced.shape)

    @staticmethod
    def _reduce_extremum(x, dim: int, want_max: bool):
        """Fold *x* along *dim* with the comparator the reduce kernel actually uses.

        The MAX/MIN reduce is a bare SFPSWAP with no NaN guard, so the SFPU total order reaches
        the result: +NaN outranks every finite value and -NaN is below -inf, where torch's
        max/min would propagate the NaN instead. A fold rather than one vectorised compare,
        since that order is not expressible as torch.max. Integer formats keep torch: they
        arrive with an integer dtype, and there is no NaN on that axis.

        Quasar's compare is not that order; see _quasar_reduce_extremum.
        """
        if not torch.is_floating_point(x):
            return (
                torch.max(x, dim=dim).values
                if want_max
                else torch.min(x, dim=dim).values
            )

        if get_chip_architecture() == ChipArchitecture.QUASAR:
            return UnarySFPUGolden._quasar_reduce_extremum(x, dim, want_max)

        moved = x.movedim(dim, 0)
        result = moved[0]
        for i in range(1, moved.shape[0]):
            result = (
                sfpu_max_elementwise(result, moved[i])
                if want_max
                else sfpu_min_elementwise(result, moved[i])
            )
        return result

    @staticmethod
    def _quasar_reduce_extremum(x, dim: int, want_max: bool):
        """The Quasar MAX/MIN reduce, folded in calculate_reduce's own order.

        Quasar's fp32 SFPSWAP compare never swaps when either operand is NaN, and treats
        -0 == +0 (ckernel_sfpu_topk.h), so every reduce_combine keeps its DST operand on a NaN or
        a tie: a NaN already in DST sticks, and a NaN arriving as SRC is dropped. Whether a NaN
        reaches the output therefore depends on where it sits in the fold, so the fold is
        modelled step for step. Taken from the Quasar simulator and that topk comment; silicon
        confirmation is pending (#69552). `a . b` below keeps a unless b is ordered and wins.

        Column (reduce_col_tile, one 32-row tile): row 4 * k + q of a half tile is row group k,
        LREG row q. Each half folds g0 . (g1 . (g2 . g3)), the top half then takes the bottom one,
        and after SFPTRANSP the four quarters fold Q0 . (Q1 . (Q2 . Q3)). Row 0 is the only
        position a NaN survives from.

        Row (reduce_row_block): per tile, lane j folds (c[2j] . c[2j+1]) . (c[16+2j] . c[17+2j]);
        the tiles fold left to right into an accumulator seeded from the first; then the 8 lanes
        (QUASAR_REDUCE_SFPU_COLUMNS) fold with rotated copies at distances 4, 2 and 1 (column X
        feeds X+1), and column 0 is lane 0. Column 0 is the only position a NaN survives from.

        A reduced axis shorter than a tile -- the sub-tile column sweep hands over only its real
        rows -- is padded with the infinity that never wins, standing in for the stimulus pad.
        """

        def fold(dst, src):
            wins = (dst < src) if want_max else (src < dst)
            return torch.where(wins, src, dst)

        def chain(a, b, c, d):
            return fold(a, fold(b, fold(c, d)))

        moved = x.movedim(dim, 0)
        short = -moved.shape[0] % TILE_DIM
        if short:
            pad = torch.full(
                (short, *moved.shape[1:]),
                -math.inf if want_max else math.inf,
                dtype=moved.dtype,
            )
            moved = torch.cat([moved, pad])

        if dim == 0:
            if moved.shape[0] != TILE_DIM:
                raise ValueError(
                    f"a Quasar column reduce folds one 32-row tile, got {moved.shape[0]} rows"
                )
            half = TILE_DIM // 2
            quarters = [
                fold(
                    chain(*(moved[4 * k + q] for k in range(4))),
                    chain(*(moved[half + 4 * k + q] for k in range(4))),
                )
                for q in range(4)
            ]
            return chain(*quarters)

        acc = None
        for start in range(0, moved.shape[0], TILE_DIM):
            c = moved[start : start + TILE_DIM]
            lanes = torch.stack(
                [
                    fold(
                        fold(c[2 * j], c[2 * j + 1]),
                        fold(c[FACE_C_DIM + 2 * j], c[FACE_C_DIM + 2 * j + 1]),
                    )
                    for j in range(QUASAR_REDUCE_SFPU_COLUMNS)
                ]
            )
            acc = lanes if acc is None else fold(acc, lanes)
        distance = QUASAR_REDUCE_SFPU_COLUMNS // 2
        while distance:
            acc = fold(acc, torch.roll(acc, shifts=distance, dims=0))
            distance //= 2
        return acc[0]

    def _reduce_columns(self, x, reduce_pool: ReducePool):
        """Reduce columns across tiles, computing sum, average, or max."""
        # Reduce columns within this tensor
        # Take max along the height (dim=0) for each column
        if reduce_pool == ReducePool.Max:
            reduced_tile = self._reduce_extremum(x, dim=0, want_max=True)
        elif reduce_pool == ReducePool.Min:
            reduced_tile = self._reduce_extremum(x, dim=0, want_max=False)
        elif reduce_pool == ReducePool.Sum:
            reduced_tile = torch.sum(x, dim=0)
        elif reduce_pool == ReducePool.Average:
            reduced_tile = torch.sum(x, dim=0) / x.shape[0]
        else:
            raise ValueError(f"Unsupported reduce pool type: {reduce_pool}")

        # Construct golden tensor: first row is column max, others are zero
        reduced_tile_tensor = torch.zeros_like(x)
        reduced_tile_tensor[0, :] = reduced_tile
        return reduced_tile_tensor

    def _reduce_rows(self, x, reduce_pool: ReducePool):
        """Reduce rows across tiles, computing sum, average, min, or max."""
        if reduce_pool == ReducePool.Max:
            reduced_tile = self._reduce_extremum(x, dim=1, want_max=True)
        elif reduce_pool == ReducePool.Min:
            reduced_tile = self._reduce_extremum(x, dim=1, want_max=False)
        elif reduce_pool == ReducePool.Sum:
            reduced_tile = torch.sum(x, dim=1)
        elif reduce_pool == ReducePool.Average:
            reduced_tile = torch.sum(x, dim=1) / x.shape[1]
        else:
            raise ValueError(
                f"Unsupported reduce pool type for row reduction: {reduce_pool}"
            )

        # Construct golden tensor: first column is row max, others are zero
        reduced_tile_tensor = torch.zeros_like(x)
        reduced_tile_tensor[:, 0] = reduced_tile
        return reduced_tile_tensor


@register_golden
class EltwiseBinaryGolden(FidelityMasking):
    def __init__(self):
        self.ops = {
            MathOperation.Elwadd: self._add,
            MathOperation.Elwsub: self._sub,
            MathOperation.Elwmul: self._mul,
        }

    def _quantize_input(self, operand, input_fmt, output_fmt):
        """Quantize a single operand to match what hardware sees after unpack."""
        if input_fmt is None:
            return to_tensor(operand, output_fmt)
        if input_fmt == DataFormat.Bfp2_b:
            return _bfp2b_to_float16b(operand)
        if input_fmt == DataFormat.Bfp4_b:
            return _bfp4b_to_float16b(operand)
        if input_fmt == DataFormat.Bfp8_b:
            return _bfp8b_to_float16b(operand)
        if input_fmt.is_mx_format():
            return quantize_mx_tensor_chunked(operand, input_fmt)
        return to_tensor(operand, input_fmt)

    _UNSET = object()

    def _compute_eltwise(
        self,
        op,
        t1,
        t2,
        src_formats,
        math_fidelity,
        keep_float32=False,
        exponent_bias=127,
    ):
        """Compute a single eltwise operation with fidelity masking.

        *src_formats* is the (SrcA, SrcB) source-register format pair the fidelity
        phases mask. When ``keep_float32`` is True, the result stays in float32 (used by
        accumulation paths that need extra precision before the final cast).
        """
        src_a_format, src_b_format = src_formats
        MATH_FIDELITY_TO_ITER_COUNT = {
            MathFidelity.LoFi: 0,
            MathFidelity.HiFi2: 1,
            MathFidelity.HiFi3: 2,
            MathFidelity.HiFi4: 3,
        }
        fidelity_iter_count = MATH_FIDELITY_TO_ITER_COUNT[math_fidelity]

        if keep_float32:
            t1 = t1.to(torch.float32)
            t2 = t2.to(torch.float32)

        if op == MathOperation.Elwmul:
            result = None
            for fidelity_iter in range(fidelity_iter_count + 1):
                # Each phase masks the *original* operands: the phases decompose one
                # multiply into high/low mantissa halves, so feeding a phase the
                # already-masked operands zeroes every phase past the first and makes
                # HiFi2/3/4 silently degrade to LoFi.
                masked_1, masked_2 = self._apply_fidelity_masking(
                    src_a_format, t1, t2, fidelity_iter, data_format_b=src_b_format
                )
                if src_a_format != src_b_format:
                    # A partial product of the two masked mantissas is exact in fp32;
                    # _mul would otherwise round it to SrcA's (narrower) dtype.
                    masked_1 = masked_1.to(torch.float32)
                    masked_2 = masked_2.to(torch.float32)
                phase_result = self.ops[op](masked_1, masked_2)
                if fidelity_iter == 0:
                    result = phase_result
                else:
                    result += phase_result
        else:
            result = self.ops[op](t1, t2)

        if op == MathOperation.Elwmul:
            result = _flush_product_underflow(t1, t2, result, exponent_bias)

        return result

    def _binary_int_op(self, op, t1, t2, data_format):
        """Integer eltwise op in int32. Int8 operands cannot overflow int32."""
        torch_format = format_dict[data_format]
        t1_int32 = t1.to(torch.int32)
        t2_int32 = t2.to(torch.int32)
        if op == MathOperation.Elwadd:
            res = t1_int32 + t2_int32
        elif op == MathOperation.Elwsub:
            res = t1_int32 - t2_int32
        elif op == MathOperation.Elwmul:
            res = t1_int32 * t2_int32
        else:
            raise ValueError(f"Unsupported integer eltwise operation: {op}")
        return res.to(torch_format)

    def _eltwise_integer(
        self,
        op,
        operand1,
        operand2,
        data_format,
        input_format,
        acc_to_dest,
        tile_shape,
        num_tiles_per_accumulation,
    ):

        t1 = to_tensor(operand1, input_format)
        t2 = to_tensor(operand2, input_format)

        if acc_to_dest:
            tile_size = tile_shape.total_tile_size()
            num_total_tiles = t1.numel() // tile_size
            num_blocks = num_total_tiles // num_tiles_per_accumulation
            if num_blocks <= 0:
                raise ValueError("Accumulation requires at least one complete block")

            t1_tiles = t1.view(num_total_tiles, tile_size)
            t2_tiles = t2.view(num_total_tiles, tile_size)

            used_tiles = num_blocks * num_tiles_per_accumulation
            partials = self._binary_int_op(
                op, t1_tiles[:used_tiles], t2_tiles[:used_tiles], data_format
            ).reshape(num_blocks, num_tiles_per_accumulation, tile_size)
            return apply_l1_accumulation(
                list(partials.unbind(dim=1)), data_format
            ).flatten()

        return self._binary_int_op(op, t1, t2, data_format)

    def __call__(
        self,
        op,
        operand1,
        operand2,
        data_format,
        math_fidelity,
        input_format=None,
        input_format_B=_UNSET,
        acc_to_dest=False,
        tile_shape=None,
        num_tiles_per_accumulation=1,
        dest_acc=DestAccumulation.No,
    ):
        if tile_shape is None:
            tile_shape = construct_tile_shape()

        if op not in self.ops:
            raise ValueError(f"Unsupported Eltwise operation: {op}")

        # If input_format_B is not provided at all, default to input_format.
        # If explicitly passed as None, it means "already quantized, skip".
        if input_format_B is EltwiseBinaryGolden._UNSET:
            input_format_B = input_format

        if input_format is not None and input_format.is_integer():
            return self._eltwise_integer(
                op,
                operand1,
                operand2,
                data_format,
                input_format,
                acc_to_dest,
                tile_shape,
                num_tiles_per_accumulation,
            )

        # On Quasar the dest register's physical storage follows the SrcA format,
        # so MX-output paths keep that precision through the golden
        # and multi-tile accumulation rounds the same way as hardware.
        out_is_mx = data_format.is_mx_format()
        hw_dest_dtype = (
            torch.float32
            if dest_acc == DestAccumulation.Yes
            else (
                torch.float16
                if (out_is_mx and input_format == DataFormat.Float16)
                else torch.bfloat16
            )
        )
        # Step 1: Quantize each input independently to match what hardware sees
        # after unpacking from L1. Each operand uses its own format.
        operand1 = self._quantize_input(operand1, input_format, data_format)
        operand2 = self._quantize_input(operand2, input_format_B, data_format)

        # Fidelity masking models the source register decomposition, so it uses the input
        # formats rather than the output format. BFP/MX operands unpack to Float16_b. Each
        # source register keeps its own format: a Float32 SrcB next to a Float16_b SrcA
        # holds TF32 (truncated), and the multiplier's fidelity phases read those TF32
        # mantissa bits. An operand passed already quantized (None) takes the
        # other operand's format.
        def _src_reg_format(fmt):
            if fmt is None:
                return None
            if (
                fmt in (DataFormat.Bfp4_b, DataFormat.Bfp8_b, DataFormat.Bfp2_b)
                or fmt.is_mx_format()
            ):
                return DataFormat.Float16_b
            return fmt

        src_a_fmt = _src_reg_format(input_format)
        src_b_fmt = _src_reg_format(input_format_B)
        fallback_fmt = src_a_fmt or src_b_fmt or data_format
        src_formats = (src_a_fmt or fallback_fmt, src_b_fmt or fallback_fmt)

        t1, t2 = operand1, operand2

        # Step 2: Calculate the eltwise result
        if acc_to_dest:
            # The concept of tile should only be used when we have accumulation, otherwise we can use the entire tensor.
            tile_size = tile_shape.total_tile_size()
            num_total_tiles = t1.numel() // tile_size
            num_blocks = num_total_tiles // num_tiles_per_accumulation
            if num_blocks <= 0:
                raise ValueError("Accumulation requires at least one complete block")

            t1_tiles = t1.view(num_total_tiles, tile_size)
            t2_tiles = t2.view(num_total_tiles, tile_size)

            used_tiles = num_blocks * num_tiles_per_accumulation
            partials = self._compute_eltwise(
                op,
                t1_tiles[:used_tiles],
                t2_tiles[:used_tiles],
                src_formats,
                math_fidelity,
                keep_float32=True,
                exponent_bias=15 if hw_dest_dtype is torch.float16 else 127,
            ).reshape(num_blocks, num_tiles_per_accumulation, tile_size)
            block_acc = partials[:, 0].to(hw_dest_dtype)
            for tile in range(1, num_tiles_per_accumulation):
                block_acc = (block_acc.to(torch.float32) + partials[:, tile]).to(
                    hw_dest_dtype
                )
            result = block_acc.flatten()
        else:
            result = self._compute_eltwise(
                op,
                t1,
                t2,
                src_formats,
                math_fidelity,
                # A Float32 output from 16-bit operands keeps the fp32 Dest result; rounding it
                # to the operand dtype first would check the packed value against a BF16 golden.
                keep_float32=data_format == DataFormat.Float32,
                exponent_bias=15 if hw_dest_dtype is torch.float16 else 127,
            )

        # Quantize output to match what hardware packs back into L1.
        if data_format == DataFormat.Bfp2_b:
            result = _bfp2b_to_float16b(result.to(torch.bfloat16))
        elif data_format == DataFormat.Bfp4_b:
            result = _bfp4b_to_float16b(result.to(torch.bfloat16))
        elif data_format == DataFormat.Bfp8_b:
            result = _bfp8b_to_float16b(result.to(torch.bfloat16))
        elif data_format.is_mx_format():
            # MX output conversion happens in the packer gasket, so quantize from the current
            # result dtype rather than forcing an extra bfloat16 cast first. Hardware flushes
            # subnormals where the math unit writes Dest, before that conversion, so flush
            # against Dest's own precision here as well as in the final _apply_ftz.
            result = _flush_subnormals_of_dtype(result)
            result = quantize_mx_tensor_chunked(result, data_format)
        else:
            if data_format.is_integer():
                result = saturate_integer(result, data_format)
            else:
                result = to_tensor(result, data_format)

        # Final FTZ pass: hardware always flushes subnormals to zero. Do this
        # after all quantization so it covers every output format (including
        # FP, where it's the only FTZ — the BFP helpers no longer FTZ
        # internally, see bfp_format_utils._finalize_bfp_quantized).
        return _apply_ftz(result, data_format)

    # Operation methods
    @staticmethod
    def _wide_dtype(t):
        """Pick a lossless wide type: int64 for integer tensors, float32 otherwise."""
        if t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            return torch.int64
        return torch.float32

    def _add(self, t1, t2):
        wide = self._wide_dtype(t1)
        return (t1.to(wide) + t2.to(wide)).to(t1.dtype)

    def _sub(self, t1, t2):
        wide = self._wide_dtype(t1)
        return (t1.to(wide) - t2.to(wide)).to(t1.dtype)

    def _mul(self, t1, t2):
        wide = self._wide_dtype(t1)
        return (t1.to(wide) * t2.to(wide)).to(t1.dtype)

    def _copy_dest(self, t1, t2):
        # Dest-to-Dest copy of the first operand; the second is unused.
        return t1

    def _div(self, t1, t2):
        # Compute in float32 to match the SFPU divide path, with the final cast modelling the
        # rounding on store to Dest. IEEE 754 division already produces the special-case
        # results the SFPU helper branches on (0/0 -> NaN, x/0 -> +/-inf, x/x -> 1.0).
        # The SFPU divides through a multiply that reads a subnormal as zero, so flush
        # subnormal operands to a signed zero: a subnormal over a zero divisor gives NaN.
        tiny = torch.finfo(torch.float32).tiny

        def flush(t):
            f = t.to(torch.float32)
            return torch.where(
                f.abs() < tiny, torch.copysign(torch.zeros_like(f), f), f
            )

        return (flush(t1) / flush(t2)).to(t1.dtype)

    def _gt_int(self, t1, t2):
        return (t1 > t2).to(torch.int32)

    def _lt_int(self, t1, t2):
        return (t1 < t2).to(torch.int32)

    def _le_int(self, t1, t2):
        return (t1 <= t2).to(torch.int32)

    def _ge_int(self, t1, t2):
        return (t1 >= t2).to(torch.int32)


# Fixed (in_band, out_band) of the fuser's SfpuCopyDestRows and the (from_row, to_row) pairs,
# applied in order, of its SfpuCopyDestRow.
# Keep in sync with COPY_DEST_ROWS_FUSER_* / COPY_DEST_ROW_FUSER_* in sfpu_operations_quasar.h.
COPY_DEST_ROWS_FUSER_BANDS = (1, 6)
# Every from_row % 4 and to_row % 4 arm of copy_dest_row's SFPTRANSP path, and its same-lane-group path for
# each of the four groups; no pair overwrites a later pair's source.
COPY_DEST_ROW_FUSER_ROWS = (
    (5, 18),
    (9, 1),
    (0, 15),
    (3, 20),
    (14, 29),
    (28, 6),
    (4, 24),
    (10, 30),
    (7, 27),
)

# Keep in sync with RESHUFFLE_ROWS_FUSER_MASK in sfpu_operations_quasar.h.
RESHUFFLE_ROWS_FUSER_MASK = [
    *(31, 30, 16, 15, 255, 32, 0, 0, 0, 47, 5, 5, 48, 254, 17, 3),
    *(1, 2, 31, 31, 100, 8, 9, 15, 16, 255, 20, 21, 22, 64, 7, 0),
]


def _multigammaln_p4(x):
    # torch.mvlgamma(x, p=4) spelled out: it raises for x <= (p - 1) / 2, so the stimuli stay above 1.5.
    terms = sum(torch.special.gammaln(x - i / 2) for i in range(4))
    return terms + 3.0 * math.log(math.pi)


# The fused BF16 backward kernels (<op>_bw_tile) at the parameters TT-NN fits them to: the
# golden is grad * f'(x), by torch autograd in float64.
_BW_FUNCTIONS = {
    MathOperation.SfpuAbsBw: torch.abs,
    MathOperation.SfpuAcosBw: torch.acos,
    MathOperation.SfpuAsinBw: torch.asin,
    MathOperation.SfpuAsinhBw: torch.asinh,
    MathOperation.SfpuAtanhBw: torch.atanh,
    MathOperation.SfpuCoshBw: torch.cosh,
    MathOperation.SfpuEluBw: lambda x: torch.nn.functional.elu(x, alpha=1.0),
    MathOperation.SfpuErfBw: torch.erf,
    MathOperation.SfpuErfinvBw: torch.erfinv,
    MathOperation.SfpuExp2Bw: torch.exp2,
    MathOperation.SfpuExpm1Bw: torch.expm1,
    MathOperation.SfpuHardshrinkBw: lambda x: torch.nn.functional.hardshrink(x, 0.5),
    MathOperation.SfpuHardsigmoidBw: torch.nn.functional.hardsigmoid,
    MathOperation.SfpuHardswishBw: torch.nn.functional.hardswish,
    MathOperation.SfpuHardtanhBw: lambda x: torch.nn.functional.hardtanh(x, -1.0, 1.0),
    MathOperation.SfpuLeakyReluBw: lambda x: torch.nn.functional.leaky_relu(x, 0.01),
    MathOperation.SfpuLogBw: torch.log,
    MathOperation.SfpuLog10Bw: torch.log10,
    MathOperation.SfpuLog1pBw: torch.log1p,
    MathOperation.SfpuLog2Bw: torch.log2,
    MathOperation.SfpuLogSigmoidBw: torch.nn.functional.logsigmoid,
    MathOperation.SfpuLogitBw: torch.logit,
    MathOperation.SfpuMultigammalnBw: _multigammaln_p4,
    MathOperation.SfpuReciprocalBw: torch.reciprocal,
    MathOperation.SfpuReluBw: torch.relu,
    MathOperation.SfpuRelu6Bw: torch.nn.functional.relu6,
    MathOperation.SfpuRsqrtBw: torch.rsqrt,
    MathOperation.SfpuSeluBw: torch.nn.functional.selu,
    MathOperation.SfpuSigmoidBw: torch.sigmoid,
    MathOperation.SfpuSiluBw: torch.nn.functional.silu,
    MathOperation.SfpuSinhBw: torch.sinh,
    MathOperation.SfpuSoftplusBw: lambda x: torch.nn.functional.softplus(
        x, beta=1.0, threshold=20.0
    ),
    MathOperation.SfpuSoftshrinkBw: lambda x: torch.nn.functional.softshrink(x, 0.5),
    MathOperation.SfpuSqrtBw: torch.sqrt,
    MathOperation.SfpuSquareBw: torch.square,
    MathOperation.SfpuTanhBw: torch.tanh,
}


def _bw_golden(function):
    """grad * f'(x) for x = t1 and grad = t2, by autograd in float64.

    The kernels round the fp32 product to bf16 once and flush a result below the smallest
    normal to zero; returning fp32 leaves the caller's bf16 cast as that rounding.
    """

    def golden(t1, t2):
        x = t1.to(torch.float64).detach().requires_grad_()
        with torch.enable_grad():
            function(x).backward(t2.to(torch.float64))
        result = x.grad
        result = torch.where(
            result.abs() < torch.finfo(torch.float32).tiny,
            torch.zeros_like(result),
            result,
        )
        return result.to(torch.float32)

    return golden


@register_golden
class BinarySFPUGolden(EltwiseBinaryGolden):
    # Atan2, pow, logaddexp/logaddexp2, fmod, and remainder stay scalar to preserve rounding and overflow behavior.
    _TENSOR_OPS = frozenset(
        {
            MathOperation.SfpuElwLt,
            MathOperation.SfpuElwGt,
            MathOperation.SfpuElwLe,
            MathOperation.SfpuElwGe,
            MathOperation.SfpuElwEq,
            MathOperation.SfpuElwNe,
            MathOperation.SfpuIsclose,
            MathOperation.SfpuIscloseEqualNan,
            MathOperation.SfpuElwadd,
            MathOperation.SfpuElwsub,
            MathOperation.SfpuElwmul,
            MathOperation.SfpuElwdiv,
            MathOperation.SfpuElwmulInt,
            MathOperation.SfpuGtInt,
            MathOperation.SfpuLtInt,
            MathOperation.SfpuLeInt,
            MathOperation.SfpuGeInt,
            MathOperation.SfpuXlogy,
            MathOperation.SfpuNextafter,
            MathOperation.SfpuNextafterBf16,
            MathOperation.SfpuElwrsub,
            MathOperation.SfpuBinaryMax,
            MathOperation.SfpuBinaryMin,
            MathOperation.SfpuBitwiseAnd,
            MathOperation.SfpuBitwiseOr,
            MathOperation.SfpuBitwiseXor,
            MathOperation.SfpuDivInt32,
            MathOperation.SfpuDivInt32Floor,
            MathOperation.SfpuGcd,
            MathOperation.SfpuLcm,
            MathOperation.SfpuRsubInt32,
            MathOperation.SfpuCopyDest,
            MathOperation.SfpuMulInt32,
            MathOperation.SfpuLogsigmoid,
            MathOperation.SfpuMaxInt32,
            MathOperation.SfpuMinInt32,
            MathOperation.SfpuMaxUint32,
            MathOperation.SfpuMinUint32,
        }
        | _BW_FUNCTIONS.keys()
    )

    def __init__(self):
        super().__init__()
        # The format of the call in progress, set by __call__.
        self.data_format = None
        self.ops.update(
            {op: _bw_golden(function) for op, function in _BW_FUNCTIONS.items()}
        )
        self.ops.update(
            {
                MathOperation.SfpuElwadd: self._add,
                MathOperation.SfpuElwsub: self._sub,
                MathOperation.SfpuElwmul: self._mul,
                MathOperation.SfpuElwdiv: self._div,
                MathOperation.SfpuElwmulInt: self._mul,
                MathOperation.SfpuGtInt: self._gt_int,
                MathOperation.SfpuLtInt: self._lt_int,
                MathOperation.SfpuLeInt: self._le_int,
                MathOperation.SfpuGeInt: self._ge_int,
                MathOperation.SfpuXlogy: self._xlogy,
                MathOperation.SfpuNextafter: self._nextafter,
                MathOperation.SfpuNextafterBf16: self._nextafter_bf16,
                MathOperation.SfpuLogaddexp: self._logaddexp,
                MathOperation.SfpuLogaddexp2: self._logaddexp2,
                MathOperation.SfpuElwrsub: self._rsub,
                MathOperation.SfpuElwpow: self._pow,
                MathOperation.SfpuElwRightShift: self._right_shift,
                MathOperation.SfpuElwLeftShift: self._left_shift,
                MathOperation.SfpuElwLogicalRightShift: self._logical_right_shift,
                MathOperation.SfpuAddTopRow: self._add_top_row,
                MathOperation.SfpuReshuffleRows: self._reshuffle_rows,
                # Dispatched with their fixed pairs ahead of the element-wise path in __call__.
                MathOperation.SfpuCopyDestRows: self._copy_dest_rows,
                MathOperation.SfpuCopyDestRow: self._copy_dest_rows,
                MathOperation.SfpuElwLt: self._lt,
                MathOperation.SfpuElwGt: self._gt,
                MathOperation.SfpuElwLe: self._le,
                MathOperation.SfpuElwGe: self._ge,
                MathOperation.SfpuElwEq: self._eq,
                MathOperation.SfpuElwNe: self._ne,
                MathOperation.SfpuBinaryMax: self._max,
                MathOperation.SfpuBinaryMin: self._min,
                MathOperation.SfpuBinaryFmod: self._fmod,
                MathOperation.SfpuBinaryRemainder: self._remainder,
                MathOperation.SfpuBitwiseAnd: self._bitwise_and,
                MathOperation.SfpuBitwiseOr: self._bitwise_or,
                MathOperation.SfpuBitwiseXor: self._bitwise_xor,
                MathOperation.SfpuDivInt32: self._div_int32,
                MathOperation.SfpuDivInt32Floor: self._div_int32_floor,
                MathOperation.SfpuGcd: self._gcd,
                MathOperation.SfpuLcm: self._lcm,
                MathOperation.SfpuRsubInt32: self._rsub_int32,
                MathOperation.SfpuMask: self._mask,
                MathOperation.SfpuMaskPosinf: self._mask_posinf,
                MathOperation.SfpuIntMask: self._int_mask,
                MathOperation.SfpuAtan2: self._atan2,
                MathOperation.SfpuCopyDest: self._copy_dest,
                MathOperation.SfpuMulInt32: self._mul_int32,
                MathOperation.SfpuIsclose: self._isclose,
                MathOperation.SfpuIscloseEqualNan: self._isclose_equal_nan,
                MathOperation.SfpuLogsigmoid: self._logsigmoid,
                # Integer / format-typed binary SFPU ops.
                MathOperation.SfpuEqInt: self._eq_int,
                MathOperation.SfpuNeInt: self._ne_int,
                MathOperation.SfpuMaxInt32: self._max,
                MathOperation.SfpuMinInt32: self._min,
                MathOperation.SfpuMaxUint32: self._max,
                MathOperation.SfpuMinUint32: self._min,
                MathOperation.SfpuRemainderInt32: self._remainder_int,
                MathOperation.SfpuRemainderUint32: self._remainder_int,
                MathOperation.SfpuLgammaStirlingFp32: self._lgamma_stirling_fp32,
                MathOperation.SfpuFmodInt32: self._fmod_int,
                MathOperation.SfpuGegluTanh: self._geglu_tanh,
                MathOperation.SfpuMoeGateSqrtSoftplusAddBias: self._moe_gate_sqrt_softplus_add_bias,
                MathOperation.SfpuIntSumAdd: self._int_sum_add,
                MathOperation.SfpuClampedSiluGlu: self._clamped_silu_glu,
                MathOperation.SfpuSiluGlu: self._silu_glu,
                MathOperation.SfpuSituGlu: self._situ_glu,
            }
        )

    def __call__(
        self,
        operation: MathOperation,
        tensor,
        src1_idx: int,
        src2_idx: int,
        dst_idx: int,
        num_iterations: int,
        dimensions: tuple[int, int],
        data_format: DataFormat,
        skip_tilize: bool = False,
        input_format: DataFormat = None,
        dest_acc: DestAccumulation = None,
        output_format: DataFormat = None,
        collect_generated_nan: bool = False,
        tile_dimensions: tuple[int, int] = TILE_DIMENSIONS,
    ):
        """*dest_acc* and *output_format* enable the Dest-width and pack-path modelling.

        Both default to None, which reproduces the pre-cat-B behaviour: compute in *data_format*,
        modelling neither the store into Dest nor the pack out of it. Sound only while every
        operand is finite, both steps being sub-ULP on a finite value and decisive on a
        non-finite one.

        Supply both for what the hardware does -- the same two steps UnarySFPUGolden and
        ScalarBinopGolden model, applied inline in __call__ below: the SFPU evaluates in fp32 and
        stores to a Dest whose width *dest_acc* selects, and the packer substitutes a signed
        infinity for a NaN a 16-bit Dest cannot hold.

        *collect_generated_nan* additionally returns a per-lane mask of the results that were a
        NaN this op *invented*, in the result's layout -- for a caller that has to stop asserting
        the sign of one. See _canonicalise_emitted_nan.
        """
        if operation not in self.ops:
            raise ValueError(f"Unsupported SFPU operation: {operation}")

        if num_iterations < 1:
            raise ValueError(f"num_iterations must be at least 1, got {num_iterations}")

        # The shift ops read it: the lane width and the right shift's rule depend on the format.
        self.data_format = data_format

        if (dest_acc is None) != (output_format is None):
            raise ValueError(
                "dest_acc and output_format must be supplied together: the Dest width comes "
                "from dest_acc and whether a NaN survives the pack depends on the output "
                "format, so modelling one without the other gives a golden that is wrong in a "
                "different way than the one it replaces"
            )

        # Quantize MX inputs through pack/unpack round-trip so the golden
        # operates on the same values hardware sees after unpack.
        if input_format is not None and input_format.is_mx_format():
            tensor = quantize_mx_tensor_chunked(tensor, input_format)

        total_elements = dimensions[0] * dimensions[1]
        elements_per_tile = tile_dimensions[0] * tile_dimensions[1]
        elements_per_row = 32

        num_tiles = total_elements // elements_per_tile

        src1_start = src1_idx * elements_per_tile
        src2_start = src2_idx * elements_per_tile
        dst_start = dst_idx * elements_per_tile

        if operation == MathOperation.SfpuAddTopRow:
            if tile_dimensions != TILE_DIMENSIONS:
                raise ValueError(
                    "SfpuAddTopRow only supports 32x32 tile indexing, got "
                    f"{tile_dimensions}"
                )
            if collect_generated_nan:
                raise ValueError(
                    "SfpuAddTopRow returns before the Dest modelling that produces the "
                    "generated-NaN mask, so it cannot report one"
                )
            return self._add_top_row(
                tensor.flatten(),
                src1_idx,
                src2_idx,
                dst_idx,
                data_format,
            )

        if operation in (
            MathOperation.SfpuCopyDestRows,
            MathOperation.SfpuCopyDestRow,
        ):
            if not skip_tilize or tile_dimensions != TILE_DIMENSIONS:
                raise ValueError(
                    f"{operation} works on a tilized Dest image of 32x32 tiles "
                    "(skip_tilize=True)"
                )
            if operation == MathOperation.SfpuCopyDestRows:
                in_band, out_band = COPY_DEST_ROWS_FUSER_BANDS
                pairs = [(4 * in_band + j, 4 * out_band + j) for j in range(4)]
            else:
                pairs = COPY_DEST_ROW_FUSER_ROWS
            return self._copy_dest_rows(tensor.flatten(), src1_idx, dst_idx, pairs)

        if operation == MathOperation.SfpuReshuffleRows:
            if not skip_tilize or tile_dimensions != TILE_DIMENSIONS:
                raise ValueError(
                    "SfpuReshuffleRows works on a tilized Dest image of 32x32 tiles "
                    "(skip_tilize=True)"
                )
            if src2_idx != src1_idx + 1 or dst_idx != src2_idx:
                raise ValueError(
                    "SfpuReshuffleRows needs src2 = src1 + 1 and dst = src2, got "
                    f"({src1_idx}, {src2_idx}, {dst_idx})"
                )
            return self._reshuffle_rows(
                tensor.flatten(), src1_idx, dst_idx, data_format
            )

        # With the Dest modelled, the tile is held in Float32 so the op's Dest-rounded
        # result is not rounded again to the operand format; only the output cast rounds.
        float_dest = (
            dest_acc is not None
            and not data_format.is_integer()
            and data_format in format_dict
            and format_dict[data_format].is_floating_point
        )
        layout_format = DataFormat.Float32 if float_dest else data_format
        if not skip_tilize and data_format not in (
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
        ):
            result = tilize_block(
                widen_to_float32(tensor.flatten()) if float_dest else tensor.flatten(),
                dimensions,
                layout_format,
                tile_dimensions=tile_dimensions,
            ).flatten()
        else:
            result = tensor.flatten().clone()

        for name, idx in [
            ("src1_idx", src1_idx),
            ("src2_idx", src2_idx),
            ("dst_idx", dst_idx),
        ]:
            if not 0 <= idx < num_tiles:
                raise ValueError(
                    f"{name} {idx} is out of bounds. Tensor has {num_tiles} tiles."
                )

        elements_to_process = num_iterations * elements_per_row

        for name, start in [
            ("src1_idx", src1_start),
            ("src2_idx", src2_start),
            ("dst_idx", dst_start),
        ]:
            if start + elements_to_process > total_elements:
                raise ValueError(
                    f"Processing {num_iterations} iterations from {name} "
                    f"would exceed tensor bounds (trying to access element {start + elements_to_process}, "
                    f"but tensor has only {total_elements} elements)"
                )

        # Dest modelling applies to the float axis only. On an integer format there is no Dest
        # narrowing to model and no NaN to substitute, and routing int32 through fp32 would cost
        # exactness above 2**24 -- so the integer ops keep the original path outright.
        model_dest = dest_acc is not None and not data_format.is_integer()
        dst_format = (
            self._dest_format(data_format, output_format, dest_acc)
            if model_dest
            else None
        )

        if model_dest and dest_acc == DestAccumulation.No and data_format.is_32_bit():
            # A 32-bit operand landing in a 16-bit Dest drops its low mantissa bits on the way
            # in, before the op ever sees it. Same helper UnarySFPUGolden.__call__ uses, so the
            # two cannot drift on the width.
            result = truncate_to_dest_width(result, dst_format).clone()

        # Same layout as `result`, so it survives the untilize below unchanged.
        generated_nan = torch.zeros(result.numel(), dtype=torch.bool)

        overlapping = any(
            start != dst_start and abs(start - dst_start) < elements_to_process
            for start in (src1_start, src2_start)
        )
        chunk_size = (
            elements_to_process
            if operation in self._TENSOR_OPS and not overlapping
            else elements_per_row
        )
        for row_offset in range(0, elements_to_process, chunk_size):

            src1_row_start = src1_start + row_offset
            src2_row_start = src2_start + row_offset
            dst_row_start = dst_start + row_offset

            src1_row = result[src1_row_start : src1_row_start + chunk_size]
            src2_row = result[src2_row_start : src2_row_start + chunk_size]

            if model_dest:
                # Hand the ops fp32 operands. The op methods cast their result back to
                # `t1.dtype`, so a bf16 operand would put torch's canonicalising bf16 cast
                # *inside* the op, before the Dest cast below could preserve anything. Widening
                # first is also what the hardware does -- the SFPU evaluates in fp32 and narrows
                # only on the store to Dest -- and is lossless for a bf16 operand.
                src1_row = src1_row.to(torch.float32)
                src2_row = src2_row.to(torch.float32)

            if operation in self._TENSOR_OPS:
                row_values = self.ops[operation](src1_row, src2_row)
            else:
                row_values = [
                    self.ops[operation](src1_row[i], src2_row[i])
                    for i in range(elements_per_row)
                ]

            if model_dest:
                result_row = torch.as_tensor(row_values, dtype=torch.float32)
                if (
                    operation == MathOperation.SfpuElwmul
                    and dest_acc == DestAccumulation.No
                    and get_chip_architecture() != ChipArchitecture.QUASAR
                ):
                    # 16-bit Dest mul stores +0 when either input is zero, including 0 * inf.
                    zero_input = (src1_row == 0) | (src2_row == 0)
                    result_row = torch.where(
                        zero_input, torch.zeros_like(result_row), result_row
                    )
                result_row, generated_row = self._canonicalise_emitted_nan(
                    operation, result_row
                )
                generated_nan[dst_row_start : dst_row_start + chunk_size] = (
                    generated_row
                )
                # The Dest write's own rounding, then the store into `result` (a no-op
                # unless `result` is narrower, as on the skip_tilize path); both keep a
                # NaN's sign.
                result_row = cast_to_dest_dtype(
                    result_row, format_dict[dst_format]
                ).float()
                result[dst_row_start : dst_row_start + chunk_size] = cast_to_dest_dtype(
                    result_row, result.dtype
                )
            else:
                result[dst_row_start : dst_row_start + chunk_size] = torch.as_tensor(
                    row_values, dtype=format_dict[data_format]
                )

        if not skip_tilize and data_format not in (
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
        ):
            result = untilize_block(
                result,
                layout_format,
                dimensions,
                tile_dimensions=tile_dimensions,
            )
            # The same permutation, so the mask keeps pointing at the lanes it was recorded for.
            # 0.0 and 1.0 are exact in every format this branch runs for, so untilize_block's
            # format cast cannot lose a lane.
            generated_nan = untilize_block(
                generated_nan.to(torch.float32),
                data_format,
                dimensions,
                tile_dimensions=tile_dimensions,
            ).flatten()

        if float_dest and output_format != DataFormat.Float32:
            # Only a Float32 output carries the Float32 tile to L1; any other gets the
            # operand dtype back, which bit-exact callers compare against.
            result = cast_to_dest_dtype(result.float(), format_dict[data_format])

        if model_dest and not nan_survives_to_l1(data_format, output_format, dest_acc):
            # The packer cannot write a NaN through this pipeline, so it substitutes an infinity
            # of the NaN's own sign (SFPSTORE: "NaN is also converted to infinity"). Asked of
            # sfpu_domains rather than restated here, so this golden and the gate that decides
            # where the probe is sent cannot disagree about which cells narrow.
            result = convert_nan_to_inf(result)

        if collect_generated_nan:
            return result, generated_nan.flatten().bool()

        return result

    # The ops whose NaN result is a selected operand rather than a computed one: binary_max_min
    # returns one of its inputs, so its NaN is the datum it was handed and the sign can be
    # asserted. Everything else builds the result through the datapath, where an emitted NaN's
    # sign is not the operand's. An exclusion list, so the composition ops (div, fmod, remainder,
    # xlogy, pow, atan2) can't be silently dropped -- their NaN is as computed as add's.
    _NAN_SIGN_SELECTED_OPS = frozenset(
        {
            MathOperation.SfpuBinaryMax,
            MathOperation.SfpuBinaryMin,
        }
    )

    @classmethod
    def _canonicalise_emitted_nan(cls, operation, result_row):
        """Clear the sign of a NaN the datapath computed; keep the sign of one SFPSWAP selected.

        IEEE 754 leaves an invalid-operation default's sign unspecified, and the ISA declines to
        promise the operand's sign even for a NaN that merely passed through: `SFPMAD.md` says
        only "if a NaN is emitted", Blackhole giving the canonical 0x7fc00000 and Wormhole "might
        or might not" setting the sign bit. So for the arithmetic ops the golden must export no
        sign at all -- neither the host libm's invented one, which made xlogy(0,0) and div(0,0)
        disagree for no reason either kernel owns, nor the operand's.

        abs() clears the sign bit without disturbing the payload, as UnarySFPUGolden does at the
        same point, and only becomes observable once the pack path substitutes a *signed* infinity
        for the NaN -- an assertion sound on Blackhole and gated off on Wormhole.

        The per-lane mask comes back too, because a caller gating that assertion needs to know
        *which lanes*: this is the last point where a NaN is still legible, the substitution
        downstream leaving none to re-derive it from. Lanes holding a genuine infinity are never
        in it -- `0 - (-inf)` is `+inf` by IEEE and stays asserted.
        """
        if operation in cls._NAN_SIGN_SELECTED_OPS:
            return result_row, torch.zeros_like(result_row, dtype=torch.bool)
        emitted = torch.isnan(result_row)
        return torch.where(emitted, result_row.abs(), result_row), emitted

    @staticmethod
    def _dest_format(
        data_format: DataFormat,
        output_format: DataFormat,
        dest_acc: DestAccumulation,
    ) -> DataFormat:
        """The format Dest holds, which is what the SFPU's precision actually follows.

        Same derivation as UnarySFPUGolden.__call__ and the one nan_survives_to_l1() applies
        internally; test_sfpu_domains pins the three to each other so a change to any one fails
        rather than drifting.
        """
        if dest_acc == DestAccumulation.Yes:
            return DataFormat.Float32
        if DataFormat.Float16 in (data_format, output_format):
            return DataFormat.Float16
        return DataFormat.Float16_b

    # Operation methods are covered by Eltwise Binary Golden
    def _xlogy(self, x, y):
        # xlogy(x, y) = x * log(y), computed in fp32 to mirror the SFPU log path. The random
        # sweeps drive strictly-positive y, where the result is always finite; the y = +0 and
        # y = denormal lanes, where ln is -inf, are driven by test_eltwise_binary_sfpu_edges
        # and test_eltwise_binary_sfpu_xlogy_denormal.
        xf = (
            x.to(torch.float32)
            if isinstance(x, torch.Tensor)
            else torch.tensor(float(x))
        )
        yf = (
            y.to(torch.float32)
            if isinstance(y, torch.Tensor)
            else torch.tensor(float(y))
        )
        # The kernel's log operand is flushed to zero when it is a positive denormal (by the
        # Dest round trip, or by the biased-exponent == 0 test of _calculate_log_body_on_reg_
        # that replaces it on a 32-bit Dest), so log(denormal) = -inf. A negative denormal
        # is not flushed here: the kernel's NaN guard (`in1 < 0.0f`) reads the sign bit of the
        # unflushed register, so that lane is NaN, which is also log of a negative.
        denormal = yf.abs() < torch.finfo(torch.float32).tiny
        yf = torch.where(denormal & ~torch.signbit(yf), 0.0, yf)
        res = xf * torch.log(yf)
        return res.to(x.dtype) if isinstance(x, torch.Tensor) else res.item()

    @staticmethod
    def _flush_subnormal(t):
        # The SFPU flushes a subnormal result to zero (keeping its sign), so nextafter(0, x)
        # returns a zero rather than the smallest denormal.
        tiny = torch.finfo(t.dtype).tiny
        return torch.where(t.abs() < tiny, t * 0.0, t)

    def _nextafter(self, t1, t2):
        # One fp32 step of t1 toward t2 (t2 itself when the two are equal).
        res = torch.nextafter(t1.to(torch.float32), t2.to(torch.float32))
        return self._flush_subnormal(res).to(t1.dtype)

    def _nextafter_bf16(self, t1, t2):
        # One bfloat16 step of t1 toward t2, whatever the Dest width: the operands are bfloat16
        # values and the kernel steps their fp32 pattern by 0x10000.
        res = torch.nextafter(t1.to(torch.bfloat16), t2.to(torch.bfloat16))
        return self._flush_subnormal(res).to(t1.dtype)

    def _logaddexp(self, t1, t2):
        # logaddexp(a, b) = log(exp(a) + exp(b)), finite for any finite pair. Computed
        # in fp32 to mirror the SFPU kernel's fused max(a,b) + log1p(exp(-|a-b|)) form,
        # which never overflows an intermediate.
        wide = self._wide_dtype(t1)
        return torch.logaddexp(t1.to(wide), t2.to(wide)).to(t1.dtype)

    def _logaddexp2(self, t1, t2):
        # logaddexp2(a, b) = log2(2**a + 2**b), finite for any finite pair. Computed
        # in fp32 to mirror the SFPU kernel's fused max(a,b) + log2(1 + 2**-|a-b|)
        # form, which never overflows an intermediate.
        wide = self._wide_dtype(t1)
        return torch.logaddexp2(t1.to(wide), t2.to(wide)).to(t1.dtype)

    def _rsub(self, t1, t2):
        # rsub(a, b) = b - a. The kernel computes in1 - in0, i.e. src2 - src1.
        wide = self._wide_dtype(t1)
        return (t2.to(wide) - t1.to(wide)).to(t1.dtype)

    def _pow(self, t1, t2):
        # pow(a, b) = a ** b, computed in fp32 to mirror the SFPU exp(b*log(a))
        # path. Default stimuli are positive ([0.1, 1.1]), so no NaN handling is
        # required for the base here.
        return (t1.to(torch.float32) ** t2.to(torch.float32)).to(t1.dtype)

    def _shift_operands(self, t1, t2):
        """(value, amount) of a shift lane, and the lane format's width mask.

        The kernels shift 32-bit lanes and read the amount as a signed int32 (UInt16 zero-extends
        it), so an unsigned amount of 2**31 or more is a negative one. UInt16 stores back the low
        16 bits.
        """
        mask = 0xFFFF if self.data_format == DataFormat.UInt16 else 0xFFFFFFFF
        amount = int(t2) & 0xFFFFFFFF
        if amount >= 2**31:
            amount -= 2**32
        return int(t1) & 0xFFFFFFFF, amount, mask

    def _shift_result(self, t1, bits):
        """*bits*, a lane's unsigned result, in *t1*'s representation (Int32 signed)."""
        if (
            t1.dtype == torch.int32
            and self.data_format != DataFormat.UInt16
            and bits >= 2**31
        ):
            return bits - 2**32
        return bits

    def _right_shift(self, t1, t2):
        # BinaryShift (sfpu/macro/binary_shift.h) gives 0 for a shift amount outside
        # [0, 31] on Int32 and UInt16. torch.bitwise_right_shift is an *arithmetic* shift,
        # so for a negative value an out-of-range shift would sign-extend to -1 rather
        # than 0; guard here so the golden matches the hardware contract.
        # UInt32 shifts logically and shifts an out-of-range amount by 31 instead, as
        # binary_right_shift_tile documents.
        if self.data_format == DataFormat.UInt32:
            value, amount, _ = self._shift_operands(t1, t2)
            return value >> (amount if 0 <= amount < 32 else 31)
        if int(t2) < 0 or int(t2) >= 32:
            return 0
        return torch.bitwise_right_shift(t1, t2).item()

    def _left_shift(self, t1, t2):
        # Shift amounts outside [0, 31] produce 0 to match the kernel contract.
        value, amount, mask = self._shift_operands(t1, t2)
        if amount < 0 or amount >= 32:
            return 0
        return self._shift_result(t1, (value << amount) & mask)

    def _logical_right_shift(self, t1, t2):
        # Shift amounts outside [0, 31] produce 0 to match the kernel contract.
        value, amount, mask = self._shift_operands(t1, t2)
        if amount < 0 or amount >= 32:
            return 0
        return self._shift_result(t1, (value >> amount) & mask)

    # The comparison family splits. Both halves route through SFPSWAP and its total order, but
    # the six comparison kernels wrap the swap in an explicit NaN rejection and so implement
    # IEEE's unordered semantics, while max/min have no such guard and do let the total order
    # reach the result. The unary comparisons keep the total order -- different kernels, no
    # guard either.
    def _lt(self, t1, t2):
        return (t1 < t2).to(torch.float32)

    def _geglu_tanh(self, t1, t2):
        # The exact product of the leaves in float64,
        # each at its input as the SFPU reads it (a subnormal as 0).
        a, b = (
            torch.tensor(
                0.0 if abs(float(t)) < 2.0**-126 else float(t), dtype=torch.float64
            )
            for t in (t1, t2)
        )
        return float(
            (
                a
                / (
                    1
                    + torch.exp(-(1.5957691216057308 * a + 0.07135481627260025 * a**3))
                )
            )
            * (b)
        )

    def _moe_gate_sqrt_softplus_add_bias(self, t1, t2):
        # calculate_moe_gate_sqrt_softplus_add_bias: sqrt(softplus(x)) + bias with x = t1 and
        # bias = t2, softplus as torch's (beta = 1, threshold = 20), exact in float64.
        x, bias = float(t1), float(t2)
        softplus = x if x > 20.0 else math.log1p(math.exp(x))
        return math.sqrt(softplus) + bias

    def _gt(self, t1, t2):
        return (t1 > t2).to(torch.float32)

    def _le(self, t1, t2):
        return (t1 <= t2).to(torch.float32)

    def _ge(self, t1, t2):
        return (t1 >= t2).to(torch.float32)

    def _eq(self, t1, t2):
        return (t1 == t2).to(torch.float32)

    def _ne(self, t1, t2):
        return (t1 != t2).to(torch.float32)

    @staticmethod
    def _is_float(t):
        """Does this operand carry a float dtype (as opposed to Int32/UInt32)?

        max/min serve both axes -- SfpuBinaryMax/Min on float and SfpuMaxInt32/MinInt32/
        MaxUint32/MinUint32 on integers -- and only the float one has a total order to follow.
        """
        return torch.is_floating_point(
            t if isinstance(t, torch.Tensor) else torch.tensor(t)
        )

    def _max(self, t1, t2):
        # torch.maximum agrees with the total order for a *positive* NaN by coincidence and
        # disagrees for a negative one, where -NaN is the order's smallest value and torch
        # propagates it -- so a one-sided NaN probe would certify torch.maximum as correct.
        if self._is_float(t1):
            return sfpu_max_elementwise(t1, t2).to(t1.dtype)
        wide = self._wide_dtype(t1)
        return torch.maximum(t1.to(wide), t2.to(wide)).to(t1.dtype)

    def _min(self, t1, t2):
        # torch.minimum propagates a NaN; the total order makes +NaN the largest value, so a
        # min against it returns the *other* operand. This one diverges on a positive NaN too.
        if self._is_float(t1):
            return sfpu_min_elementwise(t1, t2).to(t1.dtype)
        wide = self._wide_dtype(t1)
        return torch.minimum(t1.to(wide), t2.to(wide)).to(t1.dtype)

    def _fmod(self, t1, t2):
        # fmod(a, b) = a - trunc(a/b) * b (result takes the sign of a). Computed in
        # fp32 to mirror the SFPU reciprocal path; the final cast models the bf16 store.
        return torch.fmod(t1.to(torch.float32), t2.to(torch.float32)).to(t1.dtype)

    def _remainder(self, t1, t2):
        # remainder(a, b) = a - floor(a/b) * b (result takes the sign of b), matching
        # torch.remainder and the SFPU floor-based kernel.
        return torch.remainder(t1.to(torch.float32), t2.to(torch.float32)).to(t1.dtype)

    def _bitwise_and(self, t1, t2):
        return torch.bitwise_and(t1.to(torch.int32), t2.to(torch.int32)).to(torch.int32)

    def _bitwise_or(self, t1, t2):
        return torch.bitwise_or(t1.to(torch.int32), t2.to(torch.int32)).to(torch.int32)

    def _bitwise_xor(self, t1, t2):
        return torch.bitwise_xor(t1.to(torch.int32), t2.to(torch.int32)).to(torch.int32)

    def _div_int32(self, t1, t2):
        # int32 truncating division (rounds toward zero), matching calculate_div_int32_trunc.
        return torch.div(
            t1.to(torch.int64), t2.to(torch.int64), rounding_mode="trunc"
        ).to(torch.int32)

    def _div_int32_floor(self, t1, t2):
        # int32 floor division (rounds toward -inf), matching calculate_div_int32_floor.
        return torch.div(
            t1.to(torch.int64), t2.to(torch.int64), rounding_mode="floor"
        ).to(torch.int32)

    def _gcd(self, t1, t2):
        return torch.gcd(t1.to(torch.int32), t2.to(torch.int32)).to(torch.int32)

    def _lcm(self, t1, t2):
        # lcm(a, b) = |a / gcd(a, b) * b|. The kernel takes abs() of both operands
        # and assumes |a|, |b| < 2^15; goldens mirror torch.lcm (non-negative).
        return torch.lcm(t1.to(torch.int32), t2.to(torch.int32)).to(torch.int32)

    def _rsub_int32(self, t1, t2):
        # rsub_int32 computes out = in1 - in0 = t2 - t1. Exact integer subtraction
        # (widen to int64 so the intermediate can't overflow before the int32 cast).
        return (t2.to(torch.int64) - t1.to(torch.int64)).to(torch.int32)

    def _mask(self, t1, t2):
        # mask: data (t1) is zeroed wherever the mask (t2) is zero, else passed
        # through. Matches calculate_mask (v_if(is_fp16_zero(mask)) data = 0).
        return t1 if float(t2) != 0.0 else t1 * 0

    def _mask_posinf(self, t1, t2):
        # calculate_mask_posinf: data (t1) becomes +inf wherever the mask (t2) is zero.
        return t1 if float(t2) != 0.0 else float("inf")

    def _int_mask(self, t1, t2):
        # calculate_int_mask: Int32 data (t1) becomes 0 wherever the Int32 mask (t2) is 0.
        return int(t1) if int(t2) != 0 else 0

    def _atan2(self, t1, t2):
        # calculate_sfpu_atan2 computes atan2(in0, in1) = atan2(y, x) with y=t1
        # (src1) and x=t2 (src2). Evaluated in fp32 to mirror the SFPU minimax path;
        # the kernel is an approximation, so the match relies on the PCC tolerance.
        return torch.atan2(t1.to(torch.float32), t2.to(torch.float32))

    def _eq_int(self, t1, t2):
        # Integer equality, exact 0/1 (calculate_binary_eq_int over Int32 dest bits).
        return int(int(t1) == int(t2))

    def _ne_int(self, t1, t2):
        return int(int(t1) != int(t2))

    def _lgamma_stirling_fp32(self, t1, t2):
        # calculate_lgamma_stirling_fp32: t1 = x (>= 0.5 in the yaml, so no reflection), t2 = log(x)
        # computed on device and consumed only by the kernel; the golden is lgamma(x) directly.
        return float(torch.lgamma(torch.tensor(float(t1), dtype=torch.float32)))

    def _remainder_int(self, t1, t2):
        # Integer remainder, sign following the divisor (calculate_remainder_int32): Python's
        # floor-mod a % b. A zero divisor returns the dividend: the kernel's reciprocal-based
        # quotient is 0 there, so nothing is subtracted. For non-negative operands with a
        # divisor >= 1 every convention agrees, which is all the uint32 path is driven with.
        dividend, divisor = int(t1), int(t2)
        return dividend if divisor == 0 else dividend % divisor

    def _fmod_int(self, t1, t2):
        # int32 fmod, sign following the dividend (calculate_fmod_int32): a - trunc(a / b) * b.
        # A zero divisor returns the dividend, as for _remainder_int. math.fmod is exact here:
        # both operands fit a double's 53-bit significand.
        dividend, divisor = int(t1), int(t2)
        return dividend if divisor == 0 else int(math.fmod(dividend, divisor))

    def _clamped_silu_glu(self, t1, t2):
        # calculate_clamped_silu_glu: silu(min(gate, limit)) * clamp(up, -limit, limit), gate = t1,
        # up = t2, with the SFPU's min / max order (a NaN ranks above every value, so the clamps
        # turn it into the limit).
        limit = CLAMPED_SILU_GLU_LIMIT
        gate = torch.tensor(sfpu_min(float(t1), limit), dtype=torch.float32)
        up = sfpu_max(sfpu_min(float(t2), limit), -limit)
        return float(gate * torch.sigmoid(gate) * up)

    def _silu_glu(self, t1, t2):
        # The exact product of the leaves in float64,
        # each at its input as the SFPU reads it (a subnormal as 0).
        a, b = (
            torch.tensor(
                0.0 if abs(float(t)) < 2.0**-126 else float(t), dtype=torch.float64
            )
            for t in (t1, t2)
        )
        return float((a / (1 + torch.exp(-a))) * (b))

    def _situ_glu(self, t1, t2):
        # calculate_situ_glu: softcap(gate, beta_gate) * sigmoid(gate) * softcap(up, beta_up), gate
        # = t1, up = t2; sigmoid takes the raw gate, not the capped one.
        gate, up = float(t1), float(t2)
        sigmoid = float(torch.sigmoid(torch.tensor(gate, dtype=torch.float32)))
        return (
            sfpu_softcap(gate, SITU_GLU_BETA_GATE)
            * sigmoid
            * sfpu_softcap(up, SITU_GLU_BETA_UP)
        )

    def _int_sum_add(self, t1, t2):
        # add_int (ckernel_sfpu_int_sum.h): 32-bit two's-complement a + b, wrapping.
        return wrap_int32(int(t1) + int(t2))

    def _mul_int32(self, t1, t2):
        # int32 multiply, low 32 bits. The kernel stores two's-complement bits via
        # plain INT32, so only non-negative products round-trip through the harness'
        # sign-magnitude packer; the test keeps operands positive with product < 2^31.
        # Widen to int64 for the multiply so the intermediate can't overflow.
        return (t1.to(torch.int64) * t2.to(torch.int64)).to(torch.int32)

    # torch.isclose defaults; the same two values the ISCLOSE / ISCLOSE_EQNAN dispatch in
    # sfpu_operations.h hard-codes as fp32 bit patterns (ISCLOSE_RTOL_BITS / ISCLOSE_ATOL_BITS).
    _ISCLOSE_RTOL = 1e-5
    _ISCLOSE_ATOL = 1e-8

    def _isclose_impl(self, t1, t2, equal_nan):
        # isclose(a, b) = |a - b| <= atol + rtol * |b|, returned as 1.0 / 0.0 and evaluated in
        # fp32. equal_nan=True makes two NaN operands compare close.
        close = torch.isclose(
            t1.to(torch.float32),
            t2.to(torch.float32),
            rtol=self._ISCLOSE_RTOL,
            atol=self._ISCLOSE_ATOL,
            equal_nan=equal_nan,
        )
        return close.to(torch.float32)

    def _isclose(self, t1, t2):
        return self._isclose_impl(t1, t2, equal_nan=False)

    def _isclose_equal_nan(self, t1, t2):
        return self._isclose_impl(t1, t2, equal_nan=True)

    def _logsigmoid(self, t1, t2):
        # logsigmoid(x) = log(sigmoid(x)) = -softplus(-x), with x = t1. The kernel takes
        # exp(-x) as its second operand (t2), which the test bakes into the paired
        # stimuli; the golden only needs x. It is a piecewise (poly + exp) approximation,
        # so it is matched under the PCC tolerance. Evaluated in fp32.
        return torch.nn.functional.logsigmoid(t1.to(torch.float32))

    @staticmethod
    def _tilized_tile_row(tile, row):
        """Indices of the 32 datums of tile row *row* in a tilized Dest image (left face, then right)."""
        face = (row // FACE_DIM) * 2
        base = tile * ELEMENTS_PER_TILE + face * FACE_DIM * FACE_DIM
        start = base + (row % FACE_DIM) * FACE_DIM
        left = torch.arange(start, start + FACE_DIM)
        return torch.cat([left, left + FACE_DIM * FACE_DIM])

    def _copy_dest_rows(self, tensor, src_idx, dst_idx, row_pairs):
        """copy_dest_rows / copy_dest_row on a tilized Dest image: raw row copies, bit-exact, in order."""
        result = tensor.clone()
        for from_row, to_row in row_pairs:
            src = self._tilized_tile_row(src_idx, from_row)
            dst = self._tilized_tile_row(dst_idx, to_row)
            result[dst] = result[src].clone()
        return result

    def _reshuffle_rows(self, tensor, src_idx, dst_idx, data_format):
        """reshuffle_rows on a tilized Dest image; every row's SFPSTORE truncates to the Dest width."""
        result = tensor.clone()
        torch_format = format_dict[data_format]

        def tile_row(tile, row):
            face = (row // FACE_DIM) * 2
            base = tile * ELEMENTS_PER_TILE + face * FACE_DIM * FACE_DIM
            start = base + (row % FACE_DIM) * FACE_DIM
            left = torch.arange(start, start + FACE_DIM)
            return torch.cat([left, left + FACE_DIM * FACE_DIM])

        for in_row, out_row in enumerate(RESHUFFLE_ROWS_FUSER_MASK):
            if out_row >= TILE_DIM:
                continue
            src = tile_row(src_idx, in_row)
            dst = tile_row(dst_idx, out_row)
            summed = result[dst].to(torch.float32) + result[src].to(torch.float32)
            stored = truncate_to_dest_width(summed, data_format)
            result[dst] = stored.to(torch_format).to(result.dtype)
        return result

    def _add_top_row(
        self,
        tensor,
        src1_idx,
        src2_idx,
        dst_idx,
        data_format=DataFormat.Float32,
    ):
        """
        Add top row operation for tile pairs in untilized format.

        For UInt32, masks results to 32 bits to match hardware's unsigned wraparound.
        """
        src1_idx_start = src1_idx * ELEMENTS_PER_TILE
        src2_idx_start = src2_idx * ELEMENTS_PER_TILE
        dst_idx_start = dst_idx * ELEMENTS_PER_TILE

        result = tensor.clone()

        # Untilized format: row-wise layout
        ROWS_0_1_OFFSET = 0  # Rows 0-1 start at element 0
        ROWS_8_9_OFFSET = 256  # Rows 8-9 start at element 256
        # Two consecutive rows = 2 rows × 32 columns = 64 elements
        TWO_ROWS_ELEMENTS = 64

        # Add rows 0-1 (elements 0-63)
        rows_0_1_dst_start = dst_idx_start + ROWS_0_1_OFFSET
        rows_0_1_dst_end = rows_0_1_dst_start + TWO_ROWS_ELEMENTS
        rows_0_1_src1_start = src1_idx_start + ROWS_0_1_OFFSET
        rows_0_1_src1_end = rows_0_1_src1_start + TWO_ROWS_ELEMENTS
        rows_0_1_src2_start = src2_idx_start + ROWS_0_1_OFFSET
        rows_0_1_src2_end = rows_0_1_src2_start + TWO_ROWS_ELEMENTS

        added_0_1 = (
            tensor[rows_0_1_src1_start:rows_0_1_src1_end]
            + tensor[rows_0_1_src2_start:rows_0_1_src2_end]
        )
        if data_format == DataFormat.UInt32:
            added_0_1 = added_0_1 & 0xFFFFFFFF
        result[rows_0_1_dst_start:rows_0_1_dst_end] = added_0_1

        # Add rows 8-9 (elements 256-319)
        rows_8_9_dst_start = dst_idx_start + ROWS_8_9_OFFSET
        rows_8_9_dst_end = rows_8_9_dst_start + TWO_ROWS_ELEMENTS
        rows_8_9_src1_start = src1_idx_start + ROWS_8_9_OFFSET
        rows_8_9_src1_end = rows_8_9_src1_start + TWO_ROWS_ELEMENTS
        rows_8_9_src2_start = src2_idx_start + ROWS_8_9_OFFSET
        rows_8_9_src2_end = rows_8_9_src2_start + TWO_ROWS_ELEMENTS

        added_8_9 = (
            tensor[rows_8_9_src1_start:rows_8_9_src1_end]
            + tensor[rows_8_9_src2_start:rows_8_9_src2_end]
        )
        if data_format == DataFormat.UInt32:
            added_8_9 = added_8_9 & 0xFFFFFFFF
        result[rows_8_9_dst_start:rows_8_9_dst_end] = added_8_9

        return result


@register_golden
class ReduceGolden:
    """Golden for reduce operations (Max/Average/Sum pooling).

    Reduce dimensions:
        Column: f0+f2 (left), f1+f3 (right) → row 0
        Row:    f0+f1 (upper), f2+f3 (lower) → col 0
        Scalar: all elements → single value at [0]
    """

    def __init__(self):
        self.dim_handlers = {
            ReduceDimension.Column: self._reduce_column,
            ReduceDimension.Row: self._reduce_row,
            ReduceDimension.Scalar: self._reduce_scalar,
        }

    def _quantize_reduce_input(self, operand, fmt, data_format):
        """Quantize input to match what hardware sees after unpack (same as EltwiseBinaryGolden)."""
        if fmt is None:
            return to_tensor(operand, data_format)
        if fmt == DataFormat.Bfp2_b:
            return _bfp2b_to_float16b(operand)
        if fmt == DataFormat.Bfp4_b:
            return _bfp4b_to_float16b(operand)
        if fmt == DataFormat.Bfp8_b:
            return _bfp8b_to_float16b(operand)
        if fmt.is_mx_format():
            return quantize_mx_tensor_chunked(operand, fmt)
        if fmt == DataFormat.Float32:
            return truncate_to_tf32(to_tensor(operand, data_format))
        return to_tensor(operand, data_format)

    def __call__(
        self,
        operand,
        reduce_dim,
        pool_type,
        data_format,
        tile_cnt=1,
        reduce_to_one=False,
        tile_shape=None,
        input_format=None,
        accumulate_fp32=False,
    ):
        """``accumulate_fp32`` pools the quantized input in float32, as a 32-bit Dest does;
        otherwise a Float16_b input is summed in bfloat16."""
        if tile_shape is None:
            tile_shape = construct_tile_shape()

        if reduce_dim not in self.dim_handlers:
            raise ValueError(f"Unsupported reduce dimension: {reduce_dim}")

        # Same convention as EltwiseBinaryGolden: plain cast uses input format when set,
        # else output format (callers that omit input_format typically use matching I/O).
        fmt_for_plain = input_format if input_format is not None else data_format
        operand = self._quantize_reduce_input(operand, input_format, fmt_for_plain)
        if accumulate_fp32 and operand.is_floating_point():
            operand = operand.to(torch.float32)

        if reduce_to_one:
            # Accumulate all tiles into a single result
            result = self._reduce_all_tiles(
                operand, reduce_dim, pool_type, data_format, tile_cnt, tile_shape
            )
        else:
            # Process each tile independently; quantize output like eltwise binary
            result = torch.cat(
                [
                    self._quantize_reduce_output(
                        self._process_tile(
                            operand,
                            reduce_dim,
                            pool_type,
                            data_format,
                            tile,
                            tile_shape,
                        ),
                        data_format,
                    )
                    for tile in range(tile_cnt)
                ]
            )
        # MX-quantize the golden to match what hardware physically packs into L1: low-bit
        # outputs snap aggressively to the block lattice at pack time, and without this the
        # golden would carry raw input values that miss the target bins.
        if data_format.is_mx_format():
            result = quantize_mx_tensor_chunked(result, data_format)

        # Final FTZ pass: hardware always flushes subnormals to zero. Same
        # rationale as EltwiseBinaryGolden — covers both BFP and FP outputs
        # now that the BFP helpers no longer FTZ internally.
        return _apply_ftz(result, data_format)

    def _quantize_reduce_output(self, tensor: torch.Tensor, data_format: DataFormat):
        """Quantize output to match what hardware packs into L1 (same as EltwiseBinaryGolden)."""
        if data_format == DataFormat.Bfp2_b:
            return _bfp2b_to_float16b(tensor.to(torch.bfloat16))
        elif data_format == DataFormat.Bfp4_b:
            return _bfp4b_to_float16b(tensor.to(torch.bfloat16))
        elif data_format == DataFormat.Bfp8_b:
            return _bfp8b_to_float16b(tensor.to(torch.bfloat16))
        elif data_format.is_mx_format():
            return quantize_mx_tensor_chunked(tensor.to(torch.bfloat16), data_format)
        elif data_format.is_integer():
            return saturate_integer(tensor, data_format)
        else:
            return to_tensor(tensor, data_format)

    def _reduce_all_tiles(
        self, operand, reduce_dim, pool_type, data_format, tile_cnt, tile_shape
    ):
        """Accumulate reduction across all tiles into a single result."""
        accumulated = None

        for tile_idx in range(tile_cnt):
            tile_result = self._process_tile(
                operand, reduce_dim, pool_type, data_format, tile_idx, tile_shape
            )

            if accumulated is None:
                # First tile - store it in float32 for high precision accumulation
                accumulated = tile_result.to(torch.float32)
            else:
                # Subsequent tiles - pool with previous accumulation in float32
                tile_result_f32 = tile_result.to(torch.float32)
                if pool_type == ReducePool.Max:
                    accumulated = torch.maximum(accumulated, tile_result_f32)
                elif pool_type == ReducePool.Sum:
                    accumulated = torch.add(accumulated, tile_result_f32)
                elif pool_type == ReducePool.Average:
                    # Average reduce operation performs dest += avg(curr_tile) when reducing to populated dest locations.
                    # Result should simply be the accumulation of averages.
                    accumulated = torch.add(accumulated, tile_result_f32)
                else:
                    raise ValueError(f"Unsupported pool type: {pool_type}")

        # Convert back to target data format at the end (same as eltwise output path)
        return self._quantize_reduce_output(accumulated, data_format)

    def _make_tile_result(self, data_format, tile_shape):
        """Create a zero-filled tile result in a dtype wide enough to avoid integer overflow."""
        torch_format = format_dict[data_format]
        dtype = torch.int64 if data_format.is_integer() else torch_format
        return torch.zeros(tile_shape.total_tile_size(), dtype=dtype)

    def _process_tile(
        self, operand, reduce_dim, pool_type, data_format, tile_idx, tile_shape
    ):

        tile_start = tile_idx * tile_shape.total_tile_size()
        tile_data = operand[tile_start : tile_start + tile_shape.total_tile_size()]

        # Extract 4 faces as 16x16 matrices
        faces = tile_data.view(
            tile_shape.total_num_faces(), tile_shape.face_r_dim, tile_shape.face_c_dim
        )

        return self.dim_handlers[reduce_dim](faces, pool_type, data_format, tile_shape)

    def _reduce_column(self, faces, pool_type, data_format, tile_shape):
        result = self._make_tile_result(data_format, tile_shape)

        # For each column of faces, concatenate vertically and pool along rows
        for col_idx in range(tile_shape.num_faces_c_dim):
            # Gather all faces in this column (vertically stacked)
            face_indices = [
                col_idx + row_idx * tile_shape.num_faces_c_dim
                for row_idx in range(tile_shape.num_faces_r_dim)
            ]
            column_faces = torch.cat([faces[i] for i in face_indices], dim=0)

            # Pool along rows (dim=0) to get one value per column
            pooled_values = self._apply_pooling(column_faces, pool_type, dim=0)

            # Place in the first row of this face column (in tilized layout)
            # Face col_idx starts at position col_idx * face_r_dim * face_c_dim
            result_start = col_idx * tile_shape.face_r_dim * tile_shape.face_c_dim
            result[result_start : result_start + tile_shape.face_c_dim] = pooled_values

        return result

    def _reduce_row(self, faces, pool_type, data_format, tile_shape):
        result = self._make_tile_result(data_format, tile_shape)

        # For each row of faces, concatenate horizontally and pool along columns
        for row_idx in range(tile_shape.num_faces_r_dim):
            # Gather all faces in this row (horizontally stacked)
            face_indices = [
                row_idx * tile_shape.num_faces_c_dim + col_idx
                for col_idx in range(tile_shape.num_faces_c_dim)
            ]
            row_faces = torch.cat([faces[i] for i in face_indices], dim=1)

            # Pool along columns (dim=1) to get one value per row
            pooled_values = self._apply_pooling(row_faces, pool_type, dim=1)

            # Place in the first column of this face row (in tilized layout)
            # Face row starts at position row_idx * num_faces_c_dim * face_r_dim * face_c_dim
            # Within each face, we need to place values at the start of each row (stride = face_c_dim)
            face_row_start = (
                row_idx
                * tile_shape.num_faces_c_dim
                * tile_shape.face_r_dim
                * tile_shape.face_c_dim
            )
            face_row_end = (
                face_row_start + tile_shape.face_r_dim * tile_shape.face_c_dim
            )
            result[face_row_start : face_row_end : tile_shape.face_c_dim] = (
                pooled_values
            )

        return result

    def _reduce_scalar(self, faces, pool_type, data_format, tile_shape):
        result = self._make_tile_result(data_format, tile_shape)
        result[0] = self._apply_pooling(faces.flatten(), pool_type, dim=0)
        return result

    def _apply_pooling(self, tensor, pool_type, dim):
        if pool_type == ReducePool.Max:
            return torch.max(tensor, dim=dim).values
        elif pool_type == ReducePool.Average:
            return torch.mean(tensor.float(), dim=dim)
        elif pool_type == ReducePool.Sum:
            return torch.sum(tensor, dim=dim)
        else:
            raise ValueError(f"Unsupported pool type: {pool_type}")


@register_golden
class ReduceBlockMaxRowGolden:
    # Row-wise block max reduce. Works for both 32x32 (num_faces=4) and 16x32 (num_faces=2,
    # one face-row) tiles: the reduce is per-row across the full block width and the caller
    # passes block dims sized by the actual tile row/col dims. Column width per tile is 32 in
    # both cases (only the row count shrinks for tiny tiles), so the reduce span is ct_dim * 32.
    def __call__(self, operand, ct_dim, data_format, dimensions):
        operand = operand.reshape(dimensions)
        output = torch.zeros(dimensions)
        reduce_width = min(ct_dim * 32, dimensions[1])
        output[:, 0] = operand[:, :reduce_width].amax(dim=1)

        return output


@register_golden
class ReduceGapoolGolden(FidelityMasking):
    """Golden for GAPOOL reduce (Sum/Average pooling) with fidelity masking.

    Hardware computes matmul (D = srcB @ srcA) per face, accumulating across fidelity iterations.

    Reduce dimensions:
        Column: f0+f2 (left), f1+f3 (right) → row 0
        Row:    f0+f1 (upper), f2+f3 (lower) → col 0, (srcA transposed by unpacker)
        Scalar: all faces summed → transpose → pool again → single value at [0]
    """

    MATH_FIDELITY_TO_ITER_COUNT = {
        MathFidelity.LoFi: 0,
        MathFidelity.HiFi2: 1,
        MathFidelity.HiFi3: 2,
        MathFidelity.HiFi4: 3,
    }

    def __call__(
        self,
        operand1,
        operand2,
        data_format,
        reduce_dim,
        math_fidelity=MathFidelity.LoFi,
        tile_cnt=1,
        tile_shape=None,
        input_format=None,
        dest_acc: Optional[DestAccumulation] = None,
    ):
        if tile_shape is None:
            tile_shape = construct_tile_shape()

        # Integer reduce (e.g. Int8 -> Int32) is exact-integer accumulation.
        # Int8 reduce is LoFi-only: there is no mantissa multi-pass, so fidelity
        # masking does not apply, and the gapool matmul is an exact integer sum.
        if input_format is not None and input_format.is_integer():
            result = torch.cat(
                [
                    self._process_tile(
                        operand1,
                        operand2,
                        input_format,
                        reduce_dim,
                        0,
                        tile,
                        tile_shape,
                    )
                    for tile in range(tile_cnt)
                ]
            )
            return saturate_integer(result, data_format)

        # Quantize MX format inputs to match hardware behavior
        if input_format is not None and input_format.is_mx_format():
            operand1 = quantize_mx_tensor_chunked(operand1, input_format)

        fidelity_iter_count = self.MATH_FIDELITY_TO_ITER_COUNT[math_fidelity]

        # On Quasar HW dest precision follows the SrcA format:
        # Float16 → FP16A; Float16_b / MX inputs → BF16. MX-output paths keep that
        # precision through the gapool + face-accumulation chain instead of collapsing
        # inputs to the output dtype, which would force fp16 → bf16 before any math.
        # With dest_acc=Yes the HW accumulates in fp32 regardless of input, so the
        # inter-face / inter-fidelity accumulators must follow.
        out_is_mx = data_format.is_mx_format()
        fp32_acc = dest_acc == DestAccumulation.Yes
        if out_is_mx and input_format is not None:
            compute_format = (
                DataFormat.Float16_b if input_format.is_mx_format() else input_format
            )
        else:
            compute_format = data_format

        result = torch.cat(
            [
                self._process_tile(
                    operand1,
                    operand2,
                    compute_format,
                    reduce_dim,
                    fidelity_iter_count,
                    tile,
                    tile_shape,
                    fp32_acc=fp32_acc,
                )
                for tile in range(tile_cnt)
            ]
        )

        # MX output conversion is performed by the packer gasket. Avoid forcing
        # an extra bfloat16 cast before MX quantization; quantize from the current
        # result dtype so the golden follows the active pack-source path more
        # closely.
        if out_is_mx:
            result = quantize_mx_tensor_chunked(result, data_format)

        return result

    def _process_tile(
        self,
        operand1,
        operand2,
        data_format,
        reduce_dim,
        fidelity_iter_count,
        tile_idx,
        tile_shape,
        fp32_acc=False,
    ):
        # Extract srcA tile and srcB face0 (only f0 unpacked for srcB)
        tile_size = tile_shape.total_tile_size()
        face_r_dim = tile_shape.face_r_dim
        face_c_dim = tile_shape.face_c_dim
        num_faces = tile_shape.total_num_faces()
        face_size = face_r_dim * face_c_dim

        tile_start = tile_idx * tile_size
        src_a = to_tensor(operand1[tile_start : tile_start + tile_size], data_format)
        src_b = to_tensor(operand2[:face_size], data_format)
        if data_format.is_integer():
            src_a, src_b = src_a.to(torch.int64), src_b.to(torch.int64)

        # HW performs 16x16 matmul in FPU; pad rows beyond face_r_dim with zeros
        # so the golden models the padded register state.
        row_pad = face_c_dim - face_r_dim
        a_padded = src_a.view(num_faces, face_r_dim, face_c_dim)
        b_padded = src_b.view(1, face_r_dim, face_c_dim)
        if row_pad > 0:
            a_padded = torch.nn.functional.pad(a_padded, (0, 0, 0, row_pad))
            b_padded = torch.nn.functional.pad(b_padded, (0, 0, 0, row_pad))

        # Row reduce: transpose within each (padded) face of SrcA (models unpacker behavior)
        if reduce_dim == ReduceDimension.Row:
            a_padded = a_padded.transpose(1, 2).contiguous()

        src_a_flat = a_padded.flatten()
        src_b_flat = b_padded.flatten()

        # Compute gapool for each face across all fidelity iterations
        face_results = self._compute_gapool(
            src_a_flat,
            src_b_flat,
            data_format,
            fidelity_iter_count,
            num_faces,
            face_c_dim,
            fp32_acc=fp32_acc,
            data_in_srcb=reduce_dim == ReduceDimension.Row,
        )

        # Combine results based on reduce dimension
        return self._accumulate_gapool_results(
            face_results,
            src_b_flat,
            data_format,
            reduce_dim,
            fidelity_iter_count,
            tile_shape,
            fp32_acc=fp32_acc,
        )

    def _compute_gapool(
        self,
        src_a,
        src_b,
        data_format,
        fidelity_iter_count,
        num_faces,
        dim,
        fp32_acc=False,
        data_in_srcb=False,
    ):
        """Compute D = srcB @ srcA per face (dim x dim), accumulating across fidelity iterations."""
        if data_format.is_integer():
            return torch.matmul(
                src_b.view(1, dim, dim), src_a.view(num_faces, dim, dim)
            ).view(num_faces, -1)

        acc_dtype = torch.float32 if fp32_acc else src_a.dtype
        face_results = torch.zeros(
            num_faces, dim * dim, dtype=acc_dtype, device=src_a.device
        )

        for fidelity_iter in range(fidelity_iter_count + 1):
            if data_in_srcb:
                b_masked, a_masked = self._apply_fidelity_masking(
                    data_format, src_b, src_a, fidelity_iter
                )
            else:
                a_masked, b_masked = self._apply_fidelity_masking(
                    data_format, src_a, src_b, fidelity_iter
                )

            a_faces = a_masked.view(num_faces, dim, dim)
            b_face = b_masked.view(1, dim, dim)
            # When dest_acc=Yes HW dest is fp32; promote operands to fp32 so
            # the per-iter dot product is not rounded to bf16/fp16 before
            # accumulating. Operand precision was already set by fidelity
            # masking; this only affects the matmul's internal rounding.
            if fp32_acc:
                result = torch.matmul(b_face.float(), a_faces.float())
            else:
                result = torch.matmul(b_face, a_faces)

            face_results += result.view(num_faces, -1).to(acc_dtype)

        return face_results

    def _accumulate_gapool_results(
        self,
        face_results,
        src_b,
        data_format,
        reduce_dim,
        fidelity_iter_count,
        tile_shape,
        fp32_acc=False,
    ):
        """Place pooled results in output tile based on reduce dimension."""
        face_r_dim = tile_shape.face_r_dim
        face_c_dim = tile_shape.face_c_dim
        face_size = face_r_dim * face_c_dim
        result = torch.zeros(tile_shape.total_tile_size(), dtype=face_results.dtype)

        if reduce_dim == ReduceDimension.Column:
            # For each face column, sum faces vertically → row 0 of first face in that column
            for col_idx in range(tile_shape.num_faces_c_dim):
                face_indices = [
                    col_idx + row_idx * tile_shape.num_faces_c_dim
                    for row_idx in range(tile_shape.num_faces_r_dim)
                ]
                summed = sum(face_results[i] for i in face_indices)
                result_start = col_idx * face_size
                result[result_start : result_start + face_c_dim] = summed[:face_c_dim]

        elif reduce_dim == ReduceDimension.Row:
            # For each face row, sum faces horizontally → col 0 of first face in that row
            for row_idx in range(tile_shape.num_faces_r_dim):
                face_indices = [
                    row_idx * tile_shape.num_faces_c_dim + col_idx
                    for col_idx in range(tile_shape.num_faces_c_dim)
                ]
                summed = sum(face_results[i] for i in face_indices)
                face_row_start = row_idx * tile_shape.num_faces_c_dim * face_size
                for i in range(face_r_dim):
                    result[face_row_start + i * face_c_dim] = summed[i]

        elif reduce_dim == ReduceDimension.Scalar:
            # Sum all (padded 16x16) faces, transpose, pool again to get single scalar
            all_faces_sum = sum(
                face_results[i] for i in range(tile_shape.total_num_faces())
            )
            all_faces = all_faces_sum.view(face_c_dim, face_c_dim).T.flatten()
            pool_result = self._compute_gapool(
                all_faces,
                src_b,
                data_format,
                fidelity_iter_count,
                1,
                face_c_dim,
                fp32_acc=fp32_acc,
            )
            result[0] = pool_result[0][0]

        return result


@register_golden
class UntilizeGolden:
    def __call__(
        self,
        operand,
        data_format,
        dimensions=[32, 32],
        input_format: Optional[DataFormat] = None,
        tile_dimensions=None,
    ):
        from helpers.tilize_untilize import untilize_block

        operand = quantize_input_to_unpack_format(operand, input_format)

        # untilize_block's cast wraps where the packer clamps to sign-magnitude, so a modelled pack
        # saturates first; a caller that omits input_format is reshaping a device result, not packing.
        if (
            input_format is not None
            and input_format.is_integer()
            and data_format.is_integer()
        ):
            operand = saturate_integer(operand, data_format)

        result = untilize_block(
            operand,
            stimuli_format=data_format,
            dimensions=dimensions,
            tile_dimensions=tile_dimensions,
        )
        result = result.flatten()

        return result


@register_golden
class TilizeGolden:
    def __call__(
        self, operand, dimensions, data_format, num_faces=4, tile_dimensions=None
    ):
        from helpers.llk_params import format_dict
        from helpers.tile_constants import DEFAULT_TILE_C_DIM, DEFAULT_TILE_R_DIM
        from helpers.tilize_untilize import tilize_block

        # Validate the number of faces
        if not (1 <= num_faces <= 4):
            raise ValueError(f"`num_faces` must be between 1 and 4, got {num_faces}")

        # Always do full tilization first. When tile_dimensions is provided, tilize_block
        # derives the face layout (face_r_dim / num_faces) from the tile geometry.
        result = tilize_block(
            operand, dimensions, data_format, tile_dimensions=tile_dimensions
        )
        torch_format = format_dict[data_format]

        # Legacy partial-face selection only applies to standard 32x32 tiles; tiny-tile
        # layouts already carry the correct face count from tile_dimensions.
        is_standard_tile = tile_dimensions is None or tuple(tile_dimensions) == (
            DEFAULT_TILE_R_DIM,
            DEFAULT_TILE_C_DIM,
        )
        if is_standard_tile and num_faces < FACES_PER_TILE:
            elements_per_tile_needed = num_faces * ELEMENTS_PER_FACE
            tile_cnt = result.numel() // ELEMENTS_PER_TILE
            result = result.reshape(tile_cnt, ELEMENTS_PER_TILE)[
                :, :elements_per_tile_needed
            ]

        return result.flatten().to(torch_format)


@register_golden
class ReshuffleRowsGolden:
    """
    reshuffle_rows on (input, accumulator) tile pairs 2k / 2k+1 of an untilized tensor.
    Rounds only once at the end, so stimuli must keep every partial sum exact.
    """

    NO_DESTINATION = 255

    def __call__(self, operand, mask, dimensions, data_format):
        rows, cols = dimensions
        if rows % TILE_DIM or cols % (2 * TILE_DIM):
            raise ValueError(
                f"reshuffle_rows needs whole (input, accumulator) tile pairs, got {dimensions}"
            )
        if len(mask) != TILE_DIM:
            raise ValueError(f"mask must hold {TILE_DIM} entries, got {len(mask)}")

        tiles = (
            operand.to(torch.float32)
            .reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
            .clone()
        )
        for tile_row in range(rows // TILE_DIM):
            for in_tile in range(0, cols // TILE_DIM, 2):
                for in_row, out_row in enumerate(mask):
                    if out_row >= TILE_DIM:
                        continue
                    tiles[tile_row, out_row, in_tile + 1] += tiles[
                        tile_row, in_row, in_tile
                    ]

        return tiles.reshape(rows, cols).flatten().to(format_dict[data_format])


@register_golden
class PackRowsGolden:
    def __call__(
        self,
        operand,
        data_format,
        dimensions=[32, 32],
        num_rows_to_pack=1,
        tile_count=1,
    ):
        row_num_datums = 16

        if not isinstance(operand, torch.Tensor):
            operand = torch.tensor(operand, dtype=format_dict[data_format])

        operand_flat = operand.flatten()

        # Extract first num_rows_to_pack * row_num_datums elements from each tile
        num_elements_per_tile = num_rows_to_pack * row_num_datums

        # Calculate total number of elements we need
        total_elements = tile_count * ELEMENTS_PER_TILE

        operand_flat = operand_flat[:total_elements]

        # Reshape the data: (total_elements,) -> (tile_count, ELEMENTS_PER_TILE)
        tiles_reshaped = operand_flat.view(tile_count, ELEMENTS_PER_TILE)

        # Extract first num_elements_per_tile elements from each tile
        extracted_elements = tiles_reshaped[:, :num_elements_per_tile]

        result = extracted_elements.flatten()

        return result.to(format_dict[data_format])


@register_golden
class TopKGolden:
    """
    Golden generator for TopK operation.

    """

    def __call__(
        self,
        operand,
        data_format,
        K=32,
        sort_direction: TopKSortDirection = TopKSortDirection.Descending,
        input_dimensions=[32, 128],
    ):
        """
        Perform per-row topk on a tensor.

        Args:
            operand: Input tensor (flattened).
            data_format: Data format for the result.
            k: Number of top elements to extract per row (default: 32).
            sort_direction: Direction to sort top-k values (default: Descending).
            input_dimensions: Input dimensions [rows, cols] (default: [32, 128]).
        Constraint:
            In LLK api, we perform topk with k >= 32, so input tensor must always have at least 2 tiles for values and
            of course 2 tiles for indices since we need to reorder them based on the topk results.
            Therefore input_dimensions must contain at least 4 tiles.
        Returns:
            Tensor with topk applied per row. One Tile of values followed by one tile of indices.
        """
        torch_format = format_dict[data_format]

        num_stages = 2  # One stage for values and one stage for indices.

        minimal_number_of_tiles_required = 4

        # Convert to tensor if needed.
        if not isinstance(operand, torch.Tensor):
            operand = torch.tensor(operand, dtype=torch_format)
        else:
            operand = operand.to(torch_format)

        num_rows_tensor, num_cols_tensor = input_dimensions
        num_tiles_in_input = (num_rows_tensor * num_cols_tensor) // ELEMENTS_PER_TILE

        if num_tiles_in_input < minimal_number_of_tiles_required:
            raise ValueError(
                f"Expected at least 2 tiles for values and 2 tiles for indices (total 4 tiles), but got {num_tiles_in_input} tiles."
            )

        # Create a new zeroed tensor with dimensions [num_rows_tensor, num_stages * K cols].
        result_num_cols = num_stages * K
        result_num_rows = num_rows_tensor

        result = torch.zeros(result_num_rows * result_num_cols, dtype=torch_format)

        for row in range(num_rows_tensor):
            # Create uint16 indices and view as the operand's dtype to preserve bits.
            uint16_indices = torch.arange(
                0, num_cols_tensor // num_stages, dtype=torch.int16
            ).to(torch.uint16)

            # Perform Topk On Row - use operand indices
            operand_values_start_idx = row * num_cols_tensor
            operand_values_end_idx = (
                operand_values_start_idx + num_cols_tensor // num_stages
            )

            values = operand[operand_values_start_idx:operand_values_end_idx]

            # Get top-k values and their positions in the original array.
            # Use stable argsort so ties preserve original order.
            # We always do stable sort, and within the test we can check that ties are handled correctly based on the original order of indices.
            topk_positions = torch.argsort(
                values,
                descending=(sort_direction == TopKSortDirection.Descending),
                stable=True,
            )[:K]

            topk_values = values[topk_positions]

            # Convert uint16 to int32 for indexing (PyTorch doesn't support uint16 indexing)
            topk_indices = uint16_indices.to(torch.int32)[topk_positions].to(
                torch.uint16
            )

            # Write to result tensor - use result indices
            result_values_start_idx = row * result_num_cols
            result_indices_start_idx = (
                result_values_start_idx + result_num_cols // num_stages
            )

            result[result_values_start_idx : result_values_start_idx + K] = topk_values
            result[result_indices_start_idx : result_indices_start_idx + K] = (
                topk_indices.view(operand.dtype)
            )

        # Tilize to match hardware layout.
        result_tilizer = TilizeGolden()
        result = result_tilizer(
            result,
            dimensions=[result_num_rows, result_num_cols],
            data_format=data_format,
        )

        return result


@register_golden
class MaxPoolWithIndicesGolden:
    """Column-wise arg-max over the first ``num_rows`` rows of a values tile, carrying an
    indices tile in lockstep (SFPU ``calculate_max_pool_with_indices``).

    Operates on logical (untilized) 32x32 tiles. Returns ``(values_row, indices_row, argmax_row)``:
    the per-column maximum, the index-tile entry at the row that held it, and that row.
    On a tie any row holding the maximum is a valid result, so callers must check tied
    columns by value rather than against ``indices_row``.
    """

    def __call__(self, values, indices, num_rows, data_format):
        torch_format = format_dict[data_format]
        values = values.reshape(32, 32)[:num_rows].to(torch.float32)
        indices = indices.reshape(32, 32)[:num_rows]
        values_row, argmax_row = torch.max(values, dim=0)
        indices_row = indices.gather(0, argmax_row.unsqueeze(0)).squeeze(0)
        return values_row.to(torch_format), indices_row.to(torch_format), argmax_row


@register_golden
class SdpaSfpuGolden:
    # Columns the kernel writes to.
    TRANSFORMED_COLS = (0, 2, 4, 6, 8, 10, 12, 14)

    def __call__(
        self,
        input_2d,
        op,
        exp_scale: float = 1.0,
        softplus_beta: float = 1.0,
        softplus_threshold: float = 20.0,
    ):
        x = input_2d.to(torch.float32).clone()
        out = x.clone()

        if op == SdpaOp.RecipIter:
            transformed = torch.reciprocal(x)
        elif op in (
            SdpaOp.ExpAccurate,
            SdpaOp.ExpPoly,
            SdpaOp.ExpPolyDeg1,
            SdpaOp.ExpPolyDeg2,
            SdpaOp.ExpPolyDeg3,
            SdpaOp.ExpPolyDeg4,
        ):
            # All fold the scale, so the reference is exp(scale * x).
            transformed = torch.exp(exp_scale * x)
        elif op == SdpaOp.Softplus:
            transformed = torch.nn.functional.softplus(
                x, beta=softplus_beta, threshold=softplus_threshold
            )
        else:
            raise ValueError(f"SdpaSfpuGolden: unhandled op {op}")

        cols = torch.tensor(self.TRANSFORMED_COLS, dtype=torch.long)
        out[:, cols] = transformed[:, cols]
        return out


@register_golden
class SdpaCorrectionGolden:
    """Golden for calculate_fused_max_sub_exp_add_tile in ckernel_sfpu_sdpa.h."""

    def __call__(self, tiles, scale: float, reuse_cur_max_tile: bool = False):
        if reuse_cur_max_tile:
            prev_max, worker_max, worker_sum, prev_sum = (
                t.to(torch.float32) for t in tiles
            )
            cur_max_seed = worker_sum
        else:
            prev_max, worker_max, cur_max_seed, prev_sum, worker_sum = (
                t.to(torch.float32) for t in tiles
            )

        cur_max = torch.maximum(prev_max, worker_max)
        exp_prev = torch.exp(scale * (prev_max - cur_max))
        exp_worker = torch.exp(scale * (worker_max - cur_max))
        corrected_worker_sum = exp_worker * worker_sum
        corrected_prev_sum = exp_prev * prev_sum

        computed = [
            exp_prev,
            exp_worker,
            cur_max,
            corrected_worker_sum + corrected_prev_sum,
            corrected_worker_sum,
        ]

        cols = torch.tensor(SdpaSfpuGolden.TRANSFORMED_COLS, dtype=torch.long)
        seeds = [prev_max, worker_max, cur_max_seed, prev_sum, worker_sum]
        if reuse_cur_max_tile:
            seeds = seeds[:4]
            computed = computed[:4]
        out = []
        for seed, value in zip(seeds, computed):
            tile = seed.clone()
            tile[:, cols] = value[:, cols]
            out.append(tile)
        return out


@register_golden
class HadamardH128Golden:
    """
    Hadamard computes Y = H_128 @ x (* 1/sqrt(128) when normalizing), where
    H_128 is the Sylvester matrix H_128 = kron(H_8, H_16) and, for row a < 8,
    H_16[a, r < 8] == H_8[a, r], so the first 8 rows of H_16 @ X_pad are H_8 @ X.
    """

    @staticmethod
    def sylvester(order: int) -> torch.Tensor:
        """The Sylvester Hadamard matrix of the given pow2 order."""
        if order <= 0 or order & (order - 1):
            raise ValueError(f"Hadamard order must be a power of two, got {order}")
        matrix = torch.ones(1, 1, dtype=torch.float32)
        while matrix.shape[0] < order:
            matrix = torch.cat(
                [
                    torch.cat([matrix, matrix], dim=1),
                    torch.cat([matrix, -matrix], dim=1),
                ],
                dim=0,
            )
        return matrix

    def __call__(self, x, normalize: bool = True):
        x = x.reshape(-1).to(torch.float32)
        if x.numel() != 128:
            raise ValueError(f"H128 takes a 128-element input, got {x.numel()}")
        result = HadamardH128Golden.sylvester(128) @ x
        if normalize:
            result = result * (1.0 / math.sqrt(128.0))
        return result


@register_golden
class GeneralizedMoeGateGolden:
    """Golden generator for the generalized_moe_gate LLK.

    The gate ranks experts by the score+bias sort key but emits the unbiased payload score of the
    winners, normalized over the kept ranks and scaled. Grouped keeps the four column-pair groups
    {2g, 2g+1} with the largest top-2 key sum, takes the top 8 of their 128 members, and pins topk
    to 8 with linear output.

    Args:
        keys, payload, ids: [16, 16] DEST faces of the sort key, the emitted score and the id.
        topk: how many ranks survive; ranks beyond it emit weight 0 and id 0.
        eps: added to the normalization sum before the reciprocal. scale multiplies the reciprocal.
    Returns:
        float tensor [2, 8], the weight and id per rank, descending by key. One tensor, as the
        golden cache requires.
    """

    def __call__(
        self,
        keys,
        payload,
        ids,
        topk=8,
        output_softmax=False,
        eps=0.0,
        scale=1.0,
        grouped=False,
    ):
        keys = keys.reshape(-1).to(torch.float32)
        payload = payload.reshape(-1).to(torch.float32)
        ids = ids.reshape(-1).to(torch.float32)

        candidates = torch.arange(keys.numel())
        if grouped:
            groups = candidates.reshape(16, 16).t().reshape(8, 32)
            top2 = keys[groups].sort(dim=-1, descending=True).values[:, :2].sum(dim=-1)
            candidates = groups[top2.argsort(descending=True)[:4]].reshape(-1)
            topk, output_softmax = 8, False

        order = candidates[keys[candidates].argsort(descending=True)[:8]]
        weights = payload[order]
        if output_softmax:
            # The kernel subtracts rank 0's payload before the exp, not the largest payload.
            # Softmax is shift invariant so the normalized result is the same either way.
            weights = torch.exp(weights - weights[0])
        weights[topk:] = 0.0

        weights = weights * (scale / (weights[:topk].sum() + eps))
        selected_ids = ids[order]
        selected_ids[topk:] = 0.0
        return torch.stack([weights, selected_ids])


@register_golden
class TopKXLGolden:
    """Golden generator for the TopK-XL LLKs (K = 512/1024/2048).

    TopK-XL takes row-major values and returns row-major indices, so the golden
    is a plain per-row torch.topk.

    Args:
        rows: float tensor [num_rows, search_len] of the per-row values.
        K: number of top elements per row.
    Returns:
        indices: sorted int64 tensor [num_rows, K] of the top-K row-major positions.
    """

    def __call__(self, rows, K):
        _, indices = torch.topk(rows.float(), K, dim=-1, largest=True, sorted=True)
        return indices


@register_golden
class Top32RmGolden:
    """Golden generator for the DeepSeek top32_rm LLKs (row-major top-32, K=32).

    Mirrors the on-silicon gtest reference verify_top32_outputs(): rank the row's
    (score, original_index) pairs by score DESCENDING, ties broken by the smaller
    original index, and take the first K. Each surviving score is paired with its
    own original row-major position, because the kernel's index stream is
    index[i] = i and index tracking carries it through the sort.

    Every stimulus is exactly representable in bf16, so the fp32 score order equals
    the bf16 compare order the SFPU SFPSWAP uses.

    Returns (values, indices): the top-K scores and, as int64, their original
    positions, in descending-score order.
    """

    def __call__(self, row, K=32):
        row = row.flatten().float()
        n = row.numel()
        # Stable descending sort with an index tiebreak: torch.sort is stable, so
        # sorting by -score keeps the smaller original index first among equal
        # scores, matching the gtest comparator (score desc, orig_idx asc).
        order = torch.argsort(-row, stable=True)[:K]
        return row[order], order.to(torch.int64)


@register_golden
class WelfordsGolden:
    """Per-column Welford mean / population variance over ``row_blocks``, in float64.

    ``save_before_block`` also returns the state before that block, rounded to ``state_format`` (Dest).
    """

    def __call__(self, row_blocks, save_before_block=None, state_format=None):
        columns = row_blocks[0].shape[1]
        mean = torch.zeros(columns, dtype=torch.float64)
        m2 = torch.zeros(columns, dtype=torch.float64)
        count = 0
        result = {}
        for block_index, block in enumerate(row_blocks):
            if block_index == save_before_block:
                if state_format is not None:
                    torch_format = format_dict[state_format]
                    mean = mean.to(torch_format).to(torch.float64)
                    m2 = m2.to(torch_format).to(torch.float64)
                result["saved_mean"] = mean.clone()
                result["saved_m2"] = m2.clone()
            for row in block.to(torch.float64):
                count += 1
                delta = row - mean
                mean = mean + delta / count
                m2 = m2 + delta * (row - mean)
        result["mean"] = mean
        result["var"] = m2 / count
        return result


@register_golden
class WhereGolden:
    def __call__(self, operand1, true_value, false_value):
        # Element-wise select matching the C++ sfpu_ternary_function:
        #   result[i] = (cond[i] == 0) ? false_value[i] : true_value[i]
        cond = operand1.flatten().to(torch.float32)
        mask = cond != 0.0
        return torch.where(mask, true_value.flatten(), false_value.flatten())


@register_golden
class TernarySFPUGolden:
    """Golden for the ternary SFPU kernels (addcmul / addcdiv / lerp / mac / snake_beta).

    All operate element-wise on three same-shaped operands (a, b, c) — and, for
    the addc kernels, a scalar constant — so, like where, each result depends only
    on the same-position inputs. No tilize needed: the kernel copies each input
    into a Dest tile (layout-preserving) and the SFPU processes rows in place, so
    a row-major element-wise reference matches the packed result.

        addcmul:    out = a + (value * b * c)
        addcdiv:    out = a + (value * b / c)
        lerp:       out = a + c * (b - a)
        mac:        out = a * b + c
        snake_beta: out = a + sin(b * a)^2 / c    (a=x, b=alpha, c=beta)

    Known limitation: this reference computes in fp32 with a single final cast,
    while the kernels branch on is_fp32_dest_acc_en for their intermediate rounding
    (addcmul emits an SFP_STOCH_RND fp32->fp16b before the store; addcdiv/lerp
    round via float32_to_bf16_rne; snake_beta drops to a lower-degree sin
    polynomial when it is off). Both dest_acc arms are therefore checked against
    this one golden, distinguished only by the (looser, for Bfp8_b) PCC/atol
    tolerance rather than by a bit-exact reference. A dest_acc-aware golden
    modelling that rounding is tracked as follow-up.
    """

    def __call__(
        self,
        operation: MathOperation,
        operand_a,
        operand_b,
        operand_c,
        value_bits: int,
        data_format: DataFormat,
    ):
        # value is passed to the kernel as a raw fp32 bit pattern; decode it the
        # same way (Converter::as_float / SFPLOADI) so the reference agrees.
        value = struct.unpack("<f", struct.pack("<I", value_bits & 0xFFFFFFFF))[0]

        a = operand_a.flatten().to(torch.float32)
        b = operand_b.flatten().to(torch.float32)
        c = operand_c.flatten().to(torch.float32)

        if operation == MathOperation.SfpuAddcmul:
            result = a + (value * b * c)
        elif operation == MathOperation.SfpuAddcdiv:
            result = a + (value * b / c)
        elif operation == MathOperation.SfpuLerp:
            result = a + c * (b - a)
        elif operation == MathOperation.SfpuMac:
            result = a * b + c
        elif operation == MathOperation.SfpuSnakeBeta:
            result = a + torch.sin(b * a) ** 2 / c
        else:
            raise ValueError(f"Unsupported ternary SFPU operation: {operation}")

        return result.to(format_dict[data_format]).flatten()


@register_golden
class ScalarBinopGolden:
    """Golden for the float unary-with-scalar binops in binop_with_unary.h
    (add / sub / mul / div / rsub).

    Each is element-wise on a single operand plus a scalar, so — like the
    other SFPU element-wise goldens — no tilize is needed: the kernel copies
    the input tile into Dest and processes rows in place, so a row-major
    reference matches the packed result.

        add:  out = x + s
        sub:  out = x - s
        mul:  out = x * s
        div:  out = x * s      (s is the host-inverted divisor 1/d; the kernel
                                multiplies, so this reproduces x / d exactly)
        rsub: out = s - x      (kernel rounds fp32->bf16 RNE for a 16-bit dest;
                                the final cast to a bf16 output format is RNE
                                and reproduces it)
    """

    def __call__(
        self,
        operation: MathOperation,
        operand_a,
        value_bits: int,
        data_format: DataFormat,
        dest_acc: DestAccumulation,
    ):
        # Decode the scalar the same way the kernel does (Converter::as_float).
        value = struct.unpack("<f", struct.pack("<I", value_bits & 0xFFFFFFFF))[0]

        a = operand_a.flatten().to(torch.float32)

        if operation == MathOperation.ScalarAdd:
            result = a + value
        elif operation == MathOperation.ScalarSub:
            result = a - value
        elif operation in (MathOperation.ScalarMul, MathOperation.ScalarDiv):
            result = a * value
        elif operation == MathOperation.ScalarRsub:
            result = value - a
        else:
            raise ValueError(f"Unsupported scalar binop operation: {operation}")

        # Dest, then the pack path -- the same two steps UnarySFPUGolden models. dest_acc
        # decides the Dest width: Yes gives a 32-bit Dest that holds a NaN, No a 16-bit one
        # that does not, and the packer then substitutes an infinity of the NaN's own sign.
        # cast_to_dest_dtype rather than .to(), so torch's cast does not decide that sign.
        result = cast_to_dest_dtype(result, format_dict[data_format]).flatten()
        if dest_acc == DestAccumulation.No:
            result = convert_nan_to_inf(result)
        return result


def truncate_to_tf32(values: torch.Tensor) -> torch.Tensor:
    """The Float32 -> Tf32 unpack into a source register drops the 13 low mantissa bits."""
    return (
        (values.to(torch.float32).contiguous().view(torch.int32) & ~0x1FFF)
        .view(torch.float32)
        .clone()
    )


def truncate_to_bfloat16(values: torch.Tensor) -> torch.Tensor:
    """SFPSTORE into a 16-bit Dest truncates rather than rounds.

    Clearing the low 16 bits of the IEEE-754 pattern drops mantissa bits without
    touching sign or exponent, i.e. moves toward zero for either sign.
    """
    return (
        (values.to(torch.float32).contiguous().view(torch.int32) & ~0xFFFF)
        .view(torch.float32)
        .clone()
    )


def round_to_dest_width(
    values: torch.Tensor, dest_acc: DestAccumulation
) -> torch.Tensor:
    """A value as it sits in Dest, at the width dest_acc selects."""
    if dest_acc == DestAccumulation.Yes:
        return values.to(torch.float32)
    return values.to(torch.bfloat16).to(torch.float32)


@register_golden
class SoftmaxKGolden:
    """Golden for the softmax_k SFPU entry (experimental/llk_sfpu/ckernel_sfpu_softmax_k.h).

    Per-row softmax over the first ``k`` columns (``1 <= k <= 16``) of ``rows``
    (``1, 2, 4, or 8``) independent rows in face 0:

        out[r][c] = exp(x[r][c] - max_{c' < k} x[r][c']) / sum_{c' < k} exp(x[r][c'] - max)   c < k
        out[r][c] = 0                                                                          c >= k

    All intermediate reductions (max, exp, sum, reciprocal) stay in FP32 inside SFPU LRegs;
    only the final store rounds to the DEST width (BF16 nearest when ``dest_acc == No``,
    FP32 when ``dest_acc == Yes``). Dirty tail columns ``[k, face_dim)`` are masked before
    max and zeroed on output. Rows outside the processed SFPU band and face 1 remain untouched.
    """

    def __call__(self, input_tile, logits, k, dest_acc, rows=4, face_dim=16):
        golden = input_tile.to(torch.float32).clone()
        probs = torch.softmax(logits.to(torch.float32), dim=-1)
        probs = round_to_dest_width(probs, dest_acc)
        golden[:rows, :k] = probs
        golden[:rows, k:face_dim] = 0.0
        return golden


@register_golden
class MoeGateTopkGolden:
    """Golden for the generic MoE-gate top-k SFPU entry
    (experimental/ckernel_sfpu_generic_moe_gate_topk.h).

    The kernel sorts on the *biased* keys but carries the raw score as the payload, so
    the winners are chosen by `sort_keys` and the expected scores are looked up from
    `scores` by the winning id. That split is the whole point: reporting the key instead
    of the score, or pairing a score with the wrong id, both show up here.

    With normalize the kernel divides each winner score by the sum of the winners' raw
    scores (plus eps) and multiplies by scale; without it the scores pass through.

    Returns (winner_ids, expected_scores) where winner_ids is in descending-key order
    and expected_scores[i] corresponds to winner_ids[i]. Callers that only know the
    winners as an unordered set should reorder via `scores_for_ids`.
    """

    def __call__(
        self,
        sort_keys,
        scores,
        num_winners: int,
        normalize: bool,
        eps: float = 0.0,
        scale: float = 1.0,
    ):
        winner_ids = torch.argsort(sort_keys, descending=True)[:num_winners].tolist()
        return winner_ids, self.scores_for_ids(
            winner_ids, winner_ids, scores, normalize, eps, scale
        )

    def scores_for_ids(
        self,
        ids,
        winner_ids,
        scores,
        normalize: bool,
        eps: float = 0.0,
        scale: float = 1.0,
    ):
        """Expected scores for `ids`, normalized over the `winner_ids` set.

        The normalization denominator is fixed by the winner set, not by `ids`, so a
        caller can ask for the scores in the order the device returned them while
        still dividing by the same total.
        """
        factor = 1.0
        if normalize:
            total = scores[winner_ids].to(torch.float32).sum()
            factor = scale / (total + eps)
        return torch.tensor(
            [scores[i].item() * factor for i in ids], dtype=torch.float32
        )


@register_golden
class SdpaExpUnclampedGolden:
    """Golden for the upper-unclamped exp helpers
    (experimental/ckernel_sfpu_sdpa_exp_unclamped.h).

    The kernel is the accurate 21f exp with the upper input clamp removed, so across
    the domain its caller uses -- val <= 0, and anywhere well below the clamp point
    at val ~= 88.7 -- it is just exp(val * scale). The scale arrives as a *bfloat16*
    bit pattern, which is what sfpi::sFloat16b() consumes, not an fp32 one.

    The kernel static_asserts !is_fp32_dest_acc_en and then does
    `convert<vFloat16b>(y, NearestEven)` unconditionally before the store, so the value
    that reaches Dest is always bf16 regardless of the pack format -- hence the
    round_to_dest_width(DestAccumulation.No) below. The pack format only decides
    whether that value is converted a second time (a no-op) on the way to L1.
    """

    def __call__(self, operand, scale_bits: int, data_format: DataFormat):
        scale = (
            torch.tensor([scale_bits << 16], dtype=torch.int32)
            .view(torch.float32)
            .item()
        )
        result = torch.exp(operand.flatten().to(torch.float32) * scale)
        return round_to_dest_width(result, DestAccumulation.No).to(
            format_dict[data_format]
        )


@register_golden
class GatedReduceGolden:
    """Adjacent gate/up fusion: scale and activate in FP32, round only the result."""

    def __call__(
        self,
        gate,
        up,
        gate_mode,
        up_mode,
        scale_flags,
        scale,
        out_scale,
        limit,
        alpha,
        dest_acc,
    ):
        gate = gate.float()
        up = up.float()
        if scale_flags & GatedReduceScale.Gate:
            gate = gate * scale
        if scale_flags & GatedReduceScale.Up:
            up = up * scale
        if gate_mode == "ClampedSilu":
            gate = gate.clamp(max=limit)
            activated = gate * torch.sigmoid(alpha * gate)
        else:
            activated = torch.nn.functional.silu(gate)
        if up_mode == "Clamp":
            up = up.clamp(-limit, limit)
        result = activated * up
        if scale_flags & GatedReduceScale.Out:
            result = result * out_scale
        return round_to_dest_width(result, dest_acc)


@register_golden
class SamplingGolden:
    """Golden for the sampling SFPU helpers
    (experimental/llk_sfpu/ckernel_sfpu_sampling.h).

    Element-wise reference per op, followed by the store each one actually performs.
    SFPSTORE into a 16-bit Dest truncates, and only recip_scalar compensates for that
    (convert<vFloat16b>(Nearest), and only when !(DST_ACCUM_MODE || APPROX)); with a
    32-bit Dest nothing rounds at all. Callers pass the scalar operand as a raw fp32
    bit pattern so it decodes exactly the way Converter::as_float does on device.
    """

    # The only helper that converts before storing, so the only one that rounds
    # rather than truncates on a 16-bit Dest.
    ROUND_TO_NEAREST_OPS = {"recip_scalar"}

    def __call__(
        self,
        op: str,
        operand_a,
        operand_b,
        scalar_bits: int,
        dest_acc: DestAccumulation,
    ):
        scalar = struct.unpack("<f", struct.pack("<I", scalar_bits & 0xFFFFFFFF))[0]
        a = operand_a.to(torch.float32)
        b = operand_b.to(torch.float32)

        if op == "recip_scalar":
            result = 1.0 / a
        elif op == "clamp_max_scalar":
            result = torch.minimum(a, torch.full_like(a, scalar))
        elif op == "mul_unary_scalar":
            result = a * scalar
        elif op == "le":
            result = (a <= b).to(torch.float32)
        elif op == "lt":
            result = (a < b).to(torch.float32)
        elif op == "ge":
            result = (a >= b).to(torch.float32)
        elif op == "add":
            result = a + b
        elif op == "sub":
            result = a - b
        elif op == "mul":
            result = a * b
        else:
            raise ValueError(f"Unsupported sampling operation: {op}")

        return self._store(result, op, dest_acc)

    def _store(self, values, op: str, dest_acc: DestAccumulation):
        if dest_acc == DestAccumulation.Yes:
            return values.to(torch.float32)  # the whole fp32 LReg lands in Dest
        if op in self.ROUND_TO_NEAREST_OPS:
            return values.to(torch.bfloat16).to(torch.float32)
        return truncate_to_bfloat16(values)


def rope_bands(
    ht: int,
    wt: int,
    x_base: int,
    x_stride: int,
    cos_base: int,
    sin_base: int,
    cs_stride: int,
):
    """(x_row, cos_row, sin_row) for every vector sfpu_rope_all_rows issues."""
    for w in range(wt):
        for face in range(2):
            cs_offset = w * cs_stride + face * FACE_DIM
            for head in range(ht):
                x_row = x_base + w * x_stride + face * FACE_DIM + head * wt * x_stride
                yield x_row, cos_base + cs_offset, sin_base + cs_offset


def rope_rotated_rows(**geometry) -> list[int]:
    """Every Dest row the rotation writes, ascending."""
    return sorted(
        x_row + i for x_row, _, _ in rope_bands(**geometry) for i in range(4)  # rows
    )


@register_golden
class RopeGolden:
    """
    Adjacent columns of a Dest row contain these pairs:
        x'_even = cos*x_even - sin*x_odd
        x'_odd  = sin*x_even + cos*x_odd
    The golden returns the entire Dest register.
    """

    def __call__(
        self, dest: torch.Tensor, scale: float = None, **geometry
    ) -> torch.Tensor:
        source = dest.to(torch.float32)
        golden = source.clone()

        even = torch.arange(0, source.shape[1], 2)
        odd = even + 1
        factor = 1.0 if scale is None else scale

        for x_row, cos_row, sin_row in rope_bands(**geometry):
            for i in range(4):  # rows
                cos = source[cos_row + i, even] * factor
                sin = source[sin_row + i, even] * factor
                x_even = source[x_row + i, even]
                x_odd = source[x_row + i, odd]
                golden[x_row + i, even] = truncate_to_bfloat16(
                    cos * x_even - sin * x_odd
                )
                golden[x_row + i, odd] = truncate_to_bfloat16(
                    sin * x_even + cos * x_odd
                )
        return golden


@register_golden
class SfpuBcastColGolden:
    """Golden for the Quasar SFPU column-broadcast and fused-normalisation kernels of
    ``ckernel_sfpu_binary_bcast.h``, in row-major tile space.

    *dest* is the four 32x32 tiles staged into Dest 0..3, in the slot order
    ``sources/quasar/sfpu_binary_bcast_quasar_test.cpp`` lists for *kernel*; the return value
    is those four tiles after the kernel runs, so the caller can check the one it packed and
    confirm the rest are untouched. Only column 0 of a column-vector tile is read (element
    [0, 0] for ``normalize_scalar``), and the broadcast masks the other columns bitwise, so a
    nonfinite value outside the read column cannot reach the result.

    Every kernel keeps its intermediates in FP32 LREGs and rounds only on the store, so this
    reference computes in fp32 and casts once.
    """

    _BINOPS: ClassVar[dict] = {"add": torch.add, "sub": torch.sub, "mul": torch.mul}

    def __call__(
        self,
        kernel: str,
        dest,
        data_format: DataFormat,
        *,
        binop: Optional[str] = None,
        data_band: int = 0,
        bcast_band: int = 0,
    ):
        tiles = [tile.to(torch.float32).reshape(32, 32) for tile in dest]
        out = [tile.clone() for tile in tiles]

        if kernel in ("col_full", "col_rows_0_15", "col_band"):
            op = self._BINOPS[binop]
            if kernel == "col_band":
                data_rows = slice(4 * data_band, 4 * data_band + 4)
                bcast_rows = slice(4 * bcast_band, 4 * bcast_band + 4)
            else:
                rows = 16 if kernel == "col_rows_0_15" else 32
                data_rows = bcast_rows = slice(0, rows)
            out[0][data_rows] = op(tiles[0][data_rows], tiles[1][bcast_rows, 0:1])
        elif kernel == "normalize_col":
            out[0] = (tiles[0] - tiles[1][:, 0:1]) * tiles[2][:, 0:1]
        elif kernel == "normalize_col_two_tiles":
            mean, inv_std = tiles[2][:, 0:1], tiles[3][:, 0:1]
            out[0] = (tiles[0] - mean) * inv_std
            out[1] = (tiles[1] - mean) * inv_std
        elif kernel == "residual_normalize_col":
            out[0] = (tiles[0] + tiles[1] - tiles[2][:, 0:1]) * tiles[3][:, 0:1]
        elif kernel == "normalize_scalar":
            out[0] = (tiles[0] - tiles[1][0, 0]) * tiles[2][0, 0]
        else:
            raise ValueError(f"Unsupported SFPU bcast kernel: {kernel}")

        return [tile.to(format_dict[data_format]) for tile in out]
