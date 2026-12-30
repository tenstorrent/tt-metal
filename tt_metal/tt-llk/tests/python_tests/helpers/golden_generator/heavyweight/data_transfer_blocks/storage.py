# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What each register can hold, as pure functions over tensors.

Shared by several units, so the rules sit here rather than inside one of them.
See `README.md`, "Register storage".
"""

from typing import Optional, Union

import torch
from helpers.bfp_format_utils import (
    bfp2b_to_float16b,
    bfp4b_to_float16b,
    bfp8b_to_float16b,
)
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, format_dict

FP32_MANTISSA_BITS = 23

#: int32's most negative value, which is the float32 sign bit on its own.
INT32_SIGN_BIT = -(2**31)

#: Explicit mantissa bits a src-register datum holds (the datum is 19 bits:
#: 1 sign + 8 exponent + 10 mantissa).
SRC_MANT_BITS = 10

BF16_MANT_BITS = 7

E8M6_MANT_BITS = 6

INT8_MAX_MAGNITUDE = 127

#: Formats the unpacker can land in a src register.
SRC_STORAGE_FORMATS = frozenset(
    {DataFormat.Float16, DataFormat.Float16_b, DataFormat.Tf32}
)

#: Formats the unpacker can land in SrcS: the src formats plus Float32.
SRCS_STORAGE_FORMATS = SRC_STORAGE_FORMATS | {DataFormat.Float32}

#: Formats a Dest register can hold. 32-bit with accumulation, 16-bit without.
DEST_STORAGE_FORMATS = frozenset(
    {
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Float16,
        DataFormat.Float16_b,
        DataFormat.Int16,
        DataFormat.Int8,
        DataFormat.UInt8,
    }
)

#: Integer L1 formats that can drive an Int32 Dest. Int16 is left out on
#: purpose: the FPU takes it for MOV only, not in 32-bit Dest mode.
INT32_DEST_COMPATIBLE = frozenset({DataFormat.Int8, DataFormat.UInt8, DataFormat.Int32})

#: 32-bit Dest formats, valid exactly when ``DestAccumulation.Yes``.
DEST_32_BIT_FORMATS = frozenset({DataFormat.Float32, DataFormat.Int32})


def truncate_mantissa(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Keep the top `keep_bits` mantissa bits and zero the rest.

    This truncates rather than rounds, because every narrowing on the register
    paths drops the low bits. Non-finite values pass through unchanged: masking
    a NaN's mantissa can leave the infinity pattern behind (``0x7F800001``
    does, at every width here), and that would be an artefact of the mask, not
    measured behaviour.
    """
    wide = values.to(torch.float32)
    raw = wide.contiguous().view(torch.int32)
    sliced = (raw & ~((1 << (FP32_MANTISSA_BITS - keep_bits)) - 1)).view(torch.float32)
    return torch.where(torch.isfinite(wide), sliced, wide)


def round_mantissa_away(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Round to `keep_bits` mantissa bits, ties away from zero.

    IEEE and torch round ties to even, while some FPUs round them away from
    zero. Random data almost never lands on a tie, but adding two datums that
    are already on the grid can.
    """
    dropped = FP32_MANTISSA_BITS - keep_bits
    wide = values.to(torch.float32)
    raw = wide.contiguous().view(torch.int32)
    rounded = ((raw + (1 << (dropped - 1))) & ~((1 << dropped) - 1)).view(torch.float32)
    # Inf and NaN have no mantissa to round, and the add would corrupt them.
    return torch.where(torch.isfinite(wide), rounded, wide)


def pack_early_round(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Round the way the packer does when it reads a 32-bit Dest.

    It differs from IEEE in three ways, all of them hardware behaviour:

    * ties round away from zero,
    * the flush to zero happens *after* rounding, so a denormal that rounds up
      lands on the smallest normal,
    * a NaN comes out as an infinity of the same sign, because nothing checks
      the mantissa before comparing against the exponent-all-ones pattern.

    Minus zero comes out as plus zero.
    """
    wide = values.to(torch.float32)
    drop = FP32_MANTISSA_BITS - keep_bits
    if drop <= 0:
        return wide
    raw = wide.contiguous().view(torch.int32)
    negative = raw < 0
    mag = raw & 0x7FFFFFFF
    # Inf and NaN are set aside before the add, so int32 is wide enough: a
    # finite magnitude is at most 0x7F7FFFFF and the rounding bit at most
    # 1 << 22.
    non_finite = mag >= 0x7F800000
    rounded = torch.where(non_finite, torch.zeros_like(mag), mag) + (1 << (drop - 1))
    rounded &= ~((1 << drop) - 1)
    magnitude = torch.where(
        non_finite | (rounded >= 0x7F800000),
        torch.full_like(mag, 0x7F800000),  # infinity, and where NaN lands too
        torch.where(rounded < 0x00800000, torch.zeros_like(mag), rounded),
    )
    # A flush loses the sign, so minus zero comes out as plus zero. The sign
    # bit is set by adding INT32_SIGN_BIT, since int32 cannot hold 0x80000000
    # as a positive literal.
    out = torch.where(
        negative & (magnitude != 0), magnitude + INT32_SIGN_BIT, magnitude
    )
    return out.view(torch.float32)


def mantissa_ties(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Where rounding to `keep_bits` can land differently under the two modes.

    That is an exact tie where the kept bit is even. When the kept bit is odd
    both modes round up, so the mode makes no difference, and flagging the
    datum would wrongly mark a good value as unverified.
    """
    dropped = FP32_MANTISSA_BITS - keep_bits
    wide = values.to(torch.float32)
    raw = wide.contiguous().view(torch.int32)
    low = raw & ((1 << dropped) - 1)
    kept_even = ((raw >> dropped) & 1) == 0
    return (low == (1 << (dropped - 1))) & kept_even & torch.isfinite(wide)


def truncate_src_mantissa(values: torch.Tensor) -> torch.Tensor:
    """Keep the top 10 mantissa bits, truncating as the unpacker does."""
    return truncate_mantissa(values, SRC_MANT_BITS)


#: The range each integer format saturates to. It comes from the format's own
#: width, not from the torch dtype holding it: UInt16 and UInt32 are stored in
#: int32 and int64, whose ranges would let negative values through. Signed
#: formats stop at ``min + 1`` because the register is sign-magnitude.
INT_FORMAT_RANGE = {
    DataFormat.Int8: (-127, 127),
    DataFormat.UInt8: (0, 255),
    DataFormat.Int16: (-32767, 32767),
    DataFormat.UInt16: (0, 65535),
    DataFormat.Int32: (-(2**31) + 1, 2**31 - 1),
    DataFormat.UInt32: (0, 2**32 - 1),
}


def saturate_to_integer(
    values: torch.Tensor, dtype: torch.dtype, dest_format: DataFormat
) -> torch.Tensor:
    """Clamp into `dest_format`'s range, then narrow, because the hardware saturates.

    A plain cast would wrap instead, turning 200 into -56 in Int8.
    """
    bounds = INT_FORMAT_RANGE.get(dest_format)
    if bounds is None:
        raise ValueError(
            f"no saturation range for {dest_format}. Add it to "
            f"INT_FORMAT_RANGE; falling back to the holding dtype's range "
            f"would be wrong for any format torch has no dtype for."
        )
    low, high = bounds
    if values.is_floating_point():
        # Use float64, because int32's max is not representable in float32: the
        # bound would round up to 2**31, and casting that is undefined. NaN
        # survives a clamp, so it has to be mapped first.
        values = torch.nan_to_num(
            values.double(), nan=0.0, posinf=float(high), neginf=float(low)
        )
    else:
        # Widen first: clamp works in the tensor's own dtype, which for an
        # Int8 src cannot hold an Int32 Dest's bounds.
        values = values.to(torch.int64)
    return values.clamp(low, high).to(dtype)


#: Per float dtype: the integer type its bits view as, its mantissa width, the
#: mask of its exponent field once shifted down, and its exponent bias.
_FLOAT_LAYOUT = {
    torch.float32: (torch.int32, 23, 0xFF, 127),
    torch.float16: (torch.int16, 10, 0x1F, 15),
    torch.bfloat16: (torch.int16, 7, 0xFF, 127),
}


#: The output FTZ floor per format, copied from the existing golden rather than
#: imported, so changing one does not silently move the other. Float16's entry
#: is its smallest *subnormal*, reproduced as found. Absent formats take 1e-37.
_OUTPUT_FTZ_THRESHOLD = {
    DataFormat.Float32: float(torch.finfo(torch.float32).tiny),
    DataFormat.Float16_b: float(torch.finfo(torch.bfloat16).tiny),
    DataFormat.Float16: 2.0**-24,
}
_DEFAULT_OUTPUT_FTZ_THRESHOLD = 1e-37


def flush_output_subnormals(
    values: torch.Tensor, out_format: DataFormat
) -> torch.Tensor:
    """Zero subnormal-magnitude results, the last thing a run does.

    The block-float codec rounds a zero datum up to the smallest magnitude its
    shared exponent can hold, so a block near the floor comes back holding
    ~5.9e-39 where Dest held 0. No packer flushes that itself, so it lands here
    and covers every output format. Integers have no subnormals. A zero keeps
    its sign.
    """
    if out_format.is_integer():
        return values
    threshold = _OUTPUT_FTZ_THRESHOLD.get(out_format, _DEFAULT_OUTPUT_FTZ_THRESHOLD)
    wide = values.float()
    subnormal = (wide.abs() < threshold) & (wide != 0)
    return torch.where(subnormal, torch.zeros_like(wide), wide).to(values.dtype)


def flush_subnormals(
    values: torch.Tensor, dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """Zero anything below the smallest normal of `dtype`, or of `values` itself.

    Neither the FPU nor the unpacker writes a denormal. A flushed datum is +0,
    but a zero keeps its sign, since -0.0 is not a denormal. Pass `dtype` to
    flush against a narrower format while still holding the wide value.
    """
    layout = _FLOAT_LAYOUT.get(values.dtype)
    against = _FLOAT_LAYOUT.get(dtype or values.dtype)
    if (
        layout is not None
        and against is not None
        and against[3] <= layout[3]
        and values.ndim > 0
        and values.device.type == "cpu"
        and not values.requires_grad
    ):
        # A datum is below the target's smallest normal exactly when its own
        # biased exponent is at most the difference of the two biases. The sign
        # bit of that subtraction, spread across the whole word by the shift, is
        # therefore the keep mask, and it also leaves a flushed datum as +0.
        # A zero, whose magnitude bits are all clear, keeps its sign bit.
        # Done in numpy because at one tile, torch's per-call overhead would
        # dominate these small passes.
        int_type, mantissa_bits, exponent_mask, bias = layout
        raw = values.contiguous().view(int_type).numpy()
        exponent = (raw >> mantissa_bits) & exponent_mask
        keep = ((bias - against[3]) - exponent) >> (raw.itemsize * 8 - 1)
        magnitude = raw & ((1 << (raw.itemsize * 8 - 1)) - 1)
        keep |= -(magnitude == 0).astype(raw.dtype)
        return torch.from_numpy(raw & keep).view(values.dtype)
    threshold = torch.finfo(dtype or values.dtype).smallest_normal
    return torch.where(
        (values.abs() < threshold) & (values != 0),
        torch.zeros_like(values),
        values,
    )


def as_dest_acc(dest_acc: Union[bool, DestAccumulation]) -> bool:
    """Normalise an accumulation setting to a plain bool.

    ``DestAccumulation`` defines no ``__bool__``, so ``DestAccumulation.No`` is
    **truthy** under a plain ``if``.
    """
    if isinstance(dest_acc, DestAccumulation):
        return dest_acc is DestAccumulation.Yes
    return bool(dest_acc)


# Explicit mantissa bits a 16-bit Dest slot keeps.
DEST_MANTISSA_BITS = {
    DataFormat.Float16: SRC_MANT_BITS,
    DataFormat.Float16_b: BF16_MANT_BITS,
    DataFormat.Tf32: SRC_MANT_BITS,
}

# Explicit mantissa bits an L1 float format holds, for the formats whose
# lattice is a plain mantissa width.
L1_MANTISSA_BITS = {
    DataFormat.Float32: FP32_MANTISSA_BITS,
    DataFormat.Tf32: SRC_MANT_BITS,
    DataFormat.Float16: SRC_MANT_BITS,
    DataFormat.Float16_b: BF16_MANT_BITS,
    DataFormat.Fp8_e4m3: 3,
}

#: Lowest exponent each of those formats holds as a normal.
L1_MIN_NORMAL_EXP = {
    DataFormat.Float32: -126,
    DataFormat.Tf32: -126,
    DataFormat.Float16: -14,
    DataFormat.Float16_b: -126,
    DataFormat.Fp8_e4m3: -6,
}

# Datums a block-float format shares one exponent across.
BFP_BLOCK_SIZE = 16

# Magnitude bits a block-float datum stores, the sign bit excluded.
L1_BLOCK_MAGNITUDE_BITS = {
    DataFormat.Bfp8_b: 7,
    DataFormat.Bfp4_b: 3,
    DataFormat.Bfp2_b: 1,
}

SRC_MANTISSA_BITS = {
    DataFormat.Float16: SRC_MANT_BITS,
    DataFormat.Float16_b: BF16_MANT_BITS,
    DataFormat.Tf32: SRC_MANT_BITS,
}


def to_src_storage(
    values: torch.Tensor,
    src_format: DataFormat,
    mantissa_bits: Optional[int] = None,
) -> torch.Tensor:
    """Apply the precision a src-register datum can hold.

    The unpacker loses precision in two ways: the mantissa is truncated, and
    the Float16 family's 5-bit exponent saturates or flushes. Integers pass
    through unchanged. `mantissa_bits` depends on the architecture. See
    `README.md`, "Two src storage families".
    """
    if mantissa_bits is None:
        mantissa_bits = SRC_MANTISSA_BITS.get(src_format, SRC_MANT_BITS)
    if src_format is DataFormat.Float16:
        # 1+5+10 is IEEE fp16 exactly. Truncate first so the cast only has to
        # apply the range clamp. Casting straight to fp16 would round.
        truncated = truncate_mantissa(values, mantissa_bits)
        # Flush before the cast rather than after. The cast rounds to nearest,
        # so values at the top of the subnormal band would round up to the
        # smallest normal and slip past a later flush.
        return flush_subnormals(truncated, torch.float16).to(torch.float16)
    if src_format in (DataFormat.Float16_b, DataFormat.Tf32):
        return truncate_mantissa(values, mantissa_bits)
    if src_format is DataFormat.Float32:
        return values.to(torch.float32)
    return values.to(format_dict[src_format])


#: The shared block-float codec, by magnitude width. This golden and the
#: stimuli the harness writes to the device use the same function, so they
#: agree by construction rather than by review.
_BLOCK_LATTICE_CODECS = {
    7: bfp8b_to_float16b,
    3: bfp4b_to_float16b,
    1: bfp2b_to_float16b,
}


def round_to_block_lattice(values: torch.Tensor, magnitude_bits: int) -> torch.Tensor:
    """Quantize onto a block-float lattice, through the shared codec.

    One shared exponent per 16 datums, each magnitude rounded to 7 bits, then
    truncated to `magnitude_bits`. Bfp4 and Bfp2 go through Bfp8 instead of
    rounding straight to 3 or 1 bits. The two are not equivalent, because a
    datum that rounds up at 7 bits can cross a value it would not otherwise
    have reached.

    **The datum carrying the block's shared exponent is unverified**, but only
    on a 16-bit Dest. For that datum the codec truncates the low mantissa bit
    where the documented rule says to round. See `README.md`, "What this
    package does not model", for the measured rate.
    """
    codec = _BLOCK_LATTICE_CODECS.get(magnitude_bits)
    if codec is None:
        raise ValueError(
            f"no block-float codec for a {magnitude_bits}-bit magnitude; "
            f"the shared codec covers {sorted(_BLOCK_LATTICE_CODECS)}."
        )
    wide = values.to(torch.float32)
    if wide.numel() % BFP_BLOCK_SIZE:
        # Checked here to give a clear message. The codec would otherwise fail
        # inside a reshape.
        raise ValueError(
            f"a block float shares one exponent across {BFP_BLOCK_SIZE} datums, "
            f"so {wide.numel()} datums is not a whole number of blocks."
        )
    return codec(wide).to(torch.float32).reshape(values.shape)


def truncate_to_l1_lattice(
    values: torch.Tensor, l1_format: DataFormat
) -> Optional[torch.Tensor]:
    """Quantize toward zero onto `l1_format`'s lattice, or None if unmodelled.

    For a packer that truncates where the codec would round, leaving the codec
    no rounding to do. Spacing only, so it never clamps, but moving toward zero
    still lands every Fp8_e4m3 datum in (448, 480) on 448. Range is the codec's
    call from 480 up, the first lattice point past the maximum, where it
    overflows to NaN rather than saturating.
    Returns None for the MX family and the block floats, which go through
    :func:`round_to_block_lattice`.
    """
    keep = L1_MANTISSA_BITS.get(l1_format)
    if keep is None:
        return None
    wide = values.to(torch.float32)
    out = truncate_mantissa(wide, keep)
    # Subnormals step by a fixed amount, not a relative one, so truncating a
    # mantissa width would keep more precision than the format holds there.
    min_exp = L1_MIN_NORMAL_EXP.get(l1_format)
    if min_exp is None:
        return out
    subnormal = wide.abs() < 2.0**min_exp
    # torch.where evaluates both branches, so without this early return the
    # five operations below would run over the whole tensor on every pack, even
    # though subnormals are rare.
    if not bool(subnormal.any()):
        return out
    step = 2.0 ** (min_exp - keep)
    floored = torch.sign(wide) * torch.floor(wide.abs() / step) * step
    return torch.where(subnormal, floored, out)


#: The signed integer view of each float width, for its sign bit.
_INT_VIEW = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def cast_keeping_nan_sign(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``values.to(dtype)``, where a NaN keeps its sign.

    torch narrows every NaN to bf16 as ``0xFFFF``, a negative NaN, whatever
    its sign. The hardware moves the sign bit of a NaN like any other bit,
    and signbit reads it.
    """
    out = values.to(dtype)
    if not (values.is_floating_point() and out.is_floating_point()):
        return out
    nan = torch.isnan(out)
    if not bool(nan.any()):
        return out
    view = _INT_VIEW[out.element_size()]
    bits = out.contiguous().view(view)
    magnitude = bits & torch.iinfo(view).max
    signed = magnitude | torch.iinfo(view).min
    fixed = torch.where(torch.signbit(values), signed, magnitude)
    return torch.where(nan, fixed, bits).view(dtype)


def to_dest_storage(
    values: torch.Tensor,
    dest_format: DataFormat,
    ties_away: Optional[bool] = False,
) -> torch.Tensor:
    """Round `values` to what a Dest slot can hold.

    The FPU writes no denormal, so anything below the format's smallest normal
    lands as zero. `ties_away` is per architecture. ``None`` means nobody has
    measured this one, and it falls back to the IEEE ties-to-even torch gives.
    It arrives as ``None`` rather than as a ``bool()``, because the bool would
    lose that distinction before the caller holding it gets to warn. See
    :func:`.units.warn.warn_dest_ties_unmodelled`.
    """
    if not isinstance(values, torch.Tensor):
        values = torch.tensor(values)
    target = format_dict[dest_format]
    if not target.is_floating_point:
        return saturate_to_integer(values, target, dest_format)
    keep = DEST_MANTISSA_BITS.get(dest_format)
    if ties_away and keep is not None:
        # Already on the target grid, so the cast below cannot round again.
        values = round_mantissa_away(values, keep)
    return flush_subnormals(cast_keeping_nan_sign(values, target))


def dest_to_src_storage(
    values: torch.Tensor, dest_format: DataFormat, src_format: DataFormat
) -> torch.Tensor:
    """Re-quantize a Dest datum into a 19-bit src datum.

    The **Dest** format drives the conversion. `src_format` only decides
    whether a wide Dest needs rebiasing. Every case is plain bit-slicing, so
    nothing rounds. See `README.md`, "The feedback path".
    """
    if dest_format is DataFormat.Int16:
        # Passed through unchanged. The hardware moves the datum under the bf16
        # label, but that is only transport, not a conversion. Masking it as a
        # float here would quantize a real integer.
        return values
    if dest_format is DataFormat.Float16_b:
        # 7 explicit mantissa bits survive, and the low 3 arrive as zeros.
        return truncate_mantissa(values, BF16_MANT_BITS)
    if dest_format is DataFormat.Float16:
        return values.to(torch.float16).to(torch.float32)
    if dest_format is DataFormat.Int32:
        # Only 7 magnitude bits plus a sign reach the src register.
        return (
            values.to(torch.float32)
            .clamp(-INT8_MAX_MAGNITUDE, INT8_MAX_MAGNITUDE)
            .trunc()
        )
    if dest_format in (DataFormat.Float32, DataFormat.Tf32):
        if src_format is DataFormat.Float16:
            return to_src_storage(values, DataFormat.Float16)
        return truncate_src_mantissa(values)
    return to_src_storage(values, src_format)
