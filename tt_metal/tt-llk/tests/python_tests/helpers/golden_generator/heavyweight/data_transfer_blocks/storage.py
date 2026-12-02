# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What each register can hold, as pure functions over tensors.

The precision rules on their own, with no idea which block applies them. They
sit here rather than inside a unit because several units need the same rule.

See `README.md`, "Register storage", for what each one models.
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

    Truncation, not rounding. Every narrowing on the register paths drops the
    low bits, so this one primitive is behind all of them.

    Non-finite values pass through untouched. Slicing a NaN's mantissa can
    clear every bit that survives and leave the infinity pattern behind --
    ``0x7F800001`` does, at every width this package uses -- and that is an
    artefact of modelling the narrowing as a mask, not behaviour anything here
    has measured. :func:`round_mantissa_away` guards the same way; only
    :func:`pack_early_round` lets a NaN become an infinity, and there it is
    the hardware's own carry into the exponent field.
    """
    wide = values.to(torch.float32)
    raw = wide.contiguous().view(torch.int32)
    sliced = (raw & ~((1 << (FP32_MANTISSA_BITS - keep_bits)) - 1)).view(torch.float32)
    return torch.where(torch.isfinite(wide), sliced, wide)


def round_mantissa_away(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Round to `keep_bits` mantissa bits, ties away from zero.

    IEEE and torch round ties to even, some FPUs away from zero. Random data
    almost never lands on a tie, but an add of two datums already on the target
    grid does. See `README.md`, "storage.py".
    """
    dropped = FP32_MANTISSA_BITS - keep_bits
    wide = values.to(torch.float32)
    raw = wide.contiguous().view(torch.int32)
    rounded = ((raw + (1 << (dropped - 1))) & ~((1 << dropped) - 1)).view(torch.float32)
    # Inf and NaN have no mantissa to round, and the add would corrupt them.
    return torch.where(torch.isfinite(wide), rounded, wide)


def pack_early_round(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Round the way the packer does when it reads a 32-bit Dest.

    Three things make this different from ordinary rounding, and all three are
    the hardware's documented behaviour rather than IEEE's:

    * ties go **away from zero**, not to even;
    * the flush to zero happens *after* rounding, so a denormal that rounds up
      can land on the smallest normal instead of disappearing;
    * a NaN comes out as an infinity of the same sign, because the rounded
      value is compared against the exponent-all-ones pattern and nothing
      checks whether the mantissa was non-zero first.

    Minus zero comes out as plus zero. A `keep_bits` wide enough to lose
    nothing is left alone.
    """
    wide = values.to(torch.float32)
    drop = FP32_MANTISSA_BITS - keep_bits
    if drop <= 0:
        return wide
    raw = wide.contiguous().view(torch.int32)
    negative = raw < 0
    mag = raw & 0x7FFFFFFF
    # int32 throughout. The add can only overflow on a mantissa already at the
    # top of the range, which is an Inf or a NaN, and those are separated out
    # here rather than after the add: a finite magnitude is at most 0x7F7FFFFF
    # and the rounding bit at most 1 << 22, so the sum stays in range.
    non_finite = mag >= 0x7F800000
    rounded = torch.where(non_finite, torch.zeros_like(mag), mag) + (1 << (drop - 1))
    rounded &= ~((1 << drop) - 1)
    magnitude = torch.where(
        non_finite | (rounded >= 0x7F800000),
        torch.full_like(mag, 0x7F800000),  # infinity, and where NaN lands too
        torch.where(rounded < 0x00800000, torch.zeros_like(mag), rounded),
    )
    # The sign rides along except on a flush, which loses it: minus zero comes
    # out as plus zero. ``+ INT32_SIGN_BIT`` sets the bit, since int32 cannot
    # hold 0x80000000 as a positive literal.
    out = torch.where(
        negative & (magnitude != 0), magnitude + INT32_SIGN_BIT, magnitude
    )
    return out.view(torch.float32)


def mantissa_ties(values: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Where rounding to `keep_bits` can land differently under the two modes.

    An exact tie, and the kept bit even. A tie with the kept bit odd rounds up
    under ties-to-even and under ties-away alike, so the mode is unobservable
    there and flagging it would call a datum unverified that is not.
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


#: What each integer format saturates to, from the format's own width. Not from
#: the dtype holding it: torch has no uint16 or uint32, so UInt16 and UInt32 sit
#: in int32 and int64, whose ranges are far wider than the format can hold and
#: would let a negative through. Signed formats stop at ``min + 1``, since the
#: register is sign-magnitude and the most negative value has no encoding.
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
    """Clamp into `dest_format`'s range, then narrow. The hardware saturates.

    A plain cast would wrap instead, landing 200 at -56 in Int8.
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
        # float64, because int32's max is not representable in float32. That
        # would round the bound up to 2**31 and leave the cast undefined, which
        # is the bug being fixed. NaN survives a clamp, so map it first.
        values = torch.nan_to_num(
            values.double(), nan=0.0, posinf=float(high), neginf=float(low)
        )
    return values.clamp(low, high).to(dtype)


#: Per float dtype: the integer type its bits view as, its mantissa width, the
#: mask of its exponent field once shifted down, and its exponent bias.
_FLOAT_LAYOUT = {
    torch.float32: (torch.int32, 23, 0xFF, 127),
    torch.float16: (torch.int16, 10, 0x1F, 15),
    torch.bfloat16: (torch.int16, 7, 0xFF, 127),
}


def flush_subnormals(
    values: torch.Tensor, dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """Zero anything below the smallest normal of `dtype`, or of `values` itself.

    Neither the FPU nor the unpacker writes a denormal. Pass `dtype` to flush
    against a narrower format while still holding the wide value, needed
    wherever the cast rounds. See `README.md`, "storage.py".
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
        # The smallest normal of the target is 2^(1 - its bias), so a datum is
        # below it exactly when its own biased exponent is at most the
        # difference of the two biases. That is a subtraction on the exponent
        # field, and its sign bit, smeared across the word, is the keep mask:
        # all ones for a datum that stays (NaN and Inf included), zero for one
        # that flushes, which also leaves a flushed datum as +0. In numpy, on
        # the tensor's own memory, since these are a handful of tiny passes
        # and torch's per-call cost is most of them at one tile.
        int_type, mantissa_bits, exponent_mask, bias = layout
        raw = values.contiguous().view(int_type).numpy()
        exponent = (raw >> mantissa_bits) & exponent_mask
        keep = ((bias - against[3]) - exponent) >> (raw.itemsize * 8 - 1)
        return torch.from_numpy(raw & keep).view(values.dtype)
    threshold = torch.finfo(dtype or values.dtype).smallest_normal
    return torch.where(
        values.abs() < threshold,
        torch.zeros_like(values),
        values,
    )


def as_dest_acc(dest_acc: Union[bool, DestAccumulation]) -> bool:
    """Normalise an accumulation setting to a plain bool.

    Use it: ``DestAccumulation`` defines no ``__bool__``, so
    ``DestAccumulation.No`` is **truthy** under a plain ``if``.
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

    Two losses, both the unpacker's: the mantissa truncates, and the Float16
    family's 5-bit exponent saturates or flushes. Integers pass through.

    `mantissa_bits` is per architecture, because Quasar aliases Float16_b onto
    Tf32. See `README.md`, "Two src storage families".
    """
    if mantissa_bits is None:
        mantissa_bits = SRC_MANTISSA_BITS.get(src_format, SRC_MANT_BITS)
    if src_format is DataFormat.Float16:
        # 1+5+10 is IEEE fp16 exactly. Truncate first so the cast only has to
        # apply the range clamp. Casting straight to fp16 would round.
        truncated = truncate_mantissa(values, mantissa_bits)
        # Flush before the cast, not after: the cast rounds to nearest, and the
        # top of the subnormal band would round up to the smallest normal and
        # sail through a later flush.
        return flush_subnormals(truncated, torch.float16).to(torch.float16)
    if src_format in (DataFormat.Float16_b, DataFormat.Tf32):
        return truncate_mantissa(values, mantissa_bits)
    if src_format is DataFormat.Float32:
        return values.to(torch.float32)
    return values.to(format_dict[src_format])


#: The shared block-float codec, by magnitude width. Delegating instead of
#: reimplementing keeps one quantizer in the tree: this golden and the stimuli
#: the harness writes to the device come out of the same function, so they
#: agree by construction rather than by review.
_BLOCK_LATTICE_CODECS = {
    7: bfp8b_to_float16b,
    3: bfp4b_to_float16b,
    1: bfp2b_to_float16b,
}


def round_to_block_lattice(values: torch.Tensor, magnitude_bits: int) -> torch.Tensor:
    """Quantize onto a block-float lattice, through the shared codec.

    One shared exponent per 16 datums, each magnitude rounded to 7 bits, then
    truncated to `magnitude_bits` for the narrower formats. Bfp4 and Bfp2 go
    through Bfp8 rather than rounding straight to 3 or 1 bits, which is not the
    same thing: a datum that rounds up at 7 bits can cross into the next value
    at 3, where rounding directly would not have taken it there.

    The maths lives in :mod:`helpers.bfp_format_utils`, which is also what the
    harness writes the device's stimuli with, so the input side agrees by
    construction. This golden used to carry its own copy; the two disagreed on
    a 16-bit Dest, so there is now one.

    **One bit of the output side is unverified.** The codec drops the bf16
    mantissa's low bit before aligning to the shared exponent, so the datum
    that *carries* that exponent is truncated there, where the rule both
    docstrings cite -- nearest, ties away from zero -- would round it up. No
    other datum in the block is touched, and on a 32-bit Dest nothing is: the
    packer's early conversion to E8M6 has already zeroed the bit. On a 16-bit
    Dest the rate is whatever share of datums sit at the block's largest
    exponent with an odd mantissa -- measured here, 4% of Bfp8_b datums over a
    log-uniform spread, 9% over a normal one and 24% inside a single binade,
    with Bfp4_b under 1.2% and Bfp2_b never. See `README.md`, "What this
    package does not model".
    """
    codec = _BLOCK_LATTICE_CODECS.get(magnitude_bits)
    if codec is None:
        raise ValueError(
            f"no block-float codec for a {magnitude_bits}-bit magnitude; "
            f"the shared codec covers {sorted(_BLOCK_LATTICE_CODECS)}."
        )
    wide = values.to(torch.float32)
    if wide.numel() % BFP_BLOCK_SIZE:
        # Caught here for the message: the codec would fail on a reshape.
        raise ValueError(
            f"a block float shares one exponent across {BFP_BLOCK_SIZE} datums, "
            f"so {wide.numel()} datums is not a whole number of blocks."
        )
    return codec(wide).to(torch.float32).reshape(values.shape)


def truncate_to_l1_lattice(
    values: torch.Tensor, l1_format: DataFormat
) -> Optional[torch.Tensor]:
    """Quantize toward zero onto `l1_format`'s lattice, or None if unmodelled.

    For a packer that truncates where the codec rounds. The codec's own
    conversion afterwards then has nothing left to round.

    Returns None for a format with no lattice here: the MX family, and the
    block floats, which go through :func:`round_to_block_lattice`.
    """
    keep = L1_MANTISSA_BITS.get(l1_format)
    if keep is None:
        return None
    wide = values.to(torch.float32)
    out = truncate_mantissa(wide, keep)
    # Subnormals have a fixed step instead of a relative one, so truncating a
    # mantissa width keeps more precision than the format can hold there.
    min_exp = L1_MIN_NORMAL_EXP.get(l1_format)
    if min_exp is None:
        return out
    subnormal = wide.abs() < 2.0**min_exp
    # torch.where evaluates both branches, so the divide, floor, sign and two
    # multiplies below would run over the whole tensor on every pack for
    # datums that are almost never present.
    if not bool(subnormal.any()):
        return out
    step = 2.0 ** (min_exp - keep)
    floored = torch.sign(wide) * torch.floor(wide.abs() / step) * step
    return torch.where(subnormal, floored, out)


def to_dest_storage(
    values: torch.Tensor, dest_format: DataFormat, ties_away: bool = False
) -> torch.Tensor:
    """Round `values` to what a Dest slot can hold.

    The FPU writes no denormal, so anything below the format's smallest normal
    lands as zero. `ties_away` is per architecture, defaulting to the IEEE
    ties-to-even torch gives.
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
    return flush_subnormals(values.to(target))


def dest_to_src_storage(
    values: torch.Tensor, dest_format: DataFormat, src_format: DataFormat
) -> torch.Tensor:
    """Re-quantize a Dest datum into a 19-bit src datum.

    Driven by the **Dest** format. `src_format` only decides whether a wide
    Dest needs its exponent rebiased. Every case is bit-slicing, so nothing
    rounds. See `README.md`, "The feedback path".
    """
    if dest_format is DataFormat.Int16:
        # Carried unchanged. The hardware borrows the bf16 label to move the
        # datum, but that is transport, not conversion. Masking in the float
        # domain here would quantize a genuine integer.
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
