# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import List, Optional, Tuple, Union

import ml_dtypes
import numpy as np

from .tile_constants import SRCS_SLICE_32B_ELEMENT_COUNT, SRCS_SLICE_ELEMENT_COUNT

# ============================================================================
# Data Format Classes
# ============================================================================


class DataFormatInfo:
    """
    A helper class that encapsulates metadata for a data format.

    Attributes:
        name (str): A human-readable name for the data format.
        byte_size (Fraction): The size in bytes of one unit of the data format.
    """

    def __init__(self, name: str, byte_size: Union[int, float, Fraction]):
        self.name = name
        self.byte_size = (
            byte_size if isinstance(byte_size, Fraction) else Fraction(byte_size)
        )

    def _byte_size_str(self) -> str:
        if self.byte_size.denominator == 1:
            return str(self.byte_size.numerator)
        return str(float(self.byte_size))

    def __str__(self) -> str:
        """Returns the string representation of the data format info."""
        return f"{self.name}/{self._byte_size_str()}B"

    def __repr__(self) -> str:
        """Returns the representation of the data format info."""
        return self.__str__()


class DataFormat(Enum):
    """
    An enumeration of data formats supported by the LLKs.
    Holds format name and byte size, and is extendable.
    """

    Float16 = DataFormatInfo("Float16", 2)
    Float16_b = DataFormatInfo("Float16_b", 2)
    Bfp8 = DataFormatInfo("Bfp8", 1)  # WH/BH specific
    Bfp8_b = DataFormatInfo("Bfp8_b", 1)  # WH/BH specific
    Bfp4_b = DataFormatInfo("Bfp4_b", 1)  # WH/BH specific
    Bfp2_b = DataFormatInfo("Bfp2_b", 1)  # WH/BH specific
    Float32 = DataFormatInfo("Float32", 4)
    Int32 = DataFormatInfo("Int32", 4)
    Tf32 = DataFormatInfo("Tf32", 3)
    UInt32 = DataFormatInfo("UInt32", 4)  # WH/BH specific
    Int16 = DataFormatInfo("Int16", 2)  # QSR specific
    UInt16 = DataFormatInfo("UInt16", 2)  # WH/BH specific
    Int8 = DataFormatInfo("Int8", 1)
    UInt8 = DataFormatInfo("UInt8", 1)
    Int4 = DataFormatInfo("Int4", Fraction(1, 2))  # QSR specific
    UInt4 = DataFormatInfo("UInt4", Fraction(1, 2))  # QSR specific
    MxFp8R = DataFormatInfo("MxFp8R", 1)  # QSR specific
    MxFp8P = DataFormatInfo("MxFp8P", 1)  # QSR specific
    MxFp4 = DataFormatInfo(
        "MxFp4", Fraction(1, 2)
    )  # QSR specific - 4 bits (0.5 bytes) per element
    MxFp4_2x_A = DataFormatInfo(
        "MxFp4_2x_A", Fraction(1, 2)
    )  # QSR specific - 2x-packed FP4 in Src Reg, 5-bit exp (FP16 family) - 10 bits per element in one double-datumed element in src reg.
    MxFp4_2x_B = DataFormatInfo(
        "MxFp4_2x_B", Fraction(1, 2)
    )  # QSR specific - 2x-packed FP4 in Src Reg, 8-bit exp (FP16_b family) - 10 bits per element in one double-datumed element in src reg.
    Int8_2x = DataFormatInfo(
        "Int8_2x", 1
    )  # 4row_arch specific - 2x-packed INT8 in Src Reg (two sign+magnitude int8 per datum). Src-reg-only.
    UInt8_2x = DataFormatInfo(
        "UInt8_2x", 1
    )  # 4row_arch specific - 2x-packed UINT8 in Src Reg. Src-reg-only.
    MxInt8 = DataFormatInfo("MxInt8", 1)  # QSR specific - S1.6, 8 bits per element
    MxInt4 = DataFormatInfo(
        "MxInt4", Fraction(1, 2)
    )  # QSR specific - S1.2, 4 bits (0.5 bytes) per element
    MxInt2 = DataFormatInfo(
        "MxInt2", Fraction(1, 4)
    )  # QSR specific - S1.0, 2 bits (0.25 bytes) per element
    Fp8_e4m3 = DataFormatInfo("Fp8_e4m3", 1)

    @property
    def cpp_enum_value(self) -> str:
        return f"DataFormat::{self.name}"

    @property
    def cpp_underlying_value(self) -> str:
        return f"ckernel::to_underlying(DataFormat::{self.name})"

    @property
    def size(self) -> Fraction:
        """Returns the byte size of the data format."""
        return self.value.byte_size

    def __str__(self) -> str:
        """Returns the string representation of the data format."""
        return self.value.name

    def is_integer(self) -> bool:
        """Checks if the data format is an integer type."""
        return self in {
            DataFormat.Int32,
            DataFormat.UInt32,
            DataFormat.Int16,
            DataFormat.UInt16,
            DataFormat.Int8,
            DataFormat.UInt8,
            DataFormat.Int4,
            DataFormat.UInt4,
        }

    def needs_int8_math_config(self) -> bool:
        """Checks if the format requires int8 math mode in the ALU."""
        return self in {DataFormat.Int8, DataFormat.UInt8, DataFormat.Int32}

    def is_4bit_integer(self) -> bool:
        """Checks if the data format is Int4 or UInt4."""
        return self in {DataFormat.Int4, DataFormat.UInt4}

    def is_32_bit(self) -> bool:
        """Checks if the data format is a 32-bit type."""
        return self in {DataFormat.Float32, DataFormat.Int32, DataFormat.UInt32}

    def is_exponent_A(self) -> bool:
        """Checks if the data format is an exponent A format."""

        return self in {
            DataFormat.Float16,
            DataFormat.Bfp8,
            DataFormat.MxFp4_2x_A,
        }

    def is_exponent_B(self) -> bool:
        """Checks if the data format is an exponent B format."""
        return self in {
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
            DataFormat.Tf32,
            DataFormat.Float32,
            DataFormat.MxFp4_2x_B,
        }

    def num_bytes_per_tile(self, num_datums: int = 1024) -> int:
        """Returns the number of bytes per tile for the data format."""
        num_exponents = 0
        if self in {DataFormat.Bfp8, DataFormat.Bfp8_b}:
            num_exponents = num_datums // 16
        elif self in {DataFormat.Bfp4_b}:
            num_exponents = num_datums // 16
            return (num_datums // 2) + num_exponents
        elif self in {DataFormat.Bfp2_b}:
            num_exponents = num_datums // 16
            return (num_datums // 4) + num_exponents
        elif self.is_mx_format():
            # MX formats: 1 scale (E8M0, 8 bits) per 32 elements
            num_scales = num_datums // MX_FORMAT_BLOCK_SIZE
            # For MxFp4, self.size = 0.5, so convert to int to avoid float in l1_align
            element_bytes = int(self.size * num_datums)
            return l1_align(num_scales) + l1_align(element_bytes)
        # For formats with fractional byte sizes (e.g., hypothetically), ensure int result
        return int(self.size * num_datums) + num_exponents

    def is_float32(self) -> bool:
        """Checks if the data format is a Float32 type."""
        return self == DataFormat.Float32

    def is_mx_format(self) -> bool:
        """Checks if the data format is an MX (Microscaling) format."""
        return self in {
            DataFormat.MxFp8R,
            DataFormat.MxFp8P,
            DataFormat.MxFp4,
            DataFormat.MxInt8,
            DataFormat.MxInt4,
            DataFormat.MxInt2,
        }

    def is_2x_format(self) -> bool:
        return self in {
            DataFormat.MxFp4_2x_A,
            DataFormat.MxFp4_2x_B,
            DataFormat.Int8_2x,
            DataFormat.UInt8_2x,
        }

    def is_mx_int_format(self) -> bool:
        """Checks if the data format is an MX integer format."""
        return self in {
            DataFormat.MxInt8,
            DataFormat.MxInt4,
            DataFormat.MxInt2,
        }

    def is_mx_fp_format(self) -> bool:
        """Checks if the data format is an MX floating-point format."""
        return self in {
            DataFormat.MxFp8R,
            DataFormat.MxFp8P,
            DataFormat.MxFp4,
        }

    def is_block_float(self) -> bool:
        """Checks if the data format is a block float format."""
        return self in {
            DataFormat.Bfp8,
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
        }

    def supports_l1_accumulation(self) -> bool:
        """Checks if the data format supports L1 accumulation"""
        return self in {
            DataFormat.Float32,
            DataFormat.Int32,
            DataFormat.Float16,
            DataFormat.Float16_b,
        }


FOUR_BIT_INTEGER_RANGE = {
    DataFormat.Int4: (-7, 7),
    DataFormat.UInt4: (0, 15),
}

# ============================================================================
# MX (Microscaling) Format Value Maps
# ============================================================================

# Map of MX formats to their block sizes (all use 32-element blocks per OCP spec)
# This is a size of a basic block with one scale factor in MX formats.
# Bare in mind that MX formats can have multiple contiguous scales with corresponding values after.
MX_FORMAT_BLOCK_SIZE = 32

#: E8M0 block-scale encoding, shared by every MX format: an 8-bit exponent with
#: bias 127 and two reserved codes, 0xFF for a NaN block and 0xFE for a block
#: that saturated to infinity.
#:
#: Use these names only for MX block scales. 127 is also the fp32 exponent bias
#: and the BFP shared-exponent bias, and -127/128 also appear as a destination
#: register's exponent floor and ceiling -- four different quantities that
#: happen to share a number, which is why substituting the literal blindly is
#: wrong.
E8M0_BIAS = 127
E8M0_NAN_CODE = 0xFF
E8M0_INF_CODE = 0xFE


#: Unbiased exponent limits of the 8-bit-exponent register (TF32 / Float16_b)
#: that the unpacker lands MX data in. That register has no subnormals, so a
#: decoded value saturates to +/-Inf at or above the ceiling and flushes to
#: +/-0 at or below the floor.
#:
#: The floor shares its magnitude with :data:`E8M0_BIAS` and is a different
#: quantity: this is the register's smallest representable exponent, not a
#: block scale's bias.
REG_EXP_SATURATE_AT = 128
REG_EXP_FLUSH_AT = -127


def e8m0_scale_factors(scales_e8m0_array):
    """E8M0 scale codes decoded to float32 multipliers, NaN where the code is 0xFF.

    0xFF is the reserved NaN scale rather than an exponent, so it decodes to NaN
    and that NaN propagates into whatever the caller does with the block.
    Unpacking takes NaN-ness from the scale and applies it to all 32 datums,
    overriding whatever the elements decoded to -- so a block scaled 0xFF reads
    back entirely NaN even where every element decoded to zero.

    **Only an all-NaN block gets 0xFF**, because the packer sets it from
    ``np.all(np.isnan(block))``. What a *partial* NaN block keeps therefore
    depends on whether the element format can hold one, and the two answers
    differ:

    * MXFP8 keeps it in the element encoding (0x7E for E5M2, 0x7F for E4M3), so
      a lone NaN survives as a lone NaN.
    * MXFP4 and MxInt have nowhere to put it -- fp4 has no NaN nibble and MxInt
      no NaN at all -- so the packer's NaN-to-zero coercion loses it outright
      and it reads back as 0.0, not NaN.

    That loss is the format's, not the model's: the RTL excludes NaN from the
    max-exponent tree the same way (``special_exp_flush``). It does mean NaN is
    recorded at block granularity only, all-or-nothing, for those formats.

    A harmless code is substituted before exponentiating because ``exp2(128)``
    overflows float32. Computing it and masking afterwards gives the same
    numbers but raises a spurious overflow warning, which then has to be
    suppressed at every call site.

    Args:
        scales_e8m0_array: (num_blocks,) array of E8M0 scale codes, 0..255

    Returns:
        (num_blocks,) float32 array of multipliers, NaN at the 0xFF entries
    """
    nan_scales = scales_e8m0_array == E8M0_NAN_CODE
    safe_scales = np.where(nan_scales, E8M0_BIAS, scales_e8m0_array).astype(np.float32)
    return np.where(nan_scales, np.nan, np.exp2(safe_scales - E8M0_BIAS))


# Map of MX formats to their maximum normal values
# Per OCP MX Specification:
# - E5M2 (MxFp8R): Max normal = ± 2^15 × 1.75 = ± 57,344
# - E4M3 (MxFp8P): Max normal = ± 2^8 × 1.75 = ± 448
# - E2M1 (MxFp4):  Max normal = ± 2^2 × 1.5 = ± 6.0
MX_FORMAT_MAX_NORMAL = {
    DataFormat.MxFp8R: float(
        ml_dtypes.finfo(ml_dtypes.float8_e5m2).max
    ),  # 57344.0 from dtype
    DataFormat.MxFp8P: float(
        ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).max
    ),  # 448.0 from dtype,
    DataFormat.MxFp4: float(
        ml_dtypes.finfo(ml_dtypes.float4_e2m1fn).max
    ),  # 6.0 from dtype,
}

# Map of MX formats to their minimum normal values
# Per OCP MX Specification:
# - E5M2 (MxFp8R): Min normal = ± 2^-14
# - E4M3 (MxFp8P): Min normal = ± 2^-6
# - E2M1 (MxFp4):  Min normal = ± 2^0 × 1.0 = ± 1.0
MX_FORMAT_MIN_NORMAL = {
    DataFormat.MxFp8R: float(ml_dtypes.finfo(ml_dtypes.float8_e5m2).smallest_normal),
    DataFormat.MxFp8P: float(ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).smallest_normal),
    DataFormat.MxFp4: float(
        ml_dtypes.finfo(ml_dtypes.float4_e2m1fn).smallest_normal
    ),  # 1.0 from dtype
}

# Map of MX formats to their maximum subnormal values
# Per OCP MX Specification:
# - E5M2 (MxFp8R): Max subnormal = ± 2^-14 × 0.75
# - E4M3 (MxFp8P): Max subnormal = ± 2^-6 × 0.875
# - E2M1 (MxFp4):  Max subnormal = ± 2^0 × 0.5 = ± 0.5
MX_FORMAT_MAX_SUBNORMAL = {
    DataFormat.MxFp8R: float(ml_dtypes.finfo(ml_dtypes.float8_e5m2).smallest_normal)
    * 0.75,
    DataFormat.MxFp8P: float(ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).smallest_normal)
    * 0.875,
    DataFormat.MxFp4: float(ml_dtypes.finfo(ml_dtypes.float4_e2m1fn).smallest_normal)
    * 0.5,
}

# Map of MX formats to their minimum subnormal values
# Per OCP MX Specification:
# - E5M2 (MxFp8R): Min subnormal = ± 2^-16
# - E4M3 (MxFp8P): Min subnormal = ± 2^-9
# - E2M1 (MxFp4):  Min subnormal = ± 2^0 × 0.5 = ± 0.5 (same as max)
MX_FORMAT_MIN_SUBNORMAL = {
    DataFormat.MxFp8R: float(ml_dtypes.finfo(ml_dtypes.float8_e5m2).smallest_subnormal),
    DataFormat.MxFp8P: float(
        ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).smallest_subnormal
    ),
    DataFormat.MxFp4: float(
        ml_dtypes.finfo(ml_dtypes.float4_e2m1fn).smallest_subnormal
    ),
}

# Map of MX formats to safe minimum magnitudes for stimulus generation.
MX_FORMAT_MIN_MAGNITUDE = {
    DataFormat.MxFp8R: 2.44e-4,
    DataFormat.MxFp8P: 0.0625,
    DataFormat.MxFp4: 1.0,
}

# Max representable element magnitude for MxInt formats (signed 2's-complement
# with implicit power-of-2 scale per OCP spec; no normal/subnormal split).
# MxInt8 (S1.6, scale 2^-6): symmetric ±127/64; MxInt4 (S1.2, scale 2^-2):
# symmetric ±7/4; MxInt2 (S1.0, scale 2^0): symmetric ±1 (only -1/0/+1
# representable; the -2 encoding 0b10 is left unused for symmetry).
# (ws-tensix metadata says 15/8 for MxInt4, but its decode formula at
# storage.py:419-434 actually yields 7/4 = raw_7 × 2^-2.)
MX_INT_MAX = {
    DataFormat.MxInt8: 127.0 / 64.0,
    DataFormat.MxInt4: 7.0 / 4.0,
    DataFormat.MxInt2: 1.0,
}

# ============================================================================
# MX SrcS Slice L1 Layout
# ============================================================================
# Each SrcS slice is 8×16 = 128 elements.  In L1 a slice is stored as
# [scales padded to 16 B][elements padded to 16 B].


def l1_align(size: int) -> int:
    """Align *size* to the next 16B boundary."""
    l1_alignment = 16
    return (size + l1_alignment - 1) // l1_alignment * l1_alignment


# Per SrcS slice (8×16 = 128 elements, each 8-bit in L1):
#   scales:   128 / 32 = 4 bytes   → padded to 16 B
#   elements: 128 × 1 = 128 bytes  → already 16 B-aligned
#   total: 16 + 128 = 144 bytes per slice
MXFP8_SLICE_SCALE_BYTES = SRCS_SLICE_ELEMENT_COUNT // MX_FORMAT_BLOCK_SIZE  # 4
MXFP8_SLICE_ELEMENT_BYTES = SRCS_SLICE_ELEMENT_COUNT  # 128
MXFP8_SRCS_SLICE_PACKED_BYTE_LEN = l1_align(MXFP8_SLICE_SCALE_BYTES) + l1_align(
    MXFP8_SLICE_ELEMENT_BYTES
)

# 32-bit SrcS mode (dest_acc): 4x16 = 64 elements per slice
#   scales:   64 / 32 = 2 bytes   -> padded to 16 B
#   elements: 64 x 1  = 64 bytes  -> already 16 B-aligned
#   total: 16 + 64 = 80 bytes per slice
MXFP8_SLICE_32B_SCALE_BYTES = SRCS_SLICE_32B_ELEMENT_COUNT // MX_FORMAT_BLOCK_SIZE  # 2
MXFP8_SLICE_32B_ELEMENT_BYTES = SRCS_SLICE_32B_ELEMENT_COUNT  # 64
MXFP8_SRCS_SLICE_32B_PACKED_BYTE_LEN = l1_align(MXFP8_SLICE_32B_SCALE_BYTES) + l1_align(
    MXFP8_SLICE_32B_ELEMENT_BYTES
)  # 80

# ============================================================================
# MX (Microscaling) Format Utilities
# ============================================================================


def encode_e8m0_scale(max_abs_value, element_max_normal):
    """
    Encode a scale factor as E8M0 (8-bit exponent, no mantissa, bias=127).

    Per OCP MX spec Section 2.B (Gorodecky et al., 5 Nov 2024):
    e = ⌈log₂(amax/destmax)⌉ (round up to ensure no overflow)
    E8M0 = clamp(e, -127, 127) + bias

    This "round up" approach ensures post-scaling values do not exceed
    representable FP8 range, minimizing quantization error.

    Args:
        max_abs_value: Maximum absolute value in the block
        element_max_normal: Maximum normal value for element format (e.g., 448 for E4M3, 57344 for E5M2)

    Returns:
        E8M0 encoded scale (0-255), where 255 = NaN
    """
    # Handle special cases
    if max_abs_value == 0 or np.isnan(max_abs_value):
        return 127  # Scale = 2^0 = 1 (neutral scale)
    if np.isinf(max_abs_value):
        return 254  # Max representable scale

    # Calculate exponent: ceil(log2(max_value / element_max)) per OCP spec
    scale_ratio = max_abs_value / element_max_normal
    exponent = math.ceil(math.log2(scale_ratio))

    # Clamp to E8M0 range and add bias
    return int(max(-127, min(127, exponent)) + 127)


def decode_e8m0_scale(e8m0_value):
    """
    Decode E8M0 scale factor to float.

    Args:
        e8m0_value: E8M0 encoded scale (0-255)

    Returns:
        Scale factor as float (2**exponent), or NaN if e8m0_value = 255
    """
    if e8m0_value == 255:
        return float("nan")  # NaN encoding per OCP spec

    exponent = int(e8m0_value) - 127  # Remove bias
    return 2.0**exponent


@dataclass
class FormatConfig:
    """
    A data class that holds configuration details for formats passed to LLKs

    Attributes:
    unpack_A_src (DataFormat): The source format for source register A in the Unpacker, which is the format of our data in L1.
    unpack_A_dst (DataFormat): The destination format for source register A in the Unpacker, which is the format of our data in the source register.
    unpack_B_src (Optional[DataFormat]): The source format for source register B in the Unpacker, which is the format of our data in L1. Optional; defaults to `unpack_A_src` if `same_src_format=True`.
    unpack_B_dst (Optional[DataFormat]): The destination format for source register B in the Unpacker, which is the format of our data in the source register. Optional; defaults to `unpack_A_dst` if `same_src_format=True`.
    unpack_S_src (DataFormat): The source format for source register S in the Unpacker (L1). Defaults to `unpack_A_src` when omitted.
    unpack_S_dst (DataFormat): The destination format for source register S in the Unpacker (register). Defaults to `unpack_A_dst` when omitted.
    pack_src (DataFormat): The source format for the Packer.
    pack_dst (DataFormat): The destination format for the Packer.
    pack_S_src (DataFormat): The source format for the S path in the Packer. Defaults to `pack_src` when omitted.
    pack_S_dst (DataFormat): The destination format for the S path in the Packer. Defaults to `pack_dst` when omitted.
    math (DataFormat): The format used for _llk_math_ functions.
    sfpu_src (DataFormat): The format SFPU reads from the destination register.
    sfpu_dst (DataFormat): The format SFPU writes to the destination register.

    Optional Parameters:
    same_src_format (bool): If `True`, the formats for source registers A and B will be the same for unpack operations.
    If `False`, source registers A and B have different formats formats must be specified. Defaults to `True`.

    unpack_B_src (Optional[DataFormat]): The source format for source register B in the Unpacker which is the format of our data in L1, used only if `same_src_format=False` i.e when source registers don't share the same formats we distinguish source register A and B formats.
    unpack_B_dst (Optional[DataFormat]): The destination format for source register B in the Unpacker, which is the format of our data in src register used only if `same_src_format=False` i.e when source registers don't share the same formats we distinguish source register A and B formats.
    unpack_S_src (Optional[DataFormat]): Optional override for `unpack_S_src`; otherwise defaults to `unpack_A_src`.
    unpack_S_dst (Optional[DataFormat]): Optional override for `unpack_S_dst`; otherwise defaults to `unpack_A_dst`.
    pack_S_src (Optional[DataFormat]): Optional override for `pack_S_src`; otherwise defaults to `pack_src`.
    pack_S_dst (Optional[DataFormat]): Optional override for `pack_S_dst`; otherwise defaults to `pack_dst`.

    Example:
    >>> formats = FormatConfig(
    >>>     unpack_A_src=DataFormat.Float32,
    >>>     unpack_A_dst=DataFormat.Float16,
    >>>     pack_src=DataFormat.Float16,
    >>>     pack_dst=DataFormat.Float32,
    >>>     math=DataFormat.Float32    # same_src_format defaults to True, thus our source registers have same formats and we don't need to define formats for source register B
    >>> )
    >>> print(formats.unpack_A_src)
    DataFormat.Float32
    >>> print(formats.unpack_B_src)
    DataFormat.Float32                 # B formats match A if same_src_format=True
    """

    unpack_A_src: DataFormat
    unpack_A_dst: DataFormat
    unpack_B_src: Optional[DataFormat]
    unpack_B_dst: Optional[DataFormat]
    unpack_S_src: DataFormat
    unpack_S_dst: DataFormat
    pack_src: DataFormat
    pack_dst: DataFormat
    pack_S_src: DataFormat
    pack_S_dst: DataFormat
    math: DataFormat
    sfpu_src: DataFormat
    sfpu_dst: DataFormat

    def __init__(
        self,
        unpack_A_src: DataFormat,
        unpack_A_dst: DataFormat,
        pack_src: DataFormat,
        pack_dst: DataFormat,
        math: DataFormat,
        sfpu_src: Optional[
            DataFormat
        ] = None,  # Format loaded by SFPU; defaults to math.
        sfpu_dst: Optional[
            DataFormat
        ] = None,  # Format stored by SFPU; defaults to sfpu_src for non-converting operations.
        same_src_format: bool = True,  # If True, A and B share unpack formats; omit unpack_B_src / unpack_B_dst (they are set from A).
        # Optional unpack_S_* and pack_S_* default to the A and main pack paths when omitted (mirrors common "S same as A" usage).
        unpack_B_src: Optional[DataFormat] = None,
        unpack_B_dst: Optional[DataFormat] = None,
        unpack_S_src: Optional[DataFormat] = None,
        unpack_S_dst: Optional[DataFormat] = None,
        pack_S_src: Optional[DataFormat] = None,
        pack_S_dst: Optional[DataFormat] = None,
    ):

        self.unpack_A_src = unpack_A_src
        self.unpack_A_dst = unpack_A_dst
        self.pack_src = pack_src
        self.pack_dst = pack_dst
        self.math = math
        self.sfpu_src = sfpu_src if sfpu_src is not None else math
        self.sfpu_dst = sfpu_dst if sfpu_dst is not None else self.sfpu_src
        if same_src_format:
            self.unpack_B_src = unpack_A_src
            self.unpack_B_dst = unpack_A_dst
        else:
            if unpack_B_src is None or unpack_B_dst is None:
                raise ValueError(
                    "When same_src_format is False, both unpack_B_src and unpack_B_dst must be provided."
                )
            self.unpack_B_src = unpack_B_src
            self.unpack_B_dst = unpack_B_dst
        self.unpack_S_src = (
            unpack_S_src if unpack_S_src is not None else self.unpack_A_src
        )
        if unpack_S_dst is not None:
            self.unpack_S_dst = unpack_S_dst
        elif self.unpack_A_dst == DataFormat.MxFp4_2x_A:
            self.unpack_S_dst = DataFormat.Float16
        elif self.unpack_A_dst == DataFormat.MxFp4_2x_B:
            self.unpack_S_dst = DataFormat.Float16_b
        elif self.unpack_A_dst == DataFormat.Int8_2x:
            self.unpack_S_dst = DataFormat.Int8
        elif self.unpack_A_dst == DataFormat.UInt8_2x:
            self.unpack_S_dst = DataFormat.UInt8
        else:
            self.unpack_S_dst = self.unpack_A_dst
        self.pack_S_src = pack_S_src if pack_S_src is not None else self.pack_src
        self.pack_S_dst = pack_S_dst if pack_S_dst is not None else self.pack_dst

        # MxFp4_2x_A/B and Int8_2x/UInt8_2x are 2x-packed Src Register formats. They have no L1
        # or pack representation, only unpack_A_dst / unpack_B_dst and the matching math format may use them.
        for field_name, value in (
            ("unpack_A_src", self.unpack_A_src),
            ("unpack_B_src", self.unpack_B_src),
            ("unpack_S_src", self.unpack_S_src),
            ("unpack_S_dst", self.unpack_S_dst),
            ("sfpu_src", self.sfpu_src),
            ("sfpu_dst", self.sfpu_dst),
            ("pack_src", self.pack_src),
            ("pack_dst", self.pack_dst),
            ("pack_S_src", self.pack_S_src),
            ("pack_S_dst", self.pack_S_dst),
        ):
            if value.is_2x_format():
                raise ValueError(
                    f"{value.name} is a 2x-packed SrcA/SrcB-only format and cannot be used "
                    f"as {field_name}. It is only valid for unpack_A_dst / unpack_B_dst / math. "
                    f"For L1 input use DataFormat.MxFp4."
                )
        if self.math.is_2x_format() and (
            self.math != self.unpack_A_dst or self.math != self.unpack_B_dst
        ):
            raise ValueError(
                f"math={self.math.name} is a 2x register format but unpack_A_dst is "
                f"{self.unpack_A_dst.name} and unpack_B_dst is {self.unpack_B_dst.name}: "
                "the ALU SrcA/SrcB formats must be the formats the unpackers wrote."
            )

        for field_name, value in (
            ("unpack_A_dst", self.unpack_A_dst),
            ("unpack_B_dst", self.unpack_B_dst),
            ("unpack_S_dst", self.unpack_S_dst),
            ("math", self.math),
            ("sfpu_src", self.sfpu_src),
            ("sfpu_dst", self.sfpu_dst),
            ("pack_src", self.pack_src),
            ("pack_dst", self.pack_dst),
            ("pack_S_src", self.pack_S_src),
            ("pack_S_dst", self.pack_S_dst),
        ):
            if value is not None and value.is_4bit_integer():
                raise ValueError(
                    f"{value.name} is an L1 input-only format and cannot be used as {field_name}."
                )

    @property
    def output_format(self) -> DataFormat:
        return self.pack_dst

    @property
    def input_format(self) -> DataFormat:
        return self.unpack_A_src

    @property
    def input_format_B(self) -> DataFormat:
        return self.unpack_B_src


FORMATS_CONFIG_STRUCT_RUNTIME = [
    """
struct FormatConfig
{
    std::uint32_t unpack_A_src = 0;
    std::uint32_t unpack_B_src = 0;
    std::uint32_t unpack_S_src = 0;
    std::uint32_t unpack_A_dst = 0;
    std::uint32_t unpack_B_dst = 0;
    std::uint32_t unpack_S_dst = 0;
    std::uint32_t math = 0;
    std::uint32_t sfpu_src = 0;
    std::uint32_t sfpu_dst = 0;
    std::uint32_t pack_src = 0;
    std::uint32_t pack_dst = 0;
    std::uint32_t pack_S_src = 0;
    std::uint32_t pack_S_dst = 0;
};
"""
]

FORMATS_CONFIG_STRUCT_COMPILETIME = [
    "// Formats struct",
    "struct FormatConfig",
    "{",
    "    const std::uint32_t unpack_A_src;",
    "    const std::uint32_t unpack_B_src;",
    "    const std::uint32_t unpack_S_src;",
    "    const std::uint32_t unpack_A_dst;",
    "    const std::uint32_t unpack_B_dst;",
    "    const std::uint32_t unpack_S_dst;",
    "    const std::uint32_t math;",
    "    const std::uint32_t sfpu_src;",
    "    const std::uint32_t sfpu_dst;",
    "    const std::uint32_t pack_src;",
    "    const std::uint32_t pack_dst;",
    "    const std::uint32_t pack_S_src;",
    "    const std::uint32_t pack_S_dst;",
    "",
    "    constexpr FormatConfig(",
    "        std::uint32_t unpack_A_src_,",
    "        std::uint32_t unpack_B_src_,",
    "        std::uint32_t unpack_S_src_,",
    "        std::uint32_t unpack_A_dst_,",
    "        std::uint32_t unpack_B_dst_,",
    "        std::uint32_t unpack_S_dst_,",
    "        std::uint32_t math_,",
    "        std::uint32_t sfpu_src_,",
    "        std::uint32_t sfpu_dst_,",
    "        std::uint32_t pack_src_,",
    "        std::uint32_t pack_dst_,",
    "        std::uint32_t pack_S_src_,",
    "        std::uint32_t pack_S_dst_) :",
    "        unpack_A_src(unpack_A_src_),",
    "        unpack_B_src(unpack_B_src_),",
    "        unpack_S_src(unpack_S_src_),",
    "        unpack_A_dst(unpack_A_dst_),",
    "        unpack_B_dst(unpack_B_dst_),",
    "        unpack_S_dst(unpack_S_dst_),",
    "        math(math_),",
    "        sfpu_src(sfpu_src_),",
    "        sfpu_dst(sfpu_dst_),",
    "        pack_src(pack_src_),",
    "        pack_dst(pack_dst_),",
    "        pack_S_src(pack_S_src_),",
    "        pack_S_dst(pack_S_dst_)",
    "    {",
    "    }",
    "};",
    "",
]

WORMHOLE_DATA_FORMAT_ENUM_VALUES = {
    DataFormat.Float32: 0,
    DataFormat.Float16: 1,
    DataFormat.Bfp8: 2,
    DataFormat.Tf32: 4,
    DataFormat.Float16_b: 5,
    DataFormat.Bfp8_b: 6,
    DataFormat.Bfp4_b: 7,
    DataFormat.Bfp2_b: 15,
    DataFormat.Int32: 8,
    DataFormat.UInt16: 9,
    DataFormat.Int8: 14,
    DataFormat.UInt32: 24,
    DataFormat.UInt8: 30,
}

BLACKHOLE_DATA_FORMAT_ENUM_VALUES = {
    DataFormat.Float32: 0,
    DataFormat.Float16: 1,
    DataFormat.Bfp8: 2,
    DataFormat.Tf32: 4,
    DataFormat.Float16_b: 5,
    DataFormat.Bfp8_b: 6,
    DataFormat.Bfp4_b: 7,
    DataFormat.Bfp2_b: 15,
    DataFormat.Int32: 8,
    DataFormat.UInt16: 9,
    DataFormat.Int8: 14,
    DataFormat.UInt32: 24,
    DataFormat.Fp8_e4m3: 26,
    DataFormat.UInt8: 30,
}

QUASAR_DATA_FORMAT_ENUM_VALUES = {
    DataFormat.Float32: 0,
    DataFormat.Tf32: 4,
    DataFormat.Float16: 1,
    DataFormat.Float16_b: 5,
    DataFormat.MxFp8R: 18,
    DataFormat.MxFp8P: 20,
    DataFormat.MxFp4: 22,
    DataFormat.MxInt8: 2,
    DataFormat.MxInt4: 3,
    DataFormat.MxInt2: 11,
    DataFormat.MxFp4_2x_A: 27,
    DataFormat.MxFp4_2x_B: 24,
    DataFormat.Int8_2x: 26,
    DataFormat.UInt8_2x: 28,
    DataFormat.Int32: 8,
    DataFormat.Int8: 14,
    DataFormat.UInt8: 17,
    DataFormat.UInt16: 130,
    DataFormat.Int16: 9,
    DataFormat.Int4: 23,
    DataFormat.UInt4: 25,
}


@dataclass
class InputOutputFormat:
    """
    A data class that holds configuration details for formats passed to LLKs.
    This class is used to hold input and output DataFormat that the client wants to test.
    They are used for format inference model to infer the rest of the formats for the LLk pipeline, instead of the user.

    If input_B is not specified, it defaults to the same as input (input_A).

    register_format_hint: optional opt-in for SrcA/SrcB-only register formats (e.g. MxFp4_2x_A / MxFp4_2x_B).
    When set, the inferred unpack_A_dst / unpack_B_dst become the hint instead of the default
    (e.g. for MxFp4 input, defaults to Float16_b). Only valid when input == MxFp4 today.
    """

    input: DataFormat
    output: DataFormat
    input_B: Optional[DataFormat] = None
    register_format_hint: Optional[DataFormat] = None

    def __init__(
        self,
        input_format: DataFormat,
        output_format: DataFormat,
        input_format_B: Optional[DataFormat] = None,
        register_format_hint: Optional[DataFormat] = None,
    ):
        self.input = input_format
        self.output = output_format
        self.input_B = input_format_B if input_format_B is not None else input_format
        self.register_format_hint = register_format_hint

    @property
    def output_format(self) -> DataFormat:
        return self.output

    @property
    def input_format(self) -> DataFormat:
        return self.input

    @property
    def input_format_B(self) -> DataFormat:
        return self.input_B

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self):
        if self.register_format_hint is not None:
            return f"InputOutputFormat[L1_Input:{self.input},A(reg_hint):{self.register_format_hint},B(reg_hint):{self.register_format_hint},out:{self.output}]"
        return f"InputOutputFormat[A:{self.input},B:{self.input_B},out:{self.output}]"


def create_formats_for_testing(formats: List[Tuple[DataFormat]]) -> List[FormatConfig]:
    """
    A function that creates a list of FormatConfig objects from a list of DataFormat objects that client wants to test.
    This function is useful for creating a list of FormatConfig objects for testing multiple formats combinations
    and cases which the user has specifically defined and wants to particularly test instead of a full format flush.

    Args:
    formats (List[Tuple[DataFormat]]): A list of tuples of DataFormat objects for which FormatConfig objects need to be created.

    Returns:
    List[FormatConfig]: A list of FormatConfig objects created from the list of DataFormat objects passed as input.

    Example:
    >>> formats = [(DataFormat.Float16, DataFormat.Float32, DataFormat.Float16, DataFormat.Float32, DataFormat.Float32)]
    >>> format_configs = create_formats_for_testing(formats)
    >>> print(format_configs[0].unpack_A_src)
    DataFormat.Float16
    >>> print(format_configs[0].unpack_B_src)
    DataFormat.Float16
    """
    format_configs = []
    for format_tuple in formats:
        if len(format_tuple) == 5:
            format_configs.append(
                FormatConfig(
                    unpack_A_src=format_tuple[0],
                    unpack_A_dst=format_tuple[1],
                    pack_src=format_tuple[2],
                    pack_dst=format_tuple[3],
                    math=format_tuple[4],
                )
            )
        else:
            format_configs.append(
                FormatConfig(
                    unpack_A_src=format_tuple[0],
                    unpack_A_dst=format_tuple[1],
                    unpack_B_src=format_tuple[2],
                    unpack_B_dst=format_tuple[3],
                    pack_src=format_tuple[4],
                    pack_dst=format_tuple[5],
                    math=format_tuple[6],
                    same_src_format=False,
                )
            )
    return format_configs


def is_dest_acc_needed(format: InputOutputFormat) -> bool:
    """
    This function is called when a format configuration for input and output is called without dest accumulation.
    If the input-output combination is an outlier that is not supported when dest accumulation is on
    then the data format inference model will turn dest accumulation off for this combination to work.

    We must notify the user that this has happened and change the test output to reflect this.
    """
    return (
        format.input_format
        in [
            DataFormat.Bfp8_b,
            DataFormat.Bfp4_b,
            DataFormat.Bfp2_b,
            DataFormat.Float16_b,
        ]
        and format.output_format == DataFormat.Float16
    )
