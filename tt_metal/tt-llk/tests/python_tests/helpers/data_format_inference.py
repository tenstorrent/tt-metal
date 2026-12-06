# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Data format inference for LLK pipeline stages.

This module provides functionality to automatically infer data formats across
the unpacking, math, and packing stages of compute pipelines, handling
architecture-specific differences between Wormhole and Blackhole.
"""

from enum import Enum
from typing import List, Optional, Union

from .chip_architecture import ChipArchitecture, get_chip_architecture
from .format_config import DataFormat, FormatConfig
from .llk_params import DestAccumulation, Tilize

VALID_QUASAR_SRC_REG_FORMATS = [
    DataFormat.Float16_b,
    DataFormat.Float16,
    DataFormat.Tf32,
    DataFormat.Int8,
    DataFormat.UInt8,
    DataFormat.Int16,
    DataFormat.MxFp4_2x_A,
    DataFormat.MxFp4_2x_B,
    DataFormat.Int8_2x,
    DataFormat.UInt8_2x,
]

VALID_QUASAR_SRCS_REG_FORMATS = [
    DataFormat.Float16_b,
    DataFormat.Float16,
    DataFormat.Float32,
    DataFormat.Tf32,
    DataFormat.Int32,
    DataFormat.Int8,
    DataFormat.UInt8,
    DataFormat.Int16,
]

VALID_QUASAR_DEST_REG_FORMATS = [
    DataFormat.Float16_b,
    DataFormat.Float16,
    DataFormat.Float32,
    DataFormat.Int32,
    DataFormat.Int8,
    DataFormat.UInt8,
    DataFormat.Int16,
]


def validate_quasar_data_formats(
    unpack_out_A: DataFormat,
    unpack_out_B: DataFormat,
    pack_in: DataFormat,
    unpacking_to_dest: bool,
    unpack_out_S: Optional[DataFormat] = None,
    unpacking_to_srcs: bool = False,
):
    """
    Checks if the given unpack_out and pack_in formats are supported as source or destination register formats on the Quasar architecture.

    Args:
        unpack_out_A: The unpack_out_A data format, also the source register A format, or destination register format if unpacking to dest
        unpack_out_B: The unpack_out_B data format, also the source register B format
        pack_in: The pack_in data format, also the destination register format
        unpacking_to_dest: Flag indicating if unpacking targets the destination register
        unpack_out_S: The unpack_out_S data format, also the SrcS register format
        unpacking_to_srcs: Flag indicating if unpacking targets SrcS; SrcA/SrcB are then unused and not checked

    Returns:
        None if the formats are valid; raises a ValueError otherwise
    """
    if unpacking_to_srcs:
        if unpack_out_S not in VALID_QUASAR_SRCS_REG_FORMATS:
            raise ValueError(
                f"Unpack_out_S format {unpack_out_S.name} is not a supported SrcS register format"
            )
        return

    if unpacking_to_dest:
        if unpack_out_A not in VALID_QUASAR_DEST_REG_FORMATS:
            raise ValueError(
                f"Unpack_out_A format {unpack_out_A.name} is not a supported Dest register format"
            )
    else:
        if unpack_out_A not in VALID_QUASAR_SRC_REG_FORMATS:
            raise ValueError(
                f"Unpack_out_A format {unpack_out_A.name} is not a supported SrcA register format "
                "(32-bit formats only reach Dest or SrcS, pass unpack_to_dest or unpack_to_srcs)"
            )
        if unpack_out_B not in VALID_QUASAR_SRC_REG_FORMATS:
            raise ValueError(
                f"Unpack_out_B format {unpack_out_B.name} is not a supported SrcB register format "
                "(32-bit formats only reach Dest or SrcS, pass unpack_to_dest or unpack_to_srcs)"
            )
        if pack_in not in VALID_QUASAR_DEST_REG_FORMATS:
            raise ValueError(
                f"Pack_in format {pack_in.name} is not a supported Dest register format"
            )


def _check_register_format(data_format: DataFormat, valid_formats: list, role: str):
    if data_format not in valid_formats:
        raise ValueError(f"Inferred {role} format {data_format.name} is not supported")


def is_format_combination_outlier(
    input_format: DataFormat,
    output_format: DataFormat,
    is_fp32_dest_acc_en: DestAccumulation,
) -> bool:
    """
    Checks if the given input/output format combination is an outlier case
    that is unsupported by hardware and requires a workaround.

    This outlier case occurs when converting an 8-bit exponent format datum
    directly to Float16 without using an intermediate Float32 representation
    in the dest register.

    To handle this hardware limitation, the destination register stores 32-bit datums,
    and the packer input format is converted to Float32.

    Args:
        input_format: The input data format in L1
        output_format: The output data format in L1
        is_fp32_dest_acc_en: Flag indicating if 32-bit destination accumulation is enabled (dest_acc)

    Returns:
        True if the format combination is an unsupported hardware outlier; False otherwise
    """
    return (
        input_format.is_exponent_B()
        and not input_format.is_float32()
        and output_format == DataFormat.Float16
        and is_fp32_dest_acc_en == DestAccumulation.No
    )


def effective_dest_acc(
    input_format: DataFormat,
    output_format: DataFormat,
    dest_acc: DestAccumulation,
    arch: Optional[ChipArchitecture] = None,
) -> DestAccumulation:
    """The Dest width a kernel built for this variant actually runs with.

    ``TestConfig`` promotes ``dest_acc`` to ``Yes`` for an outlier combination (an
    exponent-B input packed to Float16, see :func:`is_format_combination_outlier`) on
    every architecture but Quasar, and does so silently. Everything that reasons about
    the kernel that ran -- the Dest capacity in block sizing, the distinct modes of a
    perf sweep, the cells an exhaustive sweep can key a measurement on -- has to apply
    the same rule, and used to spell it out again each time. *arch* defaults to the
    chip this session targets; a host check of another architecture's table passes
    its own. It is looked up only for an outlier, so sizing an ordinary combination
    stays a host-only call.
    """
    if not is_format_combination_outlier(input_format, output_format, dest_acc):
        return dest_acc
    if arch is None:
        arch = get_chip_architecture()
    return DestAccumulation.Yes if arch != ChipArchitecture.QUASAR else dest_acc


def _two_state_flag(value: Union[bool, Enum, None], param: str, enum_name: str) -> bool:
    """Normalise a two-state Enum-or-bool test flag to a plain bool.

    DestAccumulation and ApproximationMode wrap True and False, so ``bool(member)`` is True
    for *both* — ``.No`` included, which silently selects the True branch. Read ``.value``
    for an enum, take a bool as-is, reject anything else.

    *enum_name* is checked too, because both enums' ``.Yes`` wraps True and duck-typing on
    ``.value`` would accept the wrong one.
    """
    flag = getattr(value, "value", value)
    if not isinstance(flag, bool):
        raise TypeError(
            f"{param} must be a bool or a {enum_name} member, got "
            f"{value!r} ({type(value).__name__})"
        )
    if isinstance(value, Enum) and type(value).__name__ != enum_name:
        raise TypeError(
            f"{param} must be a bool or a {enum_name} member, got the "
            f"{type(value).__name__} member {value!r} -- both wrap a bool, so this would "
            f"otherwise select a branch silently"
        )
    return flag


def _dest_acc_flag(dest_acc: Union[bool, Enum]) -> bool:
    """Normalise a 32-bit-destination flag to a plain bool.

    DestAccumulation is an Enum whose two members wrap True and False, so ``bool(member)``
    is True for *both* of them -- ``DestAccumulation.No`` included, which would evaluate
    every triple as the 32-bit-dest case and silently flip specials on and off for whole
    rows of the matrix.

    Read ``.value`` when handed the enum, take a bool as-is, and reject anything else
    rather than guessing.
    """
    return _two_state_flag(dest_acc, "dest_acc", "DestAccumulation")


def unpacks_to_dest(
    input_format: DataFormat,
    dest_acc: Union[bool, DestAccumulation],
    tilize: Tilize = Tilize.No,
) -> bool:
    """Does *input_format* unpack straight into Dest instead of through SrcA? A 32-bit
    input at dest_acc=Yes, except a tilized Float32 input."""
    if tilize == Tilize.Yes and input_format == DataFormat.Float32:
        return False
    return input_format.is_32_bit() and _dest_acc_flag(dest_acc)


def dest_acc_for(data_format: DataFormat) -> DestAccumulation:
    """The Dest width *data_format* needs: ``Yes`` for a 32-bit format, so its datums
    are not truncated to 16 bits in Dest, otherwise ``No``."""
    return DestAccumulation.Yes if data_format.is_32_bit() else DestAccumulation.No


# The L1 input formats each 2x register format can be unpacked from. Int4 widens to Int8 in
# the unpacker, so it can feed Int8_2x as well.
_2X_L1_FORMATS = {
    DataFormat.MxFp4_2x_A: (DataFormat.MxFp4,),
    DataFormat.MxFp4_2x_B: (DataFormat.MxFp4,),
    DataFormat.Int8_2x: (DataFormat.Int8, DataFormat.Int4),
    DataFormat.UInt8_2x: (DataFormat.UInt8,),
}

_SRCS_PASSTHROUGH_FORMATS = [
    DataFormat.Int32,
    DataFormat.Int16,
    DataFormat.Int8,
    DataFormat.UInt8,
]


def infer_unpack_out(
    input_format: DataFormat,
    output_format: DataFormat,
    is_fp32_dest_acc_en: DestAccumulation,
    unpacking_to_dest: bool = False,
    unpacking_to_srcs: bool = False,
    register_format_hint: Optional[DataFormat] = None,
) -> DataFormat:
    """
    Returns the output format for the unpacker (data format config for registers)
    based on the input format in L1 and whether unpacking targets the source or destination register.

    Note:
        For Quasar, the unpacker can perform data conversions, but for now only conversions performed by the packer are tested.
        For Quasar, the conditions determining which format Float32 truncates to are designed to minimize exponent mixing, but are not a hardware limitation.

    Args:
        input_format: The data format currently stored in L1 cache
        output_format: The final desired output format
        is_fp32_dest_acc_en: Whether FP32 accumulation is enabled
        unpacking_to_dest: Indicates whether unpacking targets the destination register
        register_format_hint: Optional 2x register format that the input is unpacked into instead of its default source register format.

    Returns:
        The inferred output data format for unpacking to registers
    """
    if register_format_hint is not None:
        if input_format not in _2X_L1_FORMATS.get(register_format_hint, ()):
            raise ValueError(
                f"register_format_hint={register_format_hint.name} is not compatible with input_format={input_format.name}."
            )
        return register_format_hint

    # Int4/UInt4 are L1-only; the unpacker widens them to Int8/UInt8.
    if input_format == DataFormat.Int4:
        return DataFormat.Int8
    if input_format == DataFormat.UInt4:
        return DataFormat.UInt8

    # MX formats can only exist in L1, not in registers. Hardware unpacks MX to bfloat16 for math.
    # it can also unpack into float16 and TF32 but bfloat16 is the default for MX inputs and default in metal in general.
    if input_format.is_mx_format():
        return DataFormat.Float16_b

    # Sub-byte BFP formats can only exist in L1. For UNPACR configuration,
    # BFP2/BFP4/BFP8 inputs keep matching InDataFormat/OutDataFormat values;
    # the unpacker internally normalizes the datum into the BF16 source-register
    # representation before math consumes it.
    if input_format in [
        DataFormat.Bfp4_b,
        DataFormat.Bfp2_b,
        DataFormat.Bfp4,
        DataFormat.Bfp2,
    ]:
        return input_format

    if (
        input_format == DataFormat.Float32
        and not unpacking_to_dest
        and not unpacking_to_srcs
    ):
        # When input format in L1 is Float32 + unpacking to src registers (instead of directly to dest register)
        # Source registers can store 19-bit values, so we truncate Float32 to Tf32 if we know dest will be 32-bit format
        # which preserves the 8-bit exponent and as much mantissa precision as fits. If our dst register is 16-bit we directly truncate to 16-bit format
        if is_fp32_dest_acc_en == DestAccumulation.Yes:
            return DataFormat.Tf32
        elif output_format.is_exponent_B():  # includes Float32
            return DataFormat.Float16_b  # If output Float32 or Float16_b
        return DataFormat.Float16  # Tilize to Float16

    if unpacking_to_srcs and is_fp32_dest_acc_en == DestAccumulation.Yes:
        # Unpack-to-SrcS cannot convert fp16 to TF32 (Tensix Formats conversion table).
        if input_format in (DataFormat.Float16, DataFormat.Float16_b):
            return input_format
        if input_format in _SRCS_PASSTHROUGH_FORMATS:
            return input_format
        return DataFormat.Float32

    # For all other cases, we can keep the format the same in L1 and src register or dest register
    return input_format


def infer_pack_in(
    input_format: DataFormat,  # Parameter not used but kept for future use.
    output_format: DataFormat,
    unpack_out: DataFormat,
    is_fp32_dest_acc_en: DestAccumulation,
    unpacking_to_dest: bool = False,
    chip_arch: Optional[ChipArchitecture] = None,
    unpacking_to_srcs: bool = False,
    pack_src_from_output: bool = False,
) -> DataFormat:
    """
    Infers the packer input format based on input/output formats and architecture.

    Args:
        input_format: Input data format in L1 (unpacker input)
        output_format: Final output data format after packing
        unpack_out: The unpacker output format
        is_fp32_dest_acc_en: Flag indicating if FP32 accumulation is enabled
        unpacking_to_dest: Whether unpacking targets the destination register
        chip_arch: The chip architecture (Wormhole or Blackhole). If None, will be detected automatically.
        pack_src_from_output: Blackhole only: take the packer input of a block float input from a 16-bit DEST from the output format family, as production does.

    Returns:
        The inferred packer input format
    """
    if chip_arch is None:
        chip_arch = get_chip_architecture()

    is_wormhole = chip_arch == ChipArchitecture.WORMHOLE
    is_quasar = chip_arch == ChipArchitecture.QUASAR
    # The production packer input is a Blackhole change; the other architectures keep their measured configurations.
    pack_src_from_output = (
        pack_src_from_output and chip_arch == ChipArchitecture.BLACKHOLE
    )

    # Packer operates on register data, so use unpack_out (what's in registers) not input_format (what's in L1).
    # For MX formats, unpack_out is already Float16_b (handled in infer_unpack_out).

    if is_quasar:
        if unpacking_to_srcs:
            # PACK1 reads SrcS; dest_acc does not widen pack_in.
            return unpack_out

        if output_format.is_32_bit() and is_fp32_dest_acc_en == DestAccumulation.No:
            # When the dest register is in 32-bit mode, input_fmt=Fp16/16_b -> output_fmt=Fp32 is valid
            # because pack_in=pack_out=Fp32, which is a supported packer conversion.
            # When dest register is in 16-bit mode, input_fmt=Fp16/16_b -> output_fmt=Fp32 is not valid
            # because pack_in=Fp16/16_b and pack_out=Fp32, which is not a supported packer conversion.
            # Similarly, input_fmt=Int8/UInt8 -> output_fmt=Int32 is not valid when the dest register is in 16-bit mode.
            raise ValueError(
                f"Quasar packer does not support {input_format.name} to {output_format.name} conversion when the dest register is in 16-bit mode"
            )

        if unpack_out.is_integer():
            if (
                unpack_out == DataFormat.Int16
                and is_fp32_dest_acc_en == DestAccumulation.Yes
                and not unpacking_to_dest
            ):
                # Int16 cannot reach a 32-bit Dest through FPU datacopy. Typecast
                # remains valid because it uses the direct Unpack-to-Dest path,
                # where SFPU overwrites the narrow representation with Int32.
                raise ValueError(
                    "Quasar does not support Int16 to 32-bit Dest through the FPU path"
                )
            # When the dest register is in 32-bit mode, the packer input format is 32-bit
            return (
                DataFormat.Int32
                if is_fp32_dest_acc_en == DestAccumulation.Yes
                else unpack_out
            )
        else:
            # When the dest register is in 32-bit mode, the packer input format is 32-bit
            return (
                DataFormat.Float32
                if is_fp32_dest_acc_en == DestAccumulation.Yes
                else unpack_out
            )

    # Wormhole + FP32 dest reg datums + Float16 output: keep Float32 for packer input for conversion to desired output format
    if (
        is_wormhole
        and is_fp32_dest_acc_en == DestAccumulation.Yes
        and output_format == DataFormat.Float16
    ):
        # On wormhole architecture, datums stored as Float32 in dest register,
        # gasket cannot convert Float32 ->Float16_A, so the packer must do the conversion,
        # we leave float32 datums in dest register allowing the packer to handle the conversion successfully.
        return DataFormat.Float32

    # Float32 in L1, unpacking to src regs: choose directly if packer can convert
    if unpack_out == DataFormat.Float32 and not unpacking_to_dest:
        if (
            is_fp32_dest_acc_en == DestAccumulation.Yes
            or output_format.is_exponent_B()
            and not output_format.is_float32()
        ):
            # If float32 dest reg datums and the output format has an 8-bit exponent,
            # the packer input format can directly be the output format since packer can convert Float32 to another 8-bit exponent format
            return output_format
        # Otherwise use the unpacker output (Tf32 or 16-bit) as packer input
        return unpack_out

    # Bfp8 (5 bit exponent) operands sit in a 16-bit DEST as Float16: a Float16_b output needs Float16 as the packer input, since the packer converts Float16 to
    # Float16_b but not a block float input format (a Bfp8 packer input reads the 16-bit datums as Bfp8 and returns garbage)
    if (
        unpack_out == DataFormat.Bfp8
        and output_format == DataFormat.Float16_b
        and is_fp32_dest_acc_en == DestAccumulation.No
    ):
        return DataFormat.Float16

    # Float16_A in L1 to Bfp8_B without float32 datums in dest reg requires Bfp8_A as packer input for conversion to desired output format
    if (
        unpack_out == DataFormat.Float16
        and output_format == DataFormat.Bfp8_b
        and is_fp32_dest_acc_en == DestAccumulation.No
    ):
        return DataFormat.Bfp8

    # 8-bit exponent -> Float16 without float32 datums in dest reg requires Float32 on Wormhole
    elif is_format_combination_outlier(unpack_out, output_format, is_fp32_dest_acc_en):
        # Handling a hardware limitation: cannot convert 8-bit exponent datums to Float16 without storing them as intermediate Float32 in dest register.
        # For wormhole architecture, gasket cannot perform this conversion and packer takes input Float32 (from dest register) converting to Float16_A.
        # For blackhole architecture, gasket able to convert Float32 to Float16_A before packing (reduces work on packer).
        return DataFormat.Float32 if is_wormhole else output_format

    # Sub-byte BFP formats cannot be used as pack_src (packer in_data_format).
    # The packer reads 16-bit (or 32-bit with dest_acc) data from dest and converts to BFP for L1.
    if output_format in [DataFormat.Bfp4, DataFormat.Bfp2]:
        # production (data_format.cpp) packs block float output from a 32-bit DEST through Bfp8 (A exponent family) unless bfp8_pack_precise is set
        if pack_src_from_output and is_fp32_dest_acc_en == DestAccumulation.Yes:
            return DataFormat.Bfp8
        return (
            DataFormat.Float32
            if is_fp32_dest_acc_en == DestAccumulation.Yes
            else DataFormat.Float16
        )

    if output_format in [DataFormat.Bfp4_b, DataFormat.Bfp2_b]:
        # production (data_format.cpp) packs block float output from a 32-bit DEST through Bfp8_b unless bfp8_pack_precise is set
        if pack_src_from_output and is_fp32_dest_acc_en == DestAccumulation.Yes:
            return DataFormat.Bfp8_b
        return (
            DataFormat.Float32
            if is_fp32_dest_acc_en == DestAccumulation.Yes
            else DataFormat.Float16_b
        )

    # Block float 8-bit exponent input from a 16-bit DEST to a 16-bit or Float32 output: production takes the packer input from the output format
    # family (the DEST format), not from the block float unpack format, which would make the packer convert 8 bit datums in two phases.
    if (
        pack_src_from_output
        and is_fp32_dest_acc_en == DestAccumulation.No
        and not unpacking_to_dest
        and unpack_out in (DataFormat.Bfp8_b, DataFormat.Bfp4_b)
        and (
            output_format == DataFormat.Float16_b or output_format == DataFormat.Float32
        )
    ):
        return DataFormat.Float16_b
    # The same for A-exponent block float to a Float16 or Float32 output: production packs from Float16 (its conditional DEST format).
    if (
        pack_src_from_output
        and is_fp32_dest_acc_en == DestAccumulation.No
        and not unpacking_to_dest
        and unpack_out in (DataFormat.Bfp8, DataFormat.Bfp4, DataFormat.Bfp2)
        and (output_format == DataFormat.Float16 or output_format == DataFormat.Float32)
    ):
        return DataFormat.Float16

    # Default:
    # With float32 dest reg datums, packer gasket can do any conversion thus packer input can be the desired output format
    # Otherwise, packer input stays equal to the dest register format (unpack_out) and packer performs conversion instead of the packer gasket
    return output_format if is_fp32_dest_acc_en == DestAccumulation.Yes else unpack_out


def infer_downstream_unpack_out(unpack_out: DataFormat) -> DataFormat:
    # Keep BFP2/BFP4 only in the UNPACR config fields; downstream test
    # inference historically models the unpacked payload as BFP8_b.
    if unpack_out in [DataFormat.Bfp4_b, DataFormat.Bfp2_b]:
        return DataFormat.Bfp8_b
    if unpack_out in [DataFormat.Bfp4, DataFormat.Bfp2]:
        return DataFormat.Bfp8

    # Map a 2x-packed SrcA/SrcB-only register format back to its paired non-2x family member,
    # used to derive a math/pack format (those fields cannot hold the 2x format itself).
    if unpack_out == DataFormat.MxFp4_2x_A:
        return DataFormat.Float16
    if unpack_out == DataFormat.MxFp4_2x_B:
        return DataFormat.Float16_b
    if unpack_out == DataFormat.Int8_2x:
        return DataFormat.Int8
    if unpack_out == DataFormat.UInt8_2x:
        return DataFormat.UInt8
    return unpack_out


def infer_math_format(a: DataFormat, b: DataFormat = None) -> DataFormat:
    # Design rationale:
    # - Both inputs must belong to the same exponent "family" (e.g. exponent-B vs. non-exponent-B),
    #   and integer inputs must be the same format. Mixing is not supported and is rejected below.
    # - Once formats pass those checks, the math pipeline can operate in either format; any
    #   required conversions from L1 to the math format and back are already handled by unpack/pack.
    # - Therefore, choosing `a` as the math format is always correct when the compatibility checks
    #   pass, and keeps the behavior deterministic and simple compared to the previous heuristic.

    if b is None:
        return a

    if (a.is_exponent_B() and not b.is_exponent_B()) or (
        not a.is_exponent_B() and b.is_exponent_B()
    ):
        raise ValueError(
            f"Incompatible formats {a.name} and {b.name} with different exponent bit widths were provided."
        )

    if (a.is_integer() or b.is_integer()) and a != b:
        raise ValueError(
            f"Incompatible integer formats {a.name} and {b.name}: SrcA and SrcB must use the same integer format."
        )

    return a


def infer_data_formats(
    input_format: DataFormat,
    output_format: DataFormat,
    is_fp32_dest_acc_en: DestAccumulation,
    unpacking_to_dest: bool = False,
    chip_arch: Optional[ChipArchitecture] = None,
    input_format_B: DataFormat = None,
    unpacking_to_srcs: bool = False,
    register_format_hint: Optional[DataFormat] = None,
    pack_src_from_output: bool = False,
) -> FormatConfig:
    """
    Infers all data formats needed for unpacking, math, and packing stages in a pipeline.

    Args:
        input_format: Input data format in L1 (unpacker input). For multiple inputs, this is the format for src_A and input_format_B is used for src_B.
        output_format: Final output data format after packing
        is_fp32_dest_acc_en: Flag indicating if FP32 accumulation is enabled
        unpacking_to_dest: Whether unpacking targets the destination register (default: False)
        chip_arch: The chip architecture (Wormhole or Blackhole). If None, will be detected automatically.
        input_format_B: Optional input data format for src_B if different from src_A, used for testing specific scenarios with different A and B formats.
        unpacking_to_srcs: Whether unpacking also targets SrcS (default: False). When True, the SrcS unpack-out is inferred via a separate path.
        register_format_hint: Optional 2x register format that the input is unpacked into instead of its default source register format.

    Returns:
        FormatConfig struct containing all inferred formats. The same_src_format field
        will be True when src_A and src_B use the same input format (i.e., when
        input_format_B is not provided or equals input_format), and False otherwise.
    """

    if chip_arch is None:
        chip_arch = get_chip_architecture()

    if output_format.is_4bit_integer():
        raise ValueError(
            f"{output_format.name} is an L1 input-only format; the packer cannot output it"
        )

    # On Quasar the math and SFPU data formats can differ. Quasar has only one 16-bit integer HW
    # encoding, Int16 -- the unpacker, the SrcA/SrcB/dest register files, and the packer all lack a
    # UInt16 encoding, so UInt16 is pass-through as Int16 across the whole unpack/math/pack datapath.
    # The unsigned-16 semantics exist only as an SFPU access mode (sfpmem::UINT16), so we carry the
    # real UInt16 intent in sfpu_src to still test SFPU support for it.
    sfpu_src_override = None
    if chip_arch == ChipArchitecture.QUASAR:
        if input_format == DataFormat.UInt16:
            input_format = DataFormat.Int16
            sfpu_src_override = DataFormat.UInt16
        if input_format_B == DataFormat.UInt16:
            input_format_B = DataFormat.Int16
            sfpu_src_override = DataFormat.UInt16
        if output_format == DataFormat.UInt16:
            output_format = DataFormat.Int16
            sfpu_src_override = DataFormat.UInt16

    # Determine the intermediate formats
    unpack_out_A = infer_unpack_out(
        input_format,
        output_format,
        is_fp32_dest_acc_en,
        unpacking_to_dest,
        register_format_hint=register_format_hint,
    )

    # Infer unpack_out_B based on input_format_B separately.
    unpack_out_B = (
        unpack_out_A
        if input_format_B is None
        else infer_unpack_out(
            input_format_B,
            output_format,
            is_fp32_dest_acc_en,
            unpacking_to_dest,
            register_format_hint=register_format_hint,
        )
    )

    # Infer unpack_out_S using separate logic for SrcS.
    # SrcS does not support 2x packing, so the hint is intentionally not forwarded here.
    unpack_out_S = infer_unpack_out(
        input_format,
        output_format,
        is_fp32_dest_acc_en,
        unpacking_to_dest,
        unpacking_to_srcs,
    )

    downstream_unpack_out_A = infer_downstream_unpack_out(unpack_out_A)
    downstream_unpack_out_B = infer_downstream_unpack_out(unpack_out_B)
    downstream_unpack_out_S = infer_downstream_unpack_out(unpack_out_S)

    # The format family the dest register, SFPU and packer work in (typically matches unpack_out if both regs have same format)
    dest_family = infer_math_format(downstream_unpack_out_A, downstream_unpack_out_B)

    # FP8 is a compressed L1 format; hardware unpacks it to Float16 (float16_a) in
    # source registers. The ALU and packer must see Float16, not Lf8/Fp8_e4m3.
    if dest_family == DataFormat.Fp8_e4m3:
        dest_family = DataFormat.Float16

    # The ALU SrcA/SrcB format: a 2x register format stays 2x, everything else uses the dest family
    math = unpack_out_A if unpack_out_A.is_2x_format() else dest_family

    # SFPU source format: same as the dest family unless the SFPU operates in a format with no Tensix HW
    # encoding (UInt16 on Quasar), in which case the unpack/math/pack datapath was defaulted to Int16
    # above and only sfpu_src retains the UInt16 intent (via the sfpmem::UINT16 SFPU access mode).
    sfpu_src = sfpu_src_override if sfpu_src_override is not None else dest_family

    pack_in = infer_pack_in(
        input_format,
        output_format,
        dest_family,
        is_fp32_dest_acc_en,
        unpacking_to_dest,
        chip_arch,
        pack_src_from_output=pack_src_from_output,
    )  # input to the packing stage, determines what gasket can convert from dest register
    # potentially different from unpack_out and pack_out depending on FP32 accumulation

    # FP8 output: gasket must produce Float16 for packer's Pac_LF8_4b_exp encode path.
    # When the dest family is a B-format (Float16_b), use Float16_b so the packer can distinguish
    # A-format vs B-format pipelines and enable 10-bit mantissa rounding accordingly.
    if output_format == DataFormat.Fp8_e4m3:
        pack_in = (
            DataFormat.Float16_b if dest_family.is_exponent_B() else DataFormat.Float16
        )

    # Input to the SrcS packer (PACK1)
    pack_in_S = infer_pack_in(
        input_format,
        output_format,
        downstream_unpack_out_S,
        is_fp32_dest_acc_en,
        unpacking_to_dest,
        chip_arch,
        unpacking_to_srcs,
    )

    # We fall back to using input_format for src_B if input_format_B is not provided, ensuring same_src_format is True in this case.
    if input_format_B is None:
        input_format_B = input_format

    same_src_format = input_format == input_format_B

    # Check if unpack_out (src or dest reg) and pack_in (dest reg) formats are valid for Quasar
    if chip_arch == ChipArchitecture.QUASAR:
        validate_quasar_data_formats(
            unpack_out_A,
            unpack_out_B,
            pack_in,
            unpacking_to_dest,
            unpack_out_S,
            unpacking_to_srcs,
        )

    return FormatConfig(
        unpack_A_src=input_format,
        unpack_A_dst=unpack_out_A,
        pack_src=pack_in,
        pack_dst=output_format,
        math=math,
        sfpu_src=sfpu_src,
        same_src_format=same_src_format,
        unpack_B_src=input_format_B,
        unpack_B_dst=unpack_out_B,
        unpack_S_src=input_format,
        unpack_S_dst=unpack_out_S,
        pack_S_src=pack_in_S,
        pack_S_dst=output_format,
    )


def build_data_formats(
    num_iterations: int,
    intermediate_config: FormatConfig,
    final_config: FormatConfig,
) -> List[FormatConfig]:
    """
    Helper function to build a list of FormatConfig objects.

    This function generates a list of FormatConfig, simulating
    multiple pipeline iterations where all but the last use intermediate_config,
    and the last uses final_config.

    Args:
        num_iterations: Number of L1-to-L1 pipeline iterations (list size)
        intermediate_config: Configuration for all iterations except the last
        final_config: Configuration for the final iteration

    Returns:
        List of FormatConfig for each iteration
    """

    return (
        [intermediate_config] * (num_iterations - 1) + [final_config]
        if num_iterations > 0
        else []
    )


def data_formats(
    input_format: DataFormat,
    output_format: DataFormat,
    is_fp32_dest_acc_en: DestAccumulation,
    num_iterations: int,
    unpacking_to_dest: bool = False,
    chip_arch: Optional[ChipArchitecture] = None,
    disable_format_inference: bool = False,
    input_format_B: DataFormat = None,
    unpacking_to_srcs: bool = False,
    register_format_hint: Optional[DataFormat] = None,
    pack_src_from_output: bool = False,
) -> List[FormatConfig]:
    """
    Entry point for computing a list of FormatConfig objects.

    Each FormatConfig object contains all the data formats necessary to execute
    a specific L1-to-L1 compute run across all 3 cores: unpack, math, and pack.

    Args:
        input_format: The input data format for all pipeline runs. For multiple inputs, this is the format for src_A and input_format_B is used for src_B.
        output_format: The output data format for the final pipeline run
        is_fp32_dest_acc_en: Whether FP32 accumulation is enabled
        num_iterations: The number of pipeline runs (iterations), determines list length
        unpacking_to_dest: Whether unpacking targets the destination register (default: False)
        chip_arch: The chip architecture (Wormhole or Blackhole). If None, will be detected automatically.
        disable_format_inference: When True, disables automatic data format inference and conversions, ensuring input formats are the same in dest.
                                  Used for testing specific math kernels with explicit format requirements. Incompatible with `register_format_hint`
                                  (which is an inference-time directive); passing both raises ValueError.
        input_format_B: Optional input data format for src_B if different from src_A, used for testing specific scenarios with different A and B formats.
        unpacking_to_srcs: Whether the unpacker target is SrcS (default: False)
        register_format_hint: Optional 2x register format that the input is unpacked into instead of its default source register format.
    Returns:
        A list of FormatConfig objects of length num_iterations
    """

    if disable_format_inference:
        if register_format_hint is not None:
            raise ValueError(
                f"register_format_hint={register_format_hint.name} cannot be used with "
                "disable_format_inference=True. The hint is honored by the inference path; "
                "disabling inference would silently ignore it. Either drop the hint, or "
                "set disable_format_inference=False so inference picks up the hint."
            )

        # MX formats can't exist in registers, so "keep formats the same in dest"
        # is meaningless for them. Delegate to the inference path, which produces
        # the only valid config (unpack_dst=Float16_b, math=Float16_b, etc.).
        if input_format.is_mx_format() or (
            input_format_B is not None and input_format_B.is_mx_format()
        ):
            unpack_dst = DataFormat.Float16_b
            math_format = DataFormat.Float16_b
            # When dest_acc is enabled (FP32 destination), pack_src should be Float32 to match hardware behavior
            # This affects ReLU threshold encoding - FP32 dest requires threshold in different position
            pack_src_format = (
                DataFormat.Float32
                if is_fp32_dest_acc_en == DestAccumulation.Yes
                else DataFormat.Float16_b
            )
        elif input_format == DataFormat.Fp8_e4m3:
            unpack_dst = DataFormat.Fp8_e4m3
            math_format = DataFormat.Float16
            pack_src_format = DataFormat.Float16
        else:
            unpack_dst = input_format
            math_format = input_format
            pack_src_format = input_format
            # Widening reductions (e.g. UInt16 reduce-sum) keep a narrow input but accumulate into a
            # wider 32-bit value in a 32-bit dest. The kernel masks the garbage high bits on load (driven
            # by the narrow math format) yet stores the full 32-bit result, so the packer must read the
            # whole dest word: set pack_src to the 32-bit output format while leaving unpack/math narrow.
            if (
                is_fp32_dest_acc_en == DestAccumulation.Yes
                and not input_format.is_32_bit()
                and output_format.is_32_bit()
            ):
                pack_src_format = output_format

        # Even with inference disabled, UInt16 must ride the Int16 data path on Quasar: there is no
        # UInt16 HW encoding in the unpacker, the register files/dest, or the packer, so the whole
        # datapath defaults to Int16 and only sfpu_src keeps the UInt16 intent. See infer_data_formats.
        sfpu_src_format = math_format
        resolved_arch = chip_arch if chip_arch is not None else get_chip_architecture()
        if (
            resolved_arch == ChipArchitecture.QUASAR
            and input_format == DataFormat.UInt16
        ):
            unpack_dst = DataFormat.Int16
            math_format = DataFormat.Int16
            pack_src_format = DataFormat.Int16
            sfpu_src_format = DataFormat.UInt16
            input_format = DataFormat.Int16
            output_format = (
                DataFormat.Int16
                if output_format == DataFormat.UInt16
                else output_format
            )
            if input_format_B == DataFormat.UInt16:
                input_format_B = DataFormat.Int16

        same_src_format = (input_format_B is None) or (input_format_B == input_format)
        unpack_B_src_val = (
            input_format_B if input_format_B is not None else input_format
        )

        if input_format_B is not None and input_format_B == DataFormat.Fp8_e4m3:
            unpack_B_dst_val = DataFormat.Fp8_e4m3
        elif input_format_B is not None:
            unpack_B_dst_val = input_format_B
        else:
            unpack_B_dst_val = unpack_dst

        return [
            FormatConfig(
                unpack_A_src=input_format,
                unpack_A_dst=unpack_dst,
                pack_src=pack_src_format,
                pack_dst=output_format,
                math=math_format,
                sfpu_src=sfpu_src_format,
                same_src_format=same_src_format,
                unpack_B_src=unpack_B_src_val,
                unpack_B_dst=unpack_B_dst_val,
                unpack_S_src=input_format,
                unpack_S_dst=unpack_dst,
                pack_S_src=pack_src_format,
                pack_S_dst=output_format,
            )
        ]

    if num_iterations > 1:
        intermediate_config = infer_data_formats(
            input_format,
            input_format,
            is_fp32_dest_acc_en,
            unpacking_to_dest,
            chip_arch,
            input_format_B,
            unpacking_to_srcs,
            register_format_hint=register_format_hint,
            pack_src_from_output=pack_src_from_output,
        )
    else:
        intermediate_config = None

    final_config = infer_data_formats(
        input_format,
        output_format,
        is_fp32_dest_acc_en,
        unpacking_to_dest,
        chip_arch,
        input_format_B,
        unpacking_to_srcs,
        register_format_hint=register_format_hint,
        pack_src_from_output=pack_src_from_output,
    )

    return build_data_formats(num_iterations, intermediate_config, final_config)
