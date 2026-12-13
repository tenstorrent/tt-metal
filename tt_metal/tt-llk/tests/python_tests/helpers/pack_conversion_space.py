# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The pack LLK conversion matrix of Blackhole (cpack_common.h is_packer_to_L1_early_conversion_supported and is_packer_to_L1_late_conversion_supported, asserted
by configure_pack) as the pack_src and output pairs the LLK accepts, and the format pairs the pack conversion sweeps run.
"""

from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import infer_data_formats
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation

F = DataFormat
IO = InputOutputFormat

# configure_pack masks pack_src and pack_dst with 0xF (cpack_common.h), so UInt8, UInt32 and Fp8_e4m3 act as Int8, Int32 and Lf8
_LOW_NIBBLE = {F.UInt8: F.Int8, F.UInt32: F.Int32, F.Fp8_e4m3: F.Lf8}

# early conversion stage: DEST register format -> intermediate format
_EARLY = {
    F.Float32: {F.Float32, F.Tf32, F.Float16_b, F.Bfp8_b, F.Int32, F.Int8},
    F.Float16_b: {F.Tf32, F.Float16_b, F.Bfp8_b, F.Int8},
    F.Float16: {F.Float16, F.Bfp8, F.Lf8, F.Int8},
    F.Int32: {F.Float32, F.Tf32, F.Float16_b, F.Int32, F.Int8},
    F.UInt16: {F.UInt16},
}
_FP32_LATE = {
    F.Float32,
    F.Float16_b,
    F.Float16,
    F.Lf8,
    F.Bfp8,
    F.Bfp4,
    F.Bfp2,
    F.Bfp8_b,
    F.Bfp4_b,
    F.Bfp2_b,
}
_COMBINED_SRC = {
    F.Tf32,
    F.Float16_b,
    F.Bfp8_b,
    F.Bfp4_b,
    F.Bfp2_b,
    F.Float16,
    F.Bfp8,
    F.Bfp4,
    F.Bfp2,
    F.Lf8,
}


def llk_accepts(pack_src: DataFormat, out: DataFormat) -> bool:
    """is_packer_to_L1_conversion_supported(pack_src, out): early or late stage, on the formats as configure_pack sees them (low nibble)."""
    pack_src = _LOW_NIBBLE.get(pack_src, pack_src)
    out = _LOW_NIBBLE.get(out, out)
    if out in _EARLY.get(pack_src, ()):
        return True
    if pack_src == F.Float32:
        return out in _FP32_LATE
    if pack_src in _COMBINED_SRC:
        return out == F.Tf32 or out in _FP32_LATE
    if pack_src == F.Int32:
        return out == F.Int32
    if pack_src == F.UInt16:
        return out == F.UInt16
    if pack_src == F.Int8:
        return out == F.Int8
    return False


def configured_pack_src(formats, dest_acc) -> DataFormat:
    """The packer input format the harness programs: the one TestConfig infers from the pair (test_pack forces Float32 for its ReLU golden only)."""
    fi, fo = formats.input_format, formats.output_format
    d = infer_data_formats(
        input_format=fi,
        output_format=fo,
        is_fp32_dest_acc_en=dest_acc,
        unpacking_to_dest=fi.is_32_bit() and dest_acc == DestAccumulation.Yes,
    )
    return d.pack_src


def pack_src_of(formats, dest_acc) -> DataFormat:
    """The format the packer reads from DEST: the inferred packer input, Float32 for a float input in a 32-bit DEST on Blackhole (the override test_pack applies to its ReLU golden)."""
    src = configured_pack_src(formats, dest_acc)
    if (
        dest_acc == DestAccumulation.Yes
        and get_chip_architecture() == ChipArchitecture.BLACKHOLE
        and not formats.input_format.is_integer()
    ):
        src = F.Float32
    return src


# the A-exponent block floats and Lf8 are inputs only where the stimuli generator and the packers carry them (helpers/stimuli_config.py, helpers/pack.py)
# Tf32 is not an input either: the unpacker configuration rejects srcA Tf32 (helpers/test_config.py)
LLKX_INPUTS = [
    F.Float32,
    F.Float16_b,
    F.Float16,
    F.Int32,
    F.UInt16,
    F.Int8,
    F.UInt8,
    F.UInt32,
    F.Bfp8_b,
    F.Bfp8,
    F.Bfp4,
    F.Bfp2,
    F.Lf8,
]
LLKX_OUTPUTS = [
    F.Float32,
    F.Tf32,
    F.Float16_b,
    F.Float16,
    F.Bfp8_b,
    F.Bfp8,
    F.Bfp4,
    F.Bfp4_b,
    F.Bfp2,
    F.Bfp2_b,
    F.Lf8,
    F.Int32,
    F.Int8,
    F.UInt8,
    F.UInt16,
    F.UInt32,
    F.Fp8_e4m3,
]

# pairs the other pack sweeps already run (all the pairs of six formats, the grid pairs)
_SIX = [F.Float16_b, F.Float16, F.Float32, F.Int32, F.Bfp8_b, F.Bfp4_b]
COVERED = (
    {(i, o) for i in _SIX for o in _SIX}
    | {
        (F.Float16_b, F.Bfp8_b),
        (F.Float32, F.Bfp8_b),
        (F.Float16_b, F.Bfp4_b),
        (F.Float32, F.Bfp4_b),
        (F.Float16_b, F.Float32),
        (F.Float32, F.Float16_b),
    }
    | {(n, n) for n in (F.UInt16, F.UInt32, F.UInt8, F.Int8)}
)


def llkx_formats():
    return [
        IO(i, o) for i in LLKX_INPUTS for o in LLKX_OUTPUTS if (i, o) not in COVERED
    ]


def dest_format_of(input_format, dest_acc) -> DataFormat:
    """The format the unpacker leaves in DEST: integers stay as they are, floats are Float32 with a 32-bit DEST and else a 16-bit float of the input exponent family."""
    if input_format.is_integer():
        return input_format
    if dest_acc == DestAccumulation.Yes:
        return F.Float32
    return F.Float16 if input_format.is_exponent_A() else F.Float16_b


def llkx_accs(formats):
    """DEST accumulation modes of the pair for which the LLK accepts the packer conversion from the format DEST holds, and the harness configures the packer for that format
    (the format inference takes pack_src from the output for integers, which would misread a float DEST).
    """
    out = []
    for a in get_valid_dest_accumulation_modes(formats):
        src = pack_src_of(formats, a)
        if llk_accepts(src, formats.output_format) and src == dest_format_of(
            formats.input_format, a
        ):
            out.append(a)
    return out


_A_BFP = {F.Bfp8, F.Bfp4, F.Bfp2}
_A_SRC = {F.Float16, F.Bfp8, F.Bfp4, F.Bfp2, F.Lf8}


def hw_undefined_reason(formats, dest_acc):
    """Why a pair the LLK matrix accepts has no value-preserving result on the hardware, or None.

    The matrix (cpack_common.h) is a software assertion and is wider than the packer: the RTL simulation assertions (blackhole_tensix_core_architecture.md, Formats) take a
    5-bit exponent block float or FP8 e4m3 only from FP16A, and integer outputs only from integers. Measured on the card: the listed pairs return the same bytes on main and
    on the pack head, and the bytes are no function of the datum, so no golden can hold them. The pack sweep runs them and records the mismatch as an expected failure.
    The gap is not new (main accepts the same pairs); it is tracked in tt-metal #ISSUE.
    """
    src = pack_src_of(formats, dest_acc)
    out = formats.output_format
    if out in _A_BFP and src not in _A_SRC:
        return "A-exponent block float from a packer input with an 8-bit exponent: the packer does not rebias (reads back 0 or inf)"
    if out == F.Lf8:
        return "Lf8 (e5m2) output from the packer reads back as zeros and fixed patterns, not the datum"
    if out == F.Int8 and src in (F.Float16, F.Float16_b):
        return "float datum of a 16-bit DEST into Int8: the result is not a function of the datum (same bits give different bytes)"
    if (
        out in (F.Int8, F.UInt8)
        and formats.input_format in (F.Int8, F.UInt8)
        and out != formats.input_format
    ):
        return "Int8 and UInt8 into each other in a 16-bit DEST: the low 3 magnitude bits are lost and unsigned into signed reads back 0"
    return None
