# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The architectures, assembled from units.

An architecture is a small object holding one unit per hardware stage, passed
into :class:`.DataTransferBlocks` (it is not a subclass of the blocks). Today
the architectures differ in three things: which L1 formats they hold, the
unpacker's legality tables, and the multiplier's width per fidelity phase. They
sit side by side in this file so two of them are easy to compare.
"""

from typing import ClassVar, Optional

# The shared legal-pair table, read only to check this model against and to
# word a refusal. constraints.py keeps it private and exposes no accessor.
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import _QUASAR_UNPACK_TO_SRCA_FORMATS
from helpers.format_config import DataFormat

from .l1_support import L1Support
from .storage import (
    BF16_MANT_BITS,
    E8M6_MANT_BITS,
    FP32_MANTISSA_BITS,
    SRC_MANT_BITS,
)
from .units import Fpu, Pack, Sfpu, Unpack

BLOCK_FLOAT_FORMATS = frozenset(f for f in DataFormat if f.is_block_float())
MX_FORMATS = frozenset(f for f in DataFormat if f.is_mx_format())

_QUASAR_TO_SRC_FLOAT = frozenset(
    {DataFormat.Tf32, DataFormat.Float16, DataFormat.Float16_b}
)

_QUASAR_NARROW_FLOAT_DEST = frozenset({DataFormat.Float16, DataFormat.Float16_b})

# Formats the packer can write from any float Dest: the narrow floats and
# every MX format. Fp8_e4m3 is L1-only and belongs here too.
_QUASAR_PACK_NARROW = (
    MX_FORMATS | _QUASAR_NARROW_FLOAT_DEST | frozenset({DataFormat.Fp8_e4m3})
)


class ArchGolden:
    """One unit per hardware stage, for one architecture.

    The SFPU is optional, since only Quasar's is modelled. An architecture
    without one leaves it as None, and asking for it raises.

    The units are annotated class attributes rather than
    ``@property @abstractmethod``. A subclass that overrides a property with a
    plain class attribute leaves ``__abstractmethods__`` empty, so ``ABCMeta``
    would not enforce anything. The check that actually runs is
    ``__init_subclass__`` below.
    """

    #: Which L1 formats this architecture holds, and the checks on them.
    l1: ClassVar[L1Support]
    #: L1 -> SrcA/SrcB/SrcS/Dest.
    unpack: ClassVar[Unpack]
    #: Src registers -> Dest, and Dest back to a src register.
    fpu: ClassVar[Fpu]
    #: Dest -> L1.
    pack: ClassVar[Pack]
    #: Dest -> LREG, the vector arithmetic there, and back to Dest.
    sfpu: ClassVar[Optional[Sfpu]] = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        missing = [u for u in ("l1", "unpack", "fpu", "pack") if not hasattr(cls, u)]
        if missing:
            raise TypeError(
                f"{cls.__name__} is missing {missing}. An architecture supplies "
                f"one unit per hardware stage."
            )


# ----------------------------------------------------------------------
# Quasar: MX formats, no block float. Asking for a Bfp raises.
# ----------------------------------------------------------------------

_QUASAR_L1 = L1Support(
    arch=ChipArchitecture.QUASAR,
    formats=MX_FORMATS
    | frozenset(
        {
            DataFormat.Float32,
            DataFormat.Tf32,
            DataFormat.Float16,
            DataFormat.Float16_b,
            DataFormat.Fp8_e4m3,
            DataFormat.Int32,
            DataFormat.Int16,
            DataFormat.UInt16,
            DataFormat.Int8,
            DataFormat.UInt8,
            DataFormat.Int4,
            DataFormat.UInt4,
        }
    ),
    extra_dest_formats=frozenset({DataFormat.UInt16}),
)


#: Src formats whose datums carry mantissa bits below the multiplier's first
#: phase. The FPU skips a phase no operand can feed, so a multiply on two
#: narrow operands runs one phase whatever the fidelity asked for. Named in
#: ``has_low_mantissa``, Quasar's ``cmath_common.h``.
_QUASAR_LOW_MANTISSA_SRC_FORMATS = frozenset(
    {DataFormat.Float16, DataFormat.Tf32, DataFormat.Float32}
)


class QuasarArch(ArchGolden):
    """Quasar, the only architecture with a SrcS register."""

    l1 = _QUASAR_L1

    # Integers stay in their own width. Int32 is missing because it only unpacks
    # to Dest or SrcS. MxFp4's 2x register formats are also left out: the
    # hardware produces them, but this golden does not model their layout, so
    # it refuses them instead of answering with the plain MxFp4 layout.
    unpack = Unpack(
        _QUASAR_L1,
        to_src_formats={
            **{f: _QUASAR_TO_SRC_FLOAT for f in MX_FORMATS},
            DataFormat.Float32: _QUASAR_TO_SRC_FLOAT,
            DataFormat.Tf32: _QUASAR_TO_SRC_FLOAT,
            DataFormat.Float16: _QUASAR_TO_SRC_FLOAT,
            DataFormat.Float16_b: _QUASAR_TO_SRC_FLOAT,
            DataFormat.Fp8_e4m3: _QUASAR_TO_SRC_FLOAT,
            DataFormat.Int16: frozenset({DataFormat.Int16}),
            DataFormat.UInt16: frozenset({DataFormat.UInt16}),
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
            DataFormat.Int4: frozenset({DataFormat.Int8}),
            DataFormat.UInt4: frozenset({DataFormat.UInt8}),
        },
        to_dest_formats={
            **{f: _QUASAR_NARROW_FLOAT_DEST for f in MX_FORMATS},
            DataFormat.Float32: frozenset({DataFormat.Float32})
            | _QUASAR_NARROW_FLOAT_DEST,
            DataFormat.Tf32: frozenset({DataFormat.Float32})
            | _QUASAR_NARROW_FLOAT_DEST,
            DataFormat.Float16: _QUASAR_NARROW_FLOAT_DEST,
            DataFormat.Float16_b: _QUASAR_NARROW_FLOAT_DEST,
            DataFormat.Fp8_e4m3: _QUASAR_NARROW_FLOAT_DEST,
            DataFormat.Int32: frozenset({DataFormat.Int32}),
            DataFormat.Int16: frozenset({DataFormat.Int16}),
            DataFormat.UInt16: frozenset({DataFormat.UInt16}),
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
        },
        hardware_src_formats=_QUASAR_UNPACK_TO_SRCA_FORMATS,
        has_srcs=True,
        src_mantissa_bits={DataFormat.Float16_b: SRC_MANT_BITS},
    )
    fpu = Fpu(
        _QUASAR_L1,
        mantissa_split=(7, 7),
        dest_ties_away=False,
        low_mantissa_src_formats=_QUASAR_LOW_MANTISSA_SRC_FORMATS,
        # Measured on the Quasar simulator only.
        mov_truncates=True,
    )

    #: Quasar inverts the edge-mask register, so a set bit masks the datum.
    #: ``TestConfig`` also skips the outlier promotion here.
    pack = Pack(
        _QUASAR_L1,
        to_l1_formats={
            DataFormat.Float32: _QUASAR_PACK_NARROW
            | frozenset({DataFormat.Float32, DataFormat.Tf32}),
            DataFormat.Float16: _QUASAR_PACK_NARROW,
            DataFormat.Float16_b: _QUASAR_PACK_NARROW,
            DataFormat.Int32: frozenset(
                {DataFormat.Int32, DataFormat.Int8, DataFormat.UInt8}
            ),
            DataFormat.Int16: frozenset({DataFormat.Int16}),
            DataFormat.UInt16: frozenset({DataFormat.UInt16}),
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
        },
        edge_mask_masked_when_set=True,
        promotes_outlier_to_32_bit_dest=False,
        # Quasar's packer converts a 32-bit Dest itself, so it reads Dest's own
        # format. Wormhole and Blackhole let the gasket convert first.
        gasket_converts_wide_dest=False,
        # Measured on the Quasar simulator only.
        saturates_integer_output=True,
        dest_ties_away=False,
    )
    # Measured on the Quasar simulator only.
    sfpu = Sfpu()


# ----------------------------------------------------------------------
# Wormhole and Blackhole: block float, no MX.
# ----------------------------------------------------------------------

# What the packer's early conversion narrows a 32-bit Dest to, and whether it
# rounds. ReLU and the edge mask meet these widths. Float16 and Fp8_e4m3
# convert late instead, where the effects still see Dest.
_WH_BH_EARLY_CONVERSION = {
    DataFormat.Float32: (FP32_MANTISSA_BITS, True),
    DataFormat.Tf32: (SRC_MANT_BITS, True),
    DataFormat.Float16_b: (BF16_MANT_BITS, True),
    DataFormat.Bfp8_b: (E8M6_MANT_BITS, True),
    DataFormat.Bfp4_b: (E8M6_MANT_BITS, True),
    DataFormat.Bfp2_b: (E8M6_MANT_BITS, True),
}

# The multiplier's phase split, as (srcA, srcB) mantissa bits per phase, with
# srcA reaching only 9 of the 10 the register holds.
_WH_BH_MANTISSA_SPLIT = (4, 6)
_WH_BH_MULTIPLIER_SRCA_BITS = 9

_WORMHOLE_L1 = L1Support(
    arch=ChipArchitecture.WORMHOLE,
    formats=BLOCK_FLOAT_FORMATS
    | frozenset(
        {
            DataFormat.Float32,
            DataFormat.Tf32,
            DataFormat.Float16,
            DataFormat.Float16_b,
            DataFormat.Int32,
            DataFormat.UInt32,
            DataFormat.UInt16,
            DataFormat.Int8,
            DataFormat.UInt8,
        }
    ),
)


class WormholeArch(ArchGolden):
    """Wormhole: block float, **no MX**.

    ``Fp8_e4m3`` is absent because Wormhole's only fp8 is Lf8 (e5m2), which has
    no ``DataFormat`` in the harness and so no codec. The unpacker's pair table
    is empty, which means it is not modelled, not that every pair is legal.
    The FPU's mantissa split is set though, so a multiply still decomposes into
    phases.
    """

    l1 = _WORMHOLE_L1
    unpack = Unpack(_WORMHOLE_L1)
    # dest_ties_away is left unset on purpose, here and on the Pack below. The
    # evidence for ties away from zero only covers the matmul path, not the add
    # and subtract modelled here. While it is unset, a Dest write that lands on
    # a tie raises a warning.
    fpu = Fpu(
        _WORMHOLE_L1,
        mantissa_split=_WH_BH_MANTISSA_SPLIT,
        multiplier_srcA_bits=_WH_BH_MULTIPLIER_SRCA_BITS,
    )
    pack = Pack(
        _WORMHOLE_L1,
        early_conversion=_WH_BH_EARLY_CONVERSION,
        block_float_via_bfp8=True,
    )


_BLACKHOLE_L1 = L1Support(
    arch=ChipArchitecture.BLACKHOLE,
    formats=BLOCK_FLOAT_FORMATS
    | frozenset(
        {
            DataFormat.Float32,
            DataFormat.Tf32,
            DataFormat.Float16,
            DataFormat.Float16_b,
            DataFormat.Fp8_e4m3,
            DataFormat.Int32,
            DataFormat.UInt32,
            DataFormat.UInt16,
            DataFormat.Int8,
            DataFormat.UInt8,
        }
    ),
)


class BlackholeArch(ArchGolden):
    """Blackhole: block float, **no MX**."""

    l1 = _BLACKHOLE_L1
    unpack = Unpack(_BLACKHOLE_L1)
    # A 16-bit Dest write rounds ties away from zero here, not to even.
    fpu = Fpu(
        _BLACKHOLE_L1,
        mantissa_split=_WH_BH_MANTISSA_SPLIT,
        multiplier_srcA_bits=_WH_BH_MULTIPLIER_SRCA_BITS,
        dest_ties_away=True,
    )
    pack = Pack(
        _BLACKHOLE_L1,
        early_conversion=_WH_BH_EARLY_CONVERSION,
        truncating_outputs=frozenset({DataFormat.Fp8_e4m3}),
        truncating_from_16_bit_dest=frozenset({DataFormat.Float16_b}),
        block_float_via_bfp8=True,
        dest_ties_away=True,
    )


__all__ = [
    "BLOCK_FLOAT_FORMATS",
    "MX_FORMATS",
    "ArchGolden",
    "BlackholeArch",
    "QuasarArch",
    "WormholeArch",
]
