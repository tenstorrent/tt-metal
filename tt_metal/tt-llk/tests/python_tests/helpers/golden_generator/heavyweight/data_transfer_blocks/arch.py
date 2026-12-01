# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The architectures, assembled from units.

An architecture is not a subclass of the blocks. It is a small object holding
one unit per hardware stage, injected into :class:`.DataTransferBlocks`.

The architectures differ in three things today: which L1 formats they hold, the
unpacker's legality tables, and how wide the FPU's multiplier is per fidelity
phase. They are listed side by side here on purpose, so "how does Blackhole
differ from Wormhole" is a diff rather than a walk through two files.
"""

from abc import ABC, abstractmethod

# The shared legal-pair table, read only to check this model against and to
# word a refusal. constraints.py keeps it private and exposes no accessor;
# happy to swap this for one if the owners would rather export it.
from helpers.constraints import _QUASAR_UNPACK_TO_SRCA_FORMATS
from helpers.format_config import DataFormat

from .l1_support import L1Support
from .storage import (
    BF16_MANT_BITS,
    E8M6_MANT_BITS,
    FP32_MANTISSA_BITS,
    SRC_MANT_BITS,
    SRC_STORAGE_FORMATS,
)
from .units import Fpu, Pack, Unpack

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


class ArchGolden(ABC):
    """One unit per hardware stage, for one architecture.

    No SFPU unit yet: nothing here models the SFPU, so the member would be an
    empty class every architecture had to supply.
    """

    @property
    @abstractmethod
    def l1(self) -> L1Support:
        """Which L1 formats this architecture holds, and the checks on them."""

    @property
    @abstractmethod
    def unpack(self) -> Unpack:
        """L1 -> SrcA/SrcB/SrcS/Dest."""

    @property
    @abstractmethod
    def fpu(self) -> Fpu:
        """Src registers -> Dest, and Dest back to a src register."""

    @property
    @abstractmethod
    def pack(self) -> Pack:
        """Dest -> L1."""


# ----------------------------------------------------------------------
# Quasar: MX formats, no block float. Asking for a Bfp here raises rather
# than quietly quantizing to something the hardware cannot store.
# ----------------------------------------------------------------------

_QUASAR_L1 = L1Support(
    name="Quasar",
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
            DataFormat.Int8,
            DataFormat.UInt8,
        }
    ),
)


class QuasarArch(ArchGolden):
    """Quasar, the only architecture with a SrcS register."""

    l1 = _QUASAR_L1

    # Integers stay in their own width, and Int32 unpacks to Dest or SrcS only.
    # MxFp4's 2x register formats are omitted: the hardware produces them, but
    # this golden has no model of their datum layout, so it refuses them rather
    # than answering with the plain-MxFp4 one. hardware_src_formats is the
    # shared table that says so, and it keeps this one from ever claiming more
    # than the device does.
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
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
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
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
        },
        hardware_src_formats=_QUASAR_UNPACK_TO_SRCA_FORMATS,
        has_srcs=True,
        src_mantissa_bits={DataFormat.Float16_b: SRC_MANT_BITS},
    )
    fpu = Fpu(_QUASAR_L1, mantissa_split=(7, 7), dest_ties_away=False)

    #: Quasar inverts the edge-mask register, so a set bit masks the datum,
    #: the opposite of Wormhole and Blackhole. And ``TestConfig`` skips the
    #: outlier promotion here, so a Float16_b Dest packed to Float16 is a
    #: state this device really runs.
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
            DataFormat.Int8: frozenset({DataFormat.Int8}),
            DataFormat.UInt8: frozenset({DataFormat.UInt8}),
        },
        edge_mask_masked_when_set=True,
        promotes_outlier_to_32_bit_dest=False,
        # Quasar's packer converts a 32-bit Dest itself, so it reads Dest's own
        # format. Wormhole and Blackhole let the gasket convert first.
        gasket_converts_wide_dest=False,
    )


# ----------------------------------------------------------------------
# Wormhole and Blackhole: block float, no MX.
# ----------------------------------------------------------------------

# What the packer's early conversion narrows a 32-bit Dest to, and whether it
# rounds. ReLU and the edge mask run after it, so they meet these widths.
# Float16 and Fp8_e4m3 convert late instead, where the effects still see Dest.
_WH_BH_EARLY_CONVERSION = {
    DataFormat.Float32: (FP32_MANTISSA_BITS, True),
    DataFormat.Tf32: (SRC_MANT_BITS, True),
    DataFormat.Float16_b: (BF16_MANT_BITS, True),
    # Block floats leave early as E8M6; the late stage applies the shared block
    # exponent as a bit-slice, so it drops the low bits on every architecture.
    DataFormat.Bfp8_b: (E8M6_MANT_BITS, True),
    DataFormat.Bfp4_b: (E8M6_MANT_BITS, True),
    DataFormat.Bfp2_b: (E8M6_MANT_BITS, True),
}

# The multiplier's phase split, as (srcA, srcB) mantissa bits per phase. srcA
# reaches only 9 of the 10 the register holds, which is why no fidelity here is
# exact, unlike Quasar where the four phases rebuild the operands.
_WH_BH_MANTISSA_SPLIT = (4, 6)
_WH_BH_MULTIPLIER_SRCA_BITS = 9

_WORMHOLE_L1 = L1Support(
    name="Wormhole",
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

    ``Fp8_e4m3`` is absent, because Wormhole's only fp8 is Lf8 (e5m2), which has no
    ``DataFormat`` in the harness and so no codec.

    The unpacker's pair table is left empty: unmodelled at that level of detail,
    not a claim that everything is legal. The FPU's mantissa split *is* set, so
    a multiply here decomposes into fidelity phases and does not warn.
    """

    l1 = _WORMHOLE_L1
    unpack = Unpack(_WORMHOLE_L1)
    # Deliberately unset. The evidence for ties away from zero covers the
    # matmul path, not the add and subtract one modelled here, and ties to
    # even is no safer a guess. Unset means a write landing on a tie warns.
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
    name="Blackhole",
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
    # Measured on a card: Float16_b elwadd and elwsub match on 8192/8192 that
    # way, against 1292 and 876 wrong with ties to even.
    fpu = Fpu(
        _BLACKHOLE_L1,
        mantissa_split=_WH_BH_MANTISSA_SPLIT,
        multiplier_srcA_bits=_WH_BH_MULTIPLIER_SRCA_BITS,
        dest_ties_away=True,
    )
    # The packer truncates these on the card where the stimuli codecs round.
    # The three block floats come along because they leave by the same
    # conversion: their lattice is a shared block exponent rather than a
    # mantissa width, but it is floored the same way.
    pack = Pack(
        _BLACKHOLE_L1,
        early_conversion=_WH_BH_EARLY_CONVERSION,
        truncating_outputs=frozenset({DataFormat.Fp8_e4m3}),
        truncating_from_16_bit_dest=frozenset({DataFormat.Float16_b}),
        block_float_via_bfp8=True,
    )


__all__ = [
    "BLOCK_FLOAT_FORMATS",
    "MX_FORMATS",
    "SRC_STORAGE_FORMATS",
    "ArchGolden",
    "BlackholeArch",
    "QuasarArch",
    "WormholeArch",
]
