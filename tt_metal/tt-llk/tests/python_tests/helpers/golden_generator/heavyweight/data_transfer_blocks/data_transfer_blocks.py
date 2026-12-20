# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Value-level model of the L1 <-> register-file data-transfer blocks.

Each block answers one question: given a buffer in L1, what does the consumer
see after the hardware has moved it? **L1 takes bytes**, so a golden op can
chain them:

    l1_bytes -> l1_to_srcA -> [math] -> dest_to_l1 -> l1_bytes

There is no quantization step. Storing a tensor as MxFp8R *is* the
quantization. This class is the facade. The transfers live in units, and an
architecture is a set of those units passed in here.

See `README.md` for what each block models and why.
"""

from typing import FrozenSet, Optional, Sequence, Tuple, Union

import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    MathFidelity,
    MathOperation,
    PackerReluType,
    StochasticRounding,
    Transpose,
)

from .arch import (
    BLOCK_FLOAT_FORMATS,
    MX_FORMATS,
    ArchGolden,
    BlackholeArch,
    QuasarArch,
    WormholeArch,
)
from .l1_support import Geometry, L1Buffer, L1Support

# Re-exported so the operations layer can import the register rules from the
# blocks that apply them, instead of reaching into storage directly. The noqa
# and the __all__ entry both stop autoflake from removing imports that look
# unused.
from .storage import (  # noqa: F401
    BF16_MANT_BITS,
    DEST_32_BIT_FORMATS,
    SRC_MANT_BITS,
    SRC_STORAGE_FORMATS,
    as_dest_acc,
    flush_subnormals,
    saturate_to_integer,
    truncate_mantissa,
)
from .units.fidelity import PhaseMemo
from .units.pack_effects import PackEdgeMask
from .units.sfpu import Dst, Sfpu, SrcSBank, VectorUnit
from .units.warn import UnmodelledHardwareWarning  # noqa: F401


class DataTransferBlocks:
    """The data-transfer blocks for one architecture.

    Construct with an :class:`.arch.ArchGolden`, or use one of the
    architecture factories below.
    """

    def __init__(self, arch: ArchGolden) -> None:
        self.arch = arch
        # The units are shared between goldens and hold no state, so the memo
        # lives here, one per set of blocks.
        self._phase_memo = PhaseMemo()

    # ------------------------------------------------------------------
    # L1 -> registers
    # ------------------------------------------------------------------

    def l1_to_srcA(
        self,
        l1_bytes: L1Buffer,
        l1_format: DataFormat,
        src_format: Optional[DataFormat] = None,
        *,
        transpose: Transpose = Transpose.No,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """Values visible in SrcA after unpacking `l1_bytes` from L1."""
        return self.arch.unpack.l1_to_src(
            l1_bytes, l1_format, src_format, geometry, transpose
        )

    def l1_to_srcB(
        self,
        l1_bytes: L1Buffer,
        l1_format: DataFormat,
        src_format: Optional[DataFormat] = None,
        *,
        transpose: Transpose = Transpose.No,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """Values visible in SrcB. SrcA and SrcB share the datum layout."""
        return self.arch.unpack.l1_to_src(
            l1_bytes, l1_format, src_format, geometry, transpose
        )

    def l1_to_srcS(
        self,
        l1_bytes: L1Buffer,
        l1_format: DataFormat,
        src_format: Optional[DataFormat] = None,
        *,
        dest_acc: Union[bool, DestAccumulation] = False,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """Values visible in SrcS. Quasar only."""
        return self.arch.unpack.l1_to_srcs(
            l1_bytes,
            l1_format,
            src_format,
            dest_acc=dest_acc,
            geometry=geometry,
        )

    def l1_to_dest(
        self,
        l1_bytes: L1Buffer,
        l1_format: DataFormat,
        dest_format: Optional[DataFormat] = None,
        *,
        dest_acc: Union[bool, DestAccumulation] = False,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """Load an L1 buffer straight into Dest, bypassing the src registers."""
        return self.arch.unpack.l1_to_dest(
            l1_bytes,
            l1_format,
            dest_format,
            dest_acc=dest_acc,
            geometry=geometry,
        )

    # ------------------------------------------------------------------
    # Src registers <-> Dest
    # ------------------------------------------------------------------

    def src_to_dest(
        self,
        values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        current: Optional[torch.Tensor] = None,
        *,
        mov: bool = False,
    ) -> torch.Tensor:
        """Write a math result into Dest, replacing or accumulating.

        `mov` marks the write as a MOV, which truncates on an architecture
        whose FPU says so.
        """
        return self.arch.fpu.src_to_dest(values, dest_format, current, mov=mov)

    def dest_to_srcA(
        self,
        dest_values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        src_format: DataFormat = DataFormat.Float16_b,
    ) -> torch.Tensor:
        """Move Dest back into SrcA, so an op can use its own result as an operand."""
        return self.arch.fpu.dest_to_src(dest_values, dest_format, src_format)

    def dest_to_srcB(
        self,
        dest_values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        src_format: DataFormat = DataFormat.Float16_b,
    ) -> torch.Tensor:
        """Move Dest back into SrcB. See :meth:`dest_to_srcA`."""
        return self.arch.fpu.dest_to_src(dest_values, dest_format, src_format)

    # ------------------------------------------------------------------
    # Dest -> L1
    # ------------------------------------------------------------------

    def dest_to_l1(
        self,
        dest_values: torch.Tensor,
        l1_format: DataFormat,
        dest_format: DataFormat = DataFormat.Float32,
        *,
        relu_type: PackerReluType = PackerReluType.NoRelu,
        relu_threshold: float = 0.0,
        edge_mask: Optional[PackEdgeMask] = None,
        stoch_rnd: StochasticRounding = StochasticRounding.No,
        geometry: Geometry = Geometry(),
        l1_acc_onto: Optional[L1Buffer] = None,
    ) -> bytearray:
        """Pack Dest into L1, the T2 half mirroring :meth:`l1_to_srcA`.

        `l1_acc_onto` is what L1 already holds, for L1 accumulation.
        """
        return self.arch.pack.dest_to_l1(
            dest_values,
            l1_format,
            dest_format,
            relu_type=relu_type,
            relu_threshold=relu_threshold,
            edge_mask=edge_mask,
            stoch_rnd=stoch_rnd,
            geometry=geometry,
            l1_acc_onto=l1_acc_onto,
        )

    def srcs_to_l1(
        self,
        srcs_values: torch.Tensor,
        l1_format: DataFormat,
        srcs_format: DataFormat,
        *,
        geometry: Geometry = Geometry(),
    ) -> bytearray:
        """Pack SrcS into L1, the PACK1 half mirroring :meth:`l1_to_srcS`.
        Quasar only.

        The packer converts from a SrcS holding `srcs_format` as from a Dest
        holding it. An MX output, which SrcS packs slice by slice, is not
        modelled.
        """
        self.arch.unpack.check_has_srcs()
        if l1_format.is_mx_format():
            raise ValueError(
                f"a pack of SrcS to {l1_format}, whose blocks follow the SrcS "
                f"slices, is not modelled"
            )
        return self.arch.pack.dest_to_l1(
            srcs_values, l1_format, srcs_format, geometry=geometry
        )

    # ------------------------------------------------------------------
    # L1 access and format queries
    # ------------------------------------------------------------------

    def pack_to_l1(
        self,
        tensor: torch.Tensor,
        l1_format: DataFormat,
        *,
        geometry: Geometry = Geometry(),
    ) -> bytearray:
        """Lay `tensor` out in L1 as `l1_format`. This is where precision is lost."""
        return self.arch.l1.write(tensor, l1_format, geometry)

    def unpack_from_l1(
        self,
        l1_bytes: L1Buffer,
        l1_format: DataFormat,
        *,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """Read `l1_bytes` back as values, before any src-register conversion."""
        return self.arch.l1.read(l1_bytes, l1_format, geometry)

    def supports(self, l1_format: DataFormat) -> bool:
        """Whether this golden can move `l1_format` through L1 on this arch."""
        return self.arch.l1.supports(l1_format)

    @property
    def supported_dest_formats(self) -> FrozenSet[DataFormat]:
        """Dest formats available on this architecture."""
        return self.arch.l1.dest_formats

    @property
    def chip_architecture(self) -> ChipArchitecture:
        """The chip these blocks model, for ``effective_dest_acc``."""
        return self.arch.l1.arch

    def src_format(self, l1_format: DataFormat) -> DataFormat:
        """The src-register storage format the unpacker lands `l1_format` in."""
        return self.arch.unpack.src_format(l1_format)

    def srcs_format(
        self, l1_format: DataFormat, dest_acc: Union[bool, DestAccumulation] = False
    ) -> DataFormat:
        """The SrcS storage format the unpacker lands `l1_format` in."""
        return self.arch.unpack.srcs_format(l1_format, dest_acc)

    def dest_format_for(
        self,
        l1_input_format: DataFormat,
        dest_acc: Union[bool, DestAccumulation] = False,
    ) -> DataFormat:
        """The Dest format for an op whose *input* was `l1_input_format`."""
        return self.arch.unpack.dest_format_for(l1_input_format, dest_acc)

    def resolve_dest_format(
        self,
        dest_format: Optional[DataFormat],
        l1_input_format: DataFormat,
        dest_acc: Union[bool, DestAccumulation],
    ) -> DataFormat:
        """The Dest format to run with: derived from the input, or validated."""
        return self.arch.unpack.resolve_dest_format(
            dest_format, l1_input_format, dest_acc
        )

    # ------------------------------------------------------------------
    # FPU methods, forwarded one by one so an operation never holds the Fpu.
    # ------------------------------------------------------------------

    def fpu_broadcast(
        self,
        values: torch.Tensor,
        broadcast_type: BroadcastType,
        geometry: Geometry = Geometry(),
    ) -> torch.Tensor:
        """A register's tiles as the FPU reads them broadcast."""
        return self.arch.fpu.broadcast(values, broadcast_type, geometry)

    def fpu_elementwise(
        self, operation: MathOperation, srcA: torch.Tensor, srcB: torch.Tensor
    ) -> torch.Tensor:
        """One element-wise FPU operation on two src registers."""
        return self.arch.fpu.elementwise(operation, srcA, srcB)

    def fpu_sum_of_products(
        self, srcB_rows: torch.Tensor, srcA_cols: torch.Tensor
    ) -> torch.Tensor:
        """One matrix multiply, accumulated wider than its operands."""
        return self.arch.fpu.sum_of_products(srcB_rows, srcA_cols)

    def fpu_column_max(self, srcA_face: torch.Tensor) -> torch.Tensor:
        """GMPOOL, one SrcA face pooled to the maximum of each column."""
        return self.arch.fpu.column_max(srcA_face)

    def fpu_models_fidelity(self, in_format: DataFormat) -> bool:
        """Whether a multiply on `in_format` decomposes into fidelity phases."""
        return self.arch.fpu.models_fidelity(in_format)

    def fpu_phases(
        self,
        math_fidelity: MathFidelity,
        srcA_format: Optional[DataFormat] = None,
        srcB_format: Optional[DataFormat] = None,
    ) -> Sequence[int]:
        """The phase indices a multiply at `math_fidelity` runs."""
        return self.arch.fpu.phases(math_fidelity, srcA_format, srcB_format)

    def fpu_operand_halves(
        self, srcA: torch.Tensor, srcB: torch.Tensor, phase: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The slice of each operand this multiplier takes on `phase`."""
        return self.arch.fpu.operand_halves(srcA, srcB, phase, self._phase_memo)

    def fpu_partial_product(
        self,
        srcA: torch.Tensor,
        srcB: torch.Tensor,
        phase: int,
        dest_format: Optional[DataFormat] = None,
    ) -> torch.Tensor:
        """One fidelity phase of a multiply: window, multiply, flush."""
        return self.arch.fpu.partial_product(
            srcA, srcB, phase, dest_format, self._phase_memo
        )

    def fpu_warn_split_unmodelled(self, trace_label: str) -> None:
        """Say so when a multiply here falls back to the exact product."""
        self.arch.fpu.warn_split_unmodelled(trace_label)

    # ------------------------------------------------------------------
    # SFPU methods, forwarded the same way. Only Quasar has one.
    # ------------------------------------------------------------------

    @property
    def _sfpu(self) -> Sfpu:
        if self.arch.sfpu is None:
            raise ValueError(
                f"the SFPU is not modelled on {self.chip_architecture.name}"
            )
        return self.arch.sfpu

    def sfpu_dst(self) -> Dst:
        """A Dst for the SFPU to work on, all zeros."""
        return self._sfpu.dst()

    def sfpu_srcs(self, slices: int, srcs_format: DataFormat) -> SrcSBank:
        """A SrcS for the SFPU to work on, one bank of zeros per slice."""
        return self._sfpu.srcs(slices, srcs_format)

    def sfpu_vector_unit(
        self, dst: Dst, passes: int, srcs: Optional[SrcSBank] = None
    ) -> VectorUnit:
        """The SFPU in its reset state on `dst` and `srcs`, run as `passes`
        loop trips."""
        return self._sfpu.vector_unit(dst, passes, srcs)


# Factory functions rather than subclasses, because a subclass would bring back
# a place to override a transfer. Plain functions rather than ``partial``,
# which loses the docstring, the signature and the return annotation.


def QuasarDataTransferBlocks() -> DataTransferBlocks:
    """Quasar: MX formats, no block float, and the only SrcS register."""
    return DataTransferBlocks(QuasarArch())


def WormholeDataTransferBlocks() -> DataTransferBlocks:
    """Wormhole: block float, no MX."""
    return DataTransferBlocks(WormholeArch())


def BlackholeDataTransferBlocks() -> DataTransferBlocks:
    """Blackhole: block float, no MX, plus Fp8_e4m3."""
    return DataTransferBlocks(BlackholeArch())


__all__ = [
    "BF16_MANT_BITS",
    "BLOCK_FLOAT_FORMATS",
    "BlackholeArch",
    "BlackholeDataTransferBlocks",
    "DEST_32_BIT_FORMATS",
    "DataTransferBlocks",
    "L1Buffer",
    "L1Support",
    "MX_FORMATS",
    "PackEdgeMask",
    "QuasarArch",
    "QuasarDataTransferBlocks",
    "SRC_MANT_BITS",
    "SRC_STORAGE_FORMATS",
    "UnmodelledHardwareWarning",
    "WormholeArch",
    "WormholeDataTransferBlocks",
    "as_dest_acc",
    "flush_subnormals",
    "saturate_to_integer",
    "truncate_mantissa",
]
