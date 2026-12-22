# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Per-operation goldens.

Each op declares its pipeline in :meth:`Golden.build_chain`, built from the
block methods here, and :meth:`Golden.run` executes it. A test only needs:

    golden = get_golden(DataCopySpec(), QUASAR)
    result = golden.run(stimuli, in_format, out_format)
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    TYPE_CHECKING,
    Callable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import torch
from helpers.data_format_inference import effective_dest_acc
from helpers.format_config import DataFormat
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    L1Accumulation,
    PackerReluType,
    StochasticRounding,
    Transpose,
)
from helpers.tile_constants import MAX_FACE_R_DIM, MAX_NUM_FACES, MAX_TILE_ELEMENTS

from ..data_transfer_blocks import Geometry, PackEdgeMask
from ..data_transfer_blocks.data_transfer_blocks import (
    DEST_32_BIT_FORMATS,
    DataTransferBlocks,
    as_dest_acc,
)
from ..data_transfer_blocks.l1_codec import datums_per_tile, tile_bytes_for
from ..data_transfer_blocks.storage import flush_output_subnormals
from .chain import (
    Chain,
    Dest,
    In,
    Out,
    Reg,
    Registers,
    Slot,
    SrcS,
    StageRecord,
    Step,
)

if TYPE_CHECKING:
    # arch imports this module to build its table of pipelines, so the name is
    # only borrowed for the annotation and never at run time.
    from .arch import Arch


@dataclass(frozen=True)
class FoldLayout:
    """Default tile grid: consecutive input tiles fold into each output tile."""

    #: Input tiles of every operand accumulated into one Dest.
    num_tiles_per_output: int = 1

    @property
    def tiles_per_output(self) -> int:
        """Input tiles folded into each output tile."""
        return self.num_tiles_per_output


@dataclass(frozen=True)
class PackEffects:
    """What the packer does to Dest on its way to L1, beyond the format."""

    relu_type: PackerReluType = PackerReluType.NoRelu
    relu_threshold: float = 0.0
    edge_mask: Optional[PackEdgeMask] = None
    stoch_rnd: StochasticRounding = StochasticRounding.No
    #: Whether the packer adds onto what L1 already holds rather than
    #: overwriting it. The run then needs that L1, as `l1_acc_onto`.
    l1_acc: L1Accumulation = L1Accumulation.No


class SfpuModel(Enum):
    """How a golden runs an SFPU op on Dest."""

    #: Instruction by instruction on the Vector Unit model.
    Granular = auto()
    #: The op's result computed straight on the Dest values with torch.
    Simplified = auto()


@dataclass
class OpConfig:
    """The settings a chain is built from, fixed before it runs."""

    in_formats: Sequence[DataFormat]
    out_format: DataFormat
    dest_format: DataFormat
    geometry: Geometry = field(default_factory=Geometry)
    #: Output tiles, one ``Out`` slot each.
    output_tiles: int = 1
    #: Instance of the op's :attr:`Golden.LAYOUT`.
    layout: object = field(default_factory=FoldLayout)
    pack: PackEffects = field(default_factory=PackEffects)
    #: How an SFPU op runs on Dest.
    sfpu_model: SfpuModel = SfpuModel.Granular

    @property
    def tiles_per_output(self) -> int:
        """Input tiles folded into each output tile, read off the layout."""
        return self.layout.tiles_per_output


def check_source_layout(
    tile_count: int, geometry: Geometry, dense_layout: bool = False
) -> None:
    """Refuse several partial tiles unless the caller says they are dense.

    ``write_matrix`` strides tiles by ``MAX_TILE_ELEMENTS``, ``pack_to_l1`` by
    their own size.
    """
    per_tile = datums_per_tile(geometry.num_faces, geometry.face_r_dim)
    if not dense_layout and tile_count > 1 and per_tile != MAX_TILE_ELEMENTS:
        raise ValueError(
            f"{tile_count} tiles of {per_tile} datums is ambiguous: this packs "
            f"tiles {per_tile} apart, but StimuliConfig.write_matrix strides the "
            f"source by {MAX_TILE_ELEMENTS} for any tile size, so the two agree "
            f"only at {MAX_TILE_ELEMENTS} datums per tile or on a single tile. "
            f"If the stimuli came from use_dense_tile_dimensions=True, which "
            f"strides by the tile's own size, say so with dense_layout=True, "
            f"since this cannot tell from the tensor alone. Otherwise hand over real "
            f"L1 buffers with run_l1."
        )


def _as_slots(slots: Union[Slot, Sequence[Slot]]) -> Tuple[Slot, ...]:
    """One slot or several, as a tuple."""
    return tuple(slots) if isinstance(slots, (list, tuple)) else (slots,)


def _joined(regs: Registers, sources: Tuple[Slot, ...]) -> bytes:
    """The L1 buffers in `sources`, end to end."""
    if len(sources) == 1:
        return regs[sources[0]]
    return b"".join(bytes(regs[slot]) for slot in sources)


def _gathered(regs: Registers, slots: Tuple[Slot, ...]) -> torch.Tensor:
    """The tensors in `slots`, end to end, one tile after another."""
    if len(slots) == 1:
        return regs[slots[0]]
    return torch.cat([regs[slot].reshape(-1) for slot in slots])


def _scatter(regs: Registers, slots: Tuple[Slot, ...], values: torch.Tensor) -> None:
    """`values` back into `slots`, an equal share each."""
    if len(slots) == 1:
        regs[slots[0]] = values
        return
    for slot, tile in zip(slots, values.reshape(len(slots), -1)):
        regs[slot] = tile


def _slot_names(slots: Tuple[Slot, ...]) -> str:
    """A step label: the slot, or the first and last of several."""
    if len(slots) == 1:
        return str(slots[0])
    return f"{slots[0]}..{slots[-1]}"


def is_l1_image(operand) -> bool:
    """Whether `operand` is already an L1 image, as opposed to a tensor to pack."""
    return isinstance(operand, (bytes, bytearray, memoryview))


class Golden:
    """An operation, expressed as a chain of data-transfer blocks."""

    op_name: str = "golden"

    def __init__(
        self,
        arch: Optional["Arch"] = None,
        blocks: Optional[DataTransferBlocks] = None,
    ):
        """`arch` usually comes from ``get_golden``. `blocks` overrides its blocks."""
        if arch is None and blocks is None:
            raise TypeError(
                f"{type(self).__name__} has no architecture. Build it with "
                f"get_golden(spec, arch), or pass arch= / blocks= explicitly."
            )
        if arch is not None:
            # Imported here, since arch imports this module.
            from .arch import profile_for

            arch = profile_for(arch)
        self.arch = arch
        self.blocks = blocks if blocks is not None else arch.blocks()
        #: The latest run's chain and Dest format, for a failing test to print.
        self.last_chain: Optional[Chain] = None
        self.last_dest_format: Optional[DataFormat] = None

    # ------------------------------------------------------------------
    # What an operation declares
    # ------------------------------------------------------------------

    def chain_for(self, cfg: OpConfig) -> Chain:
        """Build the chain for a run, record it and warn once."""
        # run resolves the layout, but a hand-built cfg for run_l1 may not.
        if not isinstance(cfg.layout, self.LAYOUT):
            raise TypeError(
                f"{type(self).__name__} needs cfg.layout to be a "
                f"{self.LAYOUT.__name__}, got {type(cfg.layout).__name__}"
            )
        chain = self.build_chain(cfg)
        self.last_chain = chain
        self.warn_unmodelled(cfg)
        return chain

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """Warn about what this op cannot model. Called once per run."""

    def build_chain(self, cfg: OpConfig) -> Chain:
        """The op's pipeline over every output tile.

        Reads ``In(operand, tile)`` in L1 order, packs tile ``t`` into ``Out(t)``.
        """
        raise NotImplementedError

    #: Dataclass of the op's tile grid, passed to ``run`` as `layout`.
    LAYOUT: Type = FoldLayout

    #: Refuse input tiles the chain never reads. Reuse-dest reads only some.
    READS_EVERY_INPUT: bool = True

    def output_tile_count(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> int:
        """Output tiles the run produces, once the operands fit `layout`."""
        depth = layout.tiles_per_output
        if depth <= 0:
            raise ValueError(f"num_tiles_per_output must be positive, got {depth}")
        if len(set(operand_tiles)) > 1:
            raise ValueError(f"operands differ in size: {list(operand_tiles)} tiles")
        if operand_tiles[0] % depth:
            raise ValueError(
                f"{operand_tiles[0]} input tiles is not a multiple of the "
                f"{depth} tiles accumulated per Dest"
            )
        return operand_tiles[0] // depth

    def _resolve_layout(self, layout: Optional[object]) -> object:
        """`layout`, or the op's default, refusing another op's layout class."""
        if layout is None:
            return self.LAYOUT()
        if not isinstance(layout, self.LAYOUT):
            raise TypeError(
                f"{type(self).__name__} takes a {self.LAYOUT.__name__} layout, "
                f"got {type(layout).__name__}"
            )
        return layout

    @staticmethod
    def packs_tiles_together(cfg: OpConfig) -> bool:
        """Whether one pack can write several output tiles. Not when the
        packer works per tile: an L1 accumulation adds onto each tile's own
        L1, and an edge mask built from a bare list of row selectors reads it
        from the first tile's row on."""
        mask = cfg.pack.edge_mask
        per_tile_mask = (
            mask is not None
            and not isinstance(mask.select, int)
            and mask.select_period is None
        )
        return cfg.pack.l1_acc == L1Accumulation.No and not per_tile_mask

    @classmethod
    def tile_groups(
        cls, cfg: OpConfig, independent: bool = True
    ) -> List[Tuple[int, ...]]:
        """The output tiles a chain runs a step on at once.

        Every tile together when `independent` says each tile runs the same
        steps on its own data, as one step on all of them costs about what one
        tile does, and the pack can write them together. A tile at a time
        otherwise.
        """
        tiles = tuple(range(cfg.output_tiles))
        if independent and cls.packs_tiles_together(cfg):
            return [tiles]
        return [(tile,) for tile in tiles]

    @staticmethod
    def source(operand: int, tile: int = 0) -> In:
        """Register holding one tile of one operand's L1 buffer."""
        return In(operand, tile)

    # ------------------------------------------------------------------
    # The data-transfer blocks, as chainable steps
    # ------------------------------------------------------------------

    def _default_src_format(self, cfg: OpConfig, index: int) -> DataFormat:
        """The src format input `index` unpacks into when none is named.

        Float32 takes it from Dest, as the harness does (see
        ``test_the_float32_src_family_matches_the_harness``).
        """
        l1_format = cfg.in_formats[index]
        if l1_format in (DataFormat.Float32, DataFormat.Tf32) and cfg.dest_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        ):
            return cfg.dest_format
        return self.blocks.src_format(l1_format)

    def _l1_to_register(
        self,
        cfg: OpConfig,
        register: Reg,
        source: Union[Slot, Sequence[Slot]],
        into: Slot,
        index: int,
        src_format: Optional[DataFormat],
        transpose: Transpose,
    ) -> Step:
        """One unpack step, L1 -> `register`.

        Several `source` slots are read as one buffer, in order, as a tilize
        reads whole rows that span tiles.
        """
        sources = _as_slots(source)
        l1_format = cfg.in_formats[index]
        fmt = src_format or self._default_src_format(cfg, index)
        # Attribute references, not string names, so a rename fails at lint time.
        unpack = {
            Reg.SRC_A: self.blocks.l1_to_srcA,
            Reg.SRC_B: self.blocks.l1_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            regs[into] = unpack(
                _joined(regs, sources),
                l1_format,
                fmt,
                transpose=transpose,
                geometry=cfg.geometry,
            )

        name = f"l1_to_{register}({_slot_names(sources)})"
        if transpose == Transpose.Yes:
            name += ".T"
        return Step(name, run, reads=sources, writes=(into,))

    def _dest_to_register(
        self,
        cfg: OpConfig,
        register: Reg,
        source: Union[Slot, Sequence[Slot]],
        into: Slot,
        src_format: Optional[DataFormat],
    ) -> Step:
        """One Dest-feedback step, Dest -> `register`. Several `source` tiles
        land in the register end to end."""
        sources = _as_slots(source)
        fmt = src_format or self._default_src_format(cfg, 0)
        convert = {
            Reg.SRC_A: self.blocks.dest_to_srcA,
            Reg.SRC_B: self.blocks.dest_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            # Branches on the Dest format. The src format only decides the rebias.
            regs[into] = convert(_gathered(regs, sources), cfg.dest_format, fmt)

        return Step(
            f"dest_to_{register}({_slot_names(sources)})",
            run,
            reads=sources,
            writes=(into,),
        )

    def l1_to_srcA(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.SRC_A,
        index: int = 0,
        src_format: Optional[DataFormat] = None,
        transpose: Transpose = Transpose.No,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcA."""
        return self._l1_to_register(
            cfg, Reg.SRC_A, source, into, index, src_format, transpose
        )

    def l1_to_srcB(
        self,
        cfg: OpConfig,
        source: Slot = In(1),
        into: Slot = Reg.SRC_B,
        index: int = 1,
        src_format: Optional[DataFormat] = None,
        transpose: Transpose = Transpose.No,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcB."""
        return self._l1_to_register(
            cfg, Reg.SRC_B, source, into, index, src_format, transpose
        )

    def l1_to_srcS(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = SrcS(0),
        index: int = 0,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcS."""
        l1_format = cfg.in_formats[index]
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.l1_to_srcS(
                regs[source],
                l1_format,
                src_format,
                dest_acc=dest_acc,
                geometry=cfg.geometry,
            )

        return Step(f"l1_to_srcS({source})", run, reads=(source,), writes=(into,))

    def l1_to_dest(
        self,
        cfg: OpConfig,
        source: Union[Slot, Sequence[Slot]] = In(0),
        into: Union[Slot, Sequence[Slot]] = Dest(),
        index: int = 0,
    ) -> Step:
        """Seed Dest straight from an L1 buffer, bypassing the src registers.

        Several `source` slots are read as one buffer, and several `into`
        slots each take an equal share of it, one tile each.
        """
        sources, intos = _as_slots(source), _as_slots(into)
        l1_format = cfg.in_formats[index]
        # From the Dest format, or a 32-bit Dest is refused as a widening.
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            values = self.blocks.l1_to_dest(
                _joined(regs, sources),
                l1_format,
                cfg.dest_format,
                dest_acc=dest_acc,
                geometry=cfg.geometry,
            )
            for slot, tile in zip(intos, values.reshape(len(intos), -1)):
                regs[slot] = tile

        return Step(
            f"l1_to_dest({_slot_names(sources)})", run, reads=sources, writes=intos
        )

    def dest_to_srcA(
        self,
        cfg: OpConfig,
        source: Union[Slot, Sequence[Slot]] = Dest(),
        into: Slot = Reg.SRC_A,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcA, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_A, source, into, src_format)

    def dest_to_srcB(
        self,
        cfg: OpConfig,
        source: Union[Slot, Sequence[Slot]] = Dest(),
        into: Slot = Reg.SRC_B,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcB, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_B, source, into, src_format)

    def dest_to_l1(
        self,
        cfg: OpConfig,
        into: Union[Slot, Sequence[Slot]] = Out(),
        source: Union[Slot, Sequence[Slot]] = Dest(),
    ) -> Step:
        """Pack Dest out to the L1 buffer `into`, with the packer's effects.

        Several `source` tiles pack as one buffer, as an untilize writes rows
        that span tiles, and several `into` slots each take an equal share.
        """
        sources, intos = _as_slots(source), _as_slots(into)
        l1_acc = cfg.pack.l1_acc == L1Accumulation.Yes
        if l1_acc and len(intos) > 1:
            raise ValueError(
                "L1 accumulation is modelled one output tile at a time, not "
                "for a pack that spans tiles"
            )

        def run(regs: Registers) -> None:
            dest = (
                regs[sources[0]]
                if len(sources) == 1
                else torch.cat([regs[slot].reshape(-1) for slot in sources])
            )
            l1 = self.blocks.dest_to_l1(
                dest,
                cfg.out_format,
                cfg.dest_format,
                relu_type=cfg.pack.relu_type,
                relu_threshold=cfg.pack.relu_threshold,
                edge_mask=cfg.pack.edge_mask,
                stoch_rnd=cfg.pack.stoch_rnd,
                geometry=cfg.geometry,
                l1_acc_onto=regs[intos[0]] if l1_acc else None,
            )
            if len(intos) == 1:
                regs[intos[0]] = l1
                return
            share = len(l1) // len(intos)
            for i, slot in enumerate(intos):
                regs[slot] = l1[i * share : (i + 1) * share]

        return Step(
            f"dest_to_l1{'+=' if l1_acc else ''}({_slot_names(intos)})",
            run,
            reads=tuple(sources) + (tuple(intos) if l1_acc else ()),
            writes=intos,
        )

    def srcs_to_l1(
        self,
        cfg: OpConfig,
        srcs_format: DataFormat,
        into: Slot = Out(),
        source: Slot = SrcS(2),
    ) -> Step:
        """Pack the SrcS slot `source`, holding `srcs_format`, out to the L1
        buffer `into`."""

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.srcs_to_l1(
                regs[source], cfg.out_format, srcs_format, geometry=cfg.geometry
            )

        return Step(f"srcs_to_l1({into})", run, reads=(source,), writes=(into,))

    def broadcast(
        self,
        cfg: OpConfig,
        slot: Union[Slot, Sequence[Slot]],
        broadcast_type: BroadcastType,
    ) -> Step:
        """Replicate `slot` in place, as the FPU reads it broadcast. Each of
        several slots holds one tile.

        This stands for MOVB2D or an ELW* reading SrcB with its broadcast on,
        and for the MOVD2B and MOVB2D pair that broadcasts a tile already in
        Dest. All of them move values without rounding, so the step changes
        only which datum lands where.
        """

        slots = _as_slots(slot)

        def run(regs: Registers) -> None:
            _scatter(
                regs,
                slots,
                self.blocks.fpu_broadcast(
                    _gathered(regs, slots), broadcast_type, cfg.geometry
                ),
            )

        name = f"bcast_{broadcast_type.value.lower()}({_slot_names(slots)})"
        return Step(name, run, reads=slots, writes=slots)

    def src_to_dest(
        self,
        cfg: OpConfig,
        fn: Callable[[Registers], torch.Tensor],
        *,
        reads: Sequence[Slot] = (Reg.SRC_A,),
        into: Union[Slot, Sequence[Slot]] = Dest(),
        accumulate: bool = False,
        mov: bool = False,
        name: Optional[str] = None,
    ) -> Step:
        """Math from the src registers into Dest, computed by `fn`.

        `name` labels the step in a trace. With `accumulate` the result adds
        onto Dest, rounding to Dest precision. `mov` marks the write as a MOV,
        which truncates on an architecture whose FPU says so. Several `into`
        tiles take `fn`'s result an equal share each, in order.
        """
        intos = _as_slots(into)
        # Accumulating reads Dest, so declare it for dry_run.
        declared_reads = tuple(reads)
        if accumulate:
            declared_reads += tuple(s for s in intos if s not in declared_reads)

        def run(regs: Registers) -> None:
            # Subscript, so accumulating before any write raises.
            current = _gathered(regs, intos) if accumulate else None
            _scatter(
                regs,
                intos,
                self.blocks.src_to_dest(fn(regs), cfg.dest_format, current, mov=mov),
            )

        if name is None:
            name = f"{self.op_name}+=" if accumulate else self.op_name
        elif accumulate:
            name = f"{name}+="
        return Step(name, run, reads=declared_reads, writes=intos)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def _promote_dest_acc(
        self,
        in_format: DataFormat,
        out_format: DataFormat,
        dest_acc: Union[bool, DestAccumulation],
    ) -> bool:
        """`dest_acc` as the device ran it, by ``TestConfig``'s promotion rule.

        The arch is passed, not read from the session, for cross-arch host tests.
        """
        if not isinstance(dest_acc, DestAccumulation):
            dest_acc = DestAccumulation.Yes if dest_acc else DestAccumulation.No
        return as_dest_acc(
            effective_dest_acc(
                in_format, out_format, dest_acc, arch=self.blocks.chip_architecture
            )
        )

    def _check_promoted_dest_format(
        self,
        in_format: DataFormat,
        out_format: DataFormat,
        dest_format: DataFormat,
    ) -> None:
        """Blame the promotion, not a dest_acc the caller never passed."""
        if dest_format in DEST_32_BIT_FORMATS:
            return
        raise ValueError(
            f"a {in_format} input with a {out_format} output is the "
            f"combination TestConfig promotes to dest_acc=Yes, so the device "
            f"runs a 32-bit Dest even though this call passed dest_acc=False. "
            f"dest_format={dest_format} is 16-bit, so it is not the Dest that "
            f"runs. Pass a 32-bit dest_format, or leave it as None to derive "
            f"one."
        )

    @staticmethod
    def _expand_formats(
        in_formats: Union[DataFormat, Sequence[DataFormat]], operands: int
    ) -> List[DataFormat]:
        """One format per operand, broadcasting a single format to all."""
        if isinstance(in_formats, DataFormat):
            return [in_formats] * operands
        formats = list(in_formats)
        # zip would stop at the shorter list and quietly drop operands.
        if len(formats) != operands:
            raise ValueError(
                f"{operands} operands need {operands} input formats, got "
                f"{len(formats)}: {[str(f) for f in formats]}"
            )
        return formats

    def _make_config(
        self,
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        operands: int,
        geometry: Geometry,
        dest_format: Optional[DataFormat],
        dest_acc: Union[bool, DestAccumulation],
        output_tiles: int = 1,
        layout: Optional[object] = None,
        pack: Optional[PackEffects] = None,
        sfpu_model: SfpuModel = SfpuModel.Granular,
    ) -> Tuple[List[DataFormat], OpConfig]:
        """Normalise one run's arguments into an :class:`OpConfig`.

        Also returns the expanded formats, and applies the `dest_acc` promotion.
        """
        in_formats = self._expand_formats(in_formats, operands)
        layout = self._resolve_layout(layout)
        pack = PackEffects() if pack is None else pack
        if not isinstance(pack, PackEffects):
            raise TypeError(f"pack must be a PackEffects, got {type(pack).__name__}")
        asked_for = as_dest_acc(dest_acc)
        # Promoted on operand 0 alone, as param_config does.
        dest_acc = self._promote_dest_acc(in_formats[0], out_format, dest_acc)
        if dest_acc and not asked_for and dest_format is not None:
            self._check_promoted_dest_format(in_formats[0], out_format, dest_format)
        cfg = OpConfig(
            in_formats=in_formats,
            out_format=out_format,
            dest_format=self.blocks.resolve_dest_format(
                dest_format, in_formats[0], dest_acc
            ),
            geometry=geometry,
            output_tiles=output_tiles,
            layout=layout,
            pack=pack,
            sfpu_model=sfpu_model,
        )
        self.last_dest_format = cfg.dest_format
        return in_formats, cfg

    def _operand_tiles(
        self, operand: int, values, fmt: DataFormat, geometry: Geometry
    ) -> int:
        """Whole tiles in one operand, tensor or L1 image."""
        if is_l1_image(values):
            return self._image_tiles(operand, values, fmt, geometry)
        per_tile = datums_per_tile(geometry.num_faces, geometry.face_r_dim)
        tiles, remainder = divmod(values.reshape(-1).numel(), per_tile)
        if remainder or not tiles:
            raise ValueError(
                f"operand {operand} has {values.reshape(-1).numel()} datums, "
                f"which is not a whole number of {per_tile}-datum tiles"
            )
        return tiles

    def pack_stimuli(
        self,
        stimuli: Union[torch.Tensor, Sequence[torch.Tensor]],
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        *,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
    ) -> List[bytes]:
        """Each operand's dense L1 image, for both :meth:`run` and ``StimuliConfig``."""
        if isinstance(stimuli, torch.Tensor):
            stimuli = [stimuli]
        in_formats = self._expand_formats(in_formats, len(stimuli))
        geometry = self.operand_geometry(
            Geometry(num_faces=num_faces, face_r_dim=face_r_dim)
        )
        return [
            bytes(self.blocks.pack_to_l1(tensor, fmt, geometry=geometry))
            for tensor, fmt in zip(stimuli, in_formats)
        ]

    def operand_geometry(self, geometry: Geometry) -> Geometry:
        """The layout of the operands' L1 buffers, which is `geometry` unless
        the operation unpacks them somewhere that lays L1 out otherwise."""
        return geometry

    @staticmethod
    def _tile_bytes(fmt: DataFormat, geometry: Geometry) -> int:
        """Bytes one tile of `fmt` takes in L1 laid out as `geometry`."""
        return tile_bytes_for(
            fmt,
            geometry.num_faces,
            geometry.face_r_dim,
            use_srcs=geometry.use_srcs,
            dest_acc=geometry.dest_acc,
        )

    @classmethod
    def _image_tiles(
        cls, operand: int, image, fmt: DataFormat, geometry: Geometry
    ) -> int:
        """Whole tiles in an operand handed over as an L1 image."""
        tile_bytes = cls._tile_bytes(fmt, geometry)
        tiles, remainder = divmod(len(image), tile_bytes)
        if remainder or not tiles:
            raise ValueError(
                f"operand {operand} is an L1 image of {len(image)} bytes, which "
                f"is not a whole number of {tile_bytes}-byte {fmt} tiles at "
                f"{geometry}"
            )
        return tiles

    def run(
        self,
        stimuli: Union[torch.Tensor, Sequence[torch.Tensor]],
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        dest_acc: Union[bool, DestAccumulation] = False,
        dest_format: Optional[DataFormat] = None,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
        num_faces_r_dim: Optional[int] = None,
        dense_layout: bool = False,
        trace: Optional[List[StageRecord]] = None,
        dest_out: Optional[List[torch.Tensor]] = None,
        layout: Optional[object] = None,
        pack: Optional[PackEffects] = None,
        l1_acc_onto: Optional[torch.Tensor] = None,
        sfpu_model: SfpuModel = SfpuModel.Granular,
        twos_complement: bool = False,
    ) -> torch.Tensor:
        """Run the operation on stimuli and return the result values.

        Operands are tensors or :meth:`pack_stimuli` images. `layout` is an
        instance of :attr:`LAYOUT` and `pack` the packer's effects. `dest_out`
        collects each output tile's Dest before the pack. `num_faces_r_dim` is
        the kernel's ``NUM_FACES_R_DIM``, which only a broadcast reads.
        `l1_acc_onto` is what the output buffer holds before the run, such as
        an earlier run's result, which ``PackEffects(l1_acc=Yes)`` adds onto.
        `sfpu_model` is how an SFPU op runs. ``SfpuModel.Simplified`` skips the
        instruction model and computes the op's result straight on Dest, for
        an op too slow to run instruction by instruction. `twos_complement`
        lays integers out in L1 as two's complement words, as
        ``StimuliConfig(twos_complement=True)`` stages them, rather than as
        sign-magnitude, which has no -2**31.
        """
        if isinstance(stimuli, torch.Tensor) or is_l1_image(stimuli):
            stimuli = [stimuli]
        layout = self._resolve_layout(layout)
        geometry = Geometry(
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            num_faces_r_dim=num_faces_r_dim,
            twos_complement=twos_complement,
        )
        formats = self._expand_formats(in_formats, len(stimuli))
        in_geometry = self.operand_geometry(geometry)
        operand_tiles = [
            self._operand_tiles(i, values, fmt, in_geometry)
            for i, (values, fmt) in enumerate(zip(stimuli, formats))
        ]
        output_tiles = self.output_tile_count(layout, operand_tiles)
        in_formats, cfg = self._make_config(
            formats,
            out_format,
            operands=len(stimuli),
            geometry=geometry,
            output_tiles=output_tiles,
            layout=layout,
            dest_format=dest_format,
            dest_acc=dest_acc,
            pack=pack,
            sfpu_model=sfpu_model,
        )
        # Only a tensor's layout needs inferring.
        dense_layout = dense_layout or all(is_l1_image(v) for v in stimuli)
        for count in operand_tiles:
            check_source_layout(count, geometry, dense_layout)

        regs = Registers()
        for operand, (values, fmt, count) in enumerate(
            zip(stimuli, in_formats, operand_tiles)
        ):
            # Packed once and sliced. A tile's bytes do not depend on its neighbours.
            image = (
                values
                if is_l1_image(values)
                else self.blocks.pack_to_l1(values, fmt, geometry=in_geometry)
            )
            tile_bytes = self._tile_bytes(fmt, in_geometry)
            for tile in range(count):
                regs[self.source(operand, tile)] = image[
                    tile * tile_bytes : (tile + 1) * tile_bytes
                ]

        if (cfg.pack.l1_acc == L1Accumulation.Yes) != (l1_acc_onto is not None):
            raise ValueError(
                "PackEffects(l1_acc=Yes) adds onto what L1 already holds, so "
                "pass that as l1_acc_onto, and pass it only then"
            )
        if l1_acc_onto is not None:
            held = self.blocks.pack_to_l1(l1_acc_onto, out_format, geometry=geometry)
            tile_bytes = tile_bytes_for(
                out_format, geometry.num_faces, geometry.face_r_dim
            )
            if len(held) != cfg.output_tiles * tile_bytes:
                raise ValueError(
                    f"l1_acc_onto holds {len(held) // tile_bytes} tiles, the "
                    f"run packs {cfg.output_tiles}"
                )
            for tile in range(cfg.output_tiles):
                regs[Out(tile)] = held[tile * tile_bytes : (tile + 1) * tile_bytes]

        chain = self.chain_for(cfg)
        missing = [str(slot) for slot in chain.inputs() if slot not in regs]
        if missing:
            raise ValueError(
                f"{type(self).__name__}'s chain reads {missing}, which operands "
                f"of {operand_tiles} tiles do not hold"
            )
        ignored = chain.unread(regs.slots()) if self.READS_EVERY_INPUT else []
        if ignored:
            raise ValueError(
                f"{type(self).__name__} was given operands of {operand_tiles} "
                f"tiles but its chain never reads {[str(n) for n in ignored]}, "
                f"so they would be dropped and the result computed from the "
                f"rest. Pass only the operands and tiles this operation takes."
            )
        regs = chain.run(regs, trace=trace)
        packed = bytearray()
        for tile in range(cfg.output_tiles):
            packed.extend(regs[Out(tile)])
            if dest_out is not None:
                dest_out.append(regs[Dest(tile)].flatten().float())
        return flush_output_subnormals(
            self.blocks.unpack_from_l1(packed, out_format, geometry=geometry),
            out_format,
        )

    def run_l1(
        self,
        l1_buffers: Union[Sequence, Mapping[Slot, Sequence[int]], Registers],
        cfg: OpConfig,
        *,
        trace=None,
    ) -> Sequence[int]:
        """Run on L1 buffers and return the output tiles' L1 bytes, for chaining ops."""

        if isinstance(l1_buffers, Registers):
            regs = Registers({n: l1_buffers[n] for n in l1_buffers.slots()})
        elif isinstance(l1_buffers, Mapping):
            regs = Registers(l1_buffers)
        else:
            regs = Registers({In(i): b for i, b in enumerate(l1_buffers)})
        chain = self.chain_for(cfg)

        inputs = chain.inputs()
        missing = [name for name in inputs if name not in regs]
        unused = chain.unread(regs.slots())
        if missing or unused:
            raise ValueError(
                f"{type(self).__name__}'s chain reads "
                f"{[str(n) for n in inputs]}. "
                + (f"It is missing {[str(n) for n in missing]}. " if missing else "")
                + (f"It never reads {[str(n) for n in unused]}. " if unused else "")
                + "Pass the buffers as a mapping keyed by register name."
            )

        # run_l1 skips _make_config, so record the Dest format here.
        self.last_dest_format = cfg.dest_format
        regs = chain.run(regs, trace=trace)
        packed = bytearray()
        for tile in range(cfg.output_tiles):
            packed.extend(regs[Out(tile)])
        return packed
