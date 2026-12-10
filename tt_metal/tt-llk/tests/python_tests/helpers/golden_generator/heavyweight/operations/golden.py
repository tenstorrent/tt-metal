# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Per-operation goldens.

An operation declares its own pipeline in :meth:`Golden.build_chain`, the
sequence of data-transfer blocks and maths the hardware runs.
:meth:`Golden.run` executes it.

The block methods here return a :class:`~.chain.Step` rather than doing the
work, so an op composes them into a chain that runs later. They live here rather
than in :mod:`.chain`, which knows nothing about hardware.

Writing a test never involves the blocks: name the operation and the
architecture, then call it with tensors.

    golden = get_golden(Op.DataCopy, QUASAR)
    result = golden.run(stimuli, in_format, out_format)
"""

from dataclasses import dataclass, field, fields
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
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
from helpers.llk_params import DestAccumulation, PackerReluType, StochasticRounding
from helpers.tile_constants import MAX_FACE_R_DIM, MAX_NUM_FACES, MAX_TILE_ELEMENTS

from ..data_transfer_blocks import PackEdgeMask
from ..data_transfer_blocks.data_transfer_blocks import (
    DEST_32_BIT_FORMATS,
    DataTransferBlocks,
    as_dest_acc,
)
from ..data_transfer_blocks.l1_codec import datums_per_tile, tile_bytes_for
from ..data_transfer_blocks.storage import flush_output_subnormals
from .chain import Chain, Dest, In, Out, Reg, Registers, Slot, StageRecord, Step

if TYPE_CHECKING:
    # arch imports this module to build its table of pipelines, so the name is
    # only borrowed for the annotation and never at run time.
    from .arch import Arch


@dataclass(frozen=True)
class FoldLayout:
    """Tile grid of an op that folds consecutive input tiles into each output.

    The default :attr:`Golden.LAYOUT`. An op with its own grid declares its
    own frozen dataclass, and ``run`` builds it from the keyword arguments
    named after its fields.
    """

    #: Consecutive input tiles of every operand accumulated into one Dest.
    num_tiles_per_output: int = 1


@dataclass
class OpConfig:
    """How one invocation of an operation is configured.

    Not a register file. This is the set of knobs the chain is *built* from,
    fixed before it runs. Data flows through :class:`~.chain.Registers`.
    """

    in_formats: Sequence[DataFormat]
    out_format: DataFormat
    dest_format: DataFormat
    geometry: Dict = field(default_factory=dict)
    #: Input tiles folded into each output tile. How they fold is the op's.
    tiles_per_output: int = 1
    #: Output tiles the chain produces, one ``Out`` slot each.
    output_tiles: int = 1
    #: The op's :attr:`Golden.LAYOUT`, as this run passed it.
    layout: object = field(default_factory=FoldLayout)
    relu_type: PackerReluType = PackerReluType.NoRelu
    relu_threshold: float = 0.0
    edge_mask: Optional[PackEdgeMask] = None
    stoch_rnd: StochasticRounding = StochasticRounding.No


def check_source_layout(
    tile_count: int, geometry: Dict, dense_layout: bool = False
) -> None:
    """Refuse a stimuli layout this model cannot infer.

    ``pack_to_l1`` strides by the tile's own datum count, which matches the
    harness's ``write_matrix_w_tile_dimensions`` but not its default
    ``write_matrix``, which always strides by ``MAX_TILE_ELEMENTS``. The two
    agree only at a full tile or a single tile.
    """
    per_tile = datums_per_tile(**geometry)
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


def is_l1_image(operand) -> bool:
    """Whether `operand` is already an L1 image, as opposed to a tensor to pack."""
    return isinstance(operand, (bytes, bytearray, memoryview))


PACK_EFFECT_KEYWORDS = frozenset(
    {"relu_type", "relu_threshold", "edge_mask", "stoch_rnd"}
)


def check_pack_effects(pack_effects: Dict, layout_keywords: Sequence[str] = ()) -> Dict:
    """Reject a keyword that would otherwise fail later, inside OpConfig.

    ``run`` funnels surplus keywords into :class:`OpConfig`, so a misspelling
    would be reported against a class the caller never named.
    """
    unknown = sorted(set(pack_effects) - PACK_EFFECT_KEYWORDS)
    if unknown:
        raise TypeError(
            f"got unexpected keyword argument(s) {unknown}. The surplus "
            f"keywords are this op's tile layout {sorted(layout_keywords)} "
            f"and the pack effects {sorted(PACK_EFFECT_KEYWORDS)}."
        )
    return pack_effects


class Golden:
    """An operation, expressed as a chain of data-transfer blocks."""

    op_name: str = "golden"

    def __init__(
        self,
        arch: Optional["Arch"] = None,
        blocks: Optional[DataTransferBlocks] = None,
    ):
        """Bind the architecture this golden runs on.

        `arch` is a ``ChipArchitecture`` or one of :mod:`.arch`'s profiles, and
        normally comes from ``get_golden``. `blocks` overrides the profile's
        blocks, for a test driving one architecture's op through another's.
        """
        if arch is None and blocks is None:
            raise TypeError(
                f"{type(self).__name__} has no architecture. Build it with "
                f"get_golden(op, arch, ...), or pass arch= / blocks= explicitly."
            )
        if arch is not None:
            # Imported here because arch imports this module for its table of
            # pipelines, so the dependency only runs one way until construction.
            from .arch import profile_for

            arch = profile_for(arch)
        self.arch = arch
        self.blocks = blocks if blocks is not None else arch.blocks()
        #: What the most recent run built, for a failing test to print. Every
        #: run overwrites both, so read them straight after the run you want.
        self.last_chain: Optional[Chain] = None
        self.last_dest_format: Optional[DataFormat] = None

    # ------------------------------------------------------------------
    # What an operation declares
    # ------------------------------------------------------------------

    def chain_for(self, cfg: OpConfig) -> Chain:
        """The chain a run goes through, recorded and warned about once.

        :meth:`build_chain` stays free of side effects, so looking at a chain
        does not warn the caller again. Everything that runs one comes here.
        """
        chain = self.build_chain(cfg)
        self.last_chain = chain
        self.warn_unmodelled(cfg)
        return chain

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """Say what this operation cannot model on this architecture.

        Called once per run, so a pipeline with a gap warns here rather than
        in the middle of building its chain.
        """

    def build_chain(self, cfg: OpConfig) -> Chain:
        """The pipeline this operation runs, over every output tile.

        Every op declares its own. Output tile ``t`` packs into ``Out(t)``,
        and the input tiles it reads are ``In(operand, tile)`` in L1 order, so
        which inputs feed which output is the chain's to say, not ``run``'s.
        """
        raise NotImplementedError

    #: The dataclass of this op's tile grid. Its fields are ``run``'s
    #: keyword arguments that shape the grid, and an instance reaches
    #: :meth:`tile_grid` and, as ``cfg.layout``, the chain.
    LAYOUT: Type = FoldLayout

    #: Whether every staged input tile must be read. An op that feeds one
    #: operand from Dest, so the device never unpacks some L1 tiles, says no.
    READS_EVERY_INPUT: bool = True

    def tile_grid(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> Tuple[int, int]:
        """``(tiles_per_output, output_tiles)``, once the operands fit `layout`.

        The default folds ``num_tiles_per_output`` consecutive tiles of every
        operand into each output tile, which needs operands of equal size.
        """
        depth = layout.num_tiles_per_output
        if depth <= 0:
            raise ValueError(f"num_tiles_per_output must be positive, got {depth}")
        if len(set(operand_tiles)) > 1:
            raise ValueError(f"operands differ in size: {list(operand_tiles)} tiles")
        if operand_tiles[0] % depth:
            raise ValueError(
                f"{operand_tiles[0]} input tiles is not a multiple of the "
                f"{depth} tiles accumulated per Dest"
            )
        return depth, operand_tiles[0] // depth

    @classmethod
    def layout_keywords(cls) -> List[str]:
        """``run``'s keyword arguments that shape the tile grid."""
        return [f.name for f in fields(cls.LAYOUT)]

    @staticmethod
    def source(operand: int, tile: int = 0) -> In:
        """Register holding one tile of one operand's L1 buffer."""
        return In(operand, tile)

    # ------------------------------------------------------------------
    # The data-transfer blocks, as chainable steps
    # ------------------------------------------------------------------

    def _default_src_format(self, cfg: OpConfig, index: int) -> DataFormat:
        """The src format the kernel unpacks input `index` into, when none is named.

        A Float32 input does not name its own src family, which is the guess
        `Unpack.l1_to_src` refuses to make, so this picks from Dest. The
        harness picks from the output format and lands in the same place,
        pinned by `test_the_float32_src_family_matches_the_harness`.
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
        source: Slot,
        into: Slot,
        index: int,
        src_format: Optional[DataFormat],
    ) -> Step:
        """One unpack step, L1 -> `register`."""
        l1_format = cfg.in_formats[index]
        fmt = src_format or self._default_src_format(cfg, index)
        # Real attribute references rather than names built from strings, so a
        # rename breaks where the linter sees it.
        unpack = {
            Reg.SRC_A: self.blocks.l1_to_srcA,
            Reg.SRC_B: self.blocks.l1_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            regs[into] = unpack(regs[source], l1_format, fmt, **cfg.geometry)

        return Step(f"l1_to_{register}({source})", run, reads=(source,), writes=(into,))

    def _dest_to_register(
        self,
        cfg: OpConfig,
        register: Reg,
        source: Slot,
        into: Slot,
        src_format: Optional[DataFormat],
    ) -> Step:
        """One Dest-feedback step, Dest -> `register`."""
        fmt = src_format or self._default_src_format(cfg, 0)
        convert = {
            Reg.SRC_A: self.blocks.dest_to_srcA,
            Reg.SRC_B: self.blocks.dest_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            # The conversion branches on the **Dest** format, and the src format
            # only decides whether a wide Dest gets its exponent rebiased.
            regs[into] = convert(regs[source], cfg.dest_format, fmt)

        return Step(
            f"dest_to_{register}({source})", run, reads=(source,), writes=(into,)
        )

    def l1_to_srcA(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.SRC_A,
        index: int = 0,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcA."""
        return self._l1_to_register(cfg, Reg.SRC_A, source, into, index, src_format)

    def l1_to_srcB(
        self,
        cfg: OpConfig,
        source: Slot = In(1),
        into: Slot = Reg.SRC_B,
        index: int = 1,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcB."""
        return self._l1_to_register(cfg, Reg.SRC_B, source, into, index, src_format)

    def l1_to_srcS(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.SRC_S,
        index: int = 0,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcS."""
        l1_format = cfg.in_formats[index]
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.l1_to_srcS(
                regs[source], l1_format, src_format, dest_acc=dest_acc, **cfg.geometry
            )

        return Step(f"l1_to_srcS({source})", run, reads=(source,), writes=(into,))

    def l1_to_dest(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Dest(),
        index: int = 0,
    ) -> Step:
        """Seed Dest straight from an L1 buffer, bypassing the src registers.

        Not shared with :meth:`_l1_to_register`, whose third argument is a src
        format where this one takes the Dest format.
        """
        l1_format = cfg.in_formats[index]
        # Read off the Dest format, as l1_to_srcS does. At the default, a
        # 32-bit Dest is refused as a 16-bit one the caller asked to widen.
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.l1_to_dest(
                regs[source],
                l1_format,
                cfg.dest_format,
                dest_acc=dest_acc,
                **cfg.geometry,
            )

        return Step(f"l1_to_dest({source})", run, reads=(source,), writes=(into,))

    def dest_to_srcA(
        self,
        cfg: OpConfig,
        source: Slot = Dest(),
        into: Slot = Reg.SRC_A,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcA, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_A, source, into, src_format)

    def dest_to_srcB(
        self,
        cfg: OpConfig,
        source: Slot = Dest(),
        into: Slot = Reg.SRC_B,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcB, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_B, source, into, src_format)

    def dest_to_l1(
        self, cfg: OpConfig, into: Slot = Out(), source: Slot = Dest()
    ) -> Step:
        """Pack Dest out to the L1 buffer `into`, with the packer's effects."""

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.dest_to_l1(
                regs[source],
                cfg.out_format,
                cfg.dest_format,
                relu_type=cfg.relu_type,
                relu_threshold=cfg.relu_threshold,
                edge_mask=cfg.edge_mask,
                stoch_rnd=cfg.stoch_rnd,
                **cfg.geometry,
            )

        return Step(f"dest_to_l1({into})", run, reads=(source,), writes=(into,))

    def src_to_dest(
        self,
        cfg: OpConfig,
        fn: Callable[[Registers], torch.Tensor],
        *,
        reads: Sequence[Slot] = (Reg.SRC_A,),
        into: Slot = Dest(),
        accumulate: bool = False,
        name: Optional[str] = None,
    ) -> Step:
        """The maths between the src registers and Dest.

        `fn` supplies the arithmetic and the block decides how the result
        lands in Dest.

        `name` labels the step in a trace, defaulting to the operation's own
        name. Pass it for a second src-to-Dest step that is something else,
        such as the datacopy seeding Dest in a reuse-dest chain.

        With `accumulate` the result is added to what Dest already holds, and
        each pass rounds to Dest precision.
        """

        # Accumulating reads Dest too, so declare it. Otherwise dry_run calls
        # an accumulate-before-any-write chain sound.
        declared_reads = tuple(reads)
        if accumulate and into not in declared_reads:
            declared_reads += (into,)

        def run(regs: Registers) -> None:
            # Subscript, not .get: a missing Dest means the chain put an
            # accumulating step before anything wrote the slot.
            current = regs[into] if accumulate else None
            regs[into] = self.blocks.src_to_dest(fn(regs), cfg.dest_format, current)

        if name is None:
            name = f"{self.op_name}+=" if accumulate else self.op_name
        elif accumulate:
            name = f"{name}+="
        return Step(name, run, reads=declared_reads, writes=(into,))

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def _promote_dest_acc(
        self,
        in_format: DataFormat,
        out_format: DataFormat,
        dest_acc: Union[bool, DestAccumulation],
    ) -> bool:
        """`dest_acc` as the device ran it, not as the caller asked for it.

        The harness's own rule, so the golden promotes exactly where
        ``TestConfig`` does. The architecture is passed rather than defaulted,
        which would read the session's chip and be wrong for a host test
        driving another architecture's blocks.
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
        """Blame the promotion, not a dest_acc the caller never passed.

        Without this, resolve_dest_format sees the promoted dest_acc and tells
        a caller who passed False to pass False.
        """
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
        return list(in_formats)

    def _make_config(
        self,
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        operands: int,
        geometry: Dict,
        tiles_per_output: int,
        dest_format: Optional[DataFormat],
        dest_acc: Union[bool, DestAccumulation],
        pack_effects: Dict,
        output_tiles: int = 1,
        layout: Optional[object] = None,
    ) -> Tuple[List[DataFormat], OpConfig]:
        """Normalise one run's arguments into an :class:`OpConfig`.

        Returns the expanded `in_formats` alongside the config, since a single
        format given for several operands has to be broadcast before use.

        Also applies the `dest_acc` promotion, so a caller passes what its
        test asked for rather than what ``TestConfig`` substituted.
        """
        in_formats = self._expand_formats(in_formats, operands)
        layout = self.LAYOUT() if layout is None else layout
        if not isinstance(layout, self.LAYOUT):
            raise TypeError(
                f"{type(self).__name__} takes a {self.LAYOUT.__name__} layout, "
                f"got {type(layout).__name__}"
            )
        asked_for = as_dest_acc(dest_acc)
        # Operand 0 alone, matching param_config: a binary op with a distinct
        # input_format_B is promoted on A's format on the device too.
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
            tiles_per_output=tiles_per_output,
            output_tiles=output_tiles,
            layout=layout,
            **check_pack_effects(pack_effects, self.layout_keywords()),
        )
        self.last_dest_format = cfg.dest_format
        return in_formats, cfg

    def _operand_tiles(
        self, operand: int, values, fmt: DataFormat, geometry: Dict
    ) -> int:
        """Whole tiles in one operand, tensor or L1 image."""
        if is_l1_image(values):
            return self._image_tiles(operand, values, fmt, geometry)
        per_tile = datums_per_tile(**geometry)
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
        """Each operand's L1 image: the bytes :meth:`run` would lay out for it.

        Packs the stimuli once per test. Hand the images to :meth:`run` and to
        ``StimuliConfig``, and both sides read the same bytes without packing
        twice. Tiles sit back to back, the
        ``use_dense_tile_dimensions=True`` layout.
        """
        if isinstance(stimuli, torch.Tensor):
            stimuli = [stimuli]
        if isinstance(in_formats, DataFormat):
            in_formats = [in_formats] * len(stimuli)
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)
        return [
            bytes(self.blocks.pack_to_l1(tensor, fmt, **geometry))
            for tensor, fmt in zip(stimuli, in_formats)
        ]

    @staticmethod
    def _image_tiles(operand: int, image, fmt: DataFormat, geometry: Dict) -> int:
        """Whole tiles in an operand handed over as an L1 image."""
        tile_bytes = tile_bytes_for(fmt, **geometry)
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
        dense_layout: bool = False,
        trace: Optional[List[StageRecord]] = None,
        dest_out: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the operation on stimuli and return the result values.

        Stages every tile of every operand as ``In(operand, tile)``, runs the
        chain once and unpacks its ``Out`` tiles in order. Which inputs feed
        which output is the chain's to declare, so no op overrides this.

        An operand may be a tensor or an L1 image from :meth:`pack_stimuli`,
        which is used as it is. The keywords named in
        fields of :attr:`LAYOUT` shape the tile grid, and the rest are pack
        effects. Pass a list as `dest_out` to collect each output tile's Dest
        before the pack.
        """
        if isinstance(stimuli, torch.Tensor) or is_l1_image(stimuli):
            stimuli = [stimuli]
        layout = self.LAYOUT(
            **{
                name: kwargs.pop(name)
                for name in self.layout_keywords()
                if name in kwargs
            }
        )
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)
        formats = self._expand_formats(in_formats, len(stimuli))
        operand_tiles = [
            self._operand_tiles(i, values, fmt, geometry)
            for i, (values, fmt) in enumerate(zip(stimuli, formats))
        ]
        tiles_per_output, output_tiles = self.tile_grid(layout, operand_tiles)
        in_formats, cfg = self._make_config(
            formats,
            out_format,
            operands=len(stimuli),
            geometry=geometry,
            tiles_per_output=tiles_per_output,
            output_tiles=output_tiles,
            layout=layout,
            dest_format=dest_format,
            dest_acc=dest_acc,
            pack_effects=kwargs,
        )
        # An image states its own layout. Only a tensor leaves it to be inferred.
        dense_layout = dense_layout or all(is_l1_image(v) for v in stimuli)
        for count in operand_tiles:
            check_source_layout(count, geometry, dense_layout)

        regs = Registers()
        for operand, (values, fmt, count) in enumerate(
            zip(stimuli, in_formats, operand_tiles)
        ):
            # Packed once. A tile's bytes do not depend on its neighbours, so
            # slicing is the same as packing tile by tile.
            image = (
                values
                if is_l1_image(values)
                else self.blocks.pack_to_l1(values, fmt, **geometry)
            )
            tile_bytes = tile_bytes_for(fmt, **geometry)
            for tile in range(count):
                regs[self.source(operand, tile)] = image[
                    tile * tile_bytes : (tile + 1) * tile_bytes
                ]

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
            self.blocks.unpack_from_l1(packed, out_format, **geometry), out_format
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

        # run_l1 takes a prebuilt cfg, so _make_config never ran for it.
        self.last_dest_format = cfg.dest_format
        regs = chain.run(regs, trace=trace)
        packed = bytearray()
        for tile in range(cfg.output_tiles):
            packed.extend(regs[Out(tile)])
        return packed
